"""Matched ResNet-18 baseline: same splits, seed scheme, AMP and checkpoint protocol as the diffusion model."""

import copy
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from src.data.dataset import META_FILE, SimBADataset
from src.models.resnet import build_resnet18
from src.training.balance import group_weights
from src.utils import dist as dsys
from src.utils.persist import WallClockStop
from src.utils.run_log import print_header

KEEP_LAST_CKPTS = 3


def prep(x, device, channels_last):
    """Move a batch to the device as float32; optionally channels_last_3d (speed only, same maths)."""
    x = x.to(device, non_blocking=True).float()
    return x.contiguous(memory_format=torch.channels_last_3d) if channels_last else x


def _ema_update(ema, model, decay):
    """Exponential moving average of the weights; BatchNorm buffers are copied."""
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for be, b in zip(ema.buffers(), model.buffers()):
            be.copy_(b)


def _recompute_bn(ema, train_ds, device, use_amp, channels_last, n_vol, seed, batch=2, num_workers=2):
    """BatchNorm fix for EMA weights (declared 16 Nov). The EMA averages the weights but the BN running
    statistics were copied from the live model, so they do not match the averaged weights (diagnosis: bn-ema-diag,
    seed 0 of arm `all`: validation accuracy 52.9 percent with the copied buffers, 91.0 percent after recomputing). Rule:
    before every evaluation of the EMA model, reset all BN running statistics and re-estimate them as a cumulative
    average over a FIXED random subset of n_vol CLEAN (no augmentation) TRAIN volumes (batch 2, no grad, same autocast as
    training). Dropout stays off. Validation, test and counterfactual data are never used."""
    bns = [m for m in ema.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    moms = [b.momentum for b in bns]
    ema.eval()
    for b in bns:
        b.reset_running_stats()
        b.momentum = None  # cumulative moving average over all batches seen
        b.train()
    idx = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(7919 + seed))[:n_vol].tolist()
    try:
        with torch.no_grad():
            for batch_ in DataLoader(Subset(train_ds, idx), batch_size=batch, num_workers=num_workers, shuffle=False):
                x = prep(batch_["image"], device, channels_last)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    ema(x)
    finally:
        for b, m in zip(bns, moms):
            b.momentum = m
        ema.eval()


def _augment(x, gen, shift=3, scale_sd=0.05, noise_sd=0.02):
    """Light augmentation of a z-scored batch (B,1,D,H,W), on the GPU: integer shift of up to `shift` voxels per axis (the
    volume is surrounded by zero background, so the roll wraps zeros), global intensity scale 1 +- scale_sd and Gaussian
    noise noise_sd on non-background voxels. NO flips: the bias sits in the left putamen and a left-right flip would move it
    to the other hemisphere, i.e. change the bias location under test."""
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        sh = torch.randint(-shift, shift + 1, (3,), generator=gen, device=x.device).tolist()
        xi = torch.roll(x[i], shifts=sh, dims=(-3, -2, -1))
        scale = 1.0 + scale_sd * torch.randn((), generator=gen, device=x.device)
        noise = noise_sd * torch.randn(xi.shape, generator=gen, device=x.device)
        out[i] = torch.where(xi != 0, xi * scale + noise, xi)
    return out


def _latest_ckpt(out_dir, cell_id):
    pat = re.compile(rf"^{re.escape(cell_id)}_cnn_ckpt_(\d+)\.pt$")
    best = None
    for p in Path(out_dir).glob(f"{cell_id}_cnn_ckpt_*.pt"):
        m = pat.match(p.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best


def _save_atomic(path, state):
    tmp = path.parent / (path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _prune(out_dir, cell_id):
    pat = re.compile(rf"^{re.escape(cell_id)}_cnn_ckpt_(\d+)\.pt$")
    found = sorted(
        ((int(m.group(1)), p) for p in Path(out_dir).iterdir() if (m := pat.match(p.name))),
        key=lambda x: x[0],
    )
    for _, p in found[:-KEEP_LAST_CKPTS]:
        p.unlink()


@torch.no_grad()
def _evaluate(model, loader, device, use_amp, world, select=None, channels_last=False):
    """Validation loss and accuracy; with select (a set of filenames) also the loss and accuracy on that subset."""
    model.eval()
    total, loss_sum, correct = 0, 0.0, 0
    ms = [0.0, 0, 0]  # matched subset: loss sum, correct, n
    for batch in loader:
        x = prep(batch["image"], device, channels_last)
        y = batch["label"].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
        if select is not None:
            m = torch.tensor([f in select for f in batch["filename"]], device=device)
            ms[0] += F.cross_entropy(logits[m], y[m], reduction="sum").item()
            ms[1] += (logits[m].argmax(1) == y[m]).sum().item()
            ms[2] += int(m.sum())
    loss_sum, correct, total, *ms = dsys.all_sum([loss_sum, correct, total, *ms], device, world)
    if total == 0:
        raise ValueError("validation split is empty")
    if select is not None:
        if ms[2] == 0:
            raise ValueError("matched validation subset is empty")
        return loss_sum / total, correct / total, ms[0] / ms[2], ms[1] / ms[2]
    return loss_sum / total, correct / total


@torch.no_grad()
def _eval_groups(model, loader, device, use_amp, world, channels_last=False):
    """Descriptive only (never used for selection): accuracy on aligned and conflicting subjects."""
    model.eval()
    c = [0, 0, 0, 0]  # aligned correct, aligned n, conflicting correct, conflicting n
    for batch in loader:
        x = prep(batch["image"], device, channels_last)
        y = batch["label"].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        ok = (logits.float().argmax(1) == y).cpu()
        al = batch["bias_label"].long() == batch["label"].long()
        c[0] += int(ok[al].sum()); c[1] += int(al.sum()); c[2] += int(ok[~al].sum()); c[3] += int((~al).sum())
    c = dsys.all_sum(c, device, world)
    return c[0] / max(c[1], 1), c[2] / max(c[3], 1)


def train_cnn(cell_id, data_root, out_dir, seed, epochs, batch_size=4, lr=1e-4,
              weight_decay=1e-4, num_workers=4, normalize=False, warmup_epochs=0, track_split=None,
              select_names=None, accum_steps=1, channels_last=False, deadline=None, heartbeat=25,
              dropout=0.0, aug="none", ema_decay=0.0, label_smoothing=0.0, patience=0, min_epochs=0, bn_recompute=0, balance=False):
    """Train the ResNet-18 baseline and return the path of the best-validation-loss weights.

    The last-epoch weights stay in out_dir as {cell_id}_cnn_ckpt_{epochs-1}.pt (primary rule); best.pt holds
    the best-val-loss epoch (sensitivity). normalize: z-score each volume over nonzero voxels. warmup_epochs W:
    lr ramps (e+1)/(W+1) x base for epochs e < W, then cosine over the remaining epochs-W epochs (W=0 is the
    published protocol). select_names (set of val filenames, src/data/matched_val.py): every epoch also logs val_matched_loss
    and val_matched_acc and keeps the best epoch by matched-val accuracy (ties: lower matched loss) as
    {cell_id}_cnn_bestmatched.pt (S1 primary rule). track_split (e.g. "test"): log aligned/conflicting accuracy per epoch, descriptive only.

    batch_size is per GPU. Under torchrun each rank sees a distinct shard of every epoch.
    accum_steps A: each loaded batch is split into A micro-batches (gradient accumulation, same effective batch,
    lower memory; BatchNorm sees the micro-batch). channels_last: channels_last_3d (speed only). deadline: unix time;
    before an epoch that would not fit (estimated from the last epoch) a WallClockStop is raised, the last checkpoint
    is on disk so the run can resume. All prints are flushed and carry epoch seconds.
    Optional arms (14 Nov, pre-declared in docs/analysis-plan.md, all off by default): dropout p before the classifier,
    aug="light" (shift, intensity scale, noise; no flips), ema_decay d (evaluation and checkpoints use the EMA weights),
    label_smoothing e (training loss only; validation loss stays plain cross-entropy). Early stopping: if patience > 0 and
    select_names is given, training stops after the first epoch e >= min_epochs-1 whose matched-validation accuracy has not
    improved for `patience` epochs (validation data only, never test or conflicting-rich data); the last epoch trained is
    then the "last" rule. Use _latest_ckpt(out_dir, cell_id) to find it.
    """
    rank, world, device = dsys.setup()
    main = dsys.is_main(rank)
    out_dir = Path(out_dir)
    if main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print_header("train_cnn")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True  # fixed input shape: safe, speed only
    torch.manual_seed(seed)
    np.random.seed(seed)

    # evaluation batches use the MICRO-batch size: a full batch of 8 volumes needs 5.8 GB for one BatchNorm output and ran a
    # T4 out of memory on 14 Nov (v2 trains as accum_steps micro-batches of batch_size // accum_steps volumes)
    eval_bs = max(1, batch_size // max(1, accum_steps))
    train_ds = SimBADataset(data_root, cell_id, "train", normalize=normalize, classifier_only=True)
    val_ds = SimBADataset(data_root, cell_id, "val", normalize=normalize, with_filename=select_names is not None,
                          classifier_only=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, sampler=val_sampler, num_workers=num_workers,
                            pin_memory=use_amp, persistent_workers=num_workers > 0)
    track_loader = None
    if track_split:
        track_ds = SimBADataset(data_root, cell_id, track_split, normalize=normalize, classifier_only=True)
        track_loader = DataLoader(track_ds, batch_size=eval_bs, num_workers=num_workers, pin_memory=use_amp,
                                  persistent_workers=num_workers > 0,
                                  sampler=DistributedSampler(track_ds, num_replicas=world, rank=rank, shuffle=False))

    model = build_resnet18(in_ch=1, n_classes=2, dropout=dropout).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last_3d)
    net = DDP(model, device_ids=[device.index] if use_amp else None) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = copy.deepcopy(model).eval() if ema_decay > 0 else None
    eval_net = ema if ema is not None else net  # what is evaluated, checkpointed and exported
    eval_model = ema if ema is not None else model

    start_epoch, best_loss, history, best_m, best_m_epoch = 0, float("inf"), [], (-1.0, float("inf")), -1
    latest = _latest_ckpt(out_dir, cell_id)
    if latest is not None:
        done_epoch, path = latest
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_train", state["model"]))
        if ema is not None:
            ema.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        best_loss = state["best_loss"]
        best_m = tuple(state.get("best_matched", best_m))
        history = state["history"]
        best_m_epoch = int(state.get("best_matched_epoch", -1))
        start_epoch = done_epoch + 1
        if patience and best_m_epoch >= 0 and done_epoch + 1 >= min_epochs and done_epoch - best_m_epoch >= patience:
            start_epoch = epochs  # the early-stopping rule had already fired before the interruption
        if main:
            print(f"resumed {cell_id} cnn after epoch {done_epoch}", flush=True)

    best_path = out_dir / f"{cell_id}_cnn_best.pt"
    bestm_path = out_dir / f"{cell_id}_cnn_bestmatched.pt"
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=seed)
    drop_last = len(train_sampler) % batch_size == 1  # a final batch of 1 breaks BatchNorm; otherwise keep every volume
    weights = None
    if balance:  # group-balanced sampling (3 Dec amendment): same epoch length, 4 class x bias groups drawn equally
        metas = []
        for sid in train_ds.subjects:
            with open(os.path.join(train_ds.split_dir, sid, META_FILE)) as fh:
                m = json.load(fh)
            metas.append((m["label"], m["bias_label"]))
        weights = group_weights(metas)
    epoch_s = None
    for epoch in range(start_epoch, epochs):
        if deadline is not None and epoch_s is not None and time.time() + 1.1 * epoch_s > deadline:
            dsys.cleanup(world)
            raise WallClockStop(f"stopping before epoch {epoch}: next epoch (about {epoch_s:.0f}s) does not fit the wall clock")
        t_ep = time.time()
        if warmup_epochs and epoch <= warmup_epochs:  # at epoch == W the base lr is restored before the cosine starts
            for g in opt.param_groups:
                g["lr"] = lr * ((epoch + 1) / (warmup_epochs + 1) if epoch < warmup_epochs else 1.0)
        epoch_ds = train_ds
        if weights is not None:  # a function of (seed, epoch) only, so every rank and every resume draws the same rows
            g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
            epoch_ds = Subset(train_ds, torch.multinomial(weights, len(train_ds), replacement=True, generator=g).tolist())
            train_sampler = DistributedSampler(epoch_ds, num_replicas=world, rank=rank, shuffle=True, seed=seed)
        train_sampler.set_epoch(epoch)
        train_loader = DataLoader(
            epoch_ds, batch_size=batch_size, num_workers=num_workers,
            sampler=train_sampler, pin_memory=use_amp, drop_last=drop_last,
        )
        net.train()
        gen = torch.Generator(device=device).manual_seed(seed * 100003 + epoch) if aug == "light" else None
        run_loss, run_n = 0.0, 0
        for step, batch in enumerate(train_loader):
            x = prep(batch["image"], device, channels_last)
            if gen is not None:
                x = _augment(x, gen)
            y = batch["label"].long().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if accum_steps > 1 and x.shape[0] >= accum_steps:
                xs, ys = x.chunk(accum_steps), y.chunk(accum_steps)
            else:
                xs, ys = (x,), (y,)
            loss_tot = 0.0
            for xc, yc in zip(xs, ys):
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = net(xc)
                loss = F.cross_entropy(logits.float(), yc, label_smoothing=label_smoothing) * (yc.numel() / y.numel())
                scaler.scale(loss).backward()
                loss_tot += float(loss.detach())
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                _ema_update(ema, model, ema_decay)
            if not math.isfinite(loss_tot):
                raise SystemExit(f"non-finite training loss at epoch {epoch} step {step}: stopping early instead of burning quota")
            run_loss += loss_tot
            run_n += 1
            if main and heartbeat and (step + 1) % heartbeat == 0:
                print(f"  [seed {seed}] epoch {epoch} step {step + 1}/{len(train_loader)} loss {run_loss / run_n:.4f} "
                      f"{time.time() - t_ep:.0f}s", flush=True)
        t_train = time.time() - t_ep
        cur_lr = opt.param_groups[0]["lr"]
        if epoch >= warmup_epochs:
            sched.step()

        if ema is not None and bn_recompute > 0:
            _recompute_bn(ema, train_ds, device, use_amp, channels_last, bn_recompute, seed)
        if select_names is not None:
            val_loss, val_acc, m_loss, m_acc = _evaluate(eval_net, val_loader, device, use_amp, world, select_names,
                                                         channels_last)
        else:
            val_loss, val_acc = _evaluate(eval_net, val_loader, device, use_amp, world, channels_last=channels_last)
        if not math.isfinite(val_loss):
            raise SystemExit(f"non-finite validation loss at epoch {epoch}: stopping early instead of burning quota")
        history.append({"epoch": epoch, "train_loss": run_loss / max(run_n, 1),
                        "val_loss": val_loss, "val_acc": val_acc, "lr": cur_lr})
        if select_names is not None:
            history[-1].update(val_matched_loss=m_loss, val_matched_acc=m_acc)
            if m_acc > best_m[0] or (m_acc == best_m[0] and m_loss < best_m[1]):
                best_m = (m_acc, m_loss)
                best_m_epoch = epoch
                if main:
                    _save_atomic(bestm_path, {"model": eval_model.state_dict(), "epoch": epoch, "val_matched_acc": m_acc,
                                              "val_matched_loss": m_loss})
        if track_loader is not None:
            history[-1]["test_acc_aligned"], history[-1]["test_acc_conflicting"] = _eval_groups(
                eval_net, track_loader, device, use_amp, world, channels_last)
        epoch_s = time.time() - t_ep
        history[-1].update(seconds_epoch=round(epoch_s, 1), seconds_train=round(t_train, 1))
        if main:
            mv = f" matched_val_acc {m_acc:.4f}" if select_names is not None else ""
            print(f"[seed {seed}] epoch {epoch} train {history[-1]['train_loss']:.4f} val_loss {val_loss:.4f} val_acc {val_acc:.4f}{mv} "
                  f"epoch_s {epoch_s:.0f} (train {t_train:.0f}, eval {epoch_s - t_train:.0f})", flush=True)

        if main:
            if val_loss < best_loss:
                best_loss = val_loss
                _save_atomic(best_path, {"model": eval_model.state_dict(), "epoch": epoch,
                                         "val_loss": val_loss, "val_acc": val_acc})

            _save_atomic(out_dir / f"{cell_id}_cnn_ckpt_{epoch}.pt", {
                "epoch": epoch,
                "cell_id": cell_id,
                "seed": seed,
                "model": eval_model.state_dict(),
                "model_train": model.state_dict(),
                "best_matched_epoch": best_m_epoch,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "best_loss": best_loss,
                "best_matched": best_m,
                "history": history,
            })
            _prune(out_dir, cell_id)
        dsys.barrier(world)
        if patience and select_names is not None and (epoch + 1) >= min_epochs and epoch - best_m_epoch >= patience:
            if main:
                print(f"[seed {seed}] early stop after epoch {epoch}: matched-val accuracy best at epoch {best_m_epoch} "
                      f"({best_m[0]:.4f}), no improvement for {epoch - best_m_epoch} epochs (patience {patience})", flush=True)
            break

    dsys.cleanup(world)
    return best_path
