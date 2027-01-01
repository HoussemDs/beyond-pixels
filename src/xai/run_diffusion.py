"""Write raw diffusion XAI maps for one checkpoint (plan section 6). Test split, own AND paired no_bias images.

Maps come from src/xai/diffusion_maps.py (exact voxel x noise-band decomposition of the class score, complete by construction).
Own and paired images use the SAME (t, eps) draw (noise seed 0, identical to eval_real.py), so a map difference is the causal
effect of the bias. Subjects with bias_label 0 have identical own and paired latents (checked, as in eval_real.paired_errors):
their paired map is copied, not recomputed. Output: <out>/diffusion_maps.npz with band maps float16 (N, bands, 22, 27, 20) for
own and paired, scores, band edges, names, labels. A completeness check against the production scorer (pair_errors) runs on
CHECK_N subjects before the long job; the run aborts if it fails. Resumable: finished chunks are kept in <out>/chunks.
Usage: python src/xai/run_diffusion.py --ckpt C --latents L_test.pt --paired-latents P_test.pt --out DIR [--n-subjects N]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.eval_real import T_MIN, T_MAX, load_set  # noqa: E402
from src.models.latent_unet import LatentUNet3D  # noqa: E402
from src.scoring.diffusion_scorer import make_pairs, pair_errors  # noqa: E402
from src.xai.diffusion_maps import diffusion_maps  # noqa: E402
from src.xai.subset import choose_subset  # noqa: E402

LEVELS = (2, 4, 8, 16, 32, 64, 128)  # latent voxels patched (one voxel = one 8 mm block, same grid as the CNN maps)
CONDS = ("native:morf_signed", "native:lerf_signed", "native:morf_abs", "low:morf_signed", "high:morf_signed", "random")


def _order(m, score, kind, rng=None):
    """Voxel order (flat) for patching. m: (D,H,W) map; score: the subject's class score (sign = the model's decision)."""
    if kind == "random":
        return rng.permutation(m.size)
    sg = 1.0 if score == 0 else float(np.sign(score))
    if kind == "morf_signed":
        return np.argsort(-(sg * m).ravel(), kind="stable")
    if kind == "lerf_signed":
        return np.argsort((sg * m).ravel(), kind="stable")
    return np.argsort(-np.abs(m).ravel(), kind="stable")


def patch_curves(model, x_own, x_pair, band_own, score_own, bias, labels, t, eps, amp, seed, pair_stride=2):
    """Counterfactual patching in latent space: replace the top-k voxels (all channels) of the own latent by the paired
    no_bias latent in the order of each attribution, score with every `pair_stride`-th noise pair (same pairs for all
    conditions). Only subjects with bias_label 1 (changed paired latent). Returns dict of arrays."""
    nb = band_own.shape[1]
    sub = choose_subset(labels, bias, seed)
    sub = sub[bias[sub] == 1]
    ts, es = t[::pair_stride], eps[::pair_stride]
    gshape = tuple(x_own.shape[2:])
    curves = np.full((len(sub), len(CONDS), len(LEVELS)), np.nan, dtype=np.float32)
    s_own = np.zeros(len(sub), dtype=np.float32)
    s_pair = np.zeros(len(sub), dtype=np.float32)
    dev = x_own.device
    for si, i in enumerate(sub):
        m_all = band_own[i].astype(np.float32)  # (bands, D, H, W)
        maps = {"native": m_all.mean(0), "low": m_all[:nb // 4].mean(0), "high": m_all[-(nb // 4):].mean(0)}
        score = float(maps["native"].sum())
        rng = np.random.default_rng(1000 + int(i))
        vols = [x_own[i:i + 1], x_pair[i:i + 1]]
        for cond in CONDS:
            if cond == "random":
                order = _order(maps["native"], score, "random", rng)
            else:
                mk, kind = cond.split(":")
                order = _order(maps[mk], score, kind)
            for k in LEVELS:
                mask = torch.zeros(int(np.prod(gshape)), dtype=torch.bool)
                mask[torch.from_numpy(np.ascontiguousarray(order[:k]))] = True
                mask = mask.view(1, 1, *gshape).to(dev)
                vols.append(torch.where(mask, x_pair[i:i + 1], x_own[i:i + 1]))
        err = pair_errors(model, torch.cat(vols, 0), ts, es, amp=amp)  # (2 + conds*levels, pairs, 2)
        sc = (err[:, :, 0] - err[:, :, 1]).mean(1)
        s_own[si], s_pair[si] = sc[0], sc[1]
        curves[si] = sc[2:].reshape(len(CONDS), len(LEVELS))
        if (si + 1) % 20 == 0:
            print(f"patch curves {si + 1}/{len(sub)}", flush=True)
    return {"subjects": sub, "curves": curves, "score_own32": s_own, "score_paired32": s_pair,
            "levels": np.array(LEVELS), "conds": np.array(CONDS), "pair_stride": pair_stride}


def sanity_maps(x_own, idx, t, eps, n_bands, amp, device, volume_batch, stride=4):
    """Overall native maps of a fully re-initialised UNet (seed 0) on the first subjects: the parameter-randomisation sanity
    check (a method whose maps survive randomisation is unreliable). Fewer pairs (stride) because only similarity is needed."""
    torch.manual_seed(0)
    rm = LatentUNet3D(in_ch=3, base=32, num_classes=2).to(device).eval()
    b, _, _ = diffusion_maps(rm, x_own[idx], t[::stride], eps[::stride], n_bands=min(n_bands, len(t[::stride])), volume_batch=volume_batch, amp=amp)
    return b.mean(1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--latents", required=True)
    p.add_argument("--paired-latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-pairs", type=int, default=64)
    p.add_argument("--n-bands", type=int, default=8, help="8 bands merge exactly into the 4 declared bands (8 pairs each)")
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--n-subjects", type=int, default=0, help="0 = all test subjects; N = first N (smoke test)")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--volume-batch", type=int, default=4)
    p.add_argument("--check-n", type=int, default=4)
    p.add_argument("--sanity-n", type=int, default=16)
    p.add_argument("--max-wall-min", type=float, default=0)
    p.add_argument("--fp32", action="store_true", help="forward passes in fp32 (precision audit); default is fp16 autocast on GPU")
    p.add_argument("--save-float32", action="store_true", help="store the band maps as float32 instead of float16 (V10-7: fp16 storage of values near 1e-5 is coarse)")
    a = p.parse_args(argv)
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.fp32
    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    _cfg = {k: v for k, v in sorted(vars(a).items()) if k not in ("out", "max_wall_min", "chunk")}
    _h = hashlib.sha256(json.dumps(_cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    _cf = out / "chunks" / "CONFIG_HASH"
    if _cf.exists() and _cf.read_text().strip() != _h:
        raise SystemExit(f"chunks in {out} were made with other settings (hash {_cf.read_text().strip()} vs {_h}); use a new --out or delete chunks")
    _cf.write_text(_h)
    print(f"config hash {_h}; torch {torch.__version__}, numpy {np.__version__}, threads {torch.get_num_threads()}", flush=True)

    state = torch.load(a.ckpt, map_location=device, weights_only=False)
    model = LatentUNet3D(in_ch=3, base=32, num_classes=2).to(device)
    model.load_state_dict(state["ema"])
    model.eval()
    ckpt_info = {"step": state.get("step"), "seed": state.get("seed"), "cell_id": state.get("cell_id")}
    print("checkpoint", json.dumps(ckpt_info), flush=True)
    del state
    own, pair = load_set(a.latents), load_set(a.paired_latents)
    assert pair["names"] == own["names"] and (pair["labels"] == own["labels"]).all(), "paired set differs from own set"
    n = len(own["names"]) if not a.n_subjects else min(a.n_subjects, len(own["names"]))
    x_own, x_pair = own["latents"][:n], pair["latents"][:n]
    labels, bias = own["labels"][:n], own["bias"][:n]
    ident = np.array([bool(torch.equal(x_own[i], x_pair[i])) for i in range(n)])
    assert ident[bias == 0].all(), "a bias_label 0 subject has different own and paired latents: copy rule invalid"
    t, eps = make_pairs(x_own.shape[1:], a.n_pairs, T_MIN, T_MAX, a.noise_seed, device)

    # completeness check against the production scorer, on subjects that have a changed paired image when possible
    idx = np.concatenate([np.where(~ident)[0][:a.check_n // 2 + 1], np.where(ident)[0][:a.check_n // 2]])[:a.check_n]
    bm, edges, sc = diffusion_maps(model, x_own[idx], t, eps, n_bands=a.n_bands, volume_batch=a.volume_batch, amp=amp)
    ref = pair_errors(model, x_own[idx], t, eps, amp=amp)
    ref_score = (ref[:, :, 0] - ref[:, :, 1]).mean(1)
    tol = 1e-3 * max(1e-6, float(np.abs(ref_score).max()))
    cmp_ = {"idx": idx.tolist(), "map_sum": sc.tolist(), "scorer": ref_score.tolist(),
            "max_abs_diff": float(np.abs(sc - ref_score).max()), "tol": tol, "amp": amp, "device": device.type}
    (out / "completeness_check.json").write_text(json.dumps(cmp_, indent=1))
    print("completeness", json.dumps({k: cmp_[k] for k in ("max_abs_diff", "tol", "amp", "device")}), flush=True)
    if cmp_["max_abs_diff"] > tol:
        raise SystemExit(f"COMPLETENESS FAILED: maps do not sum to the scorer score ({cmp_['max_abs_diff']} > {tol})")

    todo = [(s, min(s + a.chunk, n)) for s in range(0, n, a.chunk)]
    for ci, (s, e) in enumerate(todo):
        f = out / "chunks" / f"chunk_{s:05d}.npz"
        if f.exists():
            continue
        if a.max_wall_min and (time.time() - t_start) / 60 > a.max_wall_min:
            print(f"MAX_WALL reached before chunk {s}: stopping, chunks kept", flush=True)
            raise SystemExit(3)
        t0 = time.time()
        b_own, edges, s_own = diffusion_maps(model, x_own[s:e], t, eps, n_bands=a.n_bands, volume_batch=a.volume_batch, amp=amp)
        b_pair, s_pair = b_own.copy(), s_own.copy()
        ch = np.where(~ident[s:e])[0]
        if len(ch):
            bp, _, sp = diffusion_maps(model, x_pair[s:e][ch], t, eps, n_bands=a.n_bands, volume_batch=a.volume_batch, amp=amp)
            b_pair[ch], s_pair[ch] = bp, sp
        e_own = pair_errors(model, x_own[s:e], t, eps, amp=amp)
        e_pair = e_own.copy()
        if len(ch):
            e_pair[ch] = pair_errors(model, x_pair[s:e][ch], t, eps, amp=amp)
        np.savez_compressed(f, own=b_own.astype(np.float32 if a.save_float32 else np.float16), paired=b_pair.astype(np.float32 if a.save_float32 else np.float16), score_own=s_own,
                            score_paired=s_pair, err_own=e_own, err_paired=e_pair)
        print(f"chunk {ci + 1}/{len(todo)} subjects {s}-{e} ({len(ch)} with changed image) in {time.time() - t0:.0f}s", flush=True)

    parts = [np.load(out / "chunks" / f"chunk_{s:05d}.npz") for s, _ in todo]
    own_b = np.concatenate([q["own"] for q in parts])
    # exact bias support on the latent grid: squared difference own vs paired latent, summed over channels
    bias_energy = ((x_own - x_pair).float() ** 2).sum(1).cpu().numpy().astype(np.float32)
    if not (out / "patch.npz").exists():
        t0 = time.time()
        pc = patch_curves(model, x_own.to(device), x_pair.to(device), own_b, None, bias, labels, t, eps, amp, a.noise_seed)
        np.savez_compressed(out / "patch.npz", **pc)
        print(f"patch curves done in {time.time() - t0:.0f}s ({len(pc['subjects'])} subjects)", flush=True)
    if not (out / "sanity.npz").exists() and a.sanity_n > 0:
        sub = choose_subset(labels, bias, a.noise_seed)[:a.sanity_n]
        sm = sanity_maps(x_own.to(device), sub, t, eps, a.n_bands, amp, device, a.volume_batch)
        np.savez_compressed(out / "sanity.npz", rand_overall=sm.astype(np.float32), idx=sub)
    np.savez_compressed(out / "diffusion_maps.npz", own=own_b, bias_energy=bias_energy,
                        err_own=np.concatenate([q["err_own"] for q in parts]),
                        err_paired=np.concatenate([q["err_paired"] for q in parts]),
                        paired=np.concatenate([q["paired"] for q in parts]),
                        score_own=np.concatenate([q["score_own"] for q in parts]),
                        score_paired=np.concatenate([q["score_paired"] for q in parts]),
                        band_edges=np.array(edges, dtype=np.float32), t=t.cpu().numpy(), noise_seed=a.noise_seed,
                        names=np.array(own["names"][:n]), labels=labels, bias=bias, changed=~ident,
                        grid=np.array(x_own.shape[2:]))
    (out / "provenance.json").write_text(json.dumps({"ckpt": a.ckpt, "ckpt_info": ckpt_info, "latents": a.latents, "n": n, "n_pairs": a.n_pairs,
                                                      "n_bands": a.n_bands, "noise_seed": a.noise_seed, "amp": amp,
                                                      "minutes": round((time.time() - t_start) / 60, 1)}, indent=1))
    for s, _ in todo:
        (out / "chunks" / f"chunk_{s:05d}.npz").unlink()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
