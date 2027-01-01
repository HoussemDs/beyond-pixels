"""Kaggle GPU probe + micro-benchmark (Phase 1, about 10 minutes). Answers, with numbers, before any real job is launched:
 1. What does the session actually give us? (torch.cuda.device_count, nvidia-smi -L): is 'NvidiaTeslaT4' honoured, or is it T4 x2?
 2. How fast is one CNN training step at batch 2/4/8 with and without cudnn.benchmark / channels_last_3d (seconds per
    step, images per second, peak memory, OOM yes/no)? This sets the seconds-per-epoch, the batch/ACCUM choice and
    the seeds per kernel.
 3. Does a larger scorer batch speed up the diffusion eval?
Reading the Kaggle quota meter before and after this kernel tells whether one GPU is billed as two.
Writes /kaggle/working/outputs/bench.json and one RESULT_JSON line per measurement. Synthetic data only, no downloads.
Placeholders: CNN_STEPS, MAX_MIN (hard stop, the kernel exits 0 with whatever it has measured).
"""
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CNN_STEPS = 10  # PLACEHOLDER: timed steps per configuration (plus 2 warm-up steps)
MAX_MIN = 20  # PLACEHOLDER: hard stop
WORK = Path("/kaggle/working/outputs")
T0 = time.time()
RES = []


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rec(kind, **kw):
    kw["kind"] = kind
    RES.append(kw)
    print("RESULT_JSON bench " + json.dumps(kw, sort_keys=True), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "bench.json").write_text(json.dumps(RES, indent=1))


def time_left():
    return MAX_MIN * 60 - (time.time() - T0)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    hits = glob.glob("/kaggle/input/**/src/models/resnet.py", recursive=True)
    root = Path(hits[0]).parents[2]
    sys.path.insert(0, str(root))
    import torch
    import torch.nn.functional as F

    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    rec("env", torch=torch.__version__, cuda=torch.version.cuda, device_count=torch.cuda.device_count(),
        names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], nvidia_smi=smi,
        mem_gb=[round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1) for i in range(torch.cuda.device_count())])
    # HF persistence check: is the HF_TOKEN secret visible to an API-pushed kernel, and can we reach HF? Booleans and the
    # account name only, the token is never printed.
    try:
        from src.utils import persist
        tok = persist.get_token()
        info = {"token_visible": bool(tok)}
        if tok:
            from huggingface_hub import HfApi
            info["hf_user"] = HfApi(token=tok).whoami().get("name")
            info["repo_ok"] = persist._api(os.environ.get("HF_REPO", "user/dataset")) is not None
        rec("hf", **info)
    except Exception as exc:
        rec("hf", token_visible=False, error=type(exc).__name__)
    dev = torch.device("cuda:0")
    from src.models.resnet import build_resnet18

    shape = (176, 216, 160)
    for mode in ("base", "bench", "bench+cl"):
        for bs in (2, 4, 8):
            if time_left() < 120:
                break
            torch.backends.cudnn.benchmark = mode != "base"
            cl = mode == "bench+cl"
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                m = build_resnet18(in_ch=1, n_classes=2).to(dev)
                if cl:
                    m = m.to(memory_format=torch.channels_last_3d)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
                sc = torch.amp.GradScaler("cuda")
                x = torch.randn(bs, 1, *shape, device=dev)
                if cl:
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                y = torch.randint(0, 2, (bs,), device=dev)
                m.train()
                for i in range(2 + CNN_STEPS):
                    if i == 2:
                        torch.cuda.synchronize()
                        t = time.time()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = m(x)
                    sc.scale(F.cross_entropy(out.float(), y)).backward()
                    sc.step(opt)
                    sc.update()
                torch.cuda.synchronize()
                dt = (time.time() - t) / CNN_STEPS
                m.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    m(x)
                    torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(3):
                        m(x)
                    torch.cuda.synchronize()
                    de = (time.time() - t) / 3
                rec("cnn_train", mode=mode, batch=bs, s_per_step=round(dt, 3), img_per_s=round(bs / dt, 2),
                    eval_img_per_s=round(bs / de, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    est_epoch_train_s_738=round(738 / (bs / dt), 0), est_epoch_train_s_1005=round(1005 / (bs / dt), 0))
            except torch.cuda.OutOfMemoryError:
                rec("cnn_train", mode=mode, batch=bs, oom=True)
            finally:
                for n in ("m", "opt", "x", "out", "sc"):
                    globals().pop(n, None)
                m = opt = x = out = None
                torch.cuda.empty_cache()
    # scorer: random-init LatentUNet3D, 64 volumes, 8 pairs
    from src.models.latent_unet import LatentUNet3D
    from src.scoring.diffusion_scorer import _errors_for_pair, make_pairs

    net = LatentUNet3D(in_ch=3, base=32, num_classes=2).to(dev).eval()
    x0 = torch.randn(64, 3, 22, 27, 20, device=dev)
    t_, eps = make_pairs(x0.shape[1:], 8, 0.02, 0.98, 0, dev)
    ref = None
    for bench in (False, True):
        for vb in (8, 32, 64):
            if time_left() < 60:
                break
            torch.backends.cudnn.benchmark = bench
            with torch.no_grad():
                _errors_for_pair(net, x0, t_[0], eps[0], dev, volume_batch=vb)
                torch.cuda.synchronize()
                t = time.time()
                outs = [_errors_for_pair(net, x0, t_[i], eps[i], dev, volume_batch=vb) for i in range(8)]
                torch.cuda.synchronize()
            dt = time.time() - t
            o = torch.stack(outs).cpu()
            if ref is None:
                ref = o
            rec("scorer", cudnn_benchmark=bench, volume_batch=vb, s_per_64vol_8pairs=round(dt, 3),
                vol_pairs_per_s=round(64 * 8 / dt, 1), max_abs_diff_vs_first=float((o - ref).abs().max()),
                same_argmin_as_first=bool((o.mean(0).argmin(1) == ref.mean(0).argmin(1)).all()))
    rec("done", minutes=round((time.time() - T0) / 60, 1))


if __name__ == "__main__":
    main()
