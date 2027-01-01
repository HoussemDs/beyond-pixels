"""Gate 1b criterion 1, pixel side: full-volume VAE reconstruction check on a CPU kernel (free quota, RAM is
the reason it could not run locally). For 12 near_bias test subjects with the bias (names.txt) the own and the paired no_bias
volume are encoded and decoded at full resolution (padded 176x216x160, fp32, encoder posterior mean as in the encode kernel).
Per subject: mean absolute reconstruction error inside the bias mask M_B (own and paired image) and inside the disease region
M_D (atlas label 102), the bias effect magnitude |own - paired| in M_B, the share of that effect kept after the round trip
(projection of the decoded difference on the true difference) and the disease effect magnitude (|class-1 minus class-0 mean
image| inside M_D, outputs/gate1b/disease_meandiff.npy).
DECLARED RULE (before the run): criterion 1 passes if the median reconstruction error in M_D is at most half of the disease
effect magnitude AND the median error in M_B (own image) is at most half of the median bias effect magnitude. All numbers are
reported either way. Inputs: code dataset (src/data/vae_encode.py, simba_files.json) and beyond-pixels-gate1b-inputs."""
import glob
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

MAX_MIN = 480  # stop cleanly after this many minutes (about 7 min per subject on CPU)
N_SUBJECTS = 36  # 17 Nov extension: 12 original + 24 random (seed 0) near_bias test subjects
WORK = Path("/kaggle/working")
RAW = Path("/tmp/g1b_raw")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def find_one(pattern):
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)})
    if len(hits) != 1:
        raise SystemExit(f"{pattern}: expected exactly 1 match, got {hits}")
    return Path(hits[0])


def download(url, dest, expected):
    socket.setdefaulttimeout(120)
    for a in range(1, 4):
        try:
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size >= 0.99 * expected:
                log(f"downloaded {dest.name} {dest.stat().st_size / 1e9:.2f} GB")
                return
        except Exception as e:
            log(f"attempt {a} failed: {e}")
    raise SystemExit(f"download failed {dest.name}")


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    import nibabel as nib
    import numpy as np
    import torch

    code = find_one("simba_files.json").parents[2]
    sys.path.insert(0, str(code))
    from src.data.vae_encode import load_vae, pad_volume

    inp = find_one("names.txt").parent
    names = inp.joinpath("names.txt").read_text().split()[:N_SUBJECTS]
    man = json.loads((code / "src/data/simba_files.json").read_text())
    RAW.mkdir(exist_ok=True)
    zips = {}
    for scen in ("near_bias", "no_bias"):
        nm = f"{scen}_test.zip"
        download(man["api"] + str(man["zips"][nm]["id"]), RAW / nm, man["zips"][nm]["bytes"])
        zips[scen] = zipfile.ZipFile(RAW / nm)
    members = {s: {Path(n).name: n for n in z.namelist() if n.endswith(".nii.gz")} for s, z in zips.items()}
    torch.set_num_threads(os.cpu_count() or 4)
    model = load_vae(inp / "autoencoder.pt", torch.device("cpu"))
    md = nib.load(find_one("disease_atlas102.nii*")).get_fdata() > 0
    meandiff = np.load(inp / "disease_meandiff.npy")
    dis_eff = float(np.abs(meandiff)[md].mean())
    log(f"disease effect magnitude in M_D (|class mean difference|): {dis_eff:.2f}; threads {torch.get_num_threads()}")

    def vol(scen, nm):
        p = RAW / "tmp.nii.gz"
        p.write_bytes(zips[scen].read(members[scen][nm]))
        return np.asarray(nib.load(p).dataobj).astype(np.float32)

    @torch.inference_mode()
    def roundtrip(v):
        x = torch.from_numpy(pad_volume(v))[None, None]
        z, _ = model.encode(x)
        r = model.decode(z)[0, 0].numpy() * 1000.0
        return r[: v.shape[0], : v.shape[1], : v.shape[2]]

    rows, t0 = [], time.time()
    for nm in names:
        if (time.time() - t0) / 60 > MAX_MIN:
            log("time limit, stopping")
            break
        a, b = vol("near_bias", nm), vol("no_bias", nm)
        MB = np.load(inp / "masks" / (nm[:-7] + "_MB.npz"))["mask"].astype(bool)
        ra, rb = roundtrip(a), roundtrip(b)
        eff, effr = (a - b)[MB], (ra - rb)[MB]
        brain = (a > 0) | (b > 0)
        r = dict(f=nm, minutes=round((time.time() - t0) / 60, 1), mb_vox=int(MB.sum()),
                 eff_abs_mb=float(np.abs(eff).mean()), err_mb_own=float(np.abs(ra - a)[MB].mean()),
                 err_mb_paired=float(np.abs(rb - b)[MB].mean()), effrec_abs_mb=float(np.abs(effr).mean()),
                 eff_corr_mb=float(np.corrcoef(eff, effr)[0, 1]), eff_retained=float((eff * effr).sum() / (eff ** 2).sum()),
                 err_md_paired=float(np.abs(rb - b)[md].mean()), err_md_own=float(np.abs(ra - a)[md].mean()),
                 err_brain_paired=float(np.abs(rb - b)[brain].mean()), disease_effect_md=dis_eff)
        rows.append(r)
        log(json.dumps(r))
        (WORK / "outputs").mkdir(exist_ok=True)
        (WORK / "outputs" / "gate1b_rows_partial.json").write_text(json.dumps(rows))
    med = lambda k: float(np.median([r[k] for r in rows]))
    res = {"n": len(rows), "median_err_md": med("err_md_paired"), "disease_effect_md": dis_eff,
           "median_err_mb_own": med("err_mb_own"), "median_bias_effect_mb": med("eff_abs_mb"),
           "median_effect_retained": med("eff_retained"), "median_eff_corr": med("eff_corr_mb"),
           "rule_md": med("err_md_paired") <= 0.5 * dis_eff, "rule_mb": med("err_mb_own") <= 0.5 * med("eff_abs_mb")}
    rng = np.random.default_rng(0)
    def ci(k):
        v = np.array([r[k] for r in rows]); m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    for k in ("err_md_paired", "err_mb_own", "eff_abs_mb", "eff_retained", "eff_corr_mb"):
        res["ci95_" + k] = ci(k)
    res["criterion1_pass"] = bool(res["rule_md"] and res["rule_mb"])
    (WORK / "outputs").mkdir(exist_ok=True)
    (WORK / "outputs" / "gate1b_recon.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    log("RESULT_JSON " + json.dumps(res))


if __name__ == "__main__":
    main()
