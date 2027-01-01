"""T5 (plan v10): spectral SNR consistency check. POST-DICTIVE (the per-band gap of band_analysis.py was seen on 16 Nov); tau is NOT fitted.
Heuristic: with x_t = cos(pi t/2) x0 + sin(pi t/2) eps (the project schedule, unit-variance white eps, orthonormal FFT so every Fourier
mode of the noise has variance 1), a Fourier mode with signal power P is above the noise when cot^2(pi t/2) * P >= tau, i.e.
t <= t*(P, tau) = (2/pi) * atan(sqrt(P / tau)). Signal = the bias effect (VAL latents: near_bias minus its paired no_bias twin, bias subjects) and,
for comparison, the disease effect (no_bias VAL latents, class 1 mean minus class 0 mean, per-subject power of the mean difference is not used:
the squared class-mean difference spectrum is). Radial shells of the 3D frequency (about 8 shells, a coarse view of a 22x27x20 grid). Control:
the same statistic for two random halves of no_bias VAL subjects (no effect). Overlay: measured per-band gap from outputs/analysis/band_analysis.csv.
Output outputs/analysis/xai_cpu/spectral/{shells.csv,summary.md}. Latent analyses see only part of the bias amplitude (Gate 1b: 67 percent). Tests: tests/test_spectral_snr.py."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "spectral"
GRID = (22, 27, 20)
NSHELL = 8
TAUS = (0.5, 1.0, 2.0)


def shell_index(grid=GRID, nshell=NSHELL):
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in grid], indexing="ij"))
    r = np.sqrt((k ** 2).sum(0))
    edges = np.linspace(0, r.max() + 1e-9, nshell + 1)
    return np.digitize(r, edges) - 1, r, edges


def power_spectrum(x):
    """x: (C, D, H, W) -> |orthonormal FFT|^2 summed over channels, shape (D, H, W)."""
    f = np.fft.fftn(x, axes=(1, 2, 3), norm="ortho")
    return (np.abs(f) ** 2).sum(0)


def shell_power(p, idx, nshell=NSHELL):
    return np.array([p[idx == s].mean() if (idx == s).any() else np.nan for s in range(nshell)])


def t_star(P, tau):
    """Largest t at which a mode of power P is above tau times the noise power (noise power 1 per mode)."""
    return (2 / math.pi) * np.arctan(np.sqrt(np.maximum(P, 0) / tau))


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    a = torch.load(ROOT / "data" / "latents" / "near_bias_val.pt", weights_only=False)
    b = torch.load(ROOT / "data" / "latents" / "no_bias_val.pt", weights_only=False)
    xa, xb = a["latents"].float().numpy(), b["latents"].float().numpy()
    bias = np.array(np.asarray(a["bias_labels"].tolist() if hasattr(a["bias_labels"],"tolist") else a["bias_labels"])).astype(int) == 1
    lab = np.array(np.asarray(b["labels"].tolist() if hasattr(b["labels"],"tolist") else b["labels"])).astype(int)
    idx, r, edges = shell_index()
    pb = np.mean([power_spectrum(xa[i] - xb[i]) for i in np.where(bias)[0]], 0)
    mu = xb[lab == 1].mean(0) - xb[lab == 0].mean(0)
    pd_ = power_spectrum(mu)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(xb)); h1, h2 = perm[: len(perm) // 2], perm[len(perm) // 2:]
    pc = power_spectrum(xb[h1].mean(0) - xb[h2].mean(0))
    rows = []
    for name, p in (("bias_effect", pb), ("disease_effect", pd_), ("control_random_halves", pc)):
        sp = shell_power(p, idx)
        for s in range(NSHELL):
            row = {"signal": name, "shell": s, "r_lo": edges[s], "r_hi": edges[s + 1], "n_modes": int((idx == s).sum()), "power": sp[s]}
            for tau in TAUS:
                row[f"t_star_tau{tau}"] = float(t_star(sp[s], tau)) if not np.isnan(sp[s]) else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    # power-weighted summary: the t at which half of the signal energy (summed over modes) is still above tau
    summ = []
    for name, p in (("bias_effect", pb), ("disease_effect", pd_), ("control_random_halves", pc)):
        flat = p.ravel()
        for tau in TAUS:
            ts = t_star(flat, tau)
            w = flat / flat.sum()
            order = np.argsort(ts)
            cw = np.cumsum(w[order])
            summ.append({"signal": name, "tau": tau, "t_star_median_energy_weighted": float(ts[order][np.searchsorted(cw, 0.5)]),
                         "frac_energy_detectable_t0.25": float(w[ts >= 0.25].sum()), "frac_energy_detectable_t0.5": float(w[ts >= 0.5].sum()),
                         "frac_energy_detectable_t0.75": float(w[ts >= 0.75].sum())})
    # second, matched-filter variant (added AFTER the per-mode variant failed, so it is explicitly post hoc): a known template of total energy
    # E in white noise is detected (d' >= sqrt(tau)) when cot^2(pi t/2) * E >= tau, i.e. t*_matched = t_star(E, tau) with E the effect energy.
    for name, E in (("bias_effect", float(pb.sum())), ("disease_effect", float(pd_.sum())), ("control_random_halves", float(pc.sum()))):
        for tau in TAUS:
            summ.append({"signal": name + " [matched filter, whole-effect energy %.1f]" % E, "tau": tau, "t_star_median_energy_weighted": float(t_star(E, tau)),
                         "frac_energy_detectable_t0.25": np.nan, "frac_energy_detectable_t0.5": np.nan, "frac_energy_detectable_t0.75": np.nan})
    sm = pd.DataFrame(summ)
    ba = pd.read_csv(ROOT / "outputs" / "analysis" / "band_analysis.csv")
    meas = ba[ba["cell"].str.contains("near_bias r0.95")].groupby(["t_lo", "t_hi"])[["gap", "paired_gap"]].mean().round(2).reset_index()
    df.round(5).to_csv(OUT / "shells.csv", index=False)
    (OUT / "summary.md").write_text("# Spectral SNR consistency check (post-dictive, tau not fitted; latent space, 67 percent of the bias amplitude)\n\n```\n"
                                    + sm.round(3).to_string(index=False) + "\n\nShell powers (first shells):\n" + df.round(4).to_string(index=False)
                                    + "\n\nMeasured per-band gap (near_bias r0.95, mean over runs, points):\n" + meas.to_string(index=False) + "\n```\n")
    print(sm.round(3).to_string(index=False)); print(meas.to_string(index=False))


if __name__ == "__main__":
    main()
