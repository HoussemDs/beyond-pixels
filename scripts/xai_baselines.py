"""T1 (plan v10, amendment 17 Nov CPU phase R3, R6, R10): null baselines, placement permutation, anatomical placebo, blind detection and
disease-support analysis on the SAVED XAI maps. CPU only, numpy, minutes. Everything is on the 22x27x20 block grid, brain blocks only,
every map divided by its own brain mass (so scale differences between models do not matter).

For every run bundle (scripts/xai_metrics.load_bundles) and every bias subject:
  - model maps (native / IG / Grad-CAM) vs model-free baselines (random smoothed, brain constant, |z_own|, local variance, 3D gradient
    magnitude of |z_own|, other subject's map = shuffled) vs the oracle ceiling (bias energy itself, labelled ORACLE, never a competitor);
  - localization: AUROC and mass inside the bias support E (threshold 0.25 of the peak, as declared) plus the standard CLEVR-XAI style
    relevance rank accuracy, relevance mass accuracy and energy pointing game;
  - placement permutation: the E mask is translated to random positions that lie fully inside the brain (anywhere) or fully inside the
    deep interior (blocks at least 2 blocks from the brain surface, a proxy for deep structures, NOT an atlas of grey matter);
    p = fraction of placements with mass >= observed (descriptive);
  - anatomical placebo: the E mask mirrored across the brain midline (axis 0, validated by containment) must carry LESS mass than E;
  - disease support: AUROC / mass density in the disease atlas mask (data/masks/disease_atlas102.nii.gz pooled to the grid) and the bias to
    disease mass-density ratio;
  - blind detection: cohort-average map over the CONFLICTING bias subjects, peak cluster (top 12 blocks) overlap with the cohort E mask vs
    translations of that mask.
Outputs: outputs/analysis/xai_cpu/baselines/<run>_per_subject.csv and summary.csv/md. Known-answer tests: tests/test_xai_baselines.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "baselines"
GRID = (22, 27, 20)
Q = 0.25
N_PLACE = 500
DEEP_ERODE = 2
MIN_SHIFTS = 30  # fewer valid placements than this: the placement null is not computed (NaN)
MIRROR_AXIS = 0
TOPK = 12


def auroc(score, mask):
    n1 = int(mask.sum()); n0 = mask.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def deep_interior(brain, erode=DEEP_ERODE):
    """Brain blocks at least `erode` blocks away from the brain surface (3D, face connectivity), a deep-structure proxy."""
    return ndi.binary_erosion(brain, structure=ndi.generate_binary_structure(3, 1), iterations=erode, border_value=0)


def valid_shifts(mask, region, n, rng, tries=40000):
    """Random integer translations of the boolean `mask` (3D) whose every block lies inside the boolean `region`. Returns (S,3) shifts
    (S <= n); may be fewer if the region is small. The observed placement (0,0,0) is never returned."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return np.zeros((0, 3), int)
    sh = np.stack([rng.integers(-GRID[a] + 1, GRID[a], size=tries) for a in range(3)], 1)
    keep = []
    for s in sh:
        if not s.any():
            continue
        c = idx + s
        if (c < 0).any() or (c >= np.array(GRID)).any():
            continue
        if region[c[:, 0], c[:, 1], c[:, 2]].all():
            keep.append(s)
            if len(keep) >= n:
                break
    return np.array(keep, int).reshape(-1, 3)


def shifted_mass(m, mask, shifts):
    """Mass of the 3D map m inside the mask translated by each shift (shifts must be valid)."""
    idx = np.argwhere(mask)
    c = idx[None] + shifts[:, None, :]
    return m[c[..., 0], c[..., 1], c[..., 2]].sum(1)


def mirror_mask(mask, brain, axis=MIRROR_AXIS):
    """Mirror `mask` across the brain's centroid along `axis`. Returns the mirrored mask (clipped to the grid)."""
    ax = np.indices(mask.shape)[axis]
    c = int(round(float(ax[brain].mean())))
    out = np.zeros_like(mask)
    idx = np.argwhere(mask)
    new = idx.copy()
    new[:, axis] = 2 * c - idx[:, axis]
    ok = (new[:, axis] >= 0) & (new[:, axis] < mask.shape[axis])
    out[tuple(new[ok].T)] = True
    return out


def rank_accuracy(m, mask):
    """CLEVR-XAI relevance rank accuracy: fraction of the |mask| highest-ranked blocks that lie inside the mask."""
    k = int(mask.sum())
    if k == 0:
        return np.nan
    top = np.argpartition(-m.ravel(), k - 1)[:k]
    return float(mask.ravel()[top].mean())


def pointing_game_energy(m, mask):
    """Energy based pointing game: relevance mass inside the mask divided by total (non-negative maps)."""
    t = m.sum()
    return float(m[mask].sum() / t) if t > 0 else np.nan


def make_baselines(z, brain, rng, shuf_map=None):
    """Model-free maps (non-negative, on brain blocks) from one subject's latent z (C,D,H,W) float: random smoothed, brain constant,
    |z|, local variance of |z|, gradient magnitude of |z|, and a shuffled-subject map if given."""
    zm = np.sqrt((z.astype(np.float32) ** 2).sum(0))
    rnd = ndi.gaussian_filter(rng.standard_normal(GRID).astype(np.float32), 1.5)
    rnd = np.abs(rnd)
    mu = ndi.uniform_filter(zm, 3)
    lv = ndi.uniform_filter(zm ** 2, 3) - mu ** 2
    gm = ndi.gaussian_gradient_magnitude(zm, 1.0)
    out = {"random_smooth": rnd, "brain_const": np.ones(GRID, np.float32), "z_mag": zm, "local_var": np.clip(lv, 0, None), "grad_mag": gm}
    if shuf_map is not None:
        out["shuffled_subject"] = shuf_map
    return out


def norm_brain(m, brain):
    m = np.where(brain, np.abs(m), 0.0).astype(np.float64)
    s = m.sum()
    return m / s if s > 0 else m


def disease_grid():
    """Disease atlas pooled to the block grid (fraction of positive voxels per block). Cached in data/masks/disease_grid.npy."""
    f = ROOT / "data" / "masks" / "disease_grid.npy"
    if f.exists():
        return np.load(f)
    import nibabel as nib
    v = np.asarray(nib.load(ROOT / "data" / "masks" / "disease_atlas102.nii.gz").dataobj) > 0
    v = np.pad(v, [(0, (-s) % 8) for s in v.shape])
    v = np.pad(v, [(0, 176 - v.shape[0]), (0, 216 - v.shape[1]), (0, 160 - v.shape[2])])
    g = v.reshape(22, 8, 27, 8, 20, 8).mean((1, 3, 5)).astype(np.float32)
    np.save(f, g)
    return g


def analyse_bundle(b, brain_all, brain_row, latents, lat_row, dgrid):
    """Per-subject table for one bundle. b: bundle dict from xai_metrics (methods (N,G), E (N,G), abs_over optional)."""
    rng = np.random.default_rng(0)
    N = len(b["names"])
    bias_idx = [i for i in range(N) if b["bias"][i] == 1]
    D_mask = dgrid >= 0.25
    rows = []
    cohort = {m: [] for m in b["methods"]}
    cohort_E = []
    for j, i in enumerate(bias_idx):
        nm = b["names"][i]
        brain = brain_all[brain_row[nm]]
        deep = deep_interior(brain)
        E = b["E"][i].reshape(GRID)
        E = np.where(brain, E, 0.0)
        mask = E >= Q * E.max()
        mir = mirror_mask(mask, brain)
        mir_in = float((mir & brain).sum() / max(mir.sum(), 1))
        other = bias_idx[(j + 1 + rng.integers(0, len(bias_idx) - 1)) % len(bias_idx)]
        maps = {}
        for m, v in b["methods"].items():
            ab = b.get("abs_over", {}).get(m)
            maps[m] = (ab[i] if ab is not None else np.abs(v[i])).reshape(GRID)
        shuf = {m: (b.get("abs_over", {}).get(m)[other] if m in b.get("abs_over", {}) else np.abs(b["methods"][m][other])).reshape(GRID)
                for m in b["methods"]}
        first = list(b["methods"])[0]
        z = latents[lat_row[nm]].float().numpy()
        base = make_baselines(z, brain, rng, shuf_map=shuf[first])
        allm = {**{f"model:{m}": v for m, v in maps.items()}, **{f"base:{k}": v for k, v in base.items()}, "ORACLE:bias_energy": E}
        sh_any = valid_shifts(mask, brain, N_PLACE, rng)
        sh_deep = valid_shifts(mask, deep, N_PLACE, rng)
        row = {"name": nm, "label": int(b["labels"][i]), "aligned": int(b["labels"][i] == 1), "R": float(b["R"][i]), "mask_blocks": int(mask.sum()),
               "mirror_inside_brain": mir_in, "n_shifts_any": len(sh_any), "n_shifts_deep": len(sh_deep), "E_in_deep": float((mask & deep).sum() / mask.sum())}
        for k, v in allm.items():
            nbm = norm_brain(v, brain)
            row[f"{k}|auroc"] = auroc(nbm[brain], mask[brain])
            row[f"{k}|mass"] = float(nbm[mask].sum())
            row[f"{k}|rank_acc"] = rank_accuracy(np.where(brain, nbm, -1), mask)
            row[f"{k}|point_energy"] = pointing_game_energy(nbm, mask)
            row[f"{k}|mass_mirror"] = float(nbm[mir & brain].sum())
            for tag, sh in (("any", sh_any), ("deep", sh_deep)):
                if len(sh) >= MIN_SHIFTS:
                    nul = shifted_mass(nbm, mask, sh)
                    row[f"{k}|p_place_{tag}"] = float((nul >= nbm[mask].sum()).mean())
                    row[f"{k}|z_place_{tag}"] = float((nbm[mask].sum() - nul.mean()) / (nul.std() + 1e-12))
                else:
                    row[f"{k}|p_place_{tag}"] = np.nan; row[f"{k}|z_place_{tag}"] = np.nan
            Dm = D_mask & brain
            if Dm.any():
                row[f"{k}|auroc_D"] = auroc(nbm[brain], Dm[brain])
                dens_D = nbm[Dm].sum() / Dm.sum()
                dens_E = nbm[mask].sum() / mask.sum()
                row[f"{k}|dens_ratio_E_over_D"] = float(dens_E / dens_D) if dens_D > 0 else np.nan
        rows.append(row)
        if row["aligned"] == 0:
            for m in b["methods"]:
                cohort[m].append(norm_brain(maps[m], brain))
            cohort_E.append(mask)
    df = pd.DataFrame(rows).set_index("name")
    blind = {}
    if cohort_E:
        brains = np.stack([brain_all[brain_row[nm]] for nm in df.index[df["aligned"] == 0]])
        common = brains.mean(0) >= 0.9
        E_coh = np.mean(cohort_E, 0) >= 0.5
        for m, lst in cohort.items():
            avg = np.mean(lst, 0)
            k = TOPK
            top = np.zeros(GRID, bool)
            flat = np.where(common, avg, -1).ravel()
            top.ravel()[np.argpartition(-flat, k - 1)[:k]] = True
            ov = float((top & E_coh).sum() / k)
            # translations of the cohort E mask inside the common brain: overlap of the same top-k with each placement
            sh = valid_shifts(E_coh, common, 2000, np.random.default_rng(1))
            if len(sh):
                idx = np.argwhere(E_coh)
                c = idx[None] + sh[:, None, :]
                nul = top[c[..., 0], c[..., 1], c[..., 2]].sum(1) / k
                p = float((nul >= ov).mean())
            else:
                nul, p = np.array([np.nan]), np.nan
            blind[m] = {"top12_overlap_with_E": ov, "null_mean": float(np.nanmean(nul)), "p_perm": p, "n_conflicting": len(lst), "n_placements": len(sh),
                        "E_cohort_blocks": int(E_coh.sum())}
    return df, blind


def summarise(df, name):
    rows = []
    keys = sorted({c.split("|")[0] for c in df.columns if "|auroc" in c and "auroc_D" not in c})
    for k in keys:
        r = {"run": name, "map": k, "n": len(df)}
        for s in ("auroc", "mass", "rank_acc", "point_energy", "mass_mirror", "auroc_D", "dens_ratio_E_over_D", "z_place_any", "z_place_deep"):
            if f"{k}|{s}" in df:
                r[s] = float(df[f"{k}|{s}"].mean())
        for tag in ("any", "deep"):
            c = f"{k}|p_place_{tag}"
            if c in df:
                r[f"frac_p<0.05_{tag}"] = float((df[c] < 0.05).mean())
        r["mass_over_mirror"] = r["mass"] / r["mass_mirror"] if r.get("mass_mirror", 0) > 0 else np.nan
        rows.append(r)
    return rows


def main():
    import torch
    import xai_metrics as X  # loads the brain grid at import
    OUT.mkdir(parents=True, exist_ok=True)
    ld = torch.load(ROOT / "data" / "latents" / "near_bias_test.pt", weights_only=False)
    lat_row = {str(n): i for i, n in enumerate(ld["filenames"])}
    brain_all = X._BR["brain"]
    brain_row = X.BRAIN_ROW
    dgrid = disease_grid()
    allrows, blinds = [], {}
    for b in X.load_bundles(False, controls=True):
        name = f"{b['family']}_{b['tag']}"
        df, blind = analyse_bundle(b, brain_all, brain_row, ld["latents"], lat_row, dgrid)
        df.to_csv(OUT / f"{name}_per_subject.csv")
        allrows += summarise(df, name)
        blinds[name] = blind
        print(name, "done", len(df), flush=True)
    s = pd.DataFrame(allrows)
    s.round(4).to_csv(OUT / "summary.csv", index=False)
    import json
    (OUT / "blind_detection.json").write_text(json.dumps(blinds, indent=1))
    print(s[s["map"].str.startswith(("model", "ORACLE", "base:z_mag", "base:random", "base:local"))].round(3).head(60).to_string(index=False))


if __name__ == "__main__":
    main()
