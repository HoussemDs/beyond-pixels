"""Four headline figures. Each writes a labelled placeholder when its input table is missing or empty."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ALIGNED = "test_aligned"
CONFLICTING = "test_conflicting"
FAMILY_COLORS = {"diffusion": "#1f6fb4", "cnn": "#c0504d", "gaussian": "#6a8f3a"}
BAND_ORDER = ["early", "middle", "late"]


def _read_csv(tables_dir, name):
    path = Path(tables_dir) / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()


def _lacks(df, cols):
    if df.empty:
        return "table is empty or missing"
    absent = [c for c in cols if c not in df.columns]
    return f"missing columns {absent}" if absent else None


def _placeholder(path, title, reason):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")
    ax.text(0.5, 0.6, title, ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(0.5, 0.4, f"No data: {reason}", ha="center", va="center", fontsize=10, color="0.4")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _with_correct(df):
    if df.empty or "correct" in df.columns:
        return df
    if {"p_disease", "label"}.issubset(df.columns):
        df = df.copy()
        pred = (df["p_disease"] >= 0.5).astype(int)
        df["correct"] = np.where(df["p_disease"].isna(), np.nan, (pred == df["label"].astype(int)).astype(float))
    return df


def _parse(pattern, text, default):
    m = re.search(pattern, str(text))
    return m.group(1) if m else default


def dose_response(tables_dir, out_dir):
    """Aligned-minus-conflicting accuracy gap against training correlation, per family and bias type."""
    out = Path(out_dir) / "dose_response.png"
    title = "Dose-response: shortcut gap vs training correlation"
    df = _with_correct(_read_csv(tables_dir, "predictions.csv"))
    reason = _lacks(df, ["cell_id", "family", "seed", "split", "correct"])
    if reason is None:
        df = df[df["split"].isin([ALIGNED, CONFLICTING])].dropna(subset=["correct"]).copy()
        df["r"] = df["cell_id"].map(lambda c: float(_parse(r"r-([0-9.]+)", c, np.nan)))
        df["bias"] = df["cell_id"].map(lambda c: _parse(r"bt-([a-z]+)", c, "all"))
        df = df.dropna(subset=["r"])
        if df.empty:
            reason = "no aligned or conflicting rows with a parsable correlation"
    if reason is not None:
        _placeholder(out, title, reason)
        return
    acc = df.groupby(["bias", "family", "r", "cell_id", "seed", "split"])["correct"].mean().unstack("split")
    acc = acc.reindex(columns=[ALIGNED, CONFLICTING])
    gap = (acc[ALIGNED] - acc[CONFLICTING]).dropna().rename("gap").reset_index()
    agg = gap.groupby(["bias", "family", "r"])["gap"].agg(["mean", "std", "count"])
    agg["sem"] = (agg["std"] / np.sqrt(agg["count"])).fillna(0.0)
    biases = sorted(agg.index.get_level_values("bias").unique())
    fig, axes = plt.subplots(1, len(biases), figsize=(5 * len(biases), 4), squeeze=False)
    for ax, bias in zip(axes[0], biases):
        for (b, fam), sub in agg.groupby(level=["bias", "family"]):
            if b != bias:
                continue
            sub = sub.droplevel(["bias", "family"]).sort_index()
            ax.errorbar(sub.index, sub["mean"], yerr=sub["sem"], marker="o", capsize=3,
                        label=fam, color=FAMILY_COLORS.get(fam))
        ax.axhline(0.0, color="0.6", linewidth=0.8, linestyle="--")
        ax.set_title(f"bias type: {bias}")
        ax.set_xlabel("training correlation r")
        ax.set_ylabel("aligned minus conflicting accuracy")
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def localization_vs_reliance(tables_dir, out_dir):
    """Per-subject localization AUROC against ground-truth reliance, with Spearman rho."""
    out = Path(out_dir) / "localization_vs_reliance.png"
    title = "Localization vs reliance"
    df = _read_csv(tables_dir, "subject_metrics.csv")
    reason = _lacks(df, ["auroc", "bar", "method"])
    if reason is None:
        df = df.dropna(subset=["auroc", "bar"])
        if df.empty:
            reason = "no subjects with both AUROC and reliance"
    if reason is not None:
        _placeholder(out, title, reason)
        return
    rho, p = (stats.spearmanr(df["auroc"], df["bar"]) if len(df) >= 3 else (np.nan, np.nan))
    fig, ax = plt.subplots(figsize=(6, 5))
    for method, sub in df.groupby("method"):
        ax.scatter(sub["auroc"], sub["bar"], s=18, alpha=0.7, label=method)
    ax.set_xlabel("localization AUROC against lesion mask")
    ax.set_ylabel("bias attribution ratio (ground-truth reliance)")
    ax.set_title(f"{title}\nSpearman rho = {rho:.2f} (p = {p:.2g}, n = {len(df)})")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def timestep_bands(tables_dir, out_dir):
    """Mean explanation relevance per diffusion timestep band, per family, with SEM across cells."""
    out = Path(out_dir) / "timestep_bands.png"
    title = "Timestep bands: relevance by noise level"
    df = _read_csv(tables_dir, "timestep_bands.csv")
    reason = _lacks(df, ["cell_id", "family", "band", "relevance"])
    if reason is None:
        df = df.dropna(subset=["relevance"])
        if df.empty:
            reason = "no relevance values"
    if reason is not None:
        _placeholder(out, title, reason)
        return
    bands = [b for b in BAND_ORDER if b in set(df["band"])] + sorted(set(df["band"]) - set(BAND_ORDER))
    agg = df.groupby(["family", "band"])["relevance"].agg(["mean", "std", "count"]).reset_index()
    agg["sem"] = (agg["std"] / np.sqrt(agg["count"])).fillna(0.0)
    families = sorted(agg["family"].unique())
    x = np.arange(len(bands))
    width = 0.8 / max(len(families), 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, fam in enumerate(families):
        sub = agg[agg["family"] == fam].set_index("band").reindex(bands)
        ax.bar(x + i * width - 0.4 + width / 2, sub["mean"].fillna(0.0), width, yerr=sub["sem"].fillna(0.0),
               capsize=3, label=fam, color=FAMILY_COLORS.get(fam))
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_xlabel("diffusion timestep band")
    ax.set_ylabel("mean relevance in disease region")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _mid_slice(a):
    a = np.squeeze(np.asarray(a, dtype=float))
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 3:
        a = a[a.shape[0] // 2]
    return a if a.ndim == 2 else None


def counterfactual_example(tables_dir, out_dir):
    """Middle slice of original, counterfactual, estimated change and true paired change."""
    out = Path(out_dir) / "counterfactual_example.png"
    title = "Class-flip counterfactual example"
    path = Path(tables_dir) / "counterfactual_example.npz"
    if not path.exists():
        _placeholder(out, title, "counterfactual_example.npz missing")
        return
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except (OSError, ValueError):
        _placeholder(out, title, "counterfactual_example.npz unreadable")
        return
    needed = ["original", "counterfactual", "paired"]
    if any(k not in arrays for k in needed):
        _placeholder(out, title, f"npz lacks keys {[k for k in needed if k not in arrays]}")
        return
    orig, cf, paired = (_mid_slice(arrays[k]) for k in needed)
    if orig is None or cf is None or paired is None or orig.size == 0:
        _placeholder(out, title, "volumes are not 2D or 3D after slicing")
        return
    est = cf - orig
    true = paired - orig
    lim = float(np.nanmax(np.abs(np.concatenate([est.ravel(), true.ravel()])))) or 1.0
    panels = [("original", orig, "gray", None), ("counterfactual", cf, "gray", None),
              ("estimated change", est, "RdBu_r", (-lim, lim)), ("true paired change", true, "RdBu_r", (-lim, lim))]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (name, img, cmap, rng) in zip(axes, panels):
        kw = {} if rng is None else {"vmin": rng[0], "vmax": rng[1]}
        im = ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(name)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_all(tables_dir, out_dir):
    """Write dose_response.png, localization_vs_reliance.png, timestep_bands.png and counterfactual_example.png."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dose_response(tables_dir, out_dir)
    localization_vs_reliance(tables_dir, out_dir)
    timestep_bands(tables_dir, out_dir)
    counterfactual_example(tables_dir, out_dir)
