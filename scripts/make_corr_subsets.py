"""Build near_bias training subsets with a chosen label-bias correlation, plus matched no_bias subsets.

Keeps every aligned row (bias_label == class_label) and subsamples conflicting rows per class,
so that the share of conflicting rows is k / (n_aligned_per_class + k). Test and val are untouched.
--draw D seeds the subsample with D (default 0 reproduces the original single-draw outputs byte for byte:
one rng, tags in order 0.80 then 0.95). Outputs, with SUF = "" for draw 0 and "_d{D}" otherwise:
  {out}/near_bias_r{tag}{SUF}_train.pt and ..._filenames.json         (near_bias train rows)
  {nobias_out}/no_bias_r{tag}_d{D}_train.pt and ..._filenames.json     (same filenames, from no_bias train)
Usage: python scripts/make_corr_subsets.py [--draw 1] [--out DIR] [--nobias-out DIR] [--no-nobias]
"""
import argparse
import json
import os

import numpy as np
import torch

SRC = "data/latents/near_bias_train.pt"
SRC_NB = "data/latents/no_bias_train.pt"
# target conflicting share -> conflicting rows kept per class (aligned per class is 360)
TARGETS = {"0.80": 40, "0.95": 9}


def pick(d, keep, extra):
    return {"latents": d["latents"][keep], "labels": d["labels"][keep], "bias_labels": d["bias_labels"][keep],
            "filenames": [d["filenames"][i] for i in keep], "scenario": d["scenario"], "split": "train", **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--out", default="data/latents_subsets")
    ap.add_argument("--nobias-out", default="data/latents_nobias_subsets")
    ap.add_argument("--no-nobias", action="store_true")
    a = ap.parse_args()
    suf = "" if a.draw == 0 else f"_d{a.draw}"
    d = torch.load(SRC, weights_only=False)
    y = np.asarray(d["labels"]).astype(int)
    b = np.asarray(d["bias_labels"]).astype(int)
    rng = np.random.default_rng(a.draw)
    os.makedirs(a.out, exist_ok=True)
    nb = None
    if not a.no_nobias:
        nb = torch.load(SRC_NB, weights_only=False)
        os.makedirs(a.nobias_out, exist_ok=True)
        nb_idx = {f: i for i, f in enumerate(nb["filenames"])}
    for tag, k in TARGETS.items():
        keep = []
        for c in (0, 1):
            aligned = np.where((y == c) & (b == c))[0]
            conflict = np.where((y == c) & (b != c))[0]
            keep += list(aligned) + list(rng.choice(conflict, size=k, replace=False))
        keep = np.sort(np.array(keep))
        yk, bk = y[keep], b[keep]
        phi = np.corrcoef(yk, bk)[0, 1]
        agree = float((yk == bk).mean())
        sub = pick(d, keep, {"source": SRC, "conflict_per_class": k})
        path = f"{a.out}/near_bias_r{tag}{suf}_train.pt"
        torch.save(sub, path)
        with open(f"{a.out}/near_bias_r{tag}{suf}_filenames.json", "w") as f:
            json.dump(sub["filenames"], f)
        print(f"near_bias r~{tag} draw {a.draw}: n={len(keep)} agree={agree:.3f} phi={phi:.3f} "
              f"class1 frac={yk.mean():.3f} -> {path}")
        if nb is not None:
            ki = np.array([nb_idx[f] for f in sub["filenames"]])
            assert (np.asarray(nb["labels"])[ki] == np.asarray(sub["labels"])).all()
            s2 = pick(nb, ki, {"source": SRC_NB, "conflict_per_class": k, "matched_to": path})
            p2 = f"{a.nobias_out}/no_bias_r{tag}_d{a.draw}_train.pt"
            torch.save(s2, p2)
            with open(f"{a.nobias_out}/no_bias_r{tag}_d{a.draw}_filenames.json", "w") as f:
                json.dump(s2["filenames"], f)
            print(f"  no_bias matched: n={len(ki)} annotation phi={phi:.3f} -> {p2}")


if __name__ == "__main__":
    main()
