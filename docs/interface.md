# Frozen interface

This file fixes the names, signatures and file formats that the modules share.

## Cell registry

File: `registry/cell_registry.json`, loaded by `src/utils/registry.py`.

```json
{"cells": [{"cell_id": "...", "owner": "", "family": "diffusion", "seeds": [0, 1],
            "status": "planned", "stage": "A", "gpu_hours": 0, "bias_type": "intensity",
            "bias_location": "near", "correlation": 0.95, "effect_ratio": 1.0}]}
```

| Field | Type | Meaning |
| --- | --- | --- |
| cell_id | string | Cell name, see the id pattern below |
| owner | string | Account or person running the cell. Empty until assigned |
| family | string | Primary model family for the cell |
| seeds | int list | Seeds to run |
| status | string | `planned`, `running`, `done`, `failed` |
| stage | string | `pilot`, `A`, `B`, `screen` |
| gpu_hours | number | GPU hours used so far |
| bias_type | string | `intensity` or `morphology` |
| bias_location | string | `near` or `far` (distance from region D) |
| correlation | number | Training correlation: 0.5, 0.8 or 0.95 |
| effect_ratio | number | Bias effect size divided by disease effect size: easier 2.0, equal 1.0, harder 0.5 |

Functions: `load_registry(path)`, `save_registry(reg, path)`, `update_cell(cell_id, path, **fields)`, `add_gpu_hours(cell_id, hours, path)`. Writes go through a temp file and `os.replace`.

## Cell ids

Pattern: `pilot`, or `bt-{intensity|morphology}_loc-{near|far}_r-{0.5|0.8|0.95}_eff-{easier|equal|harder}`.

The 16 screen cells are the 12 base cells (2 bias types x 2 locations x 3 correlations, `eff-equal`) plus 4 effect-size sweep cells (2 bias types x `eff-easier` and `eff-harder`, near, r 0.95). Stage A is the 8 base cells with r 0.5 or 0.95. The effect-ratio values in the registry are a working assumption, to be confirmed in the SimBA generation config.

## File naming rule

`map_name(cell_id, family, seed, stage, ext='npz')` returns `{cell_id}_{family}_{seed}_{stage}.{ext}`.

`cell_id` contains underscores, so parse file names from the right. Families: `diffusion`, `cnn`, `brainiac`, `gaussian`, `vae_linear`. Stages: lowercase tokens such as `native`, `ig`, `gradcam`, `cf`.

Functions: `save_map(array, root, cell_id, family, seed, stage)` and `load_map(root, cell_id, family, seed, stage)`.

## Map dtype and layout

- Format: `.npz`, compressed, float16. Written with `np.savez_compressed`.
- Key: `map`.
- Array axes: `(subject, D, H, W)`. Row i follows the subject order of the split list named by the stage, and the subject ids are stored in the prediction table.
- Grid: `latent` gives `(N, 22, 27, 20)` (after the 3 latent channels: `(N, 3, 22, 27, 20)`), because the 173x211x155 volume is zero-padded to 176x216x160 (not cropped) and the VAE downsamples 8x per side (implemented in `src/data/vae_encode.py`, `LATENT_SHAPE = (3, 22, 27, 20)`). The older 160x224x160 / (20, 28, 20) grid in the first draft is superseded. `image` gives `(N, 160, 224, 160)` after resampling with the same transform as the images.
- Schema: `registry/schemas/attribution_map.json`.

## XAI raw map files (16 to 17 Nov, written by `src/xai/run_diffusion.py` and `src/xai/run_cnn.py`, read by `scripts/xai_metrics.py`)

One folder per job `outputs/xai_<family>_<cell>_s<seed>/` (cells `full`, `r095_d0`). All maps are on the latent grid (22, 27, 20), float16, raw (no metric baked in). `diffusion_maps.npz`: own and paired maps (N, 8 bands, 22, 27, 20) for all 499 test subjects, `score_own`, `score_paired`, `err_own` and `err_paired` (N, 64 pairs, 2 classes), `bias_energy` (exact squared own-minus-paired latent difference), `t`, `band_edges`, `names`, `labels`, `bias`. `patch.npz`: causal patching curves. `cnn_maps.npz`: integrated gradients `ig_*`, abs-IG `abs_*`, Grad-CAM `cam_*` for own and paired, margins `fx_*`, completeness residual `resid_*`, `bias_energy`, patching `patch`, `idx` (global test indices of the 272 pre-declared subjects). `sanity.npz`: cascading randomisation maps (CNN, 16 subjects) or random-UNet maps (diffusion). `calibration.json`, `completeness_check.json`, `provenance.json` per job. Causal reliance R = `score_own - score_paired` (diffusion) or `fx_own - fx_paired` (CNN), bias subjects only.

## Prediction table

One row per (filename, split, image_set, noise_seed) of one trained model. Columns (real, written by `src/eval_real.py`):

`scenario, subset, draw, train_seed, noise_seed, split, image_set, filename, score_c0, score_c1, class_label, bias_label, pred, correct, aligned` (`draw` added 14 Nov: subsample draw 0, 1, 2; older files lack it and mean draw 0. CNN predictions.csv has `scenario, subset, draw, train_seed, epoch_rule, epoch, split, image_set, filename, class_label, bias_label, logit_c0, logit_c1, pred`)

- Join key: `filename` + `split` (`subject_id` repeats across splits). `split` is `val` or `test`. `image_set` is `own` or `paired` (the no_bias image of the same subject, scored with the same (t, eps) draws).
- `subset` is `full`, `r0.80`, `r0.95` or `n740`. `noise_seed` is the scorer seed; the primary prediction is noise seed 0, `own`.
- For diffusion, `score_c0` and `score_c1` are the mean squared v-errors per class; `pred` is the argmin. For discriminative families they are logits and `pred` is the argmax. `aligned` is `bias_label == class_label` of the subject, also for `paired` rows.
- No NaN: unused columns are omitted. Calibrated probabilities and reliance are derived downstream from these scores.
- Per-pair errors: `<scenario>_<split>_<own|paired>_noise<S>.npz` with `err[N, n_pairs, 2]` float32, `t[n_pairs]`, `noise_seed`, `train_seed`, `filenames` (same row order as the latents).
- Schema: `registry/schemas/prediction_table.json`.

## Split JSON

File: `registry/splits/{cell_id}_seed{seed}.json`, written by `make_splits(cell_id, seed, n_subjects, out_dir)`.

Keys: `train`, `val`, `test_aligned`, `test_conflicting`, `test_balanced`, `test_paired`. Each value is a list of subject ids.

The subject lists are disjoint across `train`, `val` and the test keys. The test keys may share subjects with each other, because the same test subjects are scored under aligned, conflicting and paired conditions.

## Shared API contract

Every agent must use these exact names and signatures.

- `src/utils/io.py`: `map_name(cell_id, family, seed, stage, ext='npz')` returns `'{cell_id}_{family}_{seed}_{stage}.{ext}'`. `save_map(array, root, cell_id, family, seed, stage)` writes float16 compressed npz under root. `load_map(root, cell_id, family, seed, stage)`.
- `src/utils/registry.py`: `REGISTRY_PATH` = `<ROOT>/registry/cell_registry.json`, resolved relative to the file. `load_registry(path=REGISTRY_PATH)` returns a dict with key `cells`. `save_registry(reg, path=REGISTRY_PATH)`. `update_cell(cell_id, path=REGISTRY_PATH, **fields)`. `add_gpu_hours(cell_id, hours, path=REGISTRY_PATH)`.
- `src/utils/run_log.py`: `log_header(script_name)` returns a dict with the git commit (or `'no-git'`), the python version, and the versions of torch, numpy and monai when importable. `print_header(script_name)`.
- `src/data/splits.py`: `make_splits(cell_id, seed, n_subjects, out_dir)` writes `{out_dir}/{cell_id}_seed{seed}.json` with keys `train`, `val`, `test_aligned`, `test_conflicting`, `test_balanced`, `test_paired`. Subject lists are disjoint across train, val and test.
- `src/data/dataset.py`: `class SimBADataset(torch.utils.data.Dataset)`, constructor `(root, cell_id, split)`. Items are dicts with keys `image`, `mask_D`, `mask_B`, `label`, `bias_label`, `paired_image`, `subject_id`.
- `src/models/vae.py`: `load_brain_vae(device)` loads `MONAI/brain_image_synthesis_latent_diffusion_model` via huggingface_hub. `encode_volumes(vae, volumes, device, batch_size)` returns latents of shape `(N, 3, 22, 27, 20)` for inputs padded to 176x216x160 (the real encoder is `src/data/vae_encode.py`).
- `src/models/latent_unet.py`: `class LatentUNet3D(in_ch=3, base=32, num_classes=2)`. `forward(x, t, y)`, where `y == num_classes` means the unconditional (null) label.
- `src/models/resnet.py`: `build_resnet18(in_ch=1, n_classes=2)` returns `monai.networks.nets.resnet18` with `spatial_dims=3`.
- `src/models/brainiac.py`: `extract_brainiac_features(volumes, device)` and `fit_probe(features, labels)` returning a fitted sklearn `LogisticRegression`.
- `src/models/gaussian_classifier.py`: `fit_gaussian_classifier(latents, labels)` and `predict_proba(model, latents)`.
- `src/scoring/diffusion_scorer.py`: `class_scores(model, latents, n_pairs=64, t_min=0.02, t_max=0.98, seed=0)` returns an array `(N, 2)` of mean squared denoising error per class, using shared `(t, eps)` pairs. `pair_errors(model, latents, t, eps, amp=None)` returns per-pair errors `(N, n_pairs, 2)` float32 for explicit draws. `sequential_decide(model, latents, batch=8, min_pairs=16, max_pairs=128, seed=0)` returns decisions and pairs used.
- `src/scoring/calibration.py`: `fit_calibrator(scores_val, y_val)` returns a fitted logistic regression. `apply_calibrator(clf, scores)`.
- `src/training/train_diffusion.py`: `train_diffusion(cell_id, latents_path, out_dir, steps, seed, ckpt_every_min=20)`. Resumes from the latest `{cell_id}_ckpt_{step}.pt`. Uses AdamW, EMA, cosine schedule, autocast on CUDA, label dropout.
- `src/training/train_cnn.py`: `train_cnn(cell_id, data_root, out_dir, seed, epochs)`. Resumable.
- `src/explanations/native_map.py`: `native_diffusion_map(model, latents, n_pairs, seed)` returns per-volume error-difference maps on the latent grid.
- `src/explanations/ig.py`: `integrated_gradients(score_fn, x, baseline, steps=32)`.
- `src/explanations/counterfactual.py`: `class_flip_counterfactual(model, latents, target_class, n_steps, seed)`, by inversion and class-conditional regeneration.
- `src/explanations/gradcam.py`: `grad_cam_3d(model, target_layer, x, class_index)`.
- `src/metrics/localization.py`: `localization_metrics(attr, mask_D)` returns a dict with `auroc`, `relevance_mass_accuracy`, `top_k_intersection`, `pointing_game`, `average_precision`.
- `src/metrics/shortcut.py`: `bias_attribution_ratio(attr, mask_B, mask_D)`. `oscar_rank_profile(attr, mask_B, mask_D)`. `reliance_correlation(bar, delta_p)` returns Spearman rho and p.
- `src/metrics/faithfulness.py`: `insertion_deletion_auc(score_fn, x, attr, fill, steps=20)`. `road_score(score_fn, x, attr, fill_levels=(0.1, 0.3, 0.5))`.
- `src/metrics/counterfactual.py`: `tea(cf, paired, mask_D, mask_B, validity_fn)` returns `effectiveness`, `amplification`, `error_in_D`, `error_in_B`, `validity`.
- `src/metrics/calibration.py`: `ece(p, y, n_bins=10)`. `vote_entropy(votes)`.
- `src/metrics/meta_eval.py`: `meta_evaluate(metric_table, reliance, n_boot=1000, seed=0)` returns Kendall tau and AUROC per metric, with a cluster bootstrap over subjects.
- `src/metrics/sanity_checks.py`: `parameter_randomization(explain_fn, model, x)`. `label_randomization(explain_fn, train_fn, data)`. Similarity is Spearman between maps.
- `src/stats/bootstrap.py`: `paired_bootstrap_gap(df, n_boot=2000, seed=0)` on columns `subject_id`, `cell_id`, `family`, `correct`. `random_intercept_model(df)` via statsmodels MixedLM.
- `src/stats/bayesian.py`: `bayesian_gap_model(gaps_diffusion, gaps_cnn, rope=0.02, prior_sd=0.1)` returns the posterior probability that the diffusion gap is smaller than the CNN gap, the probability inside the ROPE, and the TOST p-value. Conjugate normal approximation, with a sensitivity loop over three `prior_sd` values.
- `src/stats/phase_diagram.py`: `fit_boundary_gp(df)` uses sklearn `GaussianProcessClassifier` on `(correlation, effect_ratio)`, predicting `diffusion_beats_cnn`. `next_acquisition(gp, grid)` returns the grid point with P closest to 0.5.
- `src/figures/make_figures.py`: `make_all(tables_dir, out_dir)` writes four PNGs: `dose_response.png`, `localization_vs_reliance.png`, `timestep_bands.png`, `counterfactual_example.png`.
- Prediction table columns: `scenario, subset, draw, train_seed, noise_seed, split, image_set, filename, score_c0, score_c1, class_label, bias_label, pred, correct, aligned` (`draw` added 14 Nov: subsample draw 0, 1, 2; older files lack it and mean draw 0. CNN predictions.csv has `scenario, subset, draw, train_seed, epoch_rule, epoch, split, image_set, filename, class_label, bias_label, logit_c0, logit_c1, pred`).
- Cell ids: `pilot`, and screen cells named like `bt-{intensity|morphology}_loc-{near|far}_r-{0.5|0.8|0.95}_eff-{easier|equal|harder}`.
