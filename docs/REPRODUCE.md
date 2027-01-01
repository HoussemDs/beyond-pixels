# Reproduction guide

This is the working record of how every number was produced, in date order: later sections add to or supersede earlier ones. Runs are listed in `outputs/manifest.csv` (built by `scripts/build_manifest.py`); the analyses read only rows with `usable = yes`. The analysis rules are in `docs/analysis-plan.md`.

The project's working name was Beyond Pixels, so Kaggle datasets, kernels and tracking names keep the `beyond-pixels` prefix.

About this copy: the two Kaggle accounts appear as `account-a` (EDU) and `account-b` (PRO). File hashes and commit ids below refer to the original files and the original history, from before this relabelling. Anything else under `data/` (latents, checkpoints, job files), the saved maps and the Kaggle datasets are not in the repository and are available on request. The per-subject test predictions of every usable run are included: `python scripts/verify_results.py` recomputes each gap from them.

## 1. Data and weights

| Item | Source | Check |
|---|---|---|
| SimBA JAMIA 2024 images and CSVs | Borealis, `doi:10.5683/SP3/0A1IA0` (CC BY-NC 4.0), file ids in `src/data/simba_files.json`, API `https://borealisdata.ca/api/access/datafile/<id>`. Paper: Stanley et al., JAMIA 2024, `doi:10.1093/jamia/ocae165` | 9 zips (`{no_bias,near_bias,far_bias}_{train,val,test}.zip`, sizes in the json) and 3 CSVs |
| Split CSVs `train.csv`, `val.csv`, `test.csv` | same dataset, put in `data/simba_jamia2024/` and copied to `src/data/splits/` inside the code dataset | md5 train `b9af3177f4f49d95211c8b6428256830`, val `d6167fdbe8d444e5299ef6999bf6e18e`, test `81b43e60b8f15b0b16b53bf59217e76e`; rows 1005 / 498 / 499 |
| MONAI brain VAE | Hugging Face `monai/brain_image_synthesis_latent_diffusion_model`, file `models/autoencoder.pt` (local `data/weights/monai_brain_vae/`) | md5 `329e97b3085643ff235f11f049856242` |
| SimBA generator (optional, not used for any reported number) | `https://github.com/estanley16/SimBA`, local clone `external/SimBA` at commit `2f7da7a773624d03f749dedaa0f5bd88c577697f` (not committed here) | PCA models on Google Drive, download blocked 12 Nov |

Facts used: `no_bias` and `near_bias` share filenames (near_bias volume X is the counterfactual of no_bias volume X). Published near_bias split: P(bias == class) 0.72, phi 0.43 train and 0.45 test; test has 363 aligned and 136 conflicting subjects. Each volume is 173x211x155, 1 mm.

## 2. Latents (VAE encode)

Code: `src/data/vae_encode.py` (intensity / 1000, zero-pad to 176x216x160, encoder posterior mean, fp16, shape (3,22,27,20); decoder key remap `decoder.blocks.N.conv.conv.*` to `postconv.conv.*`), run by `kaggle/encode_kernel.py` (2 GPUs per account, `scenario.txt` in the dataset selects the scenario; installs `monai==1.6.1`, `nibabel` unpinned). Kernels `beyond-pixels-encode` on EDU (`no_bias`) and PRO (`near_bias`), 11 Nov. Merged local files in `data/latents/` have keys `latents, labels, bias_labels, filenames` (+ `scenario, split`). md5 values in section 7.

## 3. Subsamples (shortcut strength by subsampling near_bias train)

`.venv/bin/python scripts/make_corr_subsets.py --draw D` (D = 0, 1, 2). All aligned rows are kept; k conflicting rows per class are drawn with `numpy.random.default_rng(D)` (k = 40 for r0.80 then k = 9 for r0.95, one generator, this order). Draw 0 reproduces the original 11 Nov files byte for byte (md5 verified, section 7). The matched no_bias subset uses the same filename list taken from `data/latents/no_bias_train.pt` (annotation phi = the near_bias subset phi, no bias in the images); `data/latents_nobias_n740/no_bias_train.pt` is content-identical to `no_bias_r0.95_d0_train.pt`.

| Subset | n | agree | phi | files |
|---|---|---|---|---|
| full near_bias / no_bias | 1005 | 0.72 | 0.43 | `data/latents/*_train.pt` |
| r0.80 draws 0,1,2 | 800 | 0.900 | 0.800 | `data/latents_subsets/near_bias_r0.80[_d1|_d2]_train.pt` and `_filenames.json`; no_bias twin in `data/latents_nobias_subsets/no_bias_r0.80_d{0,1,2}_train.pt` |
| r0.95 draws 0,1,2 | 738 | 0.976 | 0.951 | same pattern with `r0.95` |

Overlap of kept rows between draws (r0.95, 738 rows each): d0 and d1 721, d0 and d2 722, d1 and d2 722, all three 720. r0.80 (800 each): 738, 744, 743, all three 725. The draws differ only in which conflicting volumes are kept (the aligned rows are identical).

## 4. Kaggle accounts, datasets, kernels

Two Kaggle accounts were used: EDU = `account-a`, PRO = `account-b`. Tokens are read from `~/.kaggle/` and are not part of the repository. Launch with `scripts/launch_kaggle.py`; it rewrites the placeholder lines of the kernel file.

Datasets (the same names exist on both accounts; verify the file listing after every upload, uploads can fail silently):
- `beyond-pixels-code` (diffusion training and eval, `src/`), `beyond-pixels-code-v2` (CNN kernels, `src/` incl. `src/data/simba_files.json`, `src/data/splits/*.csv`). Several versions of `src/eval_real.py` existed across uploads before 12 Nov; the git commit now fixes this.
- `beyond-pixels-latents` (EDU, full train/val/test latents), `beyond-pixels-latents-pro` metadata for near_bias (`data/latents_pro`), `beyond-pixels-latents-nobias-n740` (matched no_bias r0.95 draw 0, both accounts). Draw 1 and 2 and r0.80 datasets are built locally and not uploaded yet.

| Kernel file | Purpose | Settings |
|---|---|---|
| `kaggle/encode_kernel.py` | VAE encode | 2 GPUs, per-rank files |
| `kaggle/train_kernel.py` + `kaggle/eval_kernel.py` | pilot diffusion training and scoring (11 to 12 Nov runs) | torchrun, 2xT4, 20000 steps, per-GPU batch 8 (global 16), AdamW lr 1e-4, wd 1e-2, EMA 0.999, label dropout 0.1, cosine with warmup, `LatentUNet3D(base=32)`; scorer 64 (t, eps) pairs, t in [0.02, 0.98], argmin of mean error, noise seed 0 |
| `kaggle/diffusion_train_eval_kernel.py` | train and score in one kernel with intermediate checkpoints | placeholders SCENARIO, TRAIN_SEED, STEPS, LATENTS_TRAIN, TEST_LATENTS, CKPT_EVERY_MIN, N_PAIRS |
| `kaggle/cnn_kernel.py` | pilot CNN, one seed per kernel | ResNet-18 3D (MONAI 1.6.1), 12 epochs, `batch_size=2` passed in the kernel (train_cnn default is 4), raw intensities (no normalisation), no warmup, AdamW lr 1e-4, wd 1e-4, cosine; best-val-loss checkpoint (old rule) |
| `kaggle/cnn_multiseed_kernel.py` | CNN, many seeds, one download | placeholders SCENARIO, SEEDS, EPOCHS, TAG, SUBSET_FILENAMES; keeps last-epoch (primary) and best-val-loss (sensitivity) weights; scores val and test, own and paired images; .npy cache |

Seeds: training seed `TRAIN_SEED` / `SEEDS`; diffusion noise seed is `noise_seed` in the CSV (0 for all pilot runs); subsample draw 0, 1, 2. Pilot runs (11 and 12 Nov) are single-draw, draw 0 only; their provenance is reconstructed in `outputs/manifest.csv` and flagged `inferred` where it comes from folder names rather than files.

## 5. Commands (local)

```
python3 -m venv .venv   # pilot machine: Python 3.14.8, torch 2.15.0+cpu, monai 1.6.1, numpy 2.5.4 (CPU only)
.venv/bin/python scripts/make_corr_subsets.py --draw 0   # then 1, 2
.venv/bin/python scripts/launch_kaggle.py --account edu --slug beyond-pixels-cnn-r095 --code-file kaggle/cnn_multiseed_kernel.py \
   --gpu t4 --datasets beyond-pixels-code-v2 --set SCENARIO=near_bias --set 'SEEDS=[0,1,2]' --set TAG=_r095 \
   --set SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json --workdir <dir> --dry-run
.venv/bin/python scripts/build_manifest.py               # rebuild outputs/manifest.csv after each download
```
Download results with `KAGGLE_API_TOKEN="$(cat <token file>)" kaggle kernels output <owner>/<slug> -p outputs/kaggle/<owner>/<run>`.

## 6. Library versions seen in logs

Kaggle diffusion kernels (11 Nov logs): Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, 2x Tesla T4, mlflow installed unpinned by the kernel, `git_commit: no-git` (the code was not under git before 12 Nov). CNN and encode kernels `pip install monai==1.6.1 nibabel` (nibabel unpinned, version not logged). `requirements.txt` (torch 2.4.1, monai 1.3.2) does not match what actually ran and does not install on Python 3.14; treat it as the originally planned set. No CNN logs were pulled for the 11 Nov runs. Every new summary records library versions through `src/utils/run_log.py`.

## 7. Hashes (md5)

Computed 12 Nov, local machine.

Latent and subset files (paths relative to `data/`):
```
a23d10f8ee76ecd0ac613d6e526fa3b7 latents/near_bias_test.pt
fc56ea1edbeb7fe233adf1f0f26e6ea0 latents/near_bias_train.pt
7c9c2f0991dfc6aa94fa8cad88cfe879 latents/near_bias_val.pt
6bbb8c2d35fbc626324d75617b7f55b8 latents/no_bias_test.pt
5422ad93e741060156675857499437b2 latents/no_bias_train.pt
735992413874eae002b59d585bd62ab4 latents/no_bias_val.pt
4f912c3ee3c46fa9134addd7f4474f6f latents/tiny_test.pt
d5998ba1ec34c2281b6750e29919da64 latents_subsets/near_bias_r0.80_d1_train.pt
d260124c592046b40c758828319bc1a8 latents_subsets/near_bias_r0.80_d2_train.pt
29aa107d89035cbd7ee9b5fbb72244d4 latents_subsets/near_bias_r0.80_train.pt
e7bcbf0dc45b4ede9d2f11402fe07c84 latents_subsets/near_bias_r0.95_d1_train.pt
9f8e0e4c00ab1e84ddfeb62949efb46a latents_subsets/near_bias_r0.95_d2_train.pt
0e82e8169f2ae2a7ed0b2959cd58260d latents_subsets/near_bias_r0.95_train.pt
0cc5f87dd8326fe606f743fb25a4537e latents_subsets/near_bias_r0.80_d1_filenames.json
1bbf01e62b08e7b942fb0e79503a8265 latents_subsets/near_bias_r0.80_d2_filenames.json
914a1f2a2b878342324fee49b8aeffce latents_subsets/near_bias_r0.80_filenames.json
66637fd162979cbde1110494881b1732 latents_subsets/near_bias_r0.95_d1_filenames.json
7c94bd48dccdefeecf89af782ea82a16 latents_subsets/near_bias_r0.95_d2_filenames.json
5c3549db1ff84efb56aa9e345bb48c03 latents_subsets/near_bias_r0.95_filenames.json
41ef39f7497733dc37ff63ead2e0fa82 latents_nobias_subsets/no_bias_r0.80_d0_train.pt
adefa5c538676e81c452eaae89bd128e latents_nobias_subsets/no_bias_r0.80_d1_train.pt
85fb7c20065babd47ea97eaa4392c9cb latents_nobias_subsets/no_bias_r0.80_d2_train.pt
ed59bdeaf1ad4ce1e47f60242ed21acd latents_nobias_subsets/no_bias_r0.95_d0_train.pt
9d6cb7f3925a616da620a915ddd8638b latents_nobias_subsets/no_bias_r0.95_d1_train.pt
08012d2ca7f1c14a371f4a789bd8acb7 latents_nobias_subsets/no_bias_r0.95_d2_train.pt
3e460a6a5129ceb1d9d574188e6bac9a latents_nobias_n740/no_bias_train.pt
```

Code files (md5 at the first commit; `git ls-files` plus `md5sum` regenerates this list, the commit hash is the authoritative identifier):
```
58899cd257429305c238f66dae482333 kaggle/cnn_kernel.py
1e5afcc150c695cd4bce6b7fc788b58d kaggle/cnn_multiseed_kernel.py
d53a80152c01495ac52df347d71cdf5e kaggle/diffusion_train_eval_kernel.py
ec17d66da070115952aefea49d02adad kaggle/encode_kernel.py
a795a4b5d75f97c612baaa735670bc3a kaggle/eval_kernel.py
301b3e226dbcac343bcd3a7feb110523 kaggle/run_kaggle.py
1e110254c4eb1e78397349507d20ab4c kaggle/simba_gen_kernel.py
cd66154031539dd8b2d972dcfa9e990a kaggle/train_kernel.py
fcc26107aa0c687d0cd86de16789bc7c requirements.txt
608d220e12ac1ec5d4456bf635aa14f0 scripts/build_manifest.py
d20e80e7d2aa6d7f27896cc68d3edd95 scripts/build_notebooks.py
8477076a9b10739ef49da66804fad0fe scripts/derive_bias_masks.py
37c763beddc8f48b331977fb2b92b4f1 scripts/launch_kaggle.py
5c36bbb0a17d42892abf9bf4bd9b2437 scripts/make_corr_subsets.py
7036a365d6472dbf4a59f6cf0dd9e2b2 scripts/run_bootstrap.py
68b329da9893e34099c7d8ad5cb9c940 src/__init__.py
20d366d1c1a97102cbb96432b897f77c src/eval_real.py
68b329da9893e34099c7d8ad5cb9c940 src/explanations/__init__.py
7eac034783a413fd77a809e09f6b9b90 src/explanations/counterfactual.py
1b02ce1de84efff6ee9baa8ad0d106cc src/explanations/gradcam.py
fcfd6fafd01ff0ba2da00a42d55abcca src/explanations/ig.py
887f87b44d5667bc02dc8aec434d5530 src/explanations/native_map.py
68b329da9893e34099c7d8ad5cb9c940 src/figures/__init__.py
a5097d80ac3e3a01981b113fd8ca70c6 src/figures/make_figures.py
b9067f004f5529ebec3b41bb31b1116c src/gpu_bench.py
68b329da9893e34099c7d8ad5cb9c940 src/metrics/__init__.py
f288a14e42e475d29ec46986c0e113c7 src/metrics/calibration.py
f4db3750d512d5d36b48fc38532bdce7 src/metrics/counterfactual.py
b2c9efeac8fc719258ef01c840aaff46 src/metrics/faithfulness.py
ea4a02be4c535910d95469ddb30d1a80 src/metrics/localization.py
0686889a2d2ad7e7d4e3522aece90db6 src/metrics/meta_eval.py
e3cd56d0993d8cee481fc2e0bfbff8ff src/metrics/sanity_checks.py
090b6c64eac56bda0aa5c4a61a944dd9 src/metrics/shortcut.py
68b329da9893e34099c7d8ad5cb9c940 src/models/__init__.py
4f11f7a5f9864e460c1283155a9c1928 src/models/brainiac.py
8f45ed631d7b7c44afeeb56b4926f093 src/models/gaussian_classifier.py
3abd112bd201b8fbfedb3b5f7d17a8fa src/models/latent_unet.py
33275f55774a026655836167753f328d src/models/resnet.py
5b46d7aa2cba83fdf9bafbaf6cdea9de src/models/vae.py
8d3d3dc8d862be5fc993f76e4a95b506 src/run_all.py
68b329da9893e34099c7d8ad5cb9c940 src/scoring/__init__.py
41e2a5d6606494bc9ae517ac4fa0c578 src/scoring/calibration.py
6f8f940738d9b8f27b68dd0134faca84 src/scoring/diffusion_scorer.py
4858067315a7a6cb8462a959ead0905d src/smoke_test.py
68b329da9893e34099c7d8ad5cb9c940 src/stats/__init__.py
8f2ba2c24250e7ed7dc95bf9a9f4988d src/stats/bayesian.py
21b403a035be295fe57bfe075018094f src/stats/bootstrap.py
5afb8ce10d3e2ba1a76bcf6fe06a244d src/stats/paired_bootstrap.py
8f8a1d09210b3430db0836ab413ae585 src/stats/phase_diagram.py
81fad534c5e62ceba66a2dac3ce73877 src/train_real.py
68b329da9893e34099c7d8ad5cb9c940 src/training/__init__.py
517f0977aba6cd05aedb3ffd3a6666a1 src/training/train_cnn.py
48d5ffa9abfda1f6f055aff504244022 src/training/train_diffusion.py
bd86532a0a90a49d3e47d00ff5152026 src/training/train_latent_cnn.py
68b329da9893e34099c7d8ad5cb9c940 src/utils/__init__.py
ae98883b1628aac4b590683dcc8556bb src/utils/dist.py
83801725091d8e871a4bb8389b0fbf17 src/utils/io.py
eb08d9e3e3bfa1e9e35db861df1bbd32 src/utils/registry.py
826b8f78f9f7621fcad64479a07b4f58 src/utils/run_log.py
31ba317830ca849a6cb13d5edee87d28 src/utils/tracking.py
```

## 8. Non-determinism statement

Runs are not bit-reproducible. Training uses fp16 autocast on CUDA (AMP) and `torch.backends.cudnn.deterministic` is not set; DDP reduction order and DataLoader worker scheduling are not fixed; the Kaggle image (torch, CUDA, cuDNN) changes between sessions and the exact image used by each run is recorded only through the logged torch version. Seeds fix initialisation, data order and the diffusion scorer's (t, eps) draws (noise seed), but two runs with the same seed can differ: the pilot diffusion seeds agree on 95 to 99% of test predictions and aggregate metrics can coincide by chance (near_bias gap +8.3 for both seeds with different predictions). The scorer also runs under fp16 autocast. Reported uncertainty therefore comes from the paired bootstrap over test subjects with training seed, subsample draw and noise draw as separate variance sources, not from any claim of exact repeatability.

## 9. Known limitations

1. Anatomy is one scalar (`isv_dst`); every test volume has a training volume with almost identical anatomy (median |dS| 0.0012). Subject-disjoint is nominal; claims are limited to generalisation within a 1-D anatomy manifold.
2. Shortcut strength is made by subsampling the published near_bias train rows (phi 0.43 as published, 0.80, 0.95), not by SimBA generation. The published split is not phi 0.95. Subsampled cells also change training size (738, 800, 1005); matched-N no_bias controls address this.
3. One fixed split, 499 test subjects with 136 conflicting: the standard error of one gap is about 3.7 points and of a difference of gaps about 5. Val (498) is scored for more power but is not independent of the design.
4. no_bias accuracy sits at the generator ceiling (about 0.85); the Gate 1 "within 10 points" criterion is only a sanity check.
5. The bias is not confined to M_B: a weak widespread component exists, so some of the conflicting-accuracy drop may come from the bias perturbing the disease region; only paired scoring separates this. `effect_ratio = equal` in the registry is unsupported.
6. VAE: the bias survives linearly in latents (probe AUROC 1.0); the 17 Nov decode check on 12 subjects retains about 67 percent of the bias amplitude (correlation 0.36) with median error 84 to 88 intensity units, so Gate 1b criterion 1 fails its declared rule; criterion 3 (encode under 0.4 GPU h) is not met either (about 0.6 to 0.7 h). The latent grid is coarse (M_D about 27 voxels, M_B about 12 of 11880).
7. M_B was tuned while looking at test data and M_D (atlas label 102) is approximate; masks are post hoc only.
8. Training budgets and optimisers differ between families (diffusion about 318 epochs equivalent, CNN 12; CNN batch 2, raw intensities in the pilot). Budget and optimiser robustness controls are descriptive. The latent CNN control is "capacity-and-optimiser-different", not an exact ablation.
9. Evaluation hyperparameters (64 pairs, t range, EMA 0.999) were fixed before any sweep; amendments after the Stage A pilot were post hoc. Pilot results use one noise seed and, for the CNN, the best-validation-loss checkpoint of one to two seeds; they are not headline numbers.
10. Pilot provenance (draw, train seed, kernel slug for CNN runs) is partly inferred from folder names (`inferred` column of the manifest); no CNN logs were pulled and `git_commit` was `no-git` for all pilot runs.
11. Dependencies were partly unpinned (mlflow, nibabel, gdown); Python 3.13 and torch 2.11 on Kaggle, not the versions in `requirements.txt`.

## 15 Nov additions (kernels, code and tools; seeds and commands)
- Code datasets: `beyond-pixels-code-v2` v6 (CNN, arms), `beyond-pixels-code` v7 (diffusion, adds `--aug light`); both on EDU and PRO.
- CNN kernel `kaggle/cnn_multiseed_kernel.py` (protocol v2, early stopping patience 4, min 6, max 12 epochs), near_bias r0.95 d0 unless stated, seeds in brackets: base (0 to 3, EDU) and its no_bias n740 control (0 to 3, PRO); arm `all` (0, 1 PRO; 2, 3 PRO) and its control (0, 1 PRO); arms `aug`, `stab` (0, 1 EDU) and `dropout` (0, 1 PRO); base near_bias r0.80 d0 (0, 1 EDU).
- Diffusion chain kernel `kaggle/diffusion_train_eval_kernel.py`: `chain-r095-d12` (EDU: r0.95 and n740 draws 1, 2, seed 0) and `chain-r080-aug` (PRO: r0.80 and n800 d0, then r0.95 and n740 d0 with `AUG=light`), cells file `data/launch/cells_pro_r080_aug.json`.
- Tools: `scripts/sync_kaggle.py` (download all finished kernels, rebuild manifest and bootstrap), `scripts/build_mlflow.py` (curated MLflow `outputs/mlflow/paper.db`), `scripts/build_dashboard.py` (`outputs/analysis/dashboard.html`, needs `plotlylib.js`, plotly.js-dist-min 2.35.2 from jsdelivr, not committed). File hashes of the staged code: `data/stage_code_v7_*` manifests.

XAI (16 Nov): code dataset `beyond-pixels-code-v2` v10 (both accounts, adds `src/xai/run_diffusion.py`, `src/xai/run_cnn.py`, `kaggle/cnn_multiseed_kernel.py` as staging helper); inputs dataset `<account>/beyond-pixels-xai-inputs` (MD5.txt inside): diff_full_s0/s1 (train-near-bias, train-near-bias-s1), diff_r095_d0_s0/s1 (train-near-bias-r095, train-near-r095-s1), cnn_full_s0/s1 (cnn2-near-full-s01 bestmatched_fp16), cnn_r095_d0_s0/s1 (cnn2-near-r095-d0-s01 bestmatched_fp16). Kernel `kaggle/xai_kernel.py`: PRO `beyond-pixels-xai-s0` (seed 0 models), EDU `beyond-pixels-xai-s1` (seed 1 models), T4x2, MAX_WALL_MIN 200, jobs files `data/xai_run/jobs_s{0,1}.json`; smoke test `beyond-pixels-xai-smoke` (CPU, 4 subjects). Paper-style metrics: `scripts/paper_metrics_cnn.py`.

17 Nov additions (XAI and analysis). Kernels: PRO `beyond-pixels-xai2-s0` (seed 0 models) and EDU `beyond-pixels-xai2-s1` (seed 1 models), code dataset `beyond-pixels-code-v2` v11, inputs dataset `<account>/beyond-pixels-xai-inputs` (8 checkpoints, MD5.txt), jobs `data/xai_run/jobs_s{0,1}.json`; PRO `beyond-pixels-gate1b-recon` (CPU, 12 subjects, `names.txt` in `beyond-pixels-gate1b-inputs`). XAI subject set: all 499 test subjects for diffusion, 272 for the CNN chosen by `src/xai/subset.py` (all 136 conflicting plus 136 aligned with seed 0). Local commands, in order: `.venv/bin/python scripts/sync_kaggle.py`, `scripts/xai_metrics.py --boot 500` (about 2.5 min), `scripts/xai_report.py --boot 1000`, `scripts/band_analysis.py`, `scripts/paper_metrics_cnn.py`; outputs under `outputs/analysis/` (`xai/`, `band_analysis.*`). Raw map files are not committed (`outputs/kaggle/` is gitignored); their md5 are in each kaggle folder (`MD5.txt` of the inputs dataset covers the checkpoints). File hashes of staged code v7 to v11: `data/stage_code_v*_*.md5.json`; the md5 files identify the staged code. XAI limits: 2 seeds, cells full and r0.95 d0 only, CNN maps only from the biased models.

## CPU phase v10 (17 Nov 2026)
Restore point: git tag plan-v10-cpu-17nov (commit 0710dea), amendment R1 to R12 in docs/analysis-plan.md, deviations in docs/DEVIATIONS.md. Backup copy of checkpoints, latents, saved maps and analysis outputs: ~/Projects/sandbox/beyond-pixels-backup-17nov (MD5.txt, 3261 files; same disk, second physical copy advised).
Kaggle datasets added: account-b/beyond-pixels-xai-inputs-ctrl (8 diffusion checkpoints, md5 in data/xai_inputs_ctrl/MD5.txt), account-a/beyond-pixels-xai-inputs-cnnctrl (2 no_bias CNN weights, data/xai_inputs_cnnctrl/MD5.txt); code dataset v12 on both accounts (stage md5: data/stage_code_v12_pro.md5.json, data/stage_code_v12_edu.md5.json). Kernels: beyond-pixels-xai-g1 (PRO, diffusion controls and replication, jobs data/xai_run/g1/jobs_g1.json), beyond-pixels-xai-g2 (EDU, CNN controls, N_SUBJECTS 80, data/xai_run/g2/jobs_g2.json), beyond-pixels-xai-g1-smoke (PRO CPU).
CPU scripts (all under scripts/, known-answer tests under tests/, run each test file with .venv/bin/python tests/<file>.py): xai_baselines.py, xai_stability.py, mc_convergence.py, twin_invariance.py, spectral_snr.py, xai_report_v10.py, equivalence_full.py, xai_controls.py, xai_audit_compare.py, probe_encoding_vs_use.py, linear_erasure.py, make_all_figures.py. Seeds: bootstrap rng seeds are fixed inside each script (0, 1 or 2). Library versions: numpy 2.x, scipy, pandas, scikit-learn 1.9.1, matplotlib 3.11.2, python 3.14 (.venv).
Added 17 Nov afternoon: scripts/band_faithfulness.py (W4), scripts/launch_cnn_queue.sh, scripts/cf_report.py, src/xai/counterfactual.py, src/xai/run_counterfactual.py, scripts/prep_cf_inputs.py (inputs data/xai_cf/cf_inputs.npz from train and val only).

18 Nov additions: `scripts/association_mechanism.py` (mechanism test, output outputs/analysis/xai_cpu/report_v10/association_mechanism.csv, needs xai-g1, g2, g4 downloads), new figures a4_flips, a5_erasure, a6_equivalence, f8a_band_gap, f8b_band_assoc in scripts/make_paper_figures.py, Kaggle kernels beyond-pixels-cnn2-near-bias-full-s23 (PRO) and beyond-pixels-cnn2-near-bias-r080-s23 (EDU) launched with scripts/launch_cnn_queue.sh full23 pro and r080_23 edu (CNN v2 base, seeds 2 and 3).
- 18 Nov: Kaggle CPU kernels only: scripts/prototype_ensemble.py (EDU, dataset beyond-pixels-latents-all), prototype_ensemble_far.py (PRO, datasets beyond-pixels-latents-far + beyond-pixels-latents-all), prototype_ensemble_nc.py (PRO); launch with scripts/launch_kaggle.py --gpu none; outputs in outputs/kaggle/<account>/proto-*/.
19 Nov additions: far_bias explanation audit. Inputs dataset account-b/beyond-pixels-xai-inputs-far (far_full_s0.pt = diffusion far_bias full seed 0 ckpt_20000 from chain-far-r080d12, far_full_s1.pt = seed 1 ckpt_20000 from chain-seed1-far-r080; md5 f762c63e92816db5f61156416392bd43 and 1c3392f9ac2194a88cb6a93a75af2526, data/xai_inputs_far/MD5.txt). Kernels: PRO beyond-pixels-xai-far-smoke (CPU, 4 subjects) and beyond-pixels-xai-far (GPU T4x2, 4 jobs: far_full_s0, far_full_s1, farctrl_full_s0, farctrl_full_s1 = no_bias controls ctrl_full_s0/s1 from beyond-pixels-xai-inputs-ctrl scored on far_bias test latents; N_PAIRS 64, N_BANDS 8, MAX_WALL_MIN 40, session about 32 min), code kaggle/xai_kernel.py with the new LAT_SCEN placeholder (LAT_SCEN="far_bias"), datasets beyond-pixels-code-v2, latents-far, latents-all, xai-inputs-far, xai-inputs-ctrl. Local analysis: scripts/xai_far_audit.py (baselines, outputs/analysis/xai_cpu/far/summary.csv), scripts/xai_far_assoc.py (association, contrasts, patch_sanity), scripts/xai_far_confound.py (bias-amplitude covariates); xai_metrics.load_bundles gained the pats argument. Latent CNN kernels lcnn-full, lcnn-r080 (EDU) and lcnn-far (PRO), 5 seeds. Bibliography checked 19 Nov (refs.bib).

## Two-level bootstrap (19 Nov)
- Script `scripts/two_level_bootstrap.py`; `--stage DIR` copies the inputs (130 files, 646 MB: manifest, per-subject prediction CSVs of usable runs, published comparison files, eight diffusion map bundles of the far audit, test.csv, brain mask) into the Kaggle dataset `account-b/beyond-pixels-two-level-inputs` (`kaggle datasets create --dir-mode zip`).
- Kernel `kaggle/two_level_bootstrap_kernel.py` (CPU, placeholders PART gap|far|all, B). Subject stream: numpy default_rng(20261112) multinomial (same as run_bootstrap.py); run level: default_rng([7, crc32(cell name)]); far part: subject draws default_rng(23), seed picks default_rng(101), B = 2000. Outputs in outputs/analysis/two_level/.
19 Nov additions: lcnn explanation audit. Dataset beyond-pixels-lcnn-xai-code on both accounts (copies of scripts/xai_metrics.py 3fb51787a30ece13c999d368da09bd91, xai_baselines.py 71a9ac283a97bec55ccbb9e921c510a9, xai_report_v10.py ecf8b3a116af0eceb176037a14b1fb3f, data/masks/brain_grid_test.npz cb23a9fa4d170d13d3bbb3bacd16e7e3, disease_grid.npy c2f27b58642bbe6d86f0cf322ae0ac3e; staged in data/stage_lcnn_xai/, MD5.txt). Kernel code kaggle/lcnn_xai_kernel.py (CPU, no GPU), launched with scripts/launch_kaggle.py --gpu none --datasets beyond-pixels-code-v2,beyond-pixels-latents-all,beyond-pixels-lcnn-xai-code[,beyond-pixels-latents-far for far] --set SEEDS=[..] --set CELLS=[..] (cells: near_full = near_bias_train.pt + no_bias_train.pt scored on near_bias test; far_full = far_bias_train.pt + no_bias_train.pt scored on far_bias test; near_r095 = near_bias_r0.95_train.pt + no_bias_r0.95_d0_train.pt scored on near_bias test). Kernels EDU beyond-pixels-lcnn-xai-near-s01, -near-s23, -r095-s01; PRO -far-s01, -far-s23, -r095-s23; 25 epochs, seeds 0 to 3, monai 1.6.1, torch 2.11.0+cpu, IG 16 steps midpoint. Smoke kernel beyond-pixels-lcnn-xai-smoke (not in the paper). Local analysis (small tables): .venv/bin/python scripts/lcnn_xai_family.py (about 25 min niced, bootstraps over 248 rows) and scripts/lcnn_xai_extras.py (seconds); outputs outputs/analysis/lcnn_xai/. Note: the full-split and far models reproduce the earlier lcnn runs exactly; the r0.95 models do not.

## 22 Nov 2026 additions (21-22 Nov GPU phase)
Kaggle eval and kernel headers still print `git_commit: no-git` (code datasets are copies without .git): provenance is the md5 list here. Kaggle dataset VERSION NUMBERS were not recorded in logs or summaries, only slugs.
Software (summary.json versions fields): python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, numpy 2.1.3, monai 1.6.1, nibabel 5.4.2, scipy 1.16.3 (diffusion eval); every GPU kernel 2 x Tesla T4; CNN one process per GPU (one seed per GPU), diffusion `torchrun --nproc_per_node=2`, DFR 2 workers.
Local code md5 (first 12 hex): src/data/dataset.py a8075c209c02, kaggle/cnn_multiseed_kernel.py 75ac67cc0a14, kaggle/dfr_kernel.py aada9ef07388, kaggle/diffusion_train_eval_kernel.py 2aa8f737fb04, kaggle/two_level_bootstrap_kernel.py d6ec6908e60f, scripts/launch_cnn_queue.sh cd268805f355.
Data and split hashes: train filenames md5 full 87d21abad4b182e34cd703632714335f; r0.95 d0 1e404d94...; r0.80 d0 f1a7e86e5014136f8c84b998a53300e5, d1 a6f1cb7da2f727beaa66af397241269f, d2 349c411c1345a7c51a8b6ef758e4d30b; near full train latents fc56ea1edbeb7fe233adf1f0f26e6ea0; far full train latents 8e63555c4cff94622d1173a012d382fa; near test latents a23d10f8ee76ecd0ac613d6e526fa3b7; r0.95 d0 matched-val names bd4193bb57fc41586ac0d160d8a43674; diffusion cfg hashes far 961f2c18, near 5913582d; CNN cfg ids base r0.80 d2 28ebdd52, d1 4c867d58, augstab 791e39da, augdrop 8b156632, dropstab 7871feb2.
Kernels (account, datasets attached, seeds, wall):
- Raw CNN (BOTH GPUs, one seed per GPU, patience 4, min 6, max 12 epochs, matched-val rule; launch `scripts/launch_cnn_queue.sh <case> <pro|edu>`, DRY=1 dry run, code dataset `beyond-pixels-code-v2` of the account only): PRO cnn2-near-bias-r080-s01-d2 (r0.80 d2 seeds 0,1; 8670 s); PRO cnn2-near-bias-r095-s01-augstab (r0.95 d0 seeds 0,1; 8230 s); EDU cnn2-near-bias-r095-s23-augstab (seeds 2,3; 8390 s); EDU cnn2-near-bias-r095-s23-augdrop (seeds 2,3; 8040 s); EDU cnn2-near-bias-r095-s01-dropstab (seeds 0,1; 8400 s); EDU cnn2-near-bias-r080-s01-d1 (r0.80 d1 seeds 0,1; 6500 s). Earlier 21-22 Nov: far CNN seeds 2,3 (PRO), near full seeds 4,5 and r0.95 draws 1,2 (EDU/PRO), stabbn, augdrop s01, lcnn2 batch/gn/pairs (CPU).
- Diffusion (torchrun 2, 20,000 steps, 3 noise seeds, 64 pairs, paired twin scoring): EDU diff-near-full-s23 (datasets account-a/beyond-pixels-code and beyond-pixels-latents-all; seeds 2,3; about 59 min); PRO diff-far-full-s23 (account-b/beyond-pixels-code, -latents-all, -latents-far; seeds 2,3; about 66 min).
- DFR: PRO beyond-pixels-dfr-cnn rerun (account-b/beyond-pixels-code-v2 and beyond-pixels-cnn-ckpts, 24 base-arm checkpoints; raw zips far_bias_train/val/test and no_bias_val/test downloaded in-kernel with internet on; protocol in the kaggle/dfr_kernel.py docstring: group-balanced half of the 498 natural val subjects, L1 logistic, C by worst-group accuracy on the other half, 5 half-splits; about 5100 s). Output `outputs/kaggle/account-b/dfr-cnn-rerun/dfr/dfr_results.csv` (144 rows, copy dfr-cnn-rerun22nov/; first run dfr-cnn/ has 14 checkpoints).
- CPU: PRO two-level-all2 (PART all, B 5000 gap and 2000 far; started 05:21, ended 05:25; interim). Far-CNN explanation audit inputs: dataset account-b/beyond-pixels-xai-inputs-cnnfar (cnn_far_s0..3, cnn_farctrl_s0,1); NOT launched.
Analysis commands (CPU, local, small): `.venv/bin/python scripts/dfr_analysis.py --B 5000` (outputs/analysis/dfr/); `.venv/bin/python scripts/diff_seeds_analysis.py` (outputs/analysis/diff_seeds/); `.venv/bin/python scripts/cnn_arms_table.py` (outputs/analysis/cnn_arms/). Importing scripts/two_level_bootstrap.py prints harmless "twin skipped" lines for old-format diffusion eval CSVs.
sha256 (first 16 hex) of key result files at 22 Nov midday: outputs/manifest.csv 2fbb7efa158f1b74; outputs/kaggle/account-b/dfr-cnn-rerun/dfr/dfr_results.csv 0567543cb752a49a; analysis/dfr/dfr_cells.csv 5536e8f42e3d925a; dfr_contrasts.csv d8b8a4932d8120bc; dfr_per_checkpoint.csv 8326ed5827910567; analysis/diff_seeds/pooled.csv 509d3a5a3b8982bb; per_run.csv 2400ba049beea614; analysis/cnn_arms/cnn_arms_per_seed.csv e6178e4957c24297; tests_vs_base.csv 0ce2a00bb531f304; fig_cnn_arms_r095.pdf 7f57fef959f664c0; analysis/two_level/two_level_gap_twin.csv a60c8ffc35a95b2d; two_level_far_adjustment.csv f7337c8e5decc10b; scripts/dfr_analysis.py 5797efec28aadae7; scripts/diff_seeds_analysis.py f006f40c2d9e718c; scripts/cnn_arms_table.py 9c1185d8655372d7.

22 Nov appendix pass (paper appendix). Kernel and dataset names in the paper are the slugs of this file with the prefix beyond-pixels- (EDU = account-a, PRO = account-b); the paper's run inventory tables (tab:inventory, tab:inventory0) list every kernel with seeds, draws and wall time (last log timestamp, includes about 90 s start-up). Wall seconds of the 22 Nov GPU kernels from the logs: PRO cnn2-far-bias-full-s23 9780, cnn2-near-bias-r095-s01-d1 8646, cnn2-near-bias-r095-s23-stabbn 8387, cnn2-near-bias-r080-s01-d2 8680, cnn2-near-bias-r095-s01-augstab 8240, dfr-cnn first run 3292 and rerun 5127, diff-far-full-s23 3984; EDU cnn2-near-bias-full-s45 8141, cnn2-near-bias-r095-s01-d2 8591, cnn2-near-bias-r095-s01-stabbn 8777, cnn2-near-bias-r095-s01-augdrop 7357, cnn2-near-bias-r080-s01-d1 6512, cnn2-near-bias-r095-s23-augstab 8405, cnn2-near-bias-r095-s23-augdrop 8053, cnn2-near-bias-r095-s01-dropstab 8411, diff-near-full-s23 3539; total 34.4 h (PRO 15.6, EDU 18.8); CPU: lcnn2-batch 10073, lcnn2-gn 13111, lcnn2-pairs 15725, two-level-all2 209.
New local scripts (CPU, seconds, no model run): `.venv/bin/python scripts/appendix_tables_22nov.py` (outputs/analysis/appendix/: three checkpoint rules per base run and cell, typst row snippets for the appendix tables; reads stored summary.json, dfr_per_checkpoint.csv, tests_vs_base.csv, latent_cnn_arms_table.csv; sha256 scripts/appendix_tables_22nov.py e9b62a372979e210, appendix/cnn_base_three_rules.csv edc2952d0ef92c45); `.venv/bin/python scripts/make_figs_22nov.py` (figures f9 to f12 from outputs/analysis/{dfr,cnn_arms,diff_seeds,two_level}); twin shift tables rebuilt with `.venv/bin/python scripts/twin_invariance.py` then `.venv/bin/python scripts/twin_run_bootstrap.py` (per_run.csv now 75 rows, was 45; twin/per_run.csv 83b2a523a6cd8396).
Not recorded: the Kaggle dataset version numbers. The manifest carries the label draw 0 for the diffusion r0.80 replicate and noise-seed-0 gaps for diffusion.

- 23 Nov final two-level rerun: PRO CPU kernel beyond-pixels-two-level-final (code kaggle/two_level_bootstrap_kernel.py, PART all, B 5000), input dataset account-b/beyond-pixels-two-level-inputs versioned 23 Nov (175 files, staged with scripts/two_level_bootstrap.py --stage); outputs in outputs/analysis/two_level/. Seed analysis: scripts/diff_seeds_analysis.py (seeds 0 to 5).
- 23 Nov DFR on the two extra far CNN checkpoints: dataset account-b/beyond-pixels-cnn-ckpts-far45 (far_bias_full_d0_seed4.pt and seed5.pt, packed with scripts/pack_dfr_ckpts.py --only, models.json inside), PRO GPU kernel beyond-pixels-dfr-far45 (code kaggle/dfr_kernel.py, datasets beyond-pixels-code-v2 and the checkpoint dataset, 2xT4, MODEL_FILTER empty, launched with scripts/launch_kaggle.py). Earlier DFR datasets: beyond-pixels-cnn-ckpts (24 base checkpoints) and beyond-pixels-cnn-ckpts-arms (16 arm checkpoints).

## 3 Dec runs (same group labels for both families)
- Diffusion readout refit 64 features: scripts/diff_refit.py (saved errors, outputs/analysis/diff_refit/preds_1a.csv.gz). 512 features: PRO beyond-pixels-refit1b (kaggle/diff_spatial_refit_kernel.py; datasets beyond-pixels-code, -diff-ckpts-1b, -latents-all, -latents-far; 29 checkpoints, 2xT4).
- Balanced training (src/training/balance.py): PRO beyond-pixels-diff-bal-r095-d0; CNN scripts/launch_cnn_queue.sh bal01 pro, bal23 edu, balnb01 edu.
- CNN no-bias and arm refit controls: PRO beyond-pixels-dfr-ctrl (kaggle/dfr_kernel.py, dataset beyond-pixels-cnn-ckpts-arms2, 18 checkpoints).
- Statistics: kaggle/ladder_kernel.py (--collect locally, then PRO CPU kernel beyond-pixels-ladder on dataset beyond-pixels-ladder-inputs); figure scripts/make_fig_ladder.py.
- Independent check: kaggle/independent_check_kernel.py (--pack locally, CPU kernel beyond-pixels-indcheck).
- Papers: `cd docs/latex && python3 build_papers.py` (writes the two PDFs into `papers/`; needs pandoc, tectonic and rsvg-convert).

## Added 4 Dec 2026
- Balanced-training and audit queue: amendments of 4 Dec in docs/analysis-plan.md; CNN jobs scripts/launch_cnn_queue.sh bal*; diffusion cells data/launch/cells_{full_bal,r080bal,nbbal,r080mix,plainmix}.json with kaggle/diffusion_train_eval_kernel.py; audit jobs data/xai_run/s25/jobs_{near,far}.json with kaggle/xai_kernel.py, dataset beyond-pixels-diff-ckpts-1b (both accounts; EDU copy md5 in data/diff_ckpts_xai_edu/MD5.txt).
- Leakage check: CPU kernel beyond-pixels-leakcheck (kaggle/leak_check_kernel.py, datasets latents-all, latents-far). Independent recomputation: beyond-pixels-indcheck with dataset beyond-pixels-indcheck-inputs. Label-budget table: beyond-pixels-ladder with dataset beyond-pixels-ladder-inputs (now includes difference in differences and worst-group accuracy).

## Added 29 Dec 2026 (post hoc checks and new figures; CPU only, saved outputs plus SimBA test scans)
- `.venv/bin/python scripts/make_hero_figures.py` (hero figures of both papers, study-design figure)
- `.venv/bin/python scripts/make_brain_figures.py` (full-resolution brain figures; reads data/simba_jamia2024 test zips)
- `PYTHONPATH=scripts .venv/bin/python scripts/rule_contrast_bootstrap.py` -> outputs/analysis/two_level/rule_contrast.csv
- `.venv/bin/python scripts/check_e_alignment.py`
- `.venv/bin/python scripts/check_image_support.py` -> outputs/analysis/xai_cpu/image_support/runs.csv
