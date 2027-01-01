# Gate 1b report (12 Nov 2026): does the bias survive the VAE?

## 1. Latent probes
Logistic regression, standardised, C = 0.01, fitted on train, reported on test (n = 499, chance 0.503).

| latents | target | acc | AUROC |
|---|---|---|---|
| near_bias | bias_label | 1.000 | 1.000 |
| no_bias (negative control) | bias_label | 0.645 | 0.673 |
| near_bias | disease label | 0.878 | 0.951 |
| no_bias | disease label | 0.848 | 0.930 |

The bias is perfectly linearly decodable from the latents. The no_bias control is above chance (0.645): those images carry no bias, but bias_label correlates with class (phi about 0.43 to 0.45 in the published split), so the disease signal predicts part of the bias label. With disease accuracy 0.848 and phi 0.45 the expected value is about 0.65.

## 2. Paired latent difference, test split (near_bias minus no_bias, same filename)
- Bias mask downsampled by 8 (pad to 176x216x160 as in the VAE encode, block mean, voxel in the mask if more than 25% covered). 248 subjects have bias_label 1; the other 251 have empty masks and an exactly zero latent difference.
- In-mask fraction of the latent grid: 0.10%.
- Energy per latent voxel (sum of squares over 3 channels), mean over subjects: inside 0.681, outside 0.0043. Ratio of means 158x, median per-subject ratio 175x, RMS ratio 12.6x.
- Energy outside the mask is the bias leaking into neighbouring latent cells (receptive field); the disease effect is shared between the paired images and cancels.

## 3. Reconstruction check on 12 Nov: not achieved
A full-volume encode and decode did not fit the CPU memory limit. A crop around the two regions was tried on one volume, did not reproduce the full-volume latents (correlation 0.73) and was discarded: its numbers describe the crop as much as the VAE, and no pass or fail was claimed from it. The full-volume check was run later (`kaggle/gate1b_recon_kernel.py`); the VAE keeps about two thirds of the bias amplitude and this criterion fails (see `docs/DEVIATIONS.md`, D6).

## 4. Disease mask from atlas label 102
- Atlas `sri24_spgr_lpba40_labels_RAI_ROI.nii.gz`, 173x211x155, same grid as the volumes. Label 102: 9,930 voxels, centroid (53.1, 87.4, 71.8).
- Check: class-1 minus class-0 mean image over 738 no_bias train volumes (308 and 430), smoothed with sigma 2. Mean absolute difference 28.3 inside label 102 against 1.4 outside (20x); 1.16 inside the contralateral label 101, so the effect is one-sided.
- The peak absolute difference (130.1) lies 3.7 voxels outside the mask edge and 15 voxels from its centroid; only 7.9% of the top 1% of voxels lie inside the mask (45x enrichment). The mask is a core-region proxy: the effect extends into the surrounding margin, so sensitivity analyses should dilate it by about 4 voxels.

## Verdicts on 12 Nov
- Criterion 1 (the signal survives the VAE): pass on the latent evidence (probe accuracy 1.0 for the bias, in-mask energy 158x, disease AUROC 0.95). The pixel-space check was still open; it later failed (section 3).
- Criterion 3 (encoding under 0.4 GPU h per cell): fails as stated. A cell is 2002 volumes at about 1 volume per second per GPU, about 0.56 GPU h.
