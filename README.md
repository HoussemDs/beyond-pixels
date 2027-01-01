# Shortcut Twins

**Does a brain MRI classifier use the shortcut, and does its explanation map show it?**
Twin-based evidence on synthetic 3D brain MRI.

A shortcut is a feature that goes with the label in the training data but does not cause it. This project asks whether a latent diffusion classifier leans on such a shortcut less than a 3D CNN, and whether explanation maps can tell when a model does.

Short answer: under a strong shortcut it leans on it much less, but not in general. And a map that finds the shortcut region is weak evidence on its own that the model uses it.

![The same synthetic brain with and without the shortcut, their difference, and the accuracy gap of both model families](docs/paper_fig/png/h1_hero.png)

*(a) One synthetic subject with the bias, the same subject without it, and the exact difference. (b) Accuracy gap between test subjects whose bias agrees with the class and those where it disagrees, at the strongest training bias: CNN +89.2 points, latent diffusion classifier +24.8. Grey: models trained without the bias.*

## The idea: every test brain has a twin

The [SimBA](https://doi.org/10.5683/SP3/0A1IA0) benchmark generates synthetic T1-weighted brain MRI with a disease effect and an added bias, a small local deformation. Every test subject exists **with and without** the bias. So for each subject we can measure how much a model's decision moves when only the bias is removed (the **twin shift**), and compare it with models that never saw the bias.

![Study design: each image and its bias-free twin are scored by the same classifier](docs/paper_fig/png/f1_design.png)

The bias sits either next to the disease region (near) or elsewhere in the brain (far):

<p align="center"><img src="docs/paper_fig/png/x0_bias_locations.png" alt="The near and far bias locations on the same subject" width="70%"></p>

## Paper A: how much do the two families rely on the shortcut?

[**A Latent Diffusion Classifier Relies Less on a Strong Shortcut than a CNN, but Not in General**](papers/PAPER_A_reliance.pdf) (PDF)

Accuracy gap in points (bias-aligned minus bias-conflicting test subjects). φ is the training correlation between bias and class. Intervals are 95% two-level bootstrap over subjects, training subsets and seeds.

| Training bias | CNN | Latent diffusion | CNN minus diffusion |
|---|---|---|---|
| near, φ = 0.43 | +12.1 | +7.6 | +4.5 [−2.3, +11.3], undecided |
| near, φ = 0.80 | +52.6 | +19.9 | +32.7 [+24.5, +41.2] |
| near, φ = 0.95 | +89.2 | +24.8 | +64.4 [+53.9, +74.4] |
| far, φ = 0.43 | +15.6 | +24.1 | −8.4 [−15.4, −1.1], suggestive only |
| no bias (control) | −1.3 | −2.4 | |

![Gap and twin shift against training bias strength, and at the two bias locations](docs/paper_fig/png/f2_dose_twin.png)

**The VAE weakens the shortcut, but does not remove it.** In a reconstruction check the diffusion classifier's VAE keeps only about two thirds of the bias amplitude (0.66, 95% interval 0.65 to 0.76). A CNN trained on the same compressed latents still relies on the bias about as much as the CNN on full scans (+83.8 against +89.1 points at φ = 0.95), while diffusion on that input stays far lower (+25.6). Whether the weakening lowers the diffusion classifier's own reliance is untested.

What limits the headline, reported with the same weight:

- The diffusion classifier is **not shortcut-free**: +24.8 points at φ = 0.95.
- At φ = 0.43, close to the strength of the original study, the verdict depends on how the CNN checkpoint is chosen. It is undecided under the rule declared in advance, and the CNN relies more under two other rules (+10.1 and +12.4).
- At the far location the CNN relies **less** than diffusion.
- Post hoc, with bias-group labels given to both families: refitting the readouts on equal numbers of features nearly removes both gaps. Group-balanced training at φ = 0.95 leaves +1.5 for diffusion and +55.1 for the CNN (+14.0 at the CNN's best validation-loss epoch).
- Only 3 of 12 CNN runs that combine augmentation with other regularisers escape the shortcut and still learn the task. A 15-nearest-neighbour rule on the same latents relies on the bias less than diffusion does (near location, φ = 0.95).

## Paper B: do explanation maps show that a model uses the shortcut?

[**Do Explanation Maps Show Shortcut Use? An Audit against No-Bias Control Models**](papers/PAPER_B_explanation_audit.pdf) (PDF)

![A model that never saw the shortcut produces almost the same explanation map](docs/paper_fig/png/h2_audit.png)

*Latent diffusion classifier, bias next to the disease region, original strength. The map of a model trained without the shortcut looks like the map of a model that uses it. Localisation and association with reliance do not separate the two groups; the twin shift does, by a small margin.*

- The diffusion maps localise the bias far better than model-free baselines (AUROC 0.95 to 0.98 against 0.50 to 0.69). But another subject's map does almost as well (0.90 to 0.96), and at the near location models that never saw the bias localise it about as well as biased ones.
- The association between attribution and per-subject reliance also appears without the bias (0.62 in the no-bias models, 0.53 in the biased ones; near location, original strength, six seeds each).
- At the strongest bias and at the far location some map metrics do separate the two. An association seen with two seeds did not survive six, and is withdrawn in the paper.
- The twin shift separated biased from no-bias models in every audited cell. It needs bias-free twins, which clinical data do not have, so the practical advice is to **validate an explanation method on twin data before trusting its maps**.

These explanation results are descriptive: the metrics were chosen after a first look at two seeds.

## Quick start

```bash
git clone https://github.com/HoussemDs/shortcut-twins && cd shortcut-twins
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas scikit-learn matplotlib torch nibabel monai==1.6.1
for t in tests/test_*.py; do python "$t" || break; done    # known-answer tests, CPU
```

## Check the numbers without a GPU

```bash
python scripts/verify_results.py
```

It recomputes the accuracy gap of every usable run from the saved per-subject test predictions and compares it with `outputs/manifest.csv`, the table of training and evaluation runs: 197 runs, no mismatch, in seconds.

## Reproducing the study

1. Download SimBA from [Borealis](https://doi.org/10.5683/SP3/0A1IA0) and the [MONAI brain VAE](https://huggingface.co/MONAI/brain_image_synthesis_latent_diffusion_model).
2. Encode the volumes, then train and score on two T4 GPUs (Kaggle kernels in `kaggle/`).
3. Rebuild the run table and run the analyses.

The full record, with kernels, seeds, data hashes and library versions, is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). The analysis rules and their dated amendments are in [`docs/analysis-plan.md`](docs/analysis-plan.md), and the departures from the plan in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md). The runs used Python 3.13.16, PyTorch 2.11.0 and MONAI 1.6.1 (`requirements-kaggle.txt`); `requirements.txt` is the older set planned at the start. Runs are not bit-reproducible.

The per-subject predictions are in the repository. Checkpoints, latents and saved attribution maps are too large for git; they are available on request, and the explanation analyses need the maps.

## Layout

| Path | Content |
|---|---|
| `papers/` | The two manuscripts |
| `src/` | Data loading, models, training, scoring, explanations (`src/xai/`), metrics, statistics |
| `kaggle/` | The kernels that ran the training, scoring and audits |
| `scripts/` | Analyses and figure scripts |
| `tests/` | Known-answer tests of the metrics and analyses |
| `outputs/` | Run table and result tables |
| `docs/` | Reproduction record, analysis plan, paper sources and figures |

## Limitations

- Synthetic data only, with one-dimensional anatomy. No patients and no clinical claim.
- One type of bias, a local deformation, at two locations.
- Few seeds, with uneven counts between cells.
- Several analyses were added after earlier results had been seen. Each is labelled post hoc in the papers.
- The VAE keeps about two thirds of the bias amplitude, so the comparison with the raw-volume CNN is not on equal input, and latent-space statements describe the latent pipeline.
- Models and data split differ from the original SimBA diffusion study, so this is not a replication.

Both papers are manuscripts and have not been peer reviewed.

## Acknowledgements

This work builds on the SimBA benchmark and on the study of shortcut learning in a diffusion classifier by Emma Stanley, Matthias Wilms and Nils Forkert:

- Stanley et al. *Towards objective and systematic evaluation of bias in artificial intelligence for medical imaging.* JAMIA, 2024. [doi:10.1093/jamia/ocae165](https://doi.org/10.1093/jamia/ocae165)
- Stanley, Forkert and Wilms. *Does a diffusion-based generative classifier avoid shortcut learning in medical image analysis?* SPIE Medical Imaging, 2025. [doi:10.1117/12.3046811](https://doi.org/10.1117/12.3046811)

## Licence and citation

Code is under the [MIT licence](LICENSE). The SimBA split tables and the brain images derived from SimBA are CC BY-NC 4.0, and the manuscripts are not covered by the code licence; see [NOTICE.md](NOTICE.md). To cite this work, see [CITATION.cff](CITATION.cff).
