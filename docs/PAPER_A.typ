#set page(paper: "a4", margin: (x: 2.2cm, y: 2.2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt)
#set par(justify: true, leading: 0.62em, first-line-indent: 0pt, spacing: 0.9em)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.3em, below: 0.7em, text(weight: "bold", size: if it.level == 1 { 13pt } else { 11pt }, it))
#show figure.caption: set text(size: 9pt)
#show figure: set block(breakable: false, above: 1.1em, below: 1.1em)
#set figure(placement: auto)
#set table(stroke: (x, y) => (top: if y == 0 { 0.8pt } else if y == 1 { 0.5pt } else { 0pt }), inset: (x: 4pt, y: 3pt))
#show table: set text(size: 8.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#align(center)[
  #text(size: 17pt, weight: "bold")[A Latent Diffusion Classifier Relies Less on a Strong Shortcut than a CNN, but Not in General: Twin-Based Evidence on Synthetic Brain MRI]
  #v(8pt)
  #text(size: 12pt)[Houssem Eddine]
  #v(8pt)
]
#v(6pt)

#block(inset: (x: 1.2cm))[
  #set text(size: 9.5pt)
  *Abstract.* *Background.* A shortcut is a feature that goes with the label in the training data but does not cause it. Generative classifiers are said to rely on shortcuts less than discriminative ones, and a single-run study on SimBA, a synthetic 3D brain MRI benchmark, reported this for a diffusion classifier against a convolutional network (CNN). *Methods.* We compare a latent diffusion classifier with a 3D ResNet-18 at three bias strengths and two bias locations, with matched no-bias controls and repeated runs (two to eight per cell). Besides the accuracy gap between bias-aligned and bias-conflicting test subjects, we measure per subject how much the decision moves when only the bias is removed (twin shift). *Results.* Under a strong shortcut next to the disease region, the diffusion classifier relies far less on the bias than the CNN (gap +24.8 against +89.2 points), and CNN regularisers did not reliably remove the gap. Near the original study's bias strength the answer depends on how the CNN checkpoint is chosen: under our pre-declared rule the difference is undecided (CNN minus diffusion +4.5 points, 95% interval [−2.3, +11.3]), while under two other rules the CNN relies more (+10.1 and +12.4, both intervals above zero). At a second bias location the CNN's gap is lower than diffusion's, a suggestive result only. Post hoc, with the same bias-group labels for both families, refitting the readout nearly removes both gaps, and group-balanced training at the strongest bias leaves a much larger gap in the CNN than in diffusion, of a size that depends on the checkpoint rule. The latent compression weakens the bias: in a reconstruction check only about two thirds of its amplitude is kept. It still stays fully decodable in the latent space, so compression does not prevent learning the shortcut. *Conclusion.* A latent diffusion classifier relies much less on a strong shortcut than a CNN, but the advantage depends on bias strength, group labels and possibly bias location. Neither family, trained on biased data without those labels, is shortcut-free.
  // src (abstract numbers): outputs/analysis/dfr/dfr_contrasts.csv; outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (final run 23 Nov); outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md
]
= Introduction

*Shortcut learning.* A classifier takes a shortcut when it uses a feature that goes with the label in its training data but does not cause it. This is a known failure of medical image classifiers, including convolutional neural networks (CNNs) @banerjee2023shortcuts @larrazabal2020gender @seyyedkalantari2021underdiagnosis, also in neuroimaging @souza2023shortcuts @souza2024secret. Generative classifiers model the whole image distribution and have been proposed as more robust @li2023diffclf @jaini2023intriguing @li2025generative. Diffusion classifiers in medical imaging also offer difference-map explanations @favero2025cond.

#figure(image("paper_fig/h1_hero.svg", width: 100%), caption: [*A shortcut that is hard to see, used to very different degrees.* (a) One synthetic test subject (coronal slice) with the near-location shape bias, the same subject without it, and their exact difference. The bottom row enlarges the boxed region; R marks the subject's right. (b) Accuracy gap between bias-aligned and bias-conflicting test subjects at the strongest training bias (φ = 0.95). Dots are runs, bars are means: CNN +89.2 points (8 runs), latent diffusion classifier +24.8 (4 runs). Grey: models trained without the bias (ten per family; −1.3 and −2.4). The size of the advantage depends on the setting: near the original study's bias strength (φ = 0.43) CNN minus diffusion is +4.5 points [−2.3, +11.3] under the pre-declared checkpoint rule (undecided) and +12.4 [+6.8, +18.0] at the CNN's last epoch.]) <fig:hero>

*The gap in the evidence.* The closest earlier study of shortcut learning in a diffusion classifier for medical images used synthetic brain MRI. It compared a full-resolution image-space diffusion classifier with a CNN and reported one value per model, with no stated repetitions or intervals: the diffusion classifier relied on the shortcut substantially less @stanley2025spie. A single value per model cannot separate reliance on the bias from run-to-run noise or from a weak classifier. Nor does it say whether the advantage survives a stronger CNN, or giving both models the same information about the bias.

*Approach.* The SimBA benchmark @stanley2024simba, on which we build, makes a per-subject measure possible. Every test subject exists with and without the bias, so the bias-free twin shows, per subject, how much the decision changes when only the bias is removed. We ask three research questions (RQ).

- *RQ1.* Does a latent diffusion classifier rely on the bias less than a CNN, and how does this change with bias strength and bias location?
- *RQ2.* At a bias strength close to the original study's (72/28 against 70/30), are the two equivalent within a margin fixed in advance?
- *RQ3.* Is the bias used because it is encoded, or does the difference lie in how the classifiers use it?

*Post hoc question.* Does the difference survive when both families get the same bias-group labels, at the readout or during training? This was added after the first results had been seen and is answered separately (Section 4.6).

*Contributions.* Compared with the original study @stanley2025spie and the closest related work (Section 2), this paper adds four things.
- *Controls and repeats.* Matched no-bias controls and a dose-response design over three bias strengths and two bias locations for both families, with seeds and subsample draws per cell and a bootstrap that includes run variance. The original reported one run per model.
- *A per-subject measure.* The twin shift, a standardised paired margin difference between each image and its bias-free twin, with its null level from no-bias models. The original measured the effect of removing the bias at group level.
- *A stronger CNN.* A test of whether the CNN's shortcut can be reduced: seven regularisation arms (per-seed gaps under three checkpoint rules) and a last-layer refit with group labels (post hoc) @kirichenko2023dfr, with a control that separates group balancing from refitting.
- *Equal information (post hoc).* A comparison in which both families receive the same bias-group labels, at the readout and during training. This tests whether the advantage of the diffusion classifier survives equal information.

*Primary and post hoc analyses.* The plain comparison of the two families by cell, the equivalence margin, the checkpoint rule and the linear probe and CNN on the latents were declared before the data. Every analysis that uses group labels, and the later regularised and rare-group runs, was added after earlier results had been seen. Each of these was declared in a dated amendment before its own runs and is labelled post hoc. @tab:design lists the status of every analysis.

*Main findings.*
- Under a strong shortcut next to the disease region, the diffusion classifier relies far less on the bias than the CNN, whose accuracy gap reaches +89.2 points.
- Standard CNN regularisers did not reliably remove the gap: some seeds with augmentation reach the diffusion level, most do not.
- The advantage was not observed in every setting: near the original bias strength the verdict depends on the CNN checkpoint rule (undecided under the pre-declared rule, the CNN higher under two others), and at a second bias location the CNN relies less, a suggestive result only.
- The latent compression weakens the shortcut: in a reconstruction check the VAE keeps only about two thirds of the bias amplitude (0.66, 95% interval [0.65, 0.76]), so the diffusion classifier may see a weaker bias than the raw-volume CNN. Enough survives for a CNN on the same latents to learn it fully, so compression does not prevent learning the shortcut. Whether it lowers the reliance of diffusion is untested.
- Post hoc, with the same bias-group labels for both families, refitting the readouts with equal feature counts nearly removes both gaps (the CNN's stays the larger one at the near location, an order that depends on the diffusion features), and group-balanced training at the strongest bias leaves a large gap only in the CNN under the primary checkpoint rule.

*Scope.* Neither family is shortcut-free without bias-group labels, and such labels are rarely available. This paper is about reliance itself and is self-contained. Terms and abbreviations are collected in Appendix A.1.

= Related work

*SimBA.* The original study @stanley2025spie tested on SimBA the claim of Li et al. @li2025generative that generative classifiers avoid shortcuts. It used the lightweight 3D conditional diffusion model of @wilms2024diffusionmlcn. SimBA (Simulated Bias in Artificial Medical Images) is synthetic brain MRI with controllable morphological bias and subject-paired counterfactuals, introduced in @stanley2023framework @stanley2024simba. It has also been used to study where a CNN encodes bias @stanley2025encoding and as ground truth for counterfactual generators @stanley2025tea; a later extension covers user-defined causal structures @libertscott2026scar.

*Diffusion and shortcuts.* Diffusion models generate counterfactuals that detect and remove shortcuts of other classifiers @weng2024fastdime @jeanneret2022dime. Shortcut use has been measured by counterfactual analysis @vigneshwaran2026shortcut, and self-explanatory diffusion classifiers exist for fundus images @ahsan2026retcond. Counterfactual invariance @veitch2021invariance is the formal counterpart of our twin shift.

*Mitigation.* Prototype ensembles address shortcuts from hidden bias in medical data @to2026shift. For discriminative classifiers, retraining only the last layer on a small group-balanced set (deep feature reweighting, DFR) recovers most of the worst-group accuracy lost to spurious correlations on natural-image and text benchmarks @kirichenko2023dfr. On realistic medical data it improves worst-group accuracy but leaves models vulnerable to spurious correlations @le2023dfr. DFR needs group labels on the held-out set. We apply it to the CNN of a benchmark with a per-subject measure of reliance, and give the diffusion classifier's readout the same labels.

*Closest work.* Favero et al. @favero2025cond study diffusion classifiers in medical imaging without matched shortcut controls, and Vigneshwaran et al. @vigneshwaran2026shortcut analyse shortcuts counterfactually without diffusion classifiers. Apart from the original study (counterfactual set used at group level only), we know of no work that compares a diffusion classifier and a CNN on per-subject twins with matched no-bias controls.

= Data, models and statistics

== Data and bias strength

*Data.* SimBA generates synthetic T1-weighted brain MRI by deforming an atlas template with subject effects, a disease effect and, optionally, a bias effect @stanley2024simba. We use the published _near_bias_ split: the disease is a morphological deformation of the left insular cortex and the bias one of the left putamen, close to it @stanley2025spie. The same subjects exist without the bias (the _no_bias_ split, which provides the twins). The release has 1005 training, 498 validation and 499 test subjects.

*Bias strength.* In training the bias label agrees with the class for 72% of subjects, a bias strength of φ = 0.43 (φ is the correlation between bias label and class). Stronger shortcuts come from subsampling the training rows to φ = 0.80 (800 subjects, 90% aligned) and φ = 0.95 (738 subjects, 97.6% aligned), each with three random subsamples (_draws_). A second bias location, the published far-bias split, uses the full training set (Section 4.2).

*Relation to the original study.* The original study used a 50/25/25 split of 4303 subjects with a 70/30 bias (φ = 0.40 with its balanced classes). Ours is 1005/498/499 of 2002 with 72/28, so "original strength" below means close to, not identical with, the original's.

*One-dimensional anatomy.* In SimBA a subject's anatomy is one scalar, and every test subject has a training subject of almost identical anatomy (median nearest-training difference 0.0012). All results therefore describe generalisation within this one-dimensional anatomy range.
// src: original study p.3 (insular cortex, putamen, 70/30, balanced classes; φ = (0.35·0.35 − 0.15·0.15)/0.25 = 0.40); outputs/analysis/latent_baselines.md (V1 section: median nearest-train |dS| 0.0012)

@fig:locations shows both bias locations on one subject.

#figure(image("paper_fig/x0_bias_locations.svg", width: 100%), caption: [*The two bias locations, on the same subject.* Coronal slices without the bias, with it, and the exact difference of the two scans, for the near location (top, next to the disease region) and the far location (bottom). The inset enlarges the boxed region; both rows use the same difference scale (−250 to 250 intensity units). R marks the subject's right.]) <fig:locations>
// src: scripts/make_brain_figures.py x0_locations (raw scans, data/simba_jamia2024 zips)


*Measures.* The _gap_ is the accuracy on aligned minus conflicting test subjects, in points. _Conflicting_ subjects pair class and bias the opposite way to the training data, the bias on a class-0 subject or no bias on a class-1 subject (136 of 499). The _oracle_, a classifier that uses only the disease effect, reaches accuracy 85.2% (binomial 95% interval [82, 88], rounded) and a gap near −2 points. _Bias subjects_ are the 248 test subjects that carry the bias (68 conflicting, 180 aligned).
// src: binomial interval 85.2 ± 1.96·sqrt(0.852·0.148/499) = [82.1, 88.3]

== Twins, twin shift and bias support

*Twin shift.* For a test subject with the bias, the paired twin is the same subject without it (@fig:design; a worked example is in Appendix A.15). Let $m$ be a classifier's decision margin, the evidence for class 1: for the CNN the logit difference, for the diffusion classifier the difference of the two class-conditional errors. The subject-level _reliance_ is $R = m("own") - m("twin")$. The _twin shift_ is the mean of $R$ over bias subjects divided by the standard deviation (SD) of the twin margins, so it is in units of each model's own twin-margin spread.

*Null level.* The twin shift of a matched control, trained without the bias and scored on the same biased images, is the null level. It differs between families (CNN 0.01 to 0.06, diffusion 0.15 to 0.21 on near-location images; @tab:summary) and comes from different subject sets, so a cross-family ratio is only a rough guide. On far-location images the six diffusion controls spread more, from −0.40 to 0.44, still below every biased far diffusion model (0.85 to 0.98).

*Bias support.* The _bias support_ $E$ is the squared difference between the own and twin latents (summed over channels); blocks above 25% of its subject-wise peak form the support mask. It marks where the latent changes. The VAE mixes neighbouring voxels, so this support matches the anatomy only approximately: across the 68 conflicting bias subjects, $E$ correlates 0.48 (near) and 0.44 (far) with the squared image-twin difference of the scans averaged over the same 8 mm blocks (post hoc). SimBA deformations do not correspond to controlled volume changes and carry no explicit causal model @libertscott2026scar, which is why we define the support per subject from the exact image-twin difference, on the latent grid.

#figure(image("paper_fig/f1_design.svg", width: 100%), caption: [*Study design.* Every biased test image is scored by the same trained classifier as its bias-free twin. The twin shift measures reliance on the bias, and $E$ marks where the bias changes the latent. Training strength is varied by subsampling the training rows, and conflicting test subjects reverse the training correlation.]) <fig:design>

== Models

*Latent diffusion classifier.* A pretrained brain variational autoencoder (VAE, a MONAI model) maps each volume to a 3 × 22 × 27 × 20 latent. A class-conditional 3D UNet denoiser @ho2020ddpm is trained on these latents with a v-prediction loss for 20,000 steps. A test image is classified zero-shot @li2023diffclf: at 64 noise levels, with the same noise for both classes (and for an image and its twin), the class with the lower mean squared error wins. One fixed recipe, set before any sweep, is used for every cell, with the final EMA (exponential moving average of weights) step and no selection or tuning. Appendix A.2 gives every setting.

*What the VAE loses.* In a reconstruction check the VAE keeps only about two thirds of the bias amplitude (Appendix A.11), so the diffusion classifier may see a weaker bias than the raw-volume CNN. The bias stays perfectly decodable from the latents, and a CNN trained on the same latents relies on it as much as the raw-volume CNN (Section 4.5). This shows that the bias is available in the latents. It does not show that the diffusion score weights the bias as strongly as it would an unattenuated one: a denoising error can weight a weaker signal less than in proportion to its amplitude. We therefore claim only that compression does not prevent learning the shortcut, not that it plays no part in the lower reliance of diffusion. The loss also limits every latent-space statement (bias support, erasure, latent classifiers) to the latent pipeline.
// src: outputs/kaggle/account-b/gate1b-recon/outputs/gate1b_recon_summary_corrected.json

*CNN.* A 3D ResNet-18. Protocol v1 is the CNN recipe released with the benchmark, used for our first runs. Protocol v2, the primary one here, uses z-scored volumes, AdamW, a cosine schedule, at most 12 epochs and early stopping on a _matched_ validation set. This set holds the validation subjects subsampled to the bias-label agreement of the training cell, so that checkpoint selection carries no anti-shortcut information. Every run also stores the last epoch and the best natural-validation-loss epoch as sensitivities (Appendix A.5). Appendix A.2 gives every setting.

*Regularisation arms.* Seven raw-volume variants of this CNN were run at φ = 0.95 (first draw): augmentation, dropout, and EMA with label smoothing (_stab_); the pairs dropout plus stab (_dropstab_), augmentation plus stab (_augstab_) and augmentation plus dropout (_augdrop_); and all three together. Nothing is tuned on conflicting or counterfactual test subjects.

*Superseded and failed runs.* All reported EMA-arm runs use recomputed BatchNorm statistics; early runs with an incorrect update are listed as superseded and never mixed in (Appendix A.3). A run with test accuracy under 60% did not learn the task. It stays in every mean and is also reported separately, because a chance-level gap is not reduced reliance.

*Last-layer refit of the CNN (DFR).* To ask whether the CNN's shortcut sits in its last layer, we apply deep feature reweighting @kirichenko2023dfr. The network is frozen and only a new last layer is fitted on its 512 penultimate features, using a group-balanced subset of the natural validation split (groups: class by bias agreement). The penalty strength C is chosen by worst-group accuracy, the lowest accuracy over the four groups. A control refit on randomly drawn validation subjects of the same size (the _unbalanced refit_) separates balancing from refitting. The protocol and grid were fixed before the first run, the test subjects score each head once, and no conflicting or counterfactual test subject is used. Appendix A.8 gives the protocol and the checkpoints refitted.

*Caveat.* DFR uses bias-group labels on validation twice (balancing and choosing C), which neither plain classifier sees. The refitted CNN is therefore compared with a diffusion classifier refitted with the same labels.
// src: kaggle/dfr_kernel.py and outputs/kaggle/

*The same labels for the diffusion classifier (post hoc).* So that the refit is not a help given to one family only, we refit the readout of the diffusion classifier with the same protocol, validation subjects, penalty grid and unbalanced control. This was added after the CNN refit and the noise-level analysis had been seen. The plain diffusion decision is the sign of the mean, over the 64 noise levels, of the error under class 0 minus the error under class 1. The 64-feature refit replaces this equal weighting by weights fitted on the group-balanced validation subjects. How noise levels are sampled and weighted in diffusion classifiers has been studied before @clark2023zeroshot, and the weighting has been learned for accuracy @jeong2025compositionality. To match the CNN's 512 features, a second refit pools the squared error onto a 4 × 4 × 4 spatial grid and averages it in 8 equal-count noise-level bins. The denoiser itself is frozen in both.

*Group-balanced training (post hoc).* The labels can also be given during training. Every training row is drawn with replacement with probability proportional to one over the size of its class-by-bias group, with the same number of draws and otherwise the same recipe, for both families. At φ = 0.95 the two smallest groups hold 9 of 738 training subjects each, so each is repeated about twenty times as often as in plain sampling. These runs have matched no-bias runs with the same sampler.
// src: docs/analysis-plan.md amendment 3 Dec 2026; scripts/diff_refit.py; kaggle/diff_spatial_refit_kernel.py; src/training/balance.py

*Latent CNN.* A narrow 3D ResNet (MONAI, widths 16, 32, 64, 128) is trained on the frozen VAE latents of the same subjects with the same matched validation rule. It is a descriptive control for the effect of the latent compression (Section 4.5). It has its own optimiser, so it is not an ablation of the diffusion model.

*Effort asymmetry.* The CNN received seven regularisation arms; the diffusion classifier one fixed recipe with no hyperparameter search. A single diffusion run with light latent augmentation is exploratory and not pooled (Appendix A.16). In tuning effort the comparison thus favours the CNN. Training budgets also differ (at most 12 CNN epochs against 20,000 diffusion steps), so we compare two training recipes, not two architectures in isolation.

*Checkpoint choice and training length.* Diffusion trains for about 318 (full split) to 434 (φ = 0.95) epochs and uses its final step. The CNN trains for at most 12 epochs, and its primary checkpoint is chosen on a validation set as biased as its training set, a rule that could favour shortcut checkpoints. Under the last-epoch rule, which uses no validation data, the CNN gap at φ = 0.95 is +82.1 (Appendix A.5), so the contrast does not depend on this choice.
// src: epochs = 20,000 steps × global batch 16 / 1005 or 738 training subjects (Appendix A.2); last-epoch gap: outputs/analysis/appendix/cnn_base_three_rules_cells.csv

*Diffusion scoring convention.* Unless stated otherwise, every diffusion gap is the final EMA step scored at noise seed 0, the seed of the random noise added at test time. Averaging three noise seeds changes a final-step run by at most 0.9 points (Appendix A.16).
// src: outputs/analysis/diff_seeds/{pooled,per_run,agreement_near,agreement_far,diffusion_extras}.csv

== Runs per cell and status of each analysis

*Seeds and draws.* A _seed_ changes the training randomness on the same subsample; a _draw_ is a different random subsample of the training rows. @tab:runs counts the trained runs behind every cell. Matched no-bias controls are trained without the bias on the same rows and give the null level. The difference in differences subtracts, from each biased run, the gap of the full-split no-bias run of the same family and seed index on the same test subjects; a size-matched version with the 738-subject controls is in Appendix A.4.

*Why the counts differ.* The run counts are uneven because the GPU budget was fixed: the planned seed counts were cut on 17 Nov to what the quota allowed, and later amendments added runs in stages (Appendix A.18). Fewer runs widen an interval; they do not by themselves move the estimate. The uneven counts limit three things. The six full-split diffusion seeds share one draw (they agree on 95.2 to 99.6% of test predictions at the near location and 97.8 to 99.8% at the far location), so draw-level variance is not estimated there. Diffusion at φ = 0.80 has only one or two seeds per draw. Arms with two seeds cannot support a null. The uneven counts do not limit the strong-shortcut conclusions, which hold with the fewest runs; the far-location contrast is near the limit and the full-split contrast is limited by it (Appendix A.17).
// src: outputs/analysis/diff_seeds/agreement_near.csv, agreement_far.csv; docs/analysis-plan.md amendment 17 Nov seed counts

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, left),
  table.header[Training][Cell][CNN runs (draws)][Diffusion runs (draws)][No-bias controls (CNN / diffusion)],
  [*Plain*], [Near, full (φ 0.43)], [6 (1)], [6 (1)], [6 / 6],
  [], [Near, φ 0.80], [8 (3)], [4 (3)], [none / 1],
  [], [Near, φ 0.95], [8 (3)], [6 (3)#super[a]], [4 / 3],
  [], [Far, full], [6 (1)], [6 (1)], [6 / 6#super[b]],
  [*Balanced*], [Near, full], [4 (1)], [2 (1)], [2 / 2],
  [], [Near, φ 0.80], [8 (3)], [6 (3)], [4 / 4#super[c]],
  [], [Near, φ 0.95], [8 (3)], [8 (3)], [4 / 4],
  [], [Far, full], [4 (1)], [2 (1)], [2 / 2#super[b]],
  [*Arms*], [Near, φ 0.95, draw 0], [2 or 4 per arm], [–], [none], table.hline(stroke: 0.8pt)),
  caption: [*Runs per cell.* Number of trained runs, with the number of training draws in brackets; the controls are trained without the bias on the same rows. (a) Seeds per draw 4, 1, 1. Seeds 2 and 3 of draw 0 were added on 3 Dec as plain partners for the balanced-training contrast, after the headline tables were fixed. The headline means use the other four runs (2, 1, 1; gap +24.8); pooled over all six the gap is +24.6. (b) Shared with the near full split (same subjects). (c) Shared with φ 0.95 (738 subjects, not size-matched to 800). Appendix A.3 gives seeds per draw and the run sets behind each mean.]) <tab:runs>
// src: outputs/analysis/appendix tables (tab:runseeds below); outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md (balanced run counts; diffusion plain_all near r0.95 +24.60, n = 6) and ladder_runs.csv (plain_all r0.95: draw 0 seeds 0 to 3, draws 1 and 2 seed 0); docs/analysis-plan.md amendment 3 Dec item 4 (plain diffusion φ 0.95 draw 0 seeds 2 and 3 added for the matched comparison)

*Status of each analysis.* @tab:design separates what was declared in advance from what was added later. Post hoc analyses are kept out of the headline claims, or flagged where they enter them. We report every CNN variant, including those that close the gap.

#figure(table(columns: (auto, auto, auto), align: (left, left, left),
  table.header[Status][Analysis][Section],
  [*Declared in advance*], [Gap and worst-group accuracy of the plain models by cell; no-bias control at the full split], [4.1, 4.2],
  [], [Matched-validation checkpoint rule], [3.3],
  [], [Equivalence at the full split (margin 3.3 points)], [4.4],
  [], [Linear probe and CNN on the latents], [4.5],
  [*Exploratory*], [CNN regularisation arms], [4.3],
  [], [Matched no-bias controls of the subsampled cells (amendment 14 Nov)], [4.1, 4.2],
  [], [Difference in differences and two-level bootstrap, replacing the planned mixed model], [3.5, 4.2],
  [*Post hoc*], [Last-layer refit of the CNN], [4.6],
  [], [Readout refit and balanced training of both families], [4.6],
  [], [Regularised balanced CNN; rare-group experiment], [A.9],
  [], [Latent classifiers; noise-band reweighting], [A.12, A.14], table.hline(stroke: 0.8pt)),
  caption: [*Which analyses are primary.* Exploratory analyses were not part of the original design; they are reported in full, are descriptive and are not used to choose anything. Post hoc analyses were added after earlier results had been seen, each declared in a dated amendment before its own runs. Appendix A.18 lists every deviation from the plan.]) <tab:design>
// src: docs/analysis-plan.md (Primary outcomes; amendments 14 Nov, 17 Nov, 3 Dec, 4 Dec, 5 Dec)

== Statistics

*Intervals.* Unless stated otherwise, intervals are percentile bootstraps over the 499 test subjects (seeds and draws averaged within a subject), conditional on the trained models. For the gap, difference in differences, twin shift and CNN-minus-diffusion contrasts we also report a two-level bootstrap (5000 replicates). It resamples subjects, then draws (within the chosen draw) and seeds, with cells, controls and families resampled independently. With two to eight runs per cell it estimates run variance and is not a test (Appendix A.13).

*Equivalence margin.* The equivalence margin for the full split, 3.3 points, was fixed before any test from the spread of the no-bias controls and the first CNN seeds (Appendix A.17).

*Refit intervals.* The DFR tables resample draws, then seeds, with 5000 replicates on the saved per-subject predictions of every head, and include every checkpoint (Appendix A.8). The two-level table instead pools the CNN draws as seeds, so the CNN rows of the two differ at the interval ends (up to 4 points, at φ = 0.80, a row not shown in @tab:twolevel).
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

= Reliance on the bias

== Dose-response and no-bias controls (RQ1)

@fig:dose shows the gap and the twin shift by bias strength, and @tab:summary summarises each cell.

#figure(image("paper_fig/f2_dose_twin.svg", width: 100%), caption: [*Reliance on the bias grows with training strength in both families, far faster in the CNN.* (a, b) Gap and twin shift by bias strength φ at the near location; one dot per run, grey marks are matched no-bias models. (c, d) The same measures at the full split, near and far, and for the no-bias control; bars are means over six seeds with 95% t-intervals. Run details: Appendix A.3.]) <fig:dose>
// src: outputs/manifest.csv via scripts/make_paper_figures.py (rerun 22 Nov)

*The controls behave like the oracle.* Without the bias, both families reach accuracy 85% and a gap near −2 points (diffusion −2.4, CNN −1.3, ten controls each). Neither family is a weak classifier on this task. This does not exclude that the VAE weakens the bias that diffusion sees (Section 3.3).

*The gap grows with bias strength, much faster for the CNN.* At φ = 0.95 the diffusion gap is +24.8 and the CNN gap +89.2, each over three draws. At the full split the two are much closer (@tab:summary).

*The twin shift tells the same story.* It is higher for the CNN at all three strengths, and it separates biased models from their no-bias controls in both families. At the full split the margin over the controls is small for diffusion (0.23 to 0.26 against 0.15 to 0.21), and so is the family difference (CNN minus diffusion +0.16 SD, two-level [+0.02, +0.28]), where the gap difference is undecided under the primary checkpoint rule.

*Accuracy alone does not show use of the bias.* At φ = 0.95 the diffusion classifier is as accurate as the oracle while still using the bias; the CNN reaches 75.6%. The evidence is the gap and the twin shift.

*Bias strength and training-set size.* Stronger bias comes with a smaller training set (1005, 800 and 738 subjects). Matched controls trained on the same rows stay flat, so the smaller set alone does not produce a gap, but three points cannot separate the two factors.

*Seeds and draws.* Among CNN runs, seed spread is at least as large as draw spread. A draw effect was not detected, which three draws cannot exclude (Appendix A.4).
// src: outputs/analysis/cnn_arms/variance_decomposition_draws.csv, table_cells_base_and_controls.csv; outputs/analysis/diff_seeds/pooled.csv

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Cell][Gap, diffusion][Gap, CNN][Twin shift, diffusion][Twin shift, CNN],
  [Near, full (φ 0.43)], [+7.6], [+12.1], [0.23 to 0.26], [0.12 to 0.60],
  [Near, φ 0.80], [+19.9], [+52.6], [0.47 to 0.55], [1.3 to 2.2],
  [*Near, φ 0.95*], [*+24.8*], [*+89.2*], [*0.72 to 0.77*], [*2.2 to 3.9*],
  [Far, full], [+24.1], [+15.6], [0.85 to 0.98], [0.37 to 1.12],
  [No-bias controls], [−2.4], [−1.3], [0.15 to 0.21], [0.01 to 0.06], table.hline(stroke: 0.8pt)),
  caption: [*The CNN's gap and twin shift rise much faster with bias strength than the diffusion classifier's.* Gap: mean of the draw means, in points (aligned minus conflicting accuracy). Twin shift: range over runs, in SD. Run sets: @tab:runs and Appendix A.3.]) <tab:summary>
// src: outputs/analysis/dfr/dfr_per_checkpoint.csv (twin shift of the plain head), outputs/analysis/diff_seeds/per_run.csv, pooled.csv; CNN φ 0.80 +52.6: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (cnn near r0.80 all)

== Beyond the no-bias baseline, and a second bias location (RQ1)

@tab:did subtracts the full-split no-bias baseline from every cell. The far location is discussed below.

#figure(table(columns: (auto, auto, auto), align: (left, right, right),
  table.header[Cell][Diffusion (points)][CNN (points)],
  [Near, full (φ 0.43)], [+9.9 [6.4, 13.9]], [+13.2 [9.4, 17.4]],
  [Near, φ 0.80], [+21.8 [15.9, 28.2]], [+53.9 [46.3, 61.6]],
  [*Near, φ 0.95*], [*+26.7 [19.9, 33.7]*], [*+90.5 [83.8, 97.3]*],
  [Far, full], [+26.3 [19.9, 32.9]], [+16.7 [12.5, 21.1]], table.hline(stroke: 0.8pt)),
  caption: [*What the bias adds beyond the no-bias baseline.* Gap of the biased cell minus the gap of the full-split no-bias model of the same family and seed index, on the same test subjects (difference in differences), with 95% subject-bootstrap intervals. Pairing and two-level intervals: Appendix A.3 and A.13.]) <tab:did>
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

*Subtracting the baseline changes little.* At φ = 0.95 the bias adds +26.7 points for the diffusion classifier and +90.5 for the CNN. Size-matched controls trained on the same 738 subjects give nearly the same values (Appendix A.4).

*At a second bias location the order reverses, but only suggestively.* On the published far-bias split the shortcut is larger for diffusion than at the near location (gap +24.1 against +7.6). The CNN gap there is the lower one: CNN minus diffusion is −8.4 points with six seeds each (two-level [−15.4, −1.1]).

*Why the far result is suggestive only.* The interval only just excludes zero. A seed-level Welch test gives p = 0.051, and with four CNN and two diffusion seeds the interval included zero. It also includes zero under the last-epoch checkpoint rule (−3.5 [−8.2, +0.9], Appendix A.5). The CNN seeds also spread by 24 points. Accuracy is 85 to 88% in both families, so the bias shows only in the gap (Appendix A.4).
// src: outputs/analysis/diff_seeds/pooled.csv, per_run.csv; outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (far row); outputs/analysis/diff_seeds/cnn_minus_diffusion.csv (welch_p)

*Decisions flip far more often in the strong-shortcut CNN.* At φ = 0.95, removing the bias flips the decision for 25% of biased subjects with diffusion and for 71 to 96% with the CNN. The CNN's worst class-by-bias group falls to 0 to 19% accuracy: it fails on nearly every subject whose bias disagrees with the class (Appendix A.4).
// src (flip ranges): outputs/analysis/xai_cpu/twin/per_run.csv; outputs/analysis/dfr/dfr_per_checkpoint.csv (flip rate times 499/248); outputs/analysis/diff_seeds/per_run.csv

== Regularised CNNs (RQ1)

@fig:arms shows the arm means at φ = 0.95 next to diffusion. Every seed, test and checkpoint rule is in Appendix A.7. Arms use the checkpoint chosen on the matched validation set, the primary rule fixed before the runs.

#figure(image("paper_fig/f3_arms.svg", width: 100%), caption: [*No CNN regulariser lowers the gap reliably at φ = 0.95 (primary checkpoint rule).* Gap per raw-volume CNN arm and for diffusion; one dot per run, crosses are runs that did not learn (accuracy under 60), bars are arm means. Base CNN and diffusion pool three draws; the arms are draw 0. The diffusion row shows all six runs of the cell (mean +24.6); the headline +24.8 uses four of them (@tab:runs).])  <fig:arms>
// src: outputs/manifest.csv via scripts/make_paper_figures.py fig_arms (22 Nov); outputs/analysis/cnn_arms/cnn_arms_per_seed.csv

*Single regularisers do not lower the gap.* Under the primary checkpoint rule, dropout, stab and their pair stay at the base level, and augmentation alone is lower only in point estimate (+77.0, two seeds). None of these ten runs is a _clean escape_, a gap under 20 with accuracy at least 80. Arms with two seeds cannot support a null, and none of these arms has a matched no-bias control.

*Combinations with augmentation help in a minority of seeds.* The three combinations lower the mean gap; augmentation plus dropout reaches +25.4, near the diffusion level. But only 3 of their 12 runs are clean escapes, and 2 of the 12 did not learn. On those three seeds the CNN relies on the bias less than diffusion does (twin shift 0.15 to 0.34 SD against 0.72 to 0.77). The seeds form a broad scatter, not two clusters, and which seed escapes cannot be predicted in advance.

*No arm survives correction for multiple arms.* Against the four draw-0 base seeds, no arm stays below base after Holm correction over the seven arms. Against the pooled eight-run base only augmentation plus dropout does (Holm p = 0.014). That mean counts a seed that never learned as a low gap, so it is not evidence of reduced reliance. Seeds 2 and 3 of the pair arms were added after inspection, so all arm contrasts are descriptive.

*The checkpoint rule changes the ranking.* At the epoch of best natural-validation loss the best arms reach about +19 to +25, level with diffusion, against +80.9 for base. A natural validation set has far more conflicting subjects than the φ = 0.95 training set, which may explain this (not tested). The matched rule stays primary.

*Latent input and protocol check.* On the frozen VAE latents at φ = 0.95, none of 60 latent-CNN runs (12 variants, five seeds each) has a gap under 20, so low-gap seeds exist only on raw volumes; latent augmentation differs from image augmentation and the training recipes differ, so this is not like for like. The benchmark's own CNN recipe (v1) gives the same gap at φ = 0.95 as ours (+90.7 against +89.1).
// src: outputs/analysis/cnn_arms/cnn_arms_table.md; outputs/manifest.csv (protocol v1)

*Reading for RQ1.* The comparison with diffusion depends on how the CNN is trained and cannot be summarised by one CNN gap. Under the primary checkpoint rule, diffusion is far below the base CNN and below every single regulariser, and within the range of the best augmentation combinations. Under the natural-validation rule several arms, including augmentation alone, reach its level or go below it. The base CNN stays far above diffusion under all three checkpoint rules (run means +89.1, +73.9 and +82.1). Diffusion is above the CNN with a refitted last layer (Section 4.6, post hoc), which however uses bias-group labels.

== Full split versus the original study (RQ2)

@tab:orig compares our full-split cell with the original study, which reported the bias effect as differences in true-positive and false-positive rate. @fig:seeds shows every seed and the equivalence test.

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, right),
  table.header[Model][Bias][dTPR (points)][dFPR (points)][Accuracy (%)],
  [Original diffusion], [70/30], [5.15], [8.95], [84.4],
  [*This study, diffusion*], [*72/28*], [*7.0 (6.2 to 8.6)*], [*8.3 (5.8 to 10.4)*], [*86.1*],
  [Original CNN], [70/30], [17.6], [20.6], [86.7],
  [*This study, ResNet-18 v2*], [*72/28*], [*12.8 (0.1 to 22.4)*], [*11.5 (−0.6 to 22.9)*], [*86.0*], table.hline(stroke: 0.8pt)),
  caption: [*The bias effect in our data is close in size to the original study's.* dTPR and dFPR: change in true- and false-positive rate between test subjects with and without the bias. Ours are six-seed means (seed range in brackets); the original reports one run per model. Models differ (Appendix A.10), so this is not a replication.]) <tab:orig>
// src: scripts/spie_metrics_full.py -> outputs/analysis/diff_seeds/dtpr_dfpr_near_full.csv (per-seed dTPR/dFPR; the older two- and four-seed means are reproduced by it); accuracy: outputs/analysis/diff_seeds/pooled.csv (CNN 86.0), per_run.csv (diffusion near seeds, mean 86.1); original study p.3 (sections 2.1, 2.2) and p.4 (accuracies)

*Magnitudes are close to the original's.* Our latent diffusion classifier's bias effect is of similar size to the original image-space one, at a bias strength close to the original's. The original CNN's single values lie inside the spread of our six CNN seeds; only our seed mean is lower. Accuracies are similar in both studies. We did not run the original 5-block CNN, so architecture, protocol and data are confounded.

*The full-split verdict depends on the checkpoint rule.* Under the pre-declared primary rule CNN minus diffusion is +4.5 points with six seeds of each family, and with run variance included the interval [−2.3, +11.3] contains zero. The equivalence test at the 3.3-point margin fixed in advance does not conclude equivalence either, so the primary result is undecided, not "no difference" (Appendix A.10). The two other rules, declared as sensitivities, give a clearer picture: at the CNN's lowest natural-validation loss the difference is +10.1 [+1.6, +18.2], and at its last epoch +12.4 [+6.8, +18.0] (intervals computed post hoc, Appendix A.5). Both exclude zero. The last-epoch rule uses no validation data, as the diffusion scoring does not, so the primary result is not evidence that the two families rely equally on the bias at this strength. Under the primary rule, with a CNN seed SD of 8 points, neither a difference of 4.5 points nor equivalence within 3.3 points could have been shown with six seeds (Appendix A.17).
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (CNN gap minus diffusion gap block); outputs/analysis/diff_seeds/cnn_minus_diffusion.csv

*CNN seeds spread far more than diffusion seeds.* Across six seeds the CNN gap has SD 8.0 at the near location against 1.1 for diffusion. The six diffusion seeds are repeats on one draw (Section 3.4), so the uncertainty of the diffusion gap is dominated by the 499 test subjects.

#figure(image("paper_fig/f11_seeds_cnn_diff.svg", width: 100%), caption: [*Seed spread is far larger in the CNN than in diffusion.* (a) Gap of every seed at the full split, near and far, seed index above each dot; squares are means with 95% t-intervals over seeds. (b) CNN minus diffusion gap with two-level (filled) and subject-only (hollow) 95% intervals and the ±3.3 equivalence margin (shaded).]) <fig:seeds>
// src: outputs/analysis/diff_seeds/{pooled,per_run,agreement_near,agreement_far,cnn_minus_diffusion}.csv via scripts/make_figs_22nov.py

== Encoding versus use of the bias (RQ3)

The bias is linearly decodable from the VAE latents, and both a linear probe and a small CNN on them learn it about as strongly as the raw-volume CNN (@tab:probe, @tab:lcnn). Latent compression therefore does not prevent learning the shortcut. Whether the attenuated bias weighs less in the diffusion score is not tested (Section 3.3).

*The bias is perfectly decodable from the latents (primary).* A linear probe trained on training latents only separates images with and without the bias perfectly (AUROC 1.0, the area under the receiver operating characteristic curve). A class probe trained with the bias learns the shortcut: at φ = 0.95 its gap is +77.7, against +12.7 for a probe trained without the bias on matched rows (@tab:probe).

*Even the no-bias probe reacts to the bias.* The no-bias probe has a gap on biased test images but none on their bias-free twins, so the gap appears only when the bias is present (Appendix A.11).

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Probe trained on][Accuracy (%)][Gap (points)][Twin shift (SD)][Bias AUROC],
  [Near, full split], [87.8], [+18.6], [0.55], [1.0],
  [Near, φ 0.95], [78.6], [+77.7], [2.22], [1.0],
  [No bias, full split], [85.6], [+13.5], [0.21], [–],
  [No bias, rows matched to φ 0.95], [85.0], [+12.7], [0.21], [–], table.hline(stroke: 0.8pt)),
  caption: [*A linear probe on the VAE latents learns the shortcut when trained with the bias.* Probes are scored on the biased test images and their twins. Bias AUROC: separation of images with and without the bias along the probe's bias direction; a dash means not applicable.]) <tab:probe>

*A CNN on the latents relies on the bias as much as the raw-volume CNN (primary).* At φ = 0.95 the latent CNN's gap is +83.8, the size of the raw-volume CNN and far above the diffusion classifier on the same draw (@tab:lcnn). No regularisation arm brings it under 20. At the far location the latent CNN and diffusion are close. It is a descriptive control at one subset draw, not an exact ablation of the diffusion model.

*A simpler latent classifier can rely less than diffusion (post hoc, descriptive).* At φ = 0.95 a 15-nearest-neighbour rule on the same latents has gaps of +16.9 [+9.0, +25.1], +16.1 and +15.4 on the three draws, below the diffusion gap of +24.8 at similar accuracy (86.0 to 86.6%), while logistic and Gaussian classifiers reach +71 to +87 (Appendix A.12). The latents therefore do not force a large gap, and diffusion is not the only way to a small one. The comparison is not capacity-matched and holds at the near location only: at the far location the 15-nearest-neighbour twin shift (1.12 SD) is above diffusion's (0.85 to 0.98).

*The linear shortcut sits in very few latent directions.* Removing one latent direction, estimated from training twin differences only, lowers the probe's twin shift at φ = 0.95 from 2.2 to 0.1 SD, while a random direction changes nothing (Appendix A.11).

*Limits.* We probed only the VAE input latents, not features inside the CNN or the UNet, and architecture, objective and training length remain confounded. The classifier zoo on the latents and a group-balanced ensemble after To et al. @to2026shift are in Appendix A.12.
// src: outputs/gate1b/report.md; outputs/analysis/xai_cpu/erasure/summary.md; outputs/analysis/cnn_arms/latent_cnn_arms_table.csv; outputs/analysis/latent_baselines.md

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Cell][Latent CNN, base][Latent CNN, all three regularisers][No-bias control][Diffusion],
  [Near, full split], [+17.9 (14.4 to 19.5)], [+17.5 (15.8 to 19.2)], [−2.3], [+7.6],
  [Near, φ 0.80], [+48.2 (44.8 to 52.2)], [+49.1 (44.6 to 52.0)], [−2.2], [+21.4],
  [Near, φ 0.95], [+83.8 (79.9 to 89.7)], [+92.9 (87.5 to 96.3)], [−2.7], [+25.6],
  [Far, full split], [+16.6 (11.2 to 22.1)], [+22.9 (21.3 to 25.6)], [−2.3], [+24.1], table.hline(stroke: 0.8pt)),
  caption: [*A CNN on the VAE latents relies on the bias far more than the diffusion classifier at the near location.* Gap in points, mean over five seeds (range), matched-validation checkpoint; the no-bias control is the same CNN trained without the bias. Diffusion is draw 0 (Appendix A.3).]) <tab:lcnn>
// src: outputs/analysis/cnn_arms/latent_cnn_arms_table.csv (φ 0.95: base 79.9 to 89.7, all 87.5 to 96.3, controls); diffusion from outputs/analysis/diff_seeds/per_run.csv

== Post hoc: giving both families bias-group labels

The comparisons above use no group labels. Here we give them, first to the CNN alone through a last-layer refit, then to both families at the readout and during training. All of this is post hoc; each protocol was written down in a dated amendment before its runs. @fig:ladder shows the gaps and @tab:laddiff the family contrasts. Full numbers, the CNN-only refit figure and every checkpoint are in Appendices A.8 and A.9.

#figure(image("paper_fig/f14_ladder.svg", width: 100%), caption: [*Gap by use of bias-group labels, for both families.* Plain classifier, refit on random validation subjects, refit on group-balanced validation subjects, and group-balanced training. Points are means with two-level 95% intervals; hollow squares are the diffusion refit with 64 noise-level features.]) <fig:ladder>
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.csv via scripts/make_fig_ladder.py (figure regenerated 23 Dec from ladder_v14; the script's default path still points to the older ladder run)

*The CNN's last-layer refit removes most of its gap.* Across the three near-location cells the refit removes 91 to 94% of the CNN gap. At φ = 0.95 the gap falls from +89.2 to +7.1 on 8 checkpoints (reduction +82.0 [+70.7, +93.0]), and the twin shift falls from 3.06 to 0.03 SD, so reliance falls, not only the gap. A small residual gap remains (positive in all 8 checkpoints; its two-level interval just includes zero). Balancing does part of the work: a refit on randomly drawn validation subjects removes 53% and 68% of the gap at φ = 0.80 and 0.95 and nothing at the full split and the far location (Appendix A.8).
// src: outputs/analysis/dfr/dfr_analysis.md

*With the same labels and feature counts, both gaps nearly vanish, and the CNN's stays the larger one at the near location.* With 512 features each, the refitted diffusion gap lies between −4.5 and −2.1 points in all four cells, close to its refitted no-bias controls. CNN minus diffusion is then positive at all three near-location cells (+11.6 [+6.1, +17.5] at φ = 0.95), and the two are not separated at the far location. So the earlier impression that the refitted CNN is below diffusion reflected that only the CNN had been given labels. With only the 64 noise-level features the diffusion gap stays at +7.5 at both full-split cells, where the CNN is then the lower one, so this order depends on the diffusion features.
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md (8 Dec run; CNN refit minus diffusion refit1b near r0.95 +11.62 [+6.12, +17.51], r0.80 +9.37, full +4.07, far +0.31)

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[CNN minus diffusion][Near, φ 0.95][Near, φ 0.80][Near, full][Far, full],
  [Plain], [+64.4 [+53.9, +74.4]], [+32.7 [+24.5, +41.2]], [+4.5 [−2.3, +11.3]], [−8.4 [−15.4, −1.1]],
  [*Both refit, 512 features*], [*+11.6 [+6.1, +17.5]*], [*+9.4 [+5.1, +13.9]*], [*+4.1 [+1.0, +7.4]*], [*+0.3 [−2.5, +3.0]*],
  [Balanced training], [+53.6 [+39.8, +67.1]], [+0.6 [−4.5, +6.8]], [−3.2 [−7.6, +1.0]], [+0.5 [−3.9, +4.6]], table.hline(stroke: 0.8pt)),
  caption: [*With the same labels, which family relies less depends on the cell and on how the labels are used.* CNN gap minus diffusion gap in points, with two-level 95% intervals; positive means the CNN relies more. Post hoc except the plain row. Two further rows (CNN against the 64-feature diffusion refit, and the balanced CNN at its lowest validation loss) and the mean gaps are in Appendix A.9.]) <tab:laddiff>
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md (8 Dec run); plain row: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (CNN gap minus diffusion gap block)

*Balanced training separates the families at the strongest bias.* At φ = 0.95, group-balanced sampling leaves the diffusion classifier with almost no gap (+1.5) and the CNN with a large one under the primary checkpoint rule (+55.1; CNN minus diffusion +53.6 [+39.8, +67.1]). At its best natural-validation-loss epoch the balanced CNN gap is +14.0, still above diffusion (+12.6 [+4.6, +21.6]); the last epoch, chosen without any validation data, gives the same gap as the primary rule. At φ = 0.80 and at both full-split cells neither family keeps a gap.
// src: ladder_v14 balanced, balanced_last, balanced_valloss rows (+55.1, +55.1, +14.0); kaggle/cnn_multiseed_kernel.py matched_names

*Two follow-ups (Appendix A.9).* In a small CNN on the latents, balancing failed with 9 subjects per rare group, the count at φ = 0.95, and worked once the rare groups were larger; this is not a test of the raw-volume CNN. Adding the dropout and augmentation of the augmentation-plus-dropout arm to the balanced CNN lowered its mean gap, but the seeds differed widely and one of four ended at chance accuracy, so this is not a reliable fix.
// src: outputs/kaggle/account-b/pooled4dec/pooled (rare-group)

= Discussion

*A real advantage under a strong shortcut.* Under a strong shortcut next to the disease region, the latent diffusion classifier relies on the bias much less than a standard CNN. This holds for the gap, for the difference in differences against matched no-bias models, for the twin shift and for the share of decisions that flip. The diffusion classifier still relies on the bias, though: its gap at φ = 0.95 is far from zero.

*A stronger CNN closes the gap only sometimes.* Under the primary checkpoint rule single regularisers did not lower the CNN's gap, with too few seeds to support a null. Combinations containing augmentation reached the diffusion level in a minority of seeds, and some runs did not learn. The ranking of the arms also depends on the checkpoint rule: at the epoch of best natural-validation loss, three arms fall below the diffusion gap. We read this as a CNN whose reliance is sensitive to training details, not as a reliable fix.

*With equal labels and feature counts the difference shrinks and does not reverse at the near location (post hoc).* The CNN's last-layer refit with group labels removes most of its gap and its twin shift, so the gain is in reliance, not only in the gap. Given the same labels and the same number of features, the diffusion readout also loses its gap, and the CNN's stays the larger one at the near location; the two are not separated at the far location. With only 64 noise-level features the diffusion refit is weaker, so the ranking after labelling depends on what the readout is allowed to see. Used during training at φ = 0.95, the same labels leave almost no gap for diffusion and a large one for the CNN, though much less at the CNN's best-validation-loss epoch. One possible reading, not tested, is that both networks encode the disease separately from the bias and differ mainly in how the plain decision rule weights them. Only one balancing method and one CNN recipe are covered here.

*The advantage was not observed in every setting.* Near the original study's bias strength the primary rule leaves the two families undecided, although both sensitivity rules put the CNN higher; about 25 seeds per family would be needed to resolve the primary-rule difference (Appendix A.17). At the far location the CNN relies less than diffusion, the least settled of the main contrasts: its interval excluded zero only once seeds 4 and 5 were added. On the latent grid at φ = 0.95 no regularised CNN escapes the shortcut, while some raw-volume combinations do; this is descriptive and consistent with, not a test of, RQ3.
// src: outputs/analysis/dfr/dfr_contrasts.csv; outputs/analysis/cnn_arms/arms_three_rules.csv

*Compression does not prevent the shortcut.* The bias is strongly encoded in the VAE latents, and both a CNN and a linear learner on them learn it. Whether the attenuated bias weighs less in the diffusion score itself is not tested (Section 3.3). Group-balanced ensembles and a class-mean classifier lower the shift of linear learners, and a nearest-neighbour rule on the latents relies on the bias less than diffusion at φ = 0.95 (Appendix A.12).

*Implications.* Neither plain classifier is shortcut-free. Bias-group labels can repair both, by refitting the readout or by balanced training, and which works better depends on the family and the cell. Such labels are rarely available in clinical datasets, so shortcuts are usually looked for with explanation maps, whose trustworthiness needs its own test against ground truth. The original study's train-biased, test-unbiased scenario measures reliance at group level. The twin shift is its per-subject counterpart, and with its null level from models trained without the bias it separates models that use the bias from those that do not.
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

= Limitations

- *Scope.* One bias type at two locations on synthetic data with one-dimensional anatomy (Section 3.1), no patients and no clinical claim. Transfer to clinical data with hidden bias is untested. Models and data differ from the original study, so this is not a replication (Appendix A.10).
- *VAE.* The VAE keeps about two thirds of the bias amplitude (Appendix A.11). The bias stays decodable, but whether the diffusion score weights the attenuated bias less is untested (Section 3.3). Latent-space statements describe the latent pipeline only.
- *Run counts and power.* Counts are uneven (@tab:runs); full-split diffusion seeds share one draw, and bias strength covaries with training-set size. About 25 seeds per family would settle the full-split contrast under the primary checkpoint rule; the far-location one is suggestive only (Appendix A.17).
- *Unequal effort and budgets.* Only the CNN received regularisation arms, without matched no-bias controls; seeds 2 and 3 of the pair arms were added after inspection. Training budgets and checkpoint rules differ between the families (Section 3.3); we do not claim matched compute.
- *Same-label comparison.* It is post hoc, and the 512 readout features differ in kind between the families; the ranking changes with 64 diffusion features. The refit uses group labels twice, and many chosen penalties sit at the grid maximum (Appendix A.17).
- *Reproducibility.* Code, run table and result tables are public (Appendix A.19), but checkpoints, saved maps and most per-subject predictions are only available on request, commit hashes and Kaggle dataset versions were not recorded, and several planned analyses were changed or not run (Appendices A.18 and A.19).

= Conclusion

*RQ1.* On SimBA at the near location under a strong shortcut, a latent diffusion classifier relies on the bias much less than a standard CNN, but not zero, and standard CNN regularisers did not remove the gap reliably. At the far location the CNN gap is lower than diffusion's, which is suggestive only and indicates that the diffusion advantage is not general.

*RQ2.* At a strength close to the original study's, equivalence within the fixed margin was not shown. Under the pre-declared checkpoint rule a difference was not established either; under two other rules the CNN relies more (+10.1 and +12.4 points). The verdict at this strength therefore depends on the rule.

*RQ3.* The bias is strongly encoded in the VAE latents and a CNN on them learns it, so compression does not prevent learning the shortcut. Whether it weakens the bias in the diffusion score is untested.

*Post hoc question.* When both readouts are refitted with the same group labels and equal feature counts, both gaps nearly vanish and the CNN's stays the larger at the near location, with no separation at the far location. Used as a sampler during training at the strongest bias, the same labels leave the diffusion gap nearly zero and the CNN's large under the primary checkpoint rule, though much smaller under a best-validation-loss checkpoint.

*Outlook.* The twin shift against matched no-bias controls measures reliance per subject. Seed counts were limited, so we report estimates conditional on the trained models, and more seeds and draws for both families are needed to settle the comparison.

*Acknowledgements.* We thank Emma Stanley, Matthias Wilms and Nils Forkert for the SimBA benchmark and the study of shortcut learning in a diffusion classifier on which this work builds.

*Author contributions.* H.E. conceived and designed the study, wrote the code, ran all experiments and analyses, and wrote the manuscript.

#bibliography("refs_short.bib", style: "ieee")

#pagebreak()

= Appendix

This appendix holds every number behind the main text: terms, implementation settings, run sets and notes to the main figures and tables, the full results of each section, per-run and per-checkpoint tables, the two-level bootstrap, noise bands, a worked example of a twin, power and refit caveats, the deviations from the analysis plan, and the reproducibility assets.

== Terms and abbreviations

/ SimBA: Synthetic 3D brain MRI benchmark with controllable bias and subject-paired counterfactuals (Sections 1, 3.1).
/ CNN: Convolutional neural network, here a 3D ResNet-18 (Section 3.3).
/ SD: Standard deviation.
/ VAE: Variational autoencoder, here the pretrained MONAI brain model (Section 3.3).
/ Twin (bias-free twin): For a test subject with the bias, the same subject without it (Section 3.2).
/ Reliance $R$: Own margin minus twin margin, $R = m("own") - m("twin")$, per bias subject (Section 3.2).
/ Decision margin $m$: Evidence for class 1: logit difference for the CNN, difference of the two class-conditional errors for diffusion (Section 3.2).
/ Twin shift: Mean of $R$ over bias subjects divided by the SD of the twin margins, in SD units; cross-family ratios are a rough guide only (Section 3.2).
/ Null level: Twin shift of a matched no-bias model on the same biased images (CNN 0.01 to 0.06, diffusion 0.15 to 0.21) (Sections 3.2, 4.1).
/ Bias support $E$: Squared difference of own and twin latents summed over channels; blocks above 25% of the subject-wise peak form the mask; it matches the anatomy only approximately (Section 3.2).
/ φ (bias strength): Training correlation between bias label and class: 0.43 (full split, 72% aligned), 0.80 (90%), 0.95 (97.6%) (Section 3.1).
/ Near / far location: Near: deformation of the left putamen, close to the disease region. Far: the published far-bias split, a different brain location (Sections 3.1, 4.2).
/ Aligned / conflicting: Test subjects whose bias agrees with / is reversed relative to the class; 136 of 499 are conflicting (Section 3.1).
/ Gap: Accuracy on aligned minus conflicting test subjects, in points (Section 3.1).
/ Oracle: A classifier using only the disease effect: accuracy 85.2, gap near −2 (Section 3.1).
/ Matched no-bias control: Model of the same family trained on the same rows without the bias; gives the null level (Sections 3.4, 4.1).
/ Difference in differences: Biased-cell gap minus the gap of the full-split no-bias model of the same family and seed index, on the same test subjects; a size-matched version with the 738-subject controls is in Appendix A.4 (Sections 3.4, 4.2).
/ Draw / seed / run: Draw: a different random subsample of the training rows. Seed: different training randomness on the same subsample. Run: one training; counts are of trainings, not evaluation rows (Sections 3.4, A.3).
/ Latent diffusion classifier: Class-conditional 3D UNet on VAE latents, trained with v-prediction loss, classified zero-shot by the lowest mean squared v-error over 64 noise levels (Section 3.3).
/ VAE latent grid: Pretrained MONAI brain VAE output, 3 x 22 x 27 x 20; 8 mm blocks; keeps about two thirds of the bias amplitude (Sections 3.3, 4.5, A.11).
/ EMA: Exponential moving average of weights (0.999); the final EMA step is used for every diffusion cell, no selection (Section 3.3).
/ Protocol v1 / v2: v1: CNN recipe released with the benchmark. v2 (primary): z-scored volumes, AdamW, cosine schedule, at most 12 epochs, early stopping on a matched validation set (Section 3.3).
/ Checkpoint rules: Primary: best accuracy on the matched validation set. Sensitivities: lowest natural-validation loss, last epoch (Sections 3.3, A.5).
/ Matched validation set: Validation subjects subsampled to the training cell's bias agreement (Section 3.3).
/ Regularisation arms: Raw-volume CNN variants at φ = 0.95: augmentation, dropout, stab (EMA with label smoothing) and their pairs and triple (Sections 3.3, 4.3).
/ Clean escape: Gap under 20 with accuracy at least 80; runs under 60% accuracy did not learn. Both thresholds are reading aids chosen after the runs (Section 4.3).
/ DFR / refit: Deep feature reweighting: freeze the CNN, refit only the last layer on a group-balanced validation subset (natural validation split of 498 subjects; balanced halves of about 140 subjects, five half splits, L1 logistic, C chosen by worst-group accuracy on the other half) (Sections 3.3, 4.6).
/ Unbalanced refit: Control: same refit on randomly drawn validation subjects of the same size, to separate balancing from refitting (Section 4.6).
/ Readout refit (diffusion): The same refit protocol applied to the diffusion classifier: the denoiser is frozen and only the weighting of its errors is refitted, on 64 noise-level or 512 space-by-noise features (Sections 3.3, 4.6).
/ Group-balanced training: Training rows drawn with probability inversely proportional to the size of their class-by-bias group; uses group labels during training (Sections 3.3, 4.6).
/ Two-level bootstrap: Resamples subjects, then draws and seeds (5000 replicates); estimates run variance, not a test (Section 3.5).
/ Equivalence margin: 3.3 points, fixed in advance from matched controls and CNN seed spread (Section 3.5).
/ Latent CNN: Narrow 3D ResNet on the frozen VAE latents; a descriptive control for compression (Section 4.5).
/ Noise band: One of four fixed groups of 16 of the 64 noise levels (0 = low noise) (Appendix A.14).
/ WG: Worst-group accuracy, the accuracy of the worst class-by-bias group (Sections 4.6, A.9, A.12).
/ TS: Twin shift, in tables (Appendix A.12).
/ Stab, dropstab, augstab, augdrop: Stab: EMA with label smoothing and recomputed BatchNorm statistics; dropstab: dropout plus stab; augstab: augmentation plus stab; augdrop: augmentation plus dropout (Section 3.3).
/ Holm correction: Step-down adjustment of p values for multiple comparisons, here over the seven arms compared with the base CNN (Section 4.3).
/ AUROC: Area under the receiver operating characteristic curve; here the separation of images with and without the bias along the probe's bias direction (Section 4.5).
/ dTPR / dFPR: Difference in true- / false-positive rate between test subjects with and without the bias (Section 4.4).
/ DDIM: Denoising diffusion implicit model, used to invert latents for counterfactual edits (Appendix A.14).

== Implementation details

These settings are what the reported runs used, read from the code rather than from the plan.

*Data.* Volumes are zero-padded from 173 × 211 × 155 to 176 × 216 × 160.

*Diffusion classifier.* The UNet denoiser has base width 32 and a null label. It is trained with a v-prediction loss on $x_t = cos(pi t / 2) x_0 + sin(pi t / 2) epsilon$ for 20,000 steps (AdamW, learning rate $10^(-4)$, weight decay $10^(-2)$, EMA 0.999, global batch 16, 200 warm-up steps, label dropout 0.1). A test image is scored at 64 stratified noise levels in $[0.02, 0.98]$ with noise shared across classes (and between an image and its twin). The class score is the mean squared v-error and the prediction the lowest error, computed in half precision (fp16 autocast). The final EMA step is used for every cell, with no selection.

*Diffusion training, from the code.* Learning rate warmed up linearly over 200 steps, then a cosine decay to 0 at step 20,000; gradient-norm clipping at 1.0; the EMA decay is $min(0.999, (1 + s) / (10 + s))$ at step $s$; training noise levels $t$ are drawn uniformly and clamped to [0.001, 0.999]. The UNet has widths 32, 64 and 128 with two stride-2 downsamplings, GroupNorm with 8 groups, a sinusoidal time embedding and a learned class embedding with a null entry, added to the time embedding.

*Latents.* VAE posterior mean of the volume divided by 1000 and zero-padded to 176 × 216 × 160, encoded under fp16 autocast and stored in float16.

*CNN, protocol v2.* Batch 8 (4 accumulated micro-batches of 2, so BatchNorm statistics come from 2 volumes per step; batch 4 and 8 did not fit a T4 in a probe run), AdamW (learning rate $10^(-4)$, weight decay $10^(-4)$), one warm-up epoch, a cosine schedule, at most 12 epochs, and early stopping with patience 4 and at least 6 epochs on the matched validation set. The three checkpoint rules are compared in Appendix A.5.
// src: docs/analysis-plan.md amendment 14 Nov item 1

*CNN arms.* Dropout 0.3 before the classifier. Augmentation: an integer shift of up to 3 voxels per axis, a global intensity scale with SD 0.05 and Gaussian noise with SD 0.02 on non-background voxels, with no flips (a flip would move the bias to the other hemisphere). Stab: EMA of the weights with decay 0.98 per step and label smoothing 0.1; with the BatchNorm fix the statistics are re-estimated on 256 fixed clean training volumes before every evaluation.

*Latent CNN.* AdamW with learning rate $10^(-3)$, weight decay $10^(-4)$, batch 16, 25 epochs and a cosine schedule; the batch-size arms use 4 and 64.

*Refit.* Features standardised on the natural validation split; L1 logistic regression (liblinear, at most 200 iterations). The rare-group logistic probe uses 20 subject draws (the latent CNN of that experiment uses three).
// src: src/training/train_diffusion.py (_lr_factor, warmup = min(200, steps // 10), clip_grad_norm_ 1.0, EMA min(ema_decay, (1+step)/(10+step)), t clamp 1e-3); src/models/latent_unet.py (base 32, down1, down2, GroupNorm(8), class_emb num_classes + 1); src/data/vae_encode.py (INTENSITY_SCALE 1000, pad_volume, z_mu float16); src/training/train_cnn.py (_augment shift 3, scale_sd 0.05, noise_sd 0.02); kaggle/cnn_multiseed_kernel.py (DROPOUT, EMA, LABEL_SMOOTH, BN_RECOMPUTE); kaggle/latent_cnn_arms_kernel.py (LR, WD, BATCH, EPOCHS, base_b4, base_b64); kaggle/dfr_kernel.py (liblinear, max_iter 200); docs/analysis-plan.md amendments 14 Nov, 3 Dec item 1, 4 Dec 14:10

== Runs, run sets and notes to the main figures and tables

*Accounting.* Every trained model is accounted for; @tab:runseeds counts trained runs of the plain cells (not evaluation rows) with seeds per draw, and @tab:pools gives the CNN run sets behind the φ = 0.80 and 0.95 means. CNN seed pairs were trained together, so seed index is confounded with training batch. Four early all-three runs and two early stab runs at φ = 0.95, and two early all-three no-bias runs, had an incorrect BatchNorm update and are excluded as superseded. One further diffusion φ = 0.80 model was trained on the draw-1 training subset but first labelled as draw 0 (a replicate of draw 1, seed 1); it is not counted as a separate run. Plain diffusion seeds 2 and 3 of draw 0 at φ = 0.95 were added on 3 Dec as plain partners for the balanced-training contrast, after the headline tables were fixed, and enter only that contrast; pooled over all six runs the plain gap is +24.6 against +24.8 for the four headline runs.

*Run sets behind each mean.* Every mean in the text names its run set. For diffusion the matched-validation selection is a two-way choice (final or one intermediate step), so the two nearly coincide; the reliance tables use the final step. Matched no-bias controls on the same rows exist for every diffusion cell and for the CNN at φ = 0.43 and 0.95; the CNN at φ = 0.80 and the CNN regularisation arms have none. The difference in differences uses the full-split control in every cell, which is not size-matched to the φ = 0.80 and 0.95 cells (size-matched version at φ = 0.95: Appendix A.4). In total there are 10 diffusion and 10 usable CNN controls of protocol v2 (two further CNN controls are superseded), plus one CNN of protocol v1; 7 diffusion controls existed when the equivalence margin was fixed.

#figure(table(columns: 6, align: (left, left, left, right, right, right),
  table.header[Cell][Family][Seeds per draw][Draws (n)][Biased runs][Matched controls],
  [Near, full split (φ = 0.43)], [CNN, diffusion], [0 to 5], [1], [6 each], [6 each],
  [Near, φ = 0.80], [CNN], [4, 2, 2], [3], [8], [none],
  [], [Diffusion], [1, 2, 1], [3], [4], [1 (800 subjects)],
  [Near, φ = 0.95], [CNN], [4, 2, 2], [3], [8], [4 (738 subjects)],
  [], [Diffusion], [4, 1, 1#super[a]], [3], [6#super[a]], [3 (738 subjects)],
  [Far, full split], [CNN, diffusion], [0 to 5], [1], [6 each], [6], table.hline(stroke: 0.8pt)),
  caption: [*Seeds per draw in the plain cells.* CNN protocol v2, plain diffusion (final EMA step). A full-split cell has one draw, so seeds are repeats; the far controls are the full-split controls. (a) The headline means use four runs (2, 1, 1); seeds 2 and 3 of draw 0 enter only the balanced-training contrast.]) <tab:runseeds>
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_runs.csv (plain and plain_all rows); docs/analysis-plan.md amendment 3 Dec item 4

#figure(table(columns: 4, align: (left, left, right, right),
  table.header[Cell][Run set][Runs][Mean gap (points)],
  [φ = 0.80], [Draw-0 seeds], [4], [+49.4],
  [], [Refit checkpoints, draws 0 and 1 (mean of 2 draw means)], [6], [+52.1],
  [], [All runs], [8], [+51.8],
  [], [Mean of draw means], [3 draws], [+52.6],
  [φ = 0.95], [Draw-0 seeds], [4], [+89.1],
  [], [All runs], [8], [+89.1],
  [], [Mean of draw means], [3 draws], [+89.2], table.hline(stroke: 0.8pt)),
  caption: [*Run sets behind the CNN means.* Protocol v2 base arm. Draw means at φ = 0.80: +49.4, +54.8, +53.7.]) <tab:pools>

*Notes to @fig:dose.* Bars are means over six seeds per family and location with 95% t-intervals; the no-bias twin shift uses near-location images. The CNN no-bias twin shift (0.01 to 0.06) is not drawn. CNN: protocol v2 base; diffusion: final EMA step, scorer noise seed 0 (the three-noise mean differs by at most 0.9 points per run). At φ = 0.80 the four diffusion dots are draws 0 and 2 with one seed each and draw 1 with two seeds; the replicate run above is not plotted.

*Notes to @tab:summary.* Runs (diffusion / CNN): φ = 0.43 and far location, one draw, 6 seeds each; φ = 0.80, 4 runs on three draws / 8 runs on three draws; φ = 0.95, three draws (2 seeds on the first) / three draws, 8 runs; controls 10 models each (CNN twin shift: 6 models). Gaps are means of the draw means (seeds averaged within a draw first). For the CNN at φ = 0.80 this is +52.6 (two-level [+43.8, +61.5]); draw 0 alone gives +49.4 and the mean over all 8 runs +51.8 (@tab:pools). At φ = 0.95 the CNN draw 0 alone is +89.1. CNN twin shifts at φ = 0.80 and 0.95 are ranges over 6 and 8 refitted checkpoints (Section 4.6, Appendix A.8). The CNN control shift comes from the six CNN control runs scored on a fixed 80-subject subset of the test set; on those 80 subjects the biased CNNs shift 0.31 to 0.34 SD (full split) and 2.8 to 3.3 SD (φ = 0.95).

*Notes to @tab:did.* Each biased run is paired with the no-bias full-split run of the same family and seed index, scored on the same test subjects; seed variance is not included. Units: 6 pairs at φ = 0.43 and the far location; 4 runs on 3 draws (diffusion) and 8 runs (CNN) at φ = 0.80 and 0.95.

*Notes to @fig:arms and @fig:dfr.* In @fig:arms bars are arm means without intervals; the per-seed view is @fig:armseeds. In @fig:dfr the 26 checkpoints are the base arm; DFR uses bias-group labels on validation twice.

*Notes to @fig:ladder, @tab:ladder and @tab:laddiff.* Cells without a balanced-training point in @fig:ladder were not trained that way. The 512-feature rows are the primary comparison (equal feature count, declared before the numbers were computed). At φ = 0.95 the 512-feature diffusion rows pool four runs, the plain and 64-feature rows three. Balanced training at φ = 0.95 pools eight runs of each family on three draws, at φ = 0.80 six diffusion runs and eight CNN runs, both on three draws, at the near full split and at the far location two diffusion runs and four CNN runs. At φ = 0.80 the CNN refit rows pool eight checkpoints on three draws, two more than Appendix A.8.

*Notes to @tab:lcnn.* Diffusion is subsample draw 0: six-seed mean at the full split and far, two seeds at φ 0.95. At φ 0.80, +21.4 is the single draw-0 run (the mean of all four runs over three draws is +19.9).
// src: outputs/analysis/dfr/dfr_per_checkpoint.csv; outputs/analysis/diff_seeds/per_run.csv, pooled.csv; outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md; outputs/analysis/cnn_arms/latent_cnn_arms_table.csv

== Dose-response, flips and the second location: full numbers

*Controls.* The ten diffusion controls have gaps of −1.5 to −3.3 (mean −2.4); the CNN has −1.3 over ten base-arm controls of protocol v2. The matched controls trained on the same rows as the subsampled cells stay flat (diffusion −1.5 to −3.3, CNN −0.5 to −2.5).

*Gap by strength, per run.* The diffusion gap is +7.6 at φ = 0.43 (six seeds, +6.2 to +9.1), +19.9 at 0.80 (four runs on three draws) and +24.8 at 0.95 (draws +25.6, +23.9, +24.8). The CNN gap is +12.1 at φ = 0.43 (six seeds, from −0.3 to +22.6), +52.6 at 0.80 (mean of three draw means; +49.4 on the first draw) and +89.2 at 0.95 (eight runs on three draws, from +75.2 to +97.8).

*Seed and draw variance.* Among CNN seeds, spread is at least as large as draw spread (within-draw SD 8.5 and 9.3): at φ = 0.80 and 0.95 the between-draw variance component is estimated as 0 (descriptive permutation check, p = 0.76 and 0.64). With three draws, a draw SD of several points cannot be excluded, and diffusion has only one or two seeds per draw at φ = 0.80; that draws do not matter is not shown, only not detected.

*Accuracy and twin shift.* At φ = 0.95 diffusion has accuracy 87.0 to 88.0% per draw, at or slightly above the roughly 85% of the oracle and of the no-bias models, and the CNN 75.6%. Against the null level of matched no-bias models (diffusion 0.15 to 0.21 SD, CNN 0.01 to 0.06 SD), the twin shift separates biased from control models in both families (per run in @tab:twinruns).
// src: outputs/analysis/cnn_arms/variance_decomposition_draws.csv, table_cells_base_and_controls.csv; outputs/analysis/diff_seeds/pooled.csv

*Difference in differences.* At the full split the bias adds +9.9 points for diffusion and +13.2 for the CNN; at φ = 0.80 it adds +21.8 and +53.9, at φ = 0.95 +26.7 and +90.5, and at the far location +26.3 and +16.7. The difference in differences at φ = 0.95 (+26.7) exceeds the gap (+24.8) because it also removes the matched model's gap of about −2 to −3 points. The control is not size-matched to the φ = 0.80 and 0.95 cells; size-matched controls trained on the same 738 subjects give +27.7 for diffusion (3 pairs) and +90.7 for the CNN (4 pairs) at φ = 0.95, close to the values in @tab:did.
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

*Second location.* On the published far-bias split (full split, 1005 training subjects, same protocols) the shortcut is present too and is larger than at the near location with the same training set. The diffusion gap is +24.1 [16.2, 32.3] (six seeds on one draw, SD 0.7) against +7.6 near (difference in differences +26.3 [19.9, 32.9], six pairs). The CNN gaps are +5.3, +29.1, +17.1, +18.5, +12.1 and +11.6 (mean +15.6 [8.7, 22.8], subject-only; two-level [+6.6, +25.2]; difference in differences +16.7 [12.5, 21.1], two-level [+9.6, +24.8]). The CNN seeds spread by 24 points (SD 8.1), so its size is not tightly pinned down. Accuracy is 85 to 88% in both families.
// src: outputs/analysis/diff_seeds/pooled.csv, per_run.csv (CNN far accuracy 85.2 to 87.0, diffusion 86.8 to 87.6; bootstrap_summary.md is not used: its diffusion rows pool plain and group-balanced runs); outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

*Far-location contrast.* CNN minus diffusion is −8.4 points with six seeds each, computed from unrounded values (subject-only interval [−12.3, −4.8]; two-level [−15.4, −1.1], which only just excludes zero; difference in differences −9.6, two-level [−17.5, −1.9]). A Welch test over the six seeds per family, which ignores subject sampling, gives [−16.9, +0.1], p = 0.051, so the sign is not secure. This is the opposite direction to the near location at strong shortcuts (@tab:twolevel). With the earlier four-seed CNN and two-seed diffusion version the interval included zero ([−15.7, +2.6]), so the sign needed the added seeds. The twin shift is 0.85 to 0.98 for diffusion (mean 0.90; mean 24.9% of biased test subjects flip when the bias is removed) and 0.37 to 1.12 for the CNN (mean 0.67; mean 15.2% flip).
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (far row: subject-only and two-level intervals, DiD); outputs/analysis/diff_seeds/cnn_minus_diffusion.csv (welch_lo, welch_hi, welch_p), per_run.csv, pooled.csv

*Decisions that flip.* The share of biased test subjects whose predicted class changes when the bias is removed is 8 to 11% for diffusion and 3 to 25% for the CNN at the full split, 16 to 20% and 42 to 63% at φ = 0.80, and 25% and 71 to 96% at φ = 0.95. The accuracy of the worst class-by-bias group falls from 78 to 79% (diffusion) and 71 to 80% (CNN) at the full split to 65 to 66% and 0 to 19% at φ = 0.95 (@fig:flips). Run counts: at the full split six seeds per family; at φ = 0.80 four diffusion runs and eight CNN runs; at φ = 0.95 three of the four diffusion runs (the fourth was scored with twin images only in separate explanation runs) and eight CNN runs.
// src (flip ranges): outputs/analysis/xai_cpu/twin/per_run.csv; outputs/analysis/dfr/dfr_per_checkpoint.csv (flip rate times 499/248); outputs/analysis/diff_seeds/per_run.csv

#figure(image("paper_fig/a4_flips.svg", width: 100%), caption: [*Decision flips and worst-group accuracy.* (a) Share of biased test subjects whose prediction changes when the bias is removed (twin), one dot per seed or draw. (b) Accuracy of the worst class-by-bias group. Diffusion: final EMA step; CNN: protocol v2 base. Runs at the full split, φ = 0.80 and 0.95: CNN 6, 8, 8; diffusion 6, 4, 3.]) <fig:flips>

== CNN checkpoint rule and seed uncertainty

The CNN reports one checkpoint per seed: the epoch with the best accuracy on the matched validation set (primary, @tab:ckpt). Lowest validation loss and last epoch are sensitivities and were not used for selection. φ values 0.43, 0.80 and 0.95 correspond to 72%, 90% and 97.6% aligned.

*Intervals narrow with seeds.* Two-level intervals at the full split go from [+0.1, +21.3] (4 seeds) to [+3.0, +21.4] (6 seeds), and at the far location from [+0.5, +35.0] (2 seeds) to [+6.6, +29.2] (4) and [+6.6, +25.2] (6), so all lower ends exclude 0.
// src: outputs/analysis/two_level/two_level_gap_twin.md

#figure([#set text(size: 8pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  table.header[Cell][Runs][Primary][Lowest val. loss][Last epoch][Two-level 95%],
  [Near, full split (φ = 0.43)], [6], [+12.1 (−0.3 to +22.6)], [+17.7 (−0.3 to +30.1)], [+20.0 (+16.6 to +22.6)], [[+3.0, +21.4]],
  [Near, φ = 0.80], [8], [+51.8 (+38.5 to +60.9)], [+41.6 (+32.1 to +58.9)], [+42.0 (+32.1 to +49.3)], [[+43.8, +61.5]],
  [Near, φ = 0.95], [8], [+89.1 (+75.2 to +97.8)], [+73.9 (+42.6 to +89.7)], [+82.1 (+76.7 to +86.5)], [[+80.7, +95.9]],
  [Far, full split], [6], [+15.6 (+5.3 to +29.1)], [+19.6 (+12.1 to +22.8)], [+20.5 (+17.9 to +22.6)], [[+6.6, +25.2]],
  [No bias, full split], [6], [−1.1 (−1.7 to −0.5)], [−1.1 (−2.2 to +0.3)], [−1.0 (−2.2 to +0.3)], [[−7.6, +5.6]], table.hline(stroke: 0.8pt))],
  caption: [*The CNN gap depends on the checkpoint rule.* Mean gap in points over runs (min to max), protocol v2 base arm; the last column is the two-level interval of the primary rule.]) <tab:ckpt>
// src: outputs/analysis/appendix/cnn_base_three_rules_cells.csv and cnn_base_three_rules.csv (scripts/appendix_tables_22nov.py, stored summary.json of every run); two-level column outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (22 Nov, 19 Nov in two_level/19nov/)

*Notes to @tab:ckpt.* 28 biased base-arm runs in total; draws are pooled as seeds; the two-level interval resamples subjects, then seeds (5000 replicates, @tab:twolevel). The no-bias two-level interval is [−7.6, +5.6] (six runs). Primary values are means of per-run gaps; at φ = 0.95 the subject-pooled mean over the same eight runs is +89.2 (@tab:pools), and at φ = 0.80 the two-level interval belongs to the draw-weighted mean +52.6 (twin shift 1.68 [1.53, 1.88]). From the same bootstrap, CNN difference in differences minus diffusion difference in differences at the full split is +3.3 [−3.3, +10.2]. Intervals not marked two-level resample test subjects only.

*Rule dependence.* The rule changes the mean gap by 8 points at the full near split, 10 at φ = 0.80 and 15 at φ = 0.95 (+73.9 to +89.1), so the size of the CNN gap depends on it at every strength. The primary rule gives the lowest gap at the full near split and the highest at φ = 0.80 and 0.95, so it is not uniformly favourable to either side. The conclusion at φ = 0.95 (CNN far above diffusion; diffusion gap +24.8) holds under all three rules: even the lowest single run (+42.6) is above the diffusion mean. The comparison at the full near split does not (next paragraph).

*CNN minus diffusion by rule.* At the full near split the diffusion gap is +7.6 (six seeds). CNN minus diffusion, with two-level 95% intervals, is +4.5 [−2.3, +11.3] under the primary rule, +10.1 [+1.6, +18.2] at the lowest validation loss and +12.4 [+6.8, +18.0] at the last epoch: the sign is stable, the verdict is not. At the far location, where the diffusion gap is +24.1 (six seeds), the three values are −8.4 [−15.4, −1.1], −4.5 [−9.2, −0.2] and −3.5 [−8.2, +0.9], so the last-epoch interval includes zero. The intervals of the two sensitivity rules were computed post hoc (scripts/rule_contrast_bootstrap.py). At φ = 0.80 and 0.95 all three rules give intervals far above zero. Diffusion has no matching rule. With four to eight runs per cell the intervals are coarse and state how little the seeds pin down; they are not a test.
// src: outputs/analysis/appendix/cnn_base_three_rules_cells.csv; outputs/analysis/diff_seeds/pooled.csv; CNN minus diffusion differences computed from those means; two-level interval from two_level_gap_twin.md

== Twin shift across runs

@tab:twinruns gives the plain-protocol twin shift (output change between an image and its bias-free twin, in output SD units) as mean over runs, range and a 95% percentile interval from resampling runs. With three to eight runs the interval is close to the range; it states how little the runs pin down and is not a test. The intervals in @fig:dose resample test subjects within a run.

#figure(table(columns: (auto, auto, auto, auto, auto, auto), align: (left, left, right, right, right, right),
  table.header[Family][Cell][Runs][Mean][Range][95% interval],
  [*CNN*], [Near, full split], [6], [0.41], [0.12 to 0.60], [[0.28, 0.53]],
  [], [Near, φ = 0.80], [8], [1.71], [1.26 to 2.22], [[1.52, 1.91]],
  [], [Near, φ = 0.95], [8], [3.03], [2.15 to 3.87], [[2.64, 3.42]],
  [], [Far, full split], [6], [0.67], [0.37 to 1.12], [[0.51, 0.87]],
  [*Diffusion*], [Near, full split], [6], [0.25], [0.23 to 0.26], [[0.24, 0.26]],
  [], [Near, φ = 0.80], [4], [0.50], [0.47 to 0.55], [[0.48, 0.54]],
  [], [Near, φ = 0.95], [3], [0.75], [0.72 to 0.77], [[0.72, 0.77]],
  [], [Far, full split], [6], [0.90], [0.85 to 0.98], [[0.87, 0.93]], table.hline(stroke: 0.8pt)),
  caption: [*CNN twin shifts vary far more between runs than diffusion's.* Mean, range and run-resampled 95% interval (SD units), CNN protocol v2 and plain diffusion.]) <tab:twinruns>
// src: outputs/analysis/xai_cpu/twin/run_bootstrap.md (scripts/twin_run_bootstrap.py on twin/per_run.csv from scripts/twin_invariance.py)

*Notes to @tab:twinruns.* CNN at φ = 0.80 and 0.95 uses draws 0 to 2 with runs weighted equally; diffusion is the mean over three noise seeds of the final EMA step. Diffusion at φ = 0.95 has three runs here (draws 0 to 2, one model each) against four in the gap tables, because the second draw-0 model (seed 1) was scored with twin images only in separate explanation runs, where its twin shift is inside the same range. @tab:twolevel weights draws equally (CNN at φ = 0.95: 3.06 against 3.03).

CNN seeds disagree more than diffusion seeds (range at the full split 0.12 to 0.60 against 0.23 to 0.26; at φ = 0.95 2.15 to 3.87 against 0.72 to 0.77). The six diffusion seeds are repeats on one draw (95.2 to 99.8% prediction agreement), so their narrow range is a floor for run variation, not for variation over training subsets.
// src: outputs/analysis/diff_seeds/agreement_near.csv, agreement_far.csv; run_bootstrap.md

== Regularisation arms: seeds, tests and latent inputs

*Single regularisers.* Dropout (+92.7, 2 seeds), EMA with label smoothing and the BatchNorm fix (stab, +89.5, 4 seeds, against +89.1 for base on the same first draw) and dropout plus stab (+91.5, 2) stay at the base level; augmentation alone is lower in point estimate (+77.0, 2 seeds, inside the base range +75.2 to +97.8). None of these 10 runs is a clean escape, as for base (0 of 8). So no single regulariser lowers the gap reliably in the seeds we ran.

*Combinations.* All three together (augmentation, dropout and stab) (+37.2), augmentation plus dropout (+25.4) and augmentation plus stab (+49.9) have seed SDs of 28.6 to 43.3 against 8.5 for base. Only 1 of 4 seeds per arm is a clean escape (3 of 12 against 0 of 8 for base; one-sided Fisher p 0.19 to 0.50), and 2 of the 12 runs did not learn (accuracy 55.1 and 50.3), which is a chance-level gap, not reduced reliance. The escape seeds reach accuracy 82 to 87, the level of the matched no-bias models (84.8). The four values of an arm form a broad scatter, not two clusters, so we do not claim a two-mode effect. We claim only that the spread between seeds is far larger than for base and that the lowest-gap seeds are a minority.

*Tests in brief.* One-sided exact permutation tests (seeds as units, arm lower than base) give raw p = 0.043 (all three), 0.014 (augmentation plus dropout) and 0.043 (augmentation plus stab) against the four draw-0 base seeds; after Holm correction over the seven arms none stays under 0.05 (0.26, 0.10, 0.26). Against the eight-run base all three combinations have raw p below 0.05, and only augmentation plus dropout stays there after Holm (raw 0.002, Holm 0.014). Seeds 2 and 3 of these arms and the collapse criterion (accuracy under 60) were fixed after the runs (@tab:armtests).

*Checkpoint rule.* At the epoch of best natural-validation loss the best arms reach about +19 to +25 (augmentation +19.4, augmentation plus stab +20.8, augmentation plus dropout +23.8, all three +24.9) against +80.9 for base, level with diffusion (+24.8). Six of the seven arms give +19.4 to +41.8 under this rule, against +89.0 for dropout, and three arms are below the diffusion gap. A natural validation set has 28% conflicting subjects against 2.4% in the φ = 0.95 training set. We report the other rules as sensitivities, not as selection on test data (@tab:arms).

*Reading in numbers.* Diffusion (+24.8, three draws) is far below the base CNN (+89.1 to +89.2) and within the range of the best augmentation-containing arms (augmentation plus dropout +25.4, seeds +0.4 to +62.5). The raw-volume arms have no matched no-bias control (only base and the superseded early all-three arm have one); the latent CNN has them. Of the group-robust methods, the last-layer refit and group-balanced training were tested; others were not.
// src: outputs/analysis/cnn_arms/cnn_arms_table.md

*Protocol check.* The CNN protocol released with the benchmark (v1) and ours (v2) give the same gap at φ = 0.95 (v1: mean +90.7 over three seeds; v2: +89.1 over four seeds of the first draw, +89.2 over eight runs on three draws). At the full split the two v1 seeds were kept only under the older best-validation-loss rule (+12.4 and +3.0; the first is flagged unusable in the run table); v2 gives +17.7 under that rule and +12.1 under the primary one (six seeds, @tab:ckpt), so the full-split check is weak; two seeds cannot settle it.
// src: outputs/manifest.csv (protocol v1, CNN rows: selection 'best val loss (old rule; sensitivity only)' at the full split, matched-validation at φ = 0.95); outputs/analysis/appendix/cnn_base_three_rules_cells.csv

#figure(image("paper_fig/f10_cnn_arm_seeds.svg", width: 100%), caption: [*Gap of every CNN seed by arm.* (a) Gap at φ = 0.95, draw 0, per raw-volume arm; hollow circles are clean escapes and crosses are runs that did not learn. (b) Base CNN gap by training draw. Grey band: range of the 8 base runs; dashed: diffusion (+24.8); dotted: DFR head (+7.1); counts in parentheses are seeds.]) <fig:armseeds>
// src: scripts/make_figs_22nov.py from outputs/analysis/cnn_arms/ and outputs/analysis/dfr/

#figure(text(size: 8pt)[#table(columns: (auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  table.header[Arm][Runs][Gap, primary][Gap, natural-val][Accuracy (%)][Clean escapes],
  [*Base*], [*4*], [*+89.1*], [*+80.9*], [*75.7*], [*0 of 4*],
  [Augmentation], [2], [+77.0], [+19.4], [77.4], [0 of 2],
  [All three], [4], [+37.2], [+24.9], [74.7], [1 of 4],
  [Augmentation + dropout], [4], [+25.4], [+23.8], [74.2], [1 of 4],
  [Augmentation + stab], [4], [+49.9], [+20.8], [81.7], [1 of 4], table.hline(stroke: 0.8pt))],
  caption: [*Raw-volume CNN arms under two checkpoint rules.* Mean gap in points at φ = 0.95, draw 0. Dropout alone: +92.7 (2 seeds); stab alone: +89.5 (4); dropout plus stab: +91.5 (2); none has a clean escape. Base over all eight runs (draws 0 to 2): +89.2, 0 of 8.]) <tab:arms>
// src: outputs/analysis/cnn_arms/table_arms_r095_d0.csv (primary, escapes, accuracy); outputs/analysis/cnn_arms/arms_three_rules.csv and scripts/arm_rules_table.py

*More on the checkpoint rule.* In addition to the values in @tab:arms, the epoch of best natural-validation loss gives +34.6 for dropout plus stab and +41.8 for stab, against +80.9 for base.
// src: outputs/analysis/cnn_arms/arms_three_rules.csv

*Seeds of base and all three.* @tab:armseed gives the matched-validation gap and accuracy of the first and last seed of the base and the all-three arm. Seeds 2 and 3 of the pair arms were added after seeds 0 and 1 had looked striking, a data-dependent extension.

#figure([#set text(size: 8pt); #set par(justify: false); #table(columns: (3.2cm, 1.4cm, 2.4cm, 2.4cm), align: (left, right, right, right),
  table.header[Arm][Seed][Gap (points)][Accuracy (%)],
  [Base], [0], [+94.9], [74.1],
  [], [3], [+77.7], [78.6],
  [All three (BatchNorm fix)], [0], [−3.1], [55.1],
  [], [3], [+92.4], [74.5], table.hline(stroke: 0.8pt))],
  caption: [*A near-zero gap can mean a failed run.* First and last seed of the base and all-three arms, φ = 0.95, draw 0. All-three seed 0 (accuracy under 60%) did not learn. Seeds 0 and 1 and seeds 2 and 3 were trained separately.]) <tab:armseed>

#figure([#set text(size: 7.5pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
  table.header[Arm][Seed][Gap, primary][Accuracy (%)][Gap, last epoch][Gap, natural-val][Accuracy, natural-val (%)],
  [base], [0], [+94.9], [74.1], [+82.5], [+69.5], [77.8],
  [base], [1], [+87.5], [76.2], [+86.0], [+86.0], [76.6],
  [base], [2], [+96.3], [73.7], [+78.4], [+88.3], [74.5],
  [base], [3], [+77.7], [78.6], [+79.6], [+79.6], [77.8],
  [dropout], [0], [+89.7], [75.6], [+83.6], [+96.0], [72.7],
  [dropout], [1], [+95.6], [73.9], [+81.1], [+82.1], [77.4],
  [augmentation], [0], [+76.2], [76.8], [+76.2], [+24.1], [80.8],
  [augmentation], [1], [+77.9], [78.0], [+77.9], [+14.6], [86.4],
  [stab], [0], [+92.7], [74.7], [+87.5], [+48.1], [82.8],
  [stab], [1], [+94.9], [74.1], [+90.4], [+35.6], [86.2],
  [stab], [2], [+86.8], [76.4], [+86.8], [+34.1], [84.4],
  [stab], [3], [+83.8], [77.2], [+82.4], [+49.4], [83.0],
  [dropout plus stab], [0], [+89.0], [75.8], [+89.0], [+37.3], [81.6],
  [dropout plus stab], [1], [+94.1], [74.3], [+91.9], [+31.8], [86.4],
  [all three], [0], [−3.1 (did not learn)], [55.1], [+0.4], [−0.4], [49.7],
  [all three], [1], [+9.0], [86.0], [+9.0], [+9.0], [86.0],
  [all three], [2], [+50.4], [83.0], [+50.4], [+16.0], [87.4],
  [all three], [3], [+92.4], [74.5], [+92.4], [+74.9], [76.6],
  [augmentation plus dropout], [0], [+62.5], [78.6], [+30.6], [+62.5], [78.6],
  [augmentation plus dropout], [1], [+5.5], [82.0], [+11.4], [+5.5], [82.0],
  [augmentation plus dropout], [2], [+33.3], [86.0], [+33.3], [+26.8], [86.4],
  [augmentation plus dropout], [3], [+0.4 (did not learn)], [50.3], [+0.4], [+0.4], [50.3],
  [augmentation plus stab], [0], [+7.5], [85.6], [+9.2], [+7.5], [85.6],
  [augmentation plus stab], [1], [+85.8], [76.4], [+85.8], [+45.4], [81.6],
  [augmentation plus stab], [2], [+78.9], [78.0], [+78.9], [+15.6], [86.4],
  [augmentation plus stab], [3], [+27.6], [87.0], [+27.6], [+14.9], [86.6],
  [stab, stale BN (superseded)], [0], [+95.6], [73.9], [+86.8], [+91.2], [75.2],
  [stab, stale BN (superseded)], [1], [+98.5], [73.1], [+97.1], [+96.5], [73.1],
  [all three, stale BN (superseded)], [0], [+9.8], [85.8], [+2.1], [+9.8], [85.8],
  [all three, stale BN (superseded)], [1], [+8.0], [86.0], [+8.3], [+8.3], [86.2],
  [all three, stale BN (superseded)], [2], [+0.4 (did not learn)], [50.3], [−0.4], [+0.4], [50.3],
  [all three, stale BN (superseded)], [3], [+0.4 (did not learn)], [50.3], [−0.4], [−0.4], [49.7], table.hline(stroke: 0.8pt))],
  caption: [*Every seed of every raw-volume arm under the three checkpoint rules.* φ = 0.95, draw 0, gap in points. Runs marked superseded have the incorrect BatchNorm update and enter no mean.]) <tab:armsall>
// src: outputs/analysis/appendix/tab_arms_perseed_rows.typ (scripts/appendix_tables_22nov.py from every seed's summary.json); outputs/analysis/cnn_arms/arms_three_rules.csv

*Arm tests.* Each arm against the base CNN at φ = 0.95 (exact tests, seeds as units, arm lower than base; @tab:armtests). The p columns give the value against the four base runs of draw 0 and against the eight runs of draws 0 to 2, separated by a slash; Holm correction is over the seven arms (the post hoc pooled family has none). Dropout (+92.7), augmentation (+77.0), stab (+89.5) and dropstab (+91.5) show no escape (Holm p 0.44 to 1.00; not tabulated). All p values here are exploratory. The SD of the gap does not differ significantly between any arm and base (permutation p 0.09 to 0.67). The mean-gap tests count the two runs that did not learn (augdrop seed 3, accuracy 50.3; all-three seed 0, accuracy 55.1) as low gaps; without augdrop seed 3 its mean is +33.8, so the difference from base is not evidence of reduced reliance.

#figure([#set text(size: 8pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
  table.header[Arm (vs base)][Runs][Mean gap][Clean escapes][Fisher p][Permutation p][Holm p],
  [All three], [4], [+37.2], [1/4], [0.50 / 0.33], [0.043 / 0.010], [0.26 / 0.061],
  [Augdrop], [4], [+25.4], [1/4], [0.50 / 0.33], [0.014 / 0.002], [0.100 / 0.014],
  [Augstab], [4], [+49.9], [1/4], [0.50 / 0.33], [0.043 / 0.014], [0.26 / 0.071],
  [Pooled, post hoc], [12], [+37.5], [3/12], [0.39 / 0.19], [0.005 / \<0.001], [n/a], table.hline(stroke: 0.8pt))],
  caption: [*No arm is reliably below base after correction.* Each p cell gives draw 0 / draws 0 to 2; all p values are exploratory. The pooled row combines the three arms above.]) <tab:armtests>
// src: outputs/analysis/cnn_arms/tests_vs_base.csv (scripts/cnn_arms_table.py)

*Two further results.* For augmentation alone against base (+77.0 against +89.1) the exact permutation p is 0.13. A pooled contrast formed after seeing the data shows low-gap seeds (gap under 20, collapsed runs included) in 5 of the 12 runs of the three combinations with augmentation against 0 of 16 runs without augmentation (8 base, 2 dropout, 4 stab, 2 dropout plus stab; Fisher p = 0.008; with the accuracy condition of a clean escape, 3 of 12, p = 0.067): a hypothesis, not a finding.
// src: outputs/analysis/cnn_arms/cnn_arms_table.md

*Seed against draw.* Base arm. At φ = 0.80 the draw means are +49.4, +54.8 and +53.7 (permutation p of draw effect 0.76); at φ = 0.95 they are +89.1, +93.8 and +84.7 (p = 0.64). With three draws a draw SD of several points cannot be excluded: a draw effect was not detected, not shown absent.
// src: outputs/analysis/cnn_arms/variance_decomposition_draws.csv, table_cells_base_and_controls.csv

*Twin shift of the arms.* @tab:armtwin adds the twin shift, flip rate and worst-group accuracy of every raw-volume arm seed (same checkpoints as @tab:arms, scored on the twin test set). The three clean-escape seeds (augmentation plus dropout seed 1, all three seed 1, augmentation plus stab seed 0) also have a low twin shift (0.15 to 0.34 SD, below the 0.72 to 0.77 of diffusion at φ = 0.95) and worst-group accuracy 66 to 75% (diffusion 65 to 66%), so on these seeds the CNN relies less than diffusion. Arms without an escape stay near base. The two runs that did not learn also have a low twin shift (0.07 and 0.46) at worst-group accuracy 43% and 0%, so a low twin shift alone does not flag collapse. Descriptive: two to four seeds per arm and no matched control for the arms.

#figure([#set text(size: 8pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto), align: (left, right, right, right),
  table.header[Arm (seeds)][Twin shift (SD)][Flip rate (bias subjects)][Worst-group accuracy (%)],
  [Base (0 to 3)], [2.40 to 3.35], [0.76 to 0.94], [1 to 19],
  [Augmentation (0, 1)], [2.11, 1.81], [0.74, 0.72], [18, 6],
  [Dropout (0, 1)], [2.84, 3.38], [0.86, 0.92], [4, 4],
  [Stab (0 to 3)], [2.52 to 3.71], [0.77 to 0.89], [0 to 4],
  [Dropout + stab (0, 1)], [2.92, 3.50], [0.81, 0.89], [1, 1],
  [Augmentation + dropout (0 to 3)], [1.52, *0.15*, 0.85, 0.46†], [0.56, *0.04*, 0.32, 0.00†], [21, *66*, 56, 0†],
  [Augmentation + stab (0 to 3)], [*0.34*, 2.37, 1.89, 0.72], [*0.08*, 0.79, 0.69, 0.27], [*75*, 3, 6, 60],
  [All three (0 to 3)], [0.07†, *0.30*, 1.07, 3.97], [0.04†, *0.10*, 0.44, 0.90], [43†, *75*, 31, 3], table.hline(stroke: 0.8pt))],
  caption: [*Clean-escape seeds also lose most of their twin shift.* φ = 0.95, draw 0, matched-validation checkpoint, per seed in seed order or as a range. Bold: clean escapes; †: runs that did not learn. Flip rate is over the 248 bias subjects; superseded runs without the BatchNorm fix are excluded.]) <tab:armtwin>
// src: outputs/analysis/xai_cpu/twin/per_run.csv (variants v2 d0, v2-aug, v2-dropout, v2-stab-bnfix, v2-dropstab-bnfix, v2-augdrop, v2-augstab-bnfix, v2-all-bnfix; columns shift_z_mean, flip_rate, worst_group_acc); escapes from outputs/analysis/cnn_arms/cnn_arms_per_seed.csv

*Latent-input arms.* The same arms were trained on the frozen VAE latents (small 3D ResNet, five seeds each, φ = 0.95, draw 0) with a matched no-bias control per arm (@tab:latentarms). None of 60 runs (12 arms, 5 seeds each) has a gap under 20, and none falls below +70 (minimum +70.3; base +83.8, all three +92.9), with matched no-bias controls at −1.8 to −2.7 and accuracy 84.2 to 85.0. On the latents the augmentation arms give +86.9 to +95.9 and dropout +82.4, against +83.8 for base (not tabulated). Batch size 4 and 64 lower the gap by 5 to 8 points (+75.4 and +78.6, five seeds each, controls −2.4 and −2.1), still far above 20. The low-gap seeds therefore exist only on raw volumes, and BatchNorm statistics do not produce the shortcut (GroupNorm: +85.7 and +95.0).

#figure([#set text(size: 8pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  table.header[Arm][Mean gap][Range][Accuracy (%)][Gap under 20 (of 5)][Control gap],
  [Base], [+83.8], [79.9 to 89.7], [77.0], [0], [−2.7],
  [All three, GroupNorm], [+95.0], [90.4 to 97.1], [74.1], [0], [−2.6], table.hline(stroke: 0.8pt))],
  caption: [*On the latents no CNN arm escapes the shortcut.* Matched-validation gap in points, near location, φ = 0.95, draw 0, five seeds per arm, with a matched no-bias control. Latent augmentation is not image augmentation, so this is not a like-for-like test of the raw-volume arms.]) <tab:latentarms>
// src: outputs/analysis/cnn_arms/latent_cnn_arms_table.csv; outputs/kaggle/*/lcnn2-*/outputs/latent_cnn_arms/results.csv

== Last-layer refit: protocol, checks and per-checkpoint results

*Protocol.* Deep feature reweighting (DFR; Kirichenko et al. @kirichenko2023dfr): a trained 3D ResNet-18 is frozen and only the last layer is refitted on its 512-dimensional penultimate features of the matched-validation checkpoint. Data: the natural validation split (498 subjects; groups 70, 176, 72, 180). Five random half-splits; on half A, balanced to its smallest group (about 35 per group, 140 subjects), an L1 logistic head is fitted; half B picks C from {1, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01} by worst-group accuracy; the final head is the mean of the five heads. The test split (499 subjects, own images and bias-free twins) scores it once. The unbalanced refit draws half A at random at the same size (C still chosen by worst-group accuracy). Protocol, grid and split number were fixed before the first run. C is the inverse L1 regularisation strength.

*Checkpoints.* We refitted 26 base-arm checkpoints (near full seeds 0 to 5, φ = 0.80 draw 0 seeds 0 to 3 and draw 1 seeds 0 and 1, φ = 0.95 draw 0 seeds 0 to 3 and draws 1 and 2 seeds 0 and 1, far full seeds 0 to 5), that is 6, 6, 8 (three draws) and 6. In separate runs with the same protocol we refitted 22 regularised-arm checkpoints at φ = 0.95 (below), two base checkpoints at φ = 0.80 on draw 2 (@tab:ladder only) and 10 no-bias controls (Appendix A.9).

*Provenance.* Training-file lists are identified by md5 (full 87d21aba; φ = 0.95 draw 0 1e404d94; φ = 0.80 draw 0 f1a7e86e, draw 1 a6f1cb7d, draw 2 349c411c). For all 12 new CNN runs, fp16 and fp32 predictions agree on all 64 validation volumes.
// src: kaggle/dfr_kernel.py and outputs/analysis/dfr/dfr_analysis.md

*Leakage and consistency checks.* Head fit and the choice of C use validation only; test images, conflicting subjects and counterfactual sets are never used. The same validation subjects also chose the CNN checkpoint (reuses validation, not test). Group labels are used twice (balancing, and the worst-group score that picks C); the plain CNN and plain diffusion use none, so only the comparison with the refitted diffusion readout (Section 4.6) gives both families the labels. The refit gives 78 checkpoint-by-head gaps (26 checkpoints, three heads); all were recomputed from per-subject outputs and match. A separate check of all 21 latent files, the full training splits included, found no training file that shares a file name, a latent tensor or a subject's anatomy and disease values with a validation or test file. An independent script that does not import the project code (kaggle/independent_check_kernel.py, 5 Dec) recomputed the plain, refit and balanced-training gaps of 93 trainings from the raw prediction files and found no mismatch, and no file name of the 12 training-subset lists in validation or test. It predates the last four balanced CNN runs at φ = 0.95 and the arm without early stopping, and it was written by the same author, so it is a consistency check, not an external audit.
// src: outputs/kaggle/account-b/indcheck_v6/indcheck/independent_check.txt (runs read 93; PROBLEMS: 0; training-subset lists checked 12, overlap 0; CNN v2-balanced r0.95 n_runs 4)

*Main results in full.* The refit removes 91 to 94% of the gap at the three near-location cells: at φ = 0.95 from +89.2 to +7.1 (paired difference +82.0 [+70.7, +93.0], two-level 95%; 8 checkpoints, 3 draws), at φ = 0.80 from +52.1 (6 checkpoints on draws 0 and 1, so not the +49.4 or +52.6 of Section 4.1) to +4.9 (+47.2 [+36.5, +58.0]) and at the full split from +12.1 to +0.7 (+11.5 [+5.3, +18.4]); at the far location from +15.6 to −1.8 (+17.5 [+10.3, +25.9]). At φ = 0.95 accuracy rises from 75.6 to 85.4, the oracle level (85.2), and elsewhere it changes by −1.7 to +2.7 points (two-level intervals include 0 in all three).

#figure(image("paper_fig/f9_dfr.svg", width: 100%), caption: [*Group-balanced refitting removes most of the CNN gap.* Gap (a) and twin shift (b) of frozen base-arm CNN checkpoints with the plain head, the unbalanced refit and DFR, next to diffusion (fourth bar). Bars are means with two-level 95% intervals; checkpoints per split are under each label (φ 0.80: draws 0 and 1, 6 checkpoints). DFR uses bias-group labels; diffusion and the plain CNN use none.]) <fig:dfr>
// src: scripts/make_figs_22nov.py from outputs/analysis/dfr/dfr_cells.csv

*Reliance after the refit.* The twin shift falls from 3.06 to 0.03 SD at φ = 0.95, and the flip rate (share of all 499 test subjects whose decision changes between image and twin; 248 carry the bias) from 0.43 to 0.04, that is from about 86% to 9% of the biased subjects. The gap falls mostly because accuracy on conflicting subjects rises (10.7 to 80.2 at φ = 0.95), with some aligned accuracy given up (99.9 to 87.3). The residual DFR gap is +7.1 at φ = 0.95 (two-level [−0.2, +14.7]), positive in all 8 checkpoints (+1.7 to +14.6); at the full split and the far location it is indistinguishable from 0 and some refits are negative (down to −3.4). For comparison, the diffusion twin shift at φ = 0.95 is +0.75 SD plain and −0.08 SD after its 512-feature refit.
// src: outputs/analysis/dfr/dfr_analysis.md

*Regularised arms.* The same refit on the 22 regularised-arm networks at φ = 0.95 (draw 0; augmentation alone and all three regularisers together were refitted in a later run) lowers the gap of all seven arms, from +25 to +93 points for the plain head to −1 to +12 after DFR (arm means; augmentation alone −1.1, all three −0.1), with accuracy 83 to 87%. The unbalanced refit leaves +16 to +35, so for the high-gap arms most of the drop already comes from refitting on extra validation data, and balancing removes the rest. These are point estimates without bootstrap intervals, and the two-seed arms are the least certain (Appendix A.17).
// src: scripts/dfr_arms_table.py -> outputs/analysis/dfr_arms/dfr_arms_table.csv (five arms: augdrop, augstab, dropout, dropstab, stab)

*Refitting and balancing.* The unbalanced refit (same validation data, same number of subjects, drawn at random) does not help at the full split (+14.0 against +12.1) or at the far location (+18.0 against +15.6). At φ = 0.80 and 0.95 it takes the gap from 52.1 to 24.6 and from 89.2 to 28.7 points: the refit alone removes 53% and 68% of the gap (plain minus unbalanced +27.4 [+17.8, +37.6] and +60.5 [+48.9, +72.5]) and restores accuracy (75.6 to 86.4 at φ = 0.95), but balancing removes a further 13 to 22 points at every split (all two-level intervals exclude 0; @tab:dfrc, @tab:dfrshare). The validation split has about 72% aligned subjects.

*Unbalanced CNN refit against plain diffusion.* The CNN refit without balancing is not reliably below plain diffusion: its gap minus the diffusion gap is +6.4 [0.0, +12.9] at the full split, +3.9 [−2.4, +9.5] at φ = 0.95 and +4.7 [−0.1, +9.8] at φ = 0.80 (six checkpoints on draws 0 and 1; @tab:ladder pools eight), and it is below only at the far location (−6.1).
// src: outputs/analysis/dfr/dfr_contrasts.csv

*Earlier version.* A first 14-checkpoint version gave the same plain head bit for bit. Its refit gaps were +1.4 (full), +5.9 (φ = 0.80), +10.5 (φ = 0.95) and −2.1 (far), against +0.7, +4.9, +7.1 and −1.8 with the 26 checkpoints (reported).

*Caveats.* Of 130 chosen values of C, 79 (61%) sit at the grid maximum 1.0 for the refit and 54 for the unbalanced refit, and the grid was not extended. There are five half-splits and one validation split. The φ = 0.95 residual gap (+7.1) has a two-level interval that includes 0 [−0.2, +14.7].
// src: outputs/analysis/dfr/dfr_analysis.md (leakage audit; per-checkpoint C counted from dfr_per_checkpoint.csv: 79 and 54 of 130)

*Spread across checkpoints.* The refit gap spreads far less than the plain gap (@tab:dfrdraw; ranges over checkpoints): φ = 0.95 +1.7 to +14.6 (plain +75.2 to +97.8), φ = 0.80 +3.2 to +7.2 (plain +38.5 to +60.9), full split −2.3 to +4.2 (plain −0.3 to +22.6), far −3.4 to +0.3 (plain +5.3 to +29.1). @tab:dfrshare gives the share of the plain gap that each refit removes.

#figure(text(size: 8pt)[#table(columns: (auto, auto, auto, auto, auto, auto), align: (left, right, left, right, right, right),
  table.header[Split][Runs][Head][Gap [95%]][Accuracy (%)][Flips (share)],
  [Near, full (φ 0.43)], [6], [Plain], [+12.1 [+3.3, +21.7]], [86.0], [0.067],
  [], [6], [DFR], [+0.7 [−6.1, +7.6]], [85.2], [0.016],
  [Near, φ 0.80], [6], [Plain], [+52.1 [+42.0, +61.8]], [83.4], [0.266],
  [], [6], [DFR], [+4.9 [−2.2, +12.2]], [86.1], [0.034],
  [Near, φ 0.95], [8], [Plain], [+89.2 [+80.6, +96.0]], [75.6], [0.428],
  [], [*8*], [*DFR*], [*+7.1 [−0.2, +14.7]*], [*85.4*], [*0.043*],
  [], [4], [Diffusion], [+24.8 [+16.8, +33.0]], [–], [–], table.hline(stroke: 0.8pt))],
  caption: [*The refit lowers the CNN gap below the plain diffusion gap at the near location.* Plain head and DFR on 20 of the 26 base-arm checkpoints (near location) and diffusion; two-level intervals resample draws, then seeds (5000 replicates). Flips: share of all 499 test subjects whose prediction changes between image and twin.]) <tab:dfr>
// src: outputs/analysis/dfr/dfr_analysis.md (first table), dfr_cells.csv; analysis script scripts/dfr_analysis.py --B 5000 on outputs/kaggle/<account>/dfr-cnn-rerun/

#figure(text(size: 8pt)[#table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Gap contrast (points)][Near, full (φ 0.43)][Near, φ 0.80][Near, φ 0.95][Far, full],
  [Plain CNN minus DFR], [+11.5 [+5.3, +18.4]], [+47.2 [+36.5, +58.0]], [+82.0 [+70.7, +93.0]], [+17.5 [+10.3, +25.9]],
  [*DFR minus plain diffusion*], [*−7.0 [−10.7, −3.7]*], [*−15.0 [−21.4, −9.2]*], [*−17.6 [−24.5, −11.5]*], [*−25.9 [−32.8, −19.6]*],
  [Plain CNN minus diffusion], [+4.5 [−2.2, +11.2]], [+32.2 [+22.8, +41.6]], [+64.4 [+53.5, +74.6]], [−8.4 [−15.7, −1.4]], table.hline(stroke: 0.8pt))],
  caption: [*Contrasts of the last-layer refit.* Gap differences with two-level 95% intervals. CNN heads of the same checkpoints (6, 6, 8, 6 runs) against independent diffusion runs (6, 4, 4, 6). The last row uses the DFR bootstrap, so its intervals differ slightly from @tab:twolevel.]) <tab:dfrc>
// src: outputs/analysis/dfr/dfr_contrasts.csv (metric gap, two-level columns)

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Split][Plain (points)][DFR (points)][Unbalanced (points)][Runs],
  [φ = 0.95, draw 0], [+89.1], [+10.6], [+28.5], [4],
  [φ = 0.95, draw 1], [+93.8], [+3.4], [+25.8], [2],
  [φ = 0.95, draw 2], [+84.7], [+7.4], [+31.8], [2],
  [φ = 0.80, draw 0], [+49.4], [+6.3], [+25.4], [4],
  [φ = 0.80, draw 1], [+54.8], [+3.6], [+23.9], [2],
  [Full split], [+12.1], [+0.7], [+14.0], [6],
  [Far, full split], [+15.6], [−1.8], [+18.0], [6], table.hline(stroke: 0.8pt)),
  caption: [*The refit works on every training draw.* Gap of the three heads, mean over the seeds of each draw. Draw 2 at φ = 0.80 was refitted later and enters only @tab:ladder; the cell means of @tab:dfr average the draws with equal weight.]) <tab:dfrdraw>
// src: outputs/analysis/dfr/dfr_per_checkpoint.csv (means by scenario, subset and draw)

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[Split][Plain (points)][DFR (points)][Removed by DFR (%)][Removed by unbal. (%)],
  [Full], [+12.1], [+0.7], [94], [−15],
  [φ = 0.80], [+52.1], [+4.9], [91], [53],
  [φ = 0.95], [+89.2], [+7.1], [92], [68],
  [Far], [+15.6], [−1.8], [112], [−15], table.hline(stroke: 0.8pt)),
  caption: [*Share of the plain gap removed by each refit.* Point estimates; above 100% the refit gap is below 0, below 0% the unbalanced gap exceeds the plain one. At φ = 0.80 the plain gap (+52.1) covers draws 0 and 1 only.]) <tab:dfrshare>
// src: outputs/analysis/dfr/dfr_gap_fraction.csv

@tab:dfrckpt gives every checkpoint. Under the refit, 4 of the 8 φ = 0.95 checkpoints keep a gap whose subject-bootstrap interval excludes 0 (+14.6, +10.8, +9.8 and +7.8); no checkpoint at the other cells does. The twin shift falls at every checkpoint.

#figure([#set text(size: 7.5pt); #set par(justify: false); #table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right, right, right),
  table.header[Checkpoint][Plain gap][DFR gap [95%]][Unbal. gap][Plain acc.][DFR acc.][Plain TS][DFR TS][C = 1.0],
  [Near, full s0], [+8.5], [+2.1 [−4.9, +9.3]], [+10.6], [85.6], [85.4], [0.36], [0.14], [3/5],
  [Near, full s1], [+9.5], [+0.4 [−6.4, +7.3]], [+12.1], [85.6], [85.6], [0.35], [0.22], [2/5],
  [Near, full s2], [+22.6], [+4.2 [−2.7, +11.6]], [+23.3], [87.8], [86.2], [0.60], [0.22], [4/5],
  [Near, full s3], [−0.3], [−0.7 [−7.6, +6.6]], [+1.6], [84.4], [84.8], [0.12], [0.07], [1/5],
  [Near, full s4], [+17.2], [−2.3 [−9.0, +4.8]], [+18.2], [86.8], [84.4], [0.48], [0.12], [2/5],
  [Near, full s5], [+15.4], [+0.3 [−6.7, +7.6]], [+18.4], [86.2], [84.8], [0.54], [0.07], [1/5],
  [Near, φ 0.80 d0 s0], [+43.1], [+6.5 [−0.6, +14.2]], [+27.1], [85.8], [86.4], [1.68], [0.25], [5/5],
  [Near, φ 0.80 d0 s1], [+55.1], [+7.2 [−0.2, +14.8]], [+24.8], [82.8], [85.4], [2.03], [0.25], [4/5],
  [Near, φ 0.80 d0 s2], [+60.8], [+4.8 [−2.2, +12.0]], [+22.5], [81.8], [86.6], [2.22], [0.14], [4/5],
  [Near, φ 0.80 d0 s3], [+38.5], [+6.5 [−0.6, +13.9]], [+27.1], [85.4], [86.4], [1.26], [0.09], [3/5],
  [Near, φ 0.80 d1 s0], [+51.2], [+3.2 [−3.8, +10.6]], [+25.3], [83.6], [86.2], [1.56], [0.02], [5/5],
  [Near, φ 0.80 d1 s1], [+58.4], [+4.0 [−3.1, +11.6]], [+22.5], [82.2], [86.0], [1.80], [0.03], [3/5],
  [Near, φ 0.95 d0 s0], [+94.9], [+7.1 [−0.5, +15.1]], [+29.2], [74.1], [84.6], [3.30], [0.27], [3/5],
  [Near, φ 0.95 d0 s1], [+87.5], [+14.6 [+6.9, +22.9]], [+32.0], [76.2], [86.4], [2.70], [0.08], [4/5],
  [Near, φ 0.95 d0 s2], [+96.3], [+10.8 [+3.2, +18.8]], [+27.8], [73.7], [85.8], [3.35], [0.09], [4/5],
  [Near, φ 0.95 d0 s3], [+77.7], [+9.8 [+2.5, +17.7]], [+24.8], [78.6], [86.6], [2.40], [0.14], [5/5],
  [Near, φ 0.95 d1 s0], [+97.8], [+1.7 [−5.4, +9.0]], [+19.6], [73.3], [85.8], [3.69], [−0.11], [4/5],
  [Near, φ 0.95 d1 s1], [+89.7], [+5.1 [−2.4, +12.7]], [+32.0], [75.6], [84.6], [2.75], [0.15], [4/5],
  [Near, φ 0.95 d2 s0], [+94.1], [+7.8 [+0.1, +15.7]], [+33.0], [74.3], [84.4], [3.87], [−0.09], [3/5],
  [Near, φ 0.95 d2 s1], [+75.2], [+7.0 [−0.4, +14.5]], [+30.5], [79.0], [86.0], [2.15], [−0.05], [3/5],
  [Far, full s0], [+5.3], [−0.9 [−7.5, +6.1]], [+12.1], [86.2], [85.4], [0.37], [−0.04], [3/5],
  [Far, full s1], [+29.1], [−3.4 [−10.2, +3.6]], [+21.1], [85.2], [83.6], [1.12], [−0.06], [2/5],
  [Far, full s2], [+17.1], [+0.3 [−6.8, +7.5]], [+20.2], [86.0], [84.8], [0.72], [0.09], [4/5],
  [Far, full s3], [+18.5], [−1.7 [−8.4, +5.4]], [+22.3], [87.0], [84.8], [0.60], [−0.06], [1/5],
  [Far, full s4], [+12.1], [−2.3 [−9.2, +4.8]], [+15.2], [86.8], [84.4], [0.56], [−0.09], [0/5],
  [Far, full s5], [+11.6], [−3.0 [−9.8, +4.0]], [+17.0], [86.4], [84.6], [0.63], [−0.09], [2/5], table.hline(stroke: 0.8pt))],
  caption: [*Last-layer refit per checkpoint.* All 26 base-arm checkpoints (d: draw, s: seed). Gaps in points, intervals resample test subjects only; accuracy in %; TS: twin shift (SD); last column: half-splits whose chosen C is the grid maximum (79 of 130 in total).]) <tab:dfrckpt>
// src: outputs/analysis/dfr/dfr_per_checkpoint.csv (heads orig, dfr, refit_unbalanced; C_chosen), rows generated by a scratch script reading that file only

== The same labels for both families: full numbers

@tab:ladder gives the mean gaps behind @fig:ladder, and @tab:laddiff2 two further contrasts.

#figure(table(columns: (auto, auto, auto, auto, auto, auto), align: (left, left, right, right, right, right),
  table.header[Labels used][Model][Near, φ 0.95][Near, φ 0.80][Near, full][Far, full],
  [*None (plain)*], [CNN], [+89.2], [+52.6], [+12.1], [+15.6],
  [], [Diffusion], [+24.8], [+19.9], [+7.6], [+24.1],
  [*Refit, random*], [CNN], [+28.7], [+24.1], [+14.0], [+18.0],
  [], [Diffusion, 512], [+19.8], [+16.9], [+15.4], [−1.3],
  [], [Diffusion, 64], [+20.1], [+16.8], [+8.9], [+19.8],
  [*Refit, balanced*], [CNN, 512], [+7.1], [+5.1], [+0.7], [−1.8],
  [], [Diffusion, 512], [−4.5], [−4.2], [−3.4], [−2.1],
  [], [Diffusion, 64], [+0.2], [+3.0], [+7.5], [+7.5],
  [*Balanced training*], [CNN], [+55.1], [+2.1], [−1.7], [−1.2],
  [], [Diffusion], [+1.5], [+1.5], [+1.5], [−1.7], table.hline(stroke: 0.8pt)),
  caption: [*Group labels shrink both families' gaps, but not equally.* Mean gap in points. 512 and 64 are the number of readout features; the 512-feature refit is the primary same-label comparison. Runs per cell: @tab:runs and Appendix A.3.]) <tab:ladder>
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md (8 Dec run)

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
  table.header[CNN minus diffusion][Near, φ 0.95][Near, φ 0.80][Near, full][Far, full],
  [Diffusion refit, 64 features], [+7.0 [+1.5, +12.8]], [+2.1 [−2.3, +6.3]], [−6.8 [−10.9, −3.3]], [−9.3 [−13.4, −5.6]],
  [Balanced, CNN val.-loss epoch], [+12.6 [+4.6, +21.6]], [−1.8 [−6.8, +2.8]], [−2.7 [−7.1, +1.7]], [+0.7 [−4.1, +6.1]], table.hline(stroke: 0.8pt)),
  caption: [*Two further same-label contrasts (post hoc).* CNN gap minus diffusion gap in points, two-level 95% intervals. First row: the CNN's 512-feature refit against the diffusion refit with only the 64 noise-level features. Second row: the balanced CNN scored at its best natural-validation-loss epoch instead of the primary rule.]) <tab:laddiff2>
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.md (8 Dec run)

*Readout refit with 512 features.* Refitting on group-balanced validation subjects brings the diffusion gap to between −4.5 and −2.1 points in all four cells (change from plain −29.1 [−36.6, −22.2] at φ = 0.95, −24.2 [−31.0, −17.6] at φ = 0.80, −11.0 [−15.8, −7.0] at the full split and −26.2 [−33.2, −20.0] at the far location), close to the refitted no-bias controls (−1.7 to −1.2), with twin shifts of −0.08 to −0.02 SD and accuracy 84.5 to 84.8 (changes −2.8 to −1.5, all intervals include 0).

*No-bias controls after the refit.* One stored no-bias diffusion checkpoint was not available for the 512-feature refit. The same refit on models trained without the bias leaves them without a gap: CNN −1.5 (full split, six) and −1.4 (738 subjects, four), diffusion with 512 features −1.4 and −1.7; CNN minus diffusion after the refit is −0.1 [−2.5, +2.2] and +0.2 [−3.4, +3.9].

*Unbalanced 512-feature refit.* Without balancing, the 512-feature diffusion refit keeps gaps of +15.4 to +19.8 at the near location but already reaches −1.3 at the far location, where the gain is therefore not due to the balancing; the penalty strength is still chosen with group labels there.

*64-feature refit: per-subject measures.* With run-weighted means (so φ = 0.80 differs slightly from the draw-weighted values of @tab:ladder), the 64-feature refit raises worst-group accuracy from 67.7 to 82.4% and lowers the twin shift from 0.75 to 0.01 SD at φ = 0.95 (unbalanced refit: 68.6% and 0.53), and from 69.9% and 0.50 to 81.6% and 0.05 at φ = 0.80. At the far location it reaches 79.7% and 0.36 SD (plain 68.1% and 0.89), so a twin shift remains. At the near full split it changes nothing (gap +7.6 to +7.5, worst group 78.4% both, twin shift 0.25 to 0.20). Refitted no-bias controls stay at −2.0 (full, six), −1.7 (738 subjects, three) and −2.7 (800 subjects, one). This is post hoc, like the refit itself.
// src: outputs/analysis/diff_refit/summary_1a.txt (run-weighted means by scenario, subset and head); ladder_results.md

*Balanced training at φ = 0.95 and 0.80.* At φ = 0.95, eight diffusion runs on three draws trained with group-balanced sampling have a gap of +1.5 [−6.0, +9.0], against +24.6 for all six plain runs of the cell (the four runs of @tab:summary plus plain seeds 2 and 3 of the first draw, trained later; difference −23.1 [−30.5, −16.6]), with accuracy 83.3 (−4.1 [−7.3, −1.1]). At φ = 0.80 (six runs on three draws, final checkpoint) the gap is +1.5 [−5.4, +8.6] (difference from plain −18.4 [−24.7, −12.4]), with accuracy 85.1. The CNN trained with the same sampler keeps a large gap at φ = 0.95 under the primary matched-validation checkpoint: +55.1 [+41.6, +67.1] over eight runs on three draws (+40.3 to +65.9), a change from plain of −34.1 [−49.0, −20.4], with twin shift 1.42 SD and accuracy 82.3. At φ = 0.80 (eight runs on three draws) the balanced CNN has no clear gap, +2.1 [−5.5, +10.5], a change from plain of −50.6 [−59.9, −41.0], with accuracy 84.3 and twin shift 0.06 SD; CNN minus diffusion is +0.6 [−4.5, +6.8] (+1.2 [−3.8, +6.8] at the last epoch).

*Full split and far location.* At the full split (two seeds) balanced diffusion has a gap of +1.5 [−5.9, +9.1] at the near location (change from plain −6.2 [−10.0, −2.8]) and −1.7 [−8.7, +5.4] at the far location (change −25.7 [−32.7, −19.4], twin shift 0.89 to −0.02 SD), with accuracy 84.1 to 84.2. The balanced CNN at the far location (four seeds) likewise has no gap, −1.2 [−7.7, +5.7] (change from plain −16.8 [−24.7, −10.0]), and CNN minus diffusion is +0.5 [−3.9, +4.6]; the rare groups there hold about 140 training subjects each. At the near full split the balanced CNN (four seeds) also has no gap, −1.7 [−8.1, +5.2] (change from plain −13.8 [−21.3, −6.6]), with accuracy 84.6, and CNN minus diffusion is −3.2 [−7.6, +1.0].

*Checkpoint rule for the balanced CNN.* The primary and last-epoch rules give the same gap at φ = 0.95. At the epoch with the best natural-validation loss, which is earlier, the balanced CNN gap is +14.0 [+4.4, +23.8] (+1.9 to +24.5 by run) with accuracy 84.9, and CNN minus diffusion is +12.6 [+4.6, +21.6]. The primary rule was declared before these runs and stays primary. Under balanced sampling the matched validation set is still built from the agreement of the unweighted training rows: at φ = 0.95 it holds all 356 aligned validation subjects and 9 conflicting ones, while the sampler trains at equal group weights (balanced diffusion uses its final step, with no selection).
// src: kaggle/cnn_multiseed_kernel.py matched_names (agreement from unweighted train rows); src/data/matched_val.py; outputs/kaggle/account-b/cnn2-near-bias-r095-s01-balanced/outputs/cnn_near_bias_v2balanced_r095_d0/seed0/matched_val.json (365 names = 356 aligned + round(356 × 0.024 / 0.976) = 9 conflicting); ladder_v14 balanced, balanced_last, balanced_valloss rows (+55.1, +55.1, +14.0)

*Rare-group experiment (post hoc, declared before launch).* On the VAE latents with a small 3D CNN: 360 aligned subjects per class plus k subjects in each rare group, three subject draws, two seeds. With plain training the gap is 83.9, 71.0, 49.7, 30.2 and 18.3 points for k = 9, 20, 40, 80 and 140; with balanced sampling it is +35.4 [+26.2, +43.8], +9.2 [+0.8, +17.3], +1.8 [−5.1, +8.9], −0.8 [−7.9, +6.3] and −2.1 [−8.9, +4.8]. A group-weighted logistic probe falls from 38.6 to 3.3 over the same range. With the aligned groups fixed, balancing therefore works in these latent models once the rare groups are large enough and not with 9 subjects; this is not a test of the raw-volume CNN.
// src: outputs/kaggle/account-b/pooled4dec/pooled

*Balanced no-bias controls.* Trained without the bias with the same sampler (738 subjects, four seeds each), the CNN has a gap of −1.1 [−7.9, +5.9] and diffusion −1.4 [−8.4, +5.8]; their difference is +0.3 [−3.7, +4.8]. Against these controls, the difference in differences at φ = 0.95 is +56.2 [+42.7, +69.2] for the balanced CNN and +2.9 [−1.9, +7.4] for balanced diffusion; at φ = 0.80 it is +3.2 [−2.3, +9.6] and +3.0 [−1.6, +7.6] (the φ = 0.80 runs are compared with the same 738-subject controls, which are not size-matched). Balanced no-bias controls also exist at the full split (two seeds each: CNN −0.7 [−7.6, +6.5], diffusion −2.1 [−8.8, +4.9]); against them the difference in differences is −1.0 [−4.4, +2.2] (CNN) and +3.5 [+0.8, +7.0] (diffusion) at the near full split and −0.4 [−4.3, +3.5] and +0.4 [−2.2, +2.9] at the far location (descriptive, two to four runs per cell).
// src: outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.csv (section cell, level balanced, no_bias full; section did, level balanced, control 'balanced no_bias full' and 'balanced no_bias n740')

*Worst-group accuracy.* At φ = 0.95 the balanced CNN reaches 31.0% [17.8, 45.7] and balanced diffusion 77.7% [68.4, 81.9], against 5.0% and 67.7% with plain training (means over runs; diffusion at noise seed 0, as in the gap tables, whereas the per-run values of Appendix A.4 average three noise seeds and lie at 65 to 66%; CNN per run 0 to 19%); at φ = 0.80 both reach 79 to 81%.
// src: ladder_v14 ladder_results.md lines 831 and 867 (cnn plain r0.95 worst_group +5.02; diffusion plain +67.65); outputs/analysis/xai_cpu/twin/per_run.csv (diffusion r0.95 worst_group_acc 0.647 to 0.662)

*Regularised balanced CNN (post hoc).* We added the dropout (0.3) and light augmentation settings of the augmentation-plus-dropout arm to balanced sampling at φ = 0.95 (first draw, four seeds). The mean gap falls to +3.2 [−4.4, +11.7] under the primary checkpoint (+0.2 at the last epoch, +3.5 at the best validation loss), but accuracy is 73.1 [57.2, 85.4] and the seeds differ widely: two reach accuracy 85 with gaps of +2.9 and −2.7, one reaches 72 with a gap of +12.3, and one ends at chance (accuracy 50). Against balanced diffusion the gap differs by +1.7 [−6.1, +10.6], accuracy by −10.2 [−26.1, +1.9] and worst-group accuracy by −25.1 [−59.1, +4.0]. In the matched no-bias control (four seeds) the gap is +0.3 [−6.1, +7.2] and accuracy 71.7 [57.2, 84.6], 13.1 points below the plain CNN [−27.9, −0.4], so low accuracy also occurs without the shortcut. In a later post hoc check without early stopping (two no-bias seeds), one seed reached accuracy 82.9 and the other 54.5, so early stopping is not the whole cause of the instability; the same arm without early stopping at φ = 0.95 with the bias (two seeds) also failed to learn: accuracy 61.5 and 54.5 at the primary checkpoint, with gaps of −0.3 and −1.9 that mean nothing at that accuracy. The arm is reported as unstable, not as fixed, and we did not run further seeds of it.
// src: ladder_v14 ladder_results.md cnn balancedaug, balancedaug_last, balancedaug_valloss rows (near r0.95 and no_bias n740)

== Comparison with the original study: details

*Models of the two studies.* The original diffusion model is a conditional U-Net on full-resolution volumes with a wavelet packet transform (five down- and upsampling blocks, 232M parameters, $x_0$-prediction loss, Adam, learning rate $10^(-5)$, batch 5). Its CNN has five convolutional blocks with BatchNorm, sigmoid activations, max pooling and 20% dropout (batch 4, learning rate $10^(-4)$). Ours are a latent diffusion model (UNet of base width 32, v-prediction; parameter count not recorded) and a ResNet-18. Accuracy in @tab:orig is Scenario 1 (in distribution) for the original.

*Magnitudes.* Our latent diffusion classifier gives dTPR and dFPR of 7.0 and 8.3 against 5.15 and 8.95 for the original image-space one. The original CNN's single values (17.6 and 20.6) lie inside the spread of our six CNN seeds (dTPR 0.1 to 22.4, dFPR −0.6 to 22.9). The original diffusion dTPR (5.15) is below all six of our diffusion seeds and its dFPR inside their range. At this strength, under the primary checkpoint rule, the CNN is not clearly more biased than the diffusion classifier; under the two sensitivity rules it is (Appendix A.5).
// src: outputs/analysis/diff_seeds/dtpr_dfpr_near_full.csv; original study p.3 and p.4

*Distribution shift in the original.* The original study also trained on the biased data and tested on the counterfactual set (Scenario 2): in the test subjects that carried the bias, the true-positive rate fell from 95.2% to 77.0% and the false-positive rate from 29.6% to 9.50% for the CNN, and from 88.5% to 82.0% and from 24.0% to 13.4% for the diffusion classifier. Our twin shift is the per-subject counterpart of this group-level drop.

*CNN minus diffusion at the full split.* Under the primary checkpoint rule the difference is +4.5 points with six seeds of each family (other rules: Appendix A.5). The subject-only 95% interval [+1.8, +7.3] excludes 0; the two-level bootstrap, which resamples runs as well as subjects, gives [−2.3, +11.3] (90%: [−1.2, +10.2]) and does not. The equivalence test at the margin of 3.3 points does not conclude equivalence (nor does it at the narrower margin of 1.7 points; the smallest margin for which it would hold is 10.2 points). At φ = 0.80 and 0.95 the difference is large (+32.7 [+24.5, +41.2] and +64.4 [+53.9, +74.4], two-level).
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (CNN gap minus diffusion gap block; 22 Nov interim, diffusion seeds 2 and 3 and CNN r0.80 draws 1 and 2 not in it); outputs/analysis/diff_seeds/cnn_minus_diffusion.csv

*Seed by seed.* Across six seeds, diffusion has mean +7.6 near (SD 1.1) and +24.1 far (SD 0.7). The CNN spreads far more: +12.1 near (SD 8.0) and +15.6 far (SD 8.1).
// src: outputs/analysis/diff_seeds/pooled.csv

== Encoding of the bias: probe, latent CNN and erasure

*Reconstruction check.* We passed 36 sampled test subjects (25 with the bias) through the VAE and back, in raw intensity units, and compared each reconstruction with the original inside the bias support (from the exact image-twin difference). The median mean absolute reconstruction error is 84 inside the disease region, against a mean disease effect of 44, and 87 inside the bias support, against a mean bias effect of 71. The share of the bias kept is the least-squares slope of the reconstructed bias effect (own minus twin, after the round trip) on the true effect inside the support: median 0.66 over the 25 subjects (95% interval [0.65, 0.76]), so about two thirds. This fails a criterion we fixed in advance, so every latent-space statement describes the latent pipeline only. An earlier 12-subject version gave about 67%.
// src: outputs/kaggle/account-b/gate1b-recon/outputs/gate1b_recon_summary_corrected.json (median_err_md_paired 84.2, disease_effect_md 43.8, median_err_mb_own 87.0, median_eff_abs_mb 70.6, median_eff_retained 0.663 [0.648, 0.759]); kaggle/gate1b_recon_kernel.py (eff_retained = sum(eff·effr) / sum(eff²) inside the bias mask)

*Probe.* The probe is standardised L2 logistic regression trained on training latents only. A class probe trained with the bias has at φ = 0.95 a gap of +77.7 and a twin shift of 2.2 SD, against +12.7 and 0.2 SD for a probe trained without the bias on rows matched to φ = 0.95.

*The no-bias probe.* The no-bias probe on the full split shows +13.5 on biased test images (0.21 SD) and −0.7 on their bias-free twins, so the gap appears only when the bias is present. A uniform shift of 0.21 SD would reproduce only +8.5 of the +13.5 points (interval [1.2, 16.6]), so the shift is not uniform: 0.41 SD (95% interval [0.36, 0.48]) for class-0 subjects against 0.13 ([0.09, 0.17]) for class-1.

*Latent CNN.* Five seeds per arm, five arms (base, augmentation, dropout, stab, all three; @tab:lcnn shows base and all three) and further variants in Appendix A.7, matched-validation rule. At φ = 0.95 the gap is +82.4 to +92.9 across arms (seeds +76.9 to +96.3), against −1.9 to −2.7 for the same network trained without the bias. This is the size of the raw-volume CNN (+89.1) and far above the diffusion classifier at this strength (+25.6 at the same draw, two seeds); at the far location the two are close (+16.6 against +24.1). Four of the five seeds, retrained with a matched no-bias control per cell for a separate explanation analysis, have means that differ by 0.9 to 3.6 points from these.

*Latent CNN by bias strength.* The gap grows with bias strength: +17.9 at the full split, +48.2 at φ = 0.80 and +83.8 at φ = 0.95, with matched no-bias controls between −2.2 and −2.7 in every cell. At the far location it is +16.6 ([11.2, 22.1]), close to the diffusion classifier (+24.1; the two cannot be separated, @tab:twolevel). The all-three arm changes the gap by under 1 point at the full split and φ = 0.80 and raises it at φ = 0.95 and far. At φ = 0.95 the single arms give +82.4 (dropout) to +89.9 (stab), and batch size 4 or 64 gives +75.4 and +78.6, 5 to 8 points below base but far above 20, so no arm removes the latent CNN's reliance.
// src: outputs/analysis/cnn_arms/latent_cnn_arms_table.csv; outputs/gate1b/report.md

*Linear erasure.* Removing one latent direction, estimated from training twin differences, lowers the twin shift of the linear probe at φ = 0.95 from 2.2 to 0.1 SD and its gap from +77.7 to +27.4 (@tab:probe). A random direction of equal rank does not, and a noise subspace changes little up to k = 4 (at k = 8 it worsens the gap and makes the probe more reliant, so only k = 1 to 4 are clean comparisons). The linear part of the shortcut therefore sits in a very low-dimensional part of the latent space. The erasure was applied to the linear probe only; the diffusion classifier was not rescored (@fig:erasure). With a bias subspace of k = 8 directions the probe gap falls further, to +7.7 at φ = 0.95 and +3.5 at the full split (twin shift 0.025 and 0.015), and accuracy rises from 78.6 to 87.6 at k = 1 and 85.8 at k = 8 at φ = 0.95.
// src: outputs/analysis/xai_cpu/erasure/summary.md

#figure(image("paper_fig/a5_erasure.svg", width: 85%), caption: [*Removing one bias direction removes most of the probe's reliance.* Twin shift (a) and gap (b) after removing k directions (bias, random or noise subspace), fitted on training twins only. Solid: φ = 0.95, dashed: full split. The noise-direction curves rise at k = 8 (twin shift 3.9 SD, gap +97 at φ = 0.95).]) <fig:erasure>

*Bias probe and its negative control.* The probe that recovers the bias perfectly from near-bias latents (accuracy and AUROC 1.0) reaches accuracy 64.5% and AUROC 0.673 on no-bias latents, above chance only because the bias label correlates with the class. The squared own-minus-twin latent difference is 158 times larger inside the bias mask than outside (median per subject 175 times), with the mask covering 0.10% of the latent grid.
// src: outputs/gate1b/report.md sections 1 and 2 (probe C = 0.01, test n = 499); the reconstruction part of that report is a discarded crop artefact and is not used

== Group-balanced ensembles and classifier families on the latents

*Purpose and protocol.* After To et al. @to2026shift, we trained ten logistic regressions (probe setting of @tab:probe), each on a subset with equal subjects in four groups, averaged on the logit margin; settings fixed beforehand. The oracle version uses the true groups (class by bias present). The hidden-group version never reads the bias label: groups come from the class and from whether a five-fold held-out prediction was right (the error-set rule of just-train-twice, @liu2021jtt). The recall of the conflicting subjects in the error groups was 30% (full split), 52% (φ = 0.80) and 76% (φ = 0.95). At φ = 0.80 and 0.95 we used 10 subset draws. Linear learners on the latents only, not the diffusion classifier. WG is worst-group accuracy and TS the twin shift (@tab:balanced).

#figure(table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
  table.header[Method][Full: WG][Full: TS][φ 0.80: WG][φ 0.80: TS][φ 0.95: WG][φ 0.95: TS],
  [Linear probe, all data], [73.5], [0.55], [46.9], [1.27], [21.0], [2.14],
  [Balanced, oracle groups], [83.6], [0.04], [81.0], [−0.02], [74.8], [0.07],
  [Balanced, hidden groups], [72.1], [0.25], [67.6], [0.47], [60.4], [0.42],
  [CNN], [74], [0.41], [40], [1.71], [6], [3.03],
  [Diffusion], [79], [0.25], [71], [0.50], [65], [0.75], table.hline(stroke: 0.8pt)),
  caption: [*Balanced ensembles lower the twin shift of linear learners on the latents.* Worst-group accuracy (WG, %) and twin shift (TS, SD) at the near location. Ensembles: K = 10, mean over 10 subset draws at φ = 0.80 and 0.95. CNN and diffusion rows are trained models (CNN 6, 8, 8 runs; diffusion 6, 4, 3 runs). Values are run means, so WG at φ = 0.95 differs slightly from the draw-weighted values of A.9 (CNN 5.0%, diffusion 67.7%).]) <tab:balanced>

*Results.* The oracle ensemble cuts the twin shift and lifts WG at every split (@tab:balanced); a shift near zero is expected by construction. The hidden-group version is the fairer test. It lowers the shift and raises WG, less than the oracle and with wide spread over draws (WG 38 to 74% at φ = 0.95). At the full split it lowers the shift (0.55 to 0.25 SD) but not WG (72% against 74%) and costs about 10 points of accuracy. At φ = 0.95 it is close to diffusion (TS 0.42 and WG 60% against 0.75 and 65%), a comparison we did not test. At the far location the picture is the same (oracle WG 81%, TS 0.02; hidden 66% and 0.25; probe 74% and 0.55).

*Does latent compression explain the lower reliance of diffusion?* A linear probe on the latents has a twin shift of 2.14 SD at φ = 0.95 (mean over 10 subset draws; the single probe of @tab:probe has 2.22), closer to the CNN (3.03) than to diffusion (0.75), so latent compression alone does not explain the lower reliance of diffusion. We then ran seven classifiers on the same latents (no test tuning, @tab:family). Near location, logistic and shared-covariance Gaussian rely strongly on the bias, while class-mean and k-nearest-neighbour classifiers with more averaging rely much less, with WG in the same order. @tab:family shows five of the seven. Balancing a nearest-class-mean ensemble does not help (WG 75% to 46%). At the far location all seven have a twin shift between 0.44 and 1.12 SD, so the reading is about the near location only, and it does not transfer to the diffusion score without a test on the diffusion classifier.

#figure(table(columns: (auto, auto, auto, auto), align: (left, right, right, right),
  table.header[Classifier][φ 0.95: TS][φ 0.95: WG (%)][Far location: TS],
  [Logistic, C = 0.01], [2.17], [20.6], [0.55],
  [Gaussian, shared covariance], [3.33], [14.2], [0.59],
  [Nearest class mean], [0.37], [74.5], [0.52],
  [1-nearest neighbour], [0.97], [42.6], [0.44],
  [15-nearest neighbours], [0.46], [70.1], [1.12], table.hline(stroke: 0.8pt)),
  caption: [*Averaging classifiers on the latents rely less on the bias than logistic or Gaussian ones.* Five of seven classifiers; twin shift (TS, SD) and worst-group accuracy (WG); mean of three subset draws at the near location, one run at the far location (values differ slightly from @tab:balanced, 10 draws). Reference at φ = 0.95: diffusion TS 0.75, WG 65%; CNN TS 3.03, WG 6%.]) <tab:family>

*Gaps of the latent classifiers.* The same fits give gaps with subject-bootstrap intervals on all three φ = 0.95 draws. A 15-nearest-neighbour rule has +16.9 [+9.0, +25.1], +16.1 and +15.4 at accuracy 86.0 to 86.6, below the diffusion gap of +24.8 at similar accuracy; 5-nearest neighbours give +29.3 to +30.3, 1-nearest neighbour +51.3 to +54.0, logistic regression +71.3 to +77.7 and the shared-covariance Gaussian +75.5 to +86.8. Their no-bias controls lie between −1.9 and +2.1 at the full split and at 738 subjects. So a non-parametric averaging rule on the same latents relies on the bias less than diffusion at this strength. These fits are deterministic, with settings fixed before the run, but are not capacity-matched, and this is a descriptive comparison. The same fits show the limit of the data noted in Section 3.1: the 1-nearest-neighbour rule reaches accuracy 77.6 on no-bias latents.
// src: outputs/analysis/latent_baselines.md (gap table: near_bias r0.95 d0, d1, d2; no_bias full and n740 rows; settings paragraph)

== Two-level bootstrap intervals

Main-text intervals resample test subjects only and condition on the trained models. Here one shared subject resample also resamples diffusion draws (subsamples), seeds within draw and CNN seeds. The biased cell, the control and the other family are resampled independently, with equal weight per draw and seed (5000 replicates). Diffusion has 6, 4, 4 and 6 runs at the full split, φ 0.80, φ 0.95 and far (φ 0.80 and 0.95: three draws, the first draw with one and two seeds respectively); the CNN has 6, 8, 8 and 6.

The two-level analysis first reproduced the main-text estimates and subject-only intervals, except in cells that gained seeds later. Run level is coarse (one to eight runs per cell): these estimate run variance and are not tests (@tab:twolevel).

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, center, right, right, right),
  table.header[Quantity][Runs (diff., CNN)][Diffusion][CNN][CNN minus diffusion],
  [Gap, full (points)], [6, 6], [+7.6 [+0.4, +14.9]], [+12.1 [+3.0, +21.4]], [+4.5 [−2.3, +11.3]],
  [Gap, φ 0.95 (points)], [4, 8], [+24.8 [+16.8, +33.0]], [+89.2 [+80.7, +95.9]], [+64.4 [+53.9, +74.4]],
  [Gap, far (points)], [6, 6], [+24.1 [+16.2, +32.3]], [+15.6 [+6.6, +25.2]], [−8.4 [−15.4, −1.1]],
  [Twin shift, full (SD)], [–], [0.25 [0.22, 0.27]], [0.41 [0.27, 0.53]], [+0.16 [+0.02, +0.28]],
  [Twin shift, φ 0.95 (SD)], [–], [0.75 [0.70, 0.80]], [3.06 [2.55, 3.56]], [+2.30 [+1.80, +2.81]],
  [Twin shift, far (SD)], [–], [0.90 [0.86, 0.94]], [0.67 [0.51, 0.87]], [−0.23 [−0.40, −0.03]], table.hline(stroke: 0.8pt)),
  caption: [*Run variance leaves the strong-shortcut contrast clear and the full-split contrast undecided.* 95% intervals over subjects, draws and seeds. φ 0.80 and the difference in differences agree (not shown). At the full split the subject-only interval, [+1.8, +7.3], excludes zero.]) <tab:twolevel>
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (cell table, DiD blocks, CNN minus diffusion block; final run 23 Nov, kernel two-level-final)

Against an earlier analysis with fewer seeds at the far location and full split, only the far-location conclusion changed. CNN minus diffusion moved from −6.5 [−15.7, +2.6] to −8.4 [−15.4, −1.1], and the full split from +3.9 [−3.1, +10.6] to +4.5 [−2.3, +11.3], still including 0. The φ 0.95 rows are unchanged. Equivalence is not shown: the smallest margin that could be accepted is 10.2 points, not ±3.3.
// src: outputs/analysis/two_level/two_level_gap_twin.md, repro_check.md, repro_check_far.md

== Noise bands and latent counterfactuals

*Noise bands.* The 64 noise levels of the diffusion classifier are grouped into four bands fixed in advance (0 = low noise, 16 levels each). The shortcut is read at low noise: the gap of the lowest band is +94.6, +93.1 and +93.8 (three draws, one noise seed) at φ = 0.95, against +15.1, +12.1 and +14.3 in the highest (@fig:bands). Scoring without the low-noise bands cuts the gap by 10.5 to 11.8 points at φ = 0.95 (8.6 at 0.80, 2.0 at the full split) for 1.0 to 1.2 points of accuracy, without retraining.

*Specific to biased models.* The same per-run rule applied to the no-bias controls changes their gap by −1.6 to +0.5 points, with intervals that include or touch 0 (biased cells: −10.5 [−15.5, −6.0], −11.8 [−17.1, −7.3] and −10.5 [−15.4, −6.3] at φ = 0.95, −8.6 [−13.0, −4.4] at φ = 0.80). The band choice used validation data with group labels that the CNN selection did not have, so this is a diagnostic and not a mitigation.
// src: outputs/analysis/band_reweighting.csv (d_gap, d_gap_lo, d_gap_hi per run, controls included); band_analysis.md

*Spectral rules.* Spectral signal-to-noise rules do not explain the profile. A per-mode rule predicts informative noise only below noise level $t$ = 0.07 for the bias and 0.12 for the disease effect, and a matched-filter rule up to 0.94 (0.70 to 0.84 even for a control with no effect), while the measured band gaps fall from 94.6 (lowest band) to 75.4, 28.1 and 15.1 (highest).

#figure(image("paper_fig/f8a_band_gap.svg", width: 45%), caption: [*The gap is carried by the low-noise bands.* Gap of the band's own margin per noise band fixed in advance (0 = low noise, 16 of the 64 noise levels each). Full split (dashed) and φ = 0.95 (solid), seeds 0 and 1 of the first draw.]) <fig:bands>

*Latent counterfactuals.* Setup: single seed per model, 100 bias subjects, headline cell with noising depth 0.5 and guidance 3. Two generators: single-step editing (A) and inversion with a denoising diffusion implicit model (DDIM) followed by denoising to the target class (B).

*Result.* Biased-trained models move further along the disease direction than matched controls, by +0.078 (95% interval [+0.067, +0.090]; A) and +0.085 ([+0.077, +0.092]; B) at φ = 0.95, and by +0.027 and +0.020 at the full split; their edits change the bias direction less. The fraction of edits a clean-latent probe assigns to the target class differs between biased and control models by −0.05 ([−0.12, +0.02]) for A and +0.20 ([+0.12, +0.28]) for B at φ = 0.95.

*Reading.* These differences are small and rest on one model per cell and a bias mask of about 12 latent voxels; we conclude only that class flips do not isolate the bias.

== Worked example: one subject, its twin and the bias locations

@fig:twin shows one subject, its twin (same image, no bias) and the decision margins of the biased-trained and the matched no-bias model. @fig:locations (Section 3.1) shows the same subject with the bias at each location.

#figure(image("paper_fig/x1_twin_triplet.svg", width: 100%), caption: [*One subject, its twin and the decision margins.* (a) Scan with the bias, its bias-free twin and their difference, in three views. (b) Decision margins of the model trained with the bias and of the matched no-bias model, for scan and twin, in SD of the twin margins; $R$ is the scan margin minus the twin margin. The subject was chosen by rule: the conflicting bias subject with median diffusion reliance at φ = 0.95.]) <fig:twin>


== Diffusion scoring convention and seed details

*Scoring.* Every diffusion gap is the final EMA step at scorer noise seed 0; six-seed means are +7.6 at the near location (full split) and +24.1 at the far location. Averaging three noise seeds moves a final-step run by at most 0.9 points (2.5 at a selected step; near seed 3: +4.9 at the selected step against +7.4 at the final step with three noise seeds and +6.7 with noise seed 0). Three-noise per-seed gaps are +7.9, +7.5, +7.0, +7.4 near and +24.1, +22.6, +25.0, +23.8 far (means over seeds 0 to 3: +7.5 and +23.9) (sensitivity only); no step selection is used. *Noise pairs.* The gap is also stable over the noise pairs used to score it: with 16 pairs, the SD of the gap over random subsets of noise pairs is 1.5 points.
// src: paper_fig/a2_repeatability_mc.svg

*Seed agreement.* The six diffusion seeds of a full-split cell agree on 95.2 to 99.6% of test predictions (far location 97.8 to 99.8%), so they are repeats on one draw, not independent samples: their seed SD (1.1 near, 0.7 far) is a floor, and draw-level variance is not estimated at these two cells. The CNN seeds are much less alike (SD 8.0 near, 8.1 far). At φ = 0.43 seeds 0 and 1 give the same gap (+8.28; two separately trained models agreeing on 99.6% of predictions); the two first-draw seeds at φ = 0.95 give +25.56. The two-level table uses all six full-split seeds per family and location; the difference in differences pairs each biased run with the no-bias run of the same seed index.

*Matched-validation steps.* For seeds 2 and 3 the matched-validation rule (final step or one intermediate step, 497 matched validation volumes) agrees: near seed 2 step 20000 +7.3, seed 3 step 13089 +4.9; far seed 2 step 12887 +24.6, seed 3 step 12949 +24.0. Twin shifts of biased models average three noise seeds and those of diffusion controls use seed 0 (they agree to 0.01). The biased diffusion seeds 2 and 3 have twin shifts of 0.24 and 0.25 at the near location and 0.98 and 0.87 at the far location.

*Latent augmentation run (exploratory).* One run with light latent augmentation (one seed, one draw at φ = 0.95; matched no-bias control −0.1) gave a gap of +28.5 against +25.6 and is not pooled. The analysis plan had declared this arm core, with the rule that without it the comparison is not like for like; with one run it is reported as exploratory (Appendix A.18).

*Control counts* are distinct trainings, not evaluation rows. The φ = 0.95 and 0.80 controls use the subsamples of 738 and 800 training subjects; protocol v1 is the CNN recipe released with the benchmark.
- *Diffusion:* 10 controls (six full split, three at 738 subjects, one at 800; an unevaluated fourth model at 738 subjects is not counted). One further control with light augmentation is exploratory and not pooled.
- *CNN:* 12 of protocol v2 (six full split, four at 738 subjects, two early all-arm runs at 738 subjects listed as superseded), plus one of protocol v1.
- *At margin fixing (the step that set the control-based threshold):* 16 controls (7 diffusion, 6 base-arm CNNs, 2 all-arm CNNs, 1 v1 CNN); the 20 evaluation rows behind the 95th percentile of 3.34 include re-evaluations of the same models.
// src: outputs/analysis/diff_seeds/{pooled,per_run,agreement_near,agreement_far,diffusion_extras}.csv

== Power and refit caveats

*Equivalence margin.* The margin for the full split (3.3 points) was fixed before any equivalence test. It is the larger of two quantities: the 95th percentile of the absolute gaps of the matched controls (3.34 over 20 control evaluations) and the spread of the first two full-split CNN seeds (1.0). Counting each of the 16 distinct control trainings once gives a percentile of 3.1 and the same conclusion. A narrower margin of 1.7 points also fails to show equivalence.
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md

*Power.* Normal approximation (two-sided 5%, 80% power, six seeds each; gap SDs in points: CNN 8.0 at the full near split and 8.1 at the far location, diffusion 1.1 and 0.7). About 25 seeds per family are needed for the +4.5 full-split difference, which we do not reach (an earlier +1.8 estimate implied 217 and was not stable), so that comparison stays undecided: the equivalence test at 3.3 points does not conclude equivalence either (Section 4.4). The far location needs about 8 per family for 8.4 points, close to our six; φ = 0.80 and 0.95 need one or two per family for 30 and 64 points. Spreads rest on six seeds, so these are rough: the strong-shortcut conclusions are not limited by seed count, the far-location one is near the limit, and the weak-shortcut one is limited by it.
// src: n = (1.96 + 0.84)^2 (SD_cnn^2 + SD_diff^2) / difference^2 with SD 8.0 and 1.1 and difference 4.5 (full), 8.1 and 0.7 and 8.4 (far); outputs/analysis/diff_seeds/pooled.csv

*Refit caveats.* DFR is last-layer refitting on group-balanced data. The group-balanced ensemble is a linear analogue on frozen latents; its hidden-group version infers groups from cross-validated errors, not as To et al. @to2026shift do, and it was not run with diffusion; group-balanced training of the diffusion classifier was run afterwards (Section 4.6). The last-layer refit uses five random half splits of one validation set; 79 of 130 chosen values of C (61%) sit at the grid maximum (grid not extended); some refits over-correct (down to −3.4). For the regularised arms it ran only at φ = 0.95, draw 0 (two to four seeds per arm), with ranges, not bootstrap intervals.

== Deviations from the analysis plan

The study followed a frozen research plan and a statistical analysis plan with dated amendments; confirmatory here means declared before the run, never pre-registered. For this paper, these planned analyses or outcomes were changed, replaced or not reported.

- *Primary outcomes.* The plan named four primary outcomes with Holm correction: the gap, localisation AUROC, the bias attribution ratio and the reliance correlation, with worst-group accuracy also primary in the research plan. This paper reports the gap and worst-group accuracy; the explanation outcomes were redefined after a first two-seed look (post hoc) and are reported in a companion paper @eddine2026audit, which shares the data, trained models and run table with this one. No Holm correction across the four was applied; Holm is used only over the seven CNN arms, and secondary outcomes carry no Benjamini-Hochberg control.
- *Headline model across cells.* The plan's mixed model with a cell random intercept and a family-by-correlation term (with a subject-clustered GEE companion), the Bayesian twin with a ±2-point region of practical equivalence under three priors, and logistic dose-response slopes per family were run once on 17 Nov, on draw 0 with one to four seeds per cell. They were not rerun on the final runs and are not reported. They were replaced by per-cell gaps, the difference in differences and the two-level bootstrap. Equivalence uses the 3.3-point margin fixed on 17 Nov, not the ±2-point region.
- *Grid screen, phase diagram and Stage B.* The adaptive second stage and the phase diagram were not run; the bias-type, effect-size and second-VAE comparisons were not run because those data were not available. Only one bias type at two locations was studied.
- *Controls.* The placebo-bias and forced-shortcut (φ about 0.99) controls, and the rule that a metric moving in a negative control is dropped, were not run. Matched no-bias controls are the negative control. Calibration on conflicting data (expected calibration error) was not computed.
- *CNN arms.* Each arm was to have its own matched no-bias control, and an arm counts as adequate only if that control reaches 80% accuracy; the raw-volume arms have none, so adequacy is not shown. The strongest-arm rule of 14 Nov was withdrawn on 15 Nov before the remaining arms were read; seeds 2 and 3 of the pair arms were a data-dependent extension.
- *Diffusion augmentation arm.* Declared core on 15 Nov, with its own matched control; one run and its control exist (Appendix A.16), so the like-for-like comparison was not done.
- *Seed counts.* The plan asked for 5 to 10 CNN seeds and 2 to 3 diffusion seeds per cell. On 17 Nov this was cut to what the GPU quota allowed; later amendments added seeds and draws, giving the counts in @tab:runs.
- *Declared but not run.* Of the cells declared on 4 and 5 Dec: diffusion balanced training at φ = 0.80 on draws 1 and 2 (one of two seeds each was run), plain diffusion at φ = 0.80 draw 0 seeds 1 to 3 and draw 2 seed 1, plain diffusion no-bias controls at 738 subjects seeds 2 and 3, and seeds 2 and 3 of the balanced CNN arm without early stopping (biased and control). The training-budget ladder of 8 Dec was withdrawn the same day; no run produced data.
- *Post hoc additions.* The last-layer refit of the CNN, the readout refit and balanced training of both families, the regularised balanced CNN, the rare-group experiment, the latent classifiers and the noise-band reweighting were added after earlier results had been seen. Each was declared in a dated amendment before its own runs, and each is labelled post hoc in the text.
- *Checks added while writing.* Two-level intervals of CNN minus diffusion under the two sensitivity checkpoint rules (Appendix A.5) and the comparison of $E$ with the scan difference (Section 3.2) were computed from stored outputs after all results had been seen. Neither was declared in advance.
// src: docs/analysis-plan.md (Primary outcomes; Analyses 2 to 7; Controls; amendments 14 Nov items 5 and 6, 15 Nov items 1 and 3, 17 Nov seed counts, 17 Nov XAI metrics, 17 Nov R2 and R7, 22 Nov item 2, 3 Dec, 4 Dec, 5 Dec, 8 Dec and its withdrawal); docs/DEVIATIONS.md D1 to D7; outputs/analysis/stats_real.md (17 Nov, draw 0); run counts from outputs/kaggle/account-b/ladder_v14/ladder/ladder_runs.csv

== Code, data and reproducibility

*Assets.* The code, run table and result tables are public at #link("https://github.com/HoussemDs/shortcut-twins"). Checkpoints, latents, saved maps and most per-subject predictions are too large for it and are available from the author on request. The run table outputs/manifest.csv, built by scripts/build_manifest.py, lists every training and evaluation with a usable flag (26 base-arm and 22 regularised-arm checkpoints for the refit, plus the later control checkpoints, are kept by the author). The repository names the SimBA release and the MONAI brain VAE checkpoint. docs/REPRODUCE.md gives the md5 hashes of the split files, the VAE weights and every training-subset list, sha256 hashes of key result files (taken before account names were replaced by labels in the public copy), the library versions recorded in every run summary (Python 3.13.16, PyTorch 2.11.0, MONAI 1.6.1, NumPy 2.1.3, SciPy 1.16.3) and the kernels that produced each output. The Typst source of this paper names the result file behind every table. The figures are rebuilt by five plotting scripts in scripts/ (make_paper_figures, make_figs_22nov, make_fig_ladder, make_hero_figures and make_brain_figures) from saved result files; the brain figures also read test scans from the SimBA release. In kaggle/, the independent check kernel recomputes the reported gaps from raw predictions (Appendix A.8) and the leak check kernel checks the latent files for overlap; tests/ holds 55 unit tests in 16 files, mainly known-answer tests of the explanation metrics, twin invariance, equivalence, erasure and Monte Carlo convergence.

*Not pinned or not covered.* The Kaggle kernels ran on copies of the code without git, so their logs carry no commit hash, the public repository was set up after the runs, and the Kaggle dataset version numbers were not recorded. requirements.txt lists older versions (PyTorch 2.4.1, MONAI 1.3.2) than those that ran, and the refit kernel installed scikit-learn and nibabel without a version. The training loop, the refit, the matched-validation subset, the balanced sampler and the two bootstraps have no unit tests, and the tables were typed by hand from the result files. The automatically built outputs/analysis/bootstrap_summary.md groups diffusion runs without their training protocol, so its diffusion rows mix plain and group-balanced runs; no number in this paper is taken from those rows.
// src: docs/REPRODUCE.md (data table lines 10 to 18, 22 Nov additions: software versions, md5 and sha256 lists, git_commit no-git, dataset versions not recorded); requirements.txt; kaggle/dfr_kernel.py line 202 (pip install monai==1.6.1 nibabel scikit-learn); tests/ (16 files, 55 test functions); outputs/analysis/bootstrap_summary.md far_bias rows (seed 0 +11.8 against +24.4 in diff_seeds/per_run.csv)
