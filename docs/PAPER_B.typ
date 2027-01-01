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
  #text(size: 17pt, weight: "bold")[Do Explanation Maps Show Shortcut Use? An Audit against No-Bias Control Models in Synthetic 3D Brain MRI]
  #v(8pt)
  #text(size: 12pt)[Houssem Eddine]
  #v(4pt)
  #v(8pt)
]
#v(6pt)

#block(inset: (x: 1.2cm))[
  #set text(size: 9.5pt)
  *Abstract.* Explanation maps are often read as evidence that a medical image classifier uses a shortcut, but this is rarely tested against ground truth. We test it on SimBA, a synthetic 3D brain MRI benchmark where every test subject exists with and without a morphological bias. The bias-free twin shows where the bias is and how much each subject's score changes when it is removed (the reliance $R$; its mean in standard deviations of the twin margins is the _twin shift_). We explain a latent diffusion classifier by an exact decomposition of its score, and two 3D convolutional networks by integrated gradients and Grad-CAM, and compare each map with model-free baselines, another subject's map and matched models that never saw the bias. For the diffusion classifier with a bias next to the disease region, the maps localise the bias far better than model-free baselines (AUROC 0.95 to 0.98) and correlate with each subject's reliance. Yet models that never saw the bias give maps that localise it about as well at the original bias strength and correlate at least as strongly (pooled partial Spearman over six seeds 0.62, against 0.53), so at that strength these metrics do not show use. At the strongest bias and at a second bias location some map metrics do separate the two, and some CNN maps also do; these explanation results are descriptive and depend on analysis choices. The twin shift against no-bias models, which needs no map but does need bias-free twins, separated biased from control models in every audited cell.
]
// src (abstract numbers): AUROC 0.95 to 0.98 = range over all biased near runs in outputs/kaggle/account-b/xai-tables/xai_tables/summary.csv and outputs/analysis/xai_cpu/controls/summary.md (Table 3); 0.60 to 0.70 and 0.51 to 0.74 from outputs/analysis/xai_cpu/report_v10/control_partial.csv, partial_multi.csv, association_mechanism.csv (E rows); pooled 0.62 and 0.53 from pooled4dec/pooled/xai_six_seeds.csv

= Introduction

Shortcut learning is the use of features that correlate with the label in the training data but do not cause it. It is a known failure mode of medical image classifiers @stanley2024simba @stanley2025spie. Labels of the bias group, which would let a developer measure or remove a shortcut, are rarely available in clinical data. So shortcuts are in practice looked for with saliency and attribution maps, and a map that highlights a suspicious region is read as evidence that the model uses it.

*The gap.* Explanations are usually judged by agreement with a known or plausible region, but whether agreement shows that a model uses the region has rarely been tested against ground truth @arun2021saliency @adebayo2022spurious @clark2024xaitris. Ground-truth benchmarks exist @clark2024xaitris @ozseker2026llift @arras2022clevrxai, but they give a region and no per-subject measure of how much the model relies on it. A map can also agree with the region for reasons that have nothing to do with use, for example because the region is where the population of images differs.

*This paper.* The SimBA benchmark @stanley2024simba, on which we build, provides both pieces. Every test subject exists with and without the bias, so the bias-free twin gives the exact bias region and, for each subject, how much the decision changes when the bias is removed. We train a latent diffusion classifier and two 3D convolutional neural networks (CNNs) with and without the bias, measure their reliance through the twins (Section 3.4), and ask whether explanation maps reveal it. Planned analyses that were changed, replaced or not reported are listed in Appendix A.10. A companion paper @eddine2026reliance studies how much the two families rely on the bias; the two papers share the data, trained models, run table, study-design figure and worked-example figures. Terms and abbreviations are listed in Appendix A.9.

*Main message.* The headline result is negative. For the diffusion classifier, with the bias next to the disease region at its original strength, a model that never saw the shortcut produces almost the same map as a model that uses it, and that map scores as well. We audit models trained at two bias strengths and two bias locations (Section 3.1) and ask three research questions (RQ).

#figure(image("paper_fig/h2_audit.svg", width: 100%), caption: [*A model that never saw the shortcut produces almost the same explanation map.* Latent diffusion classifier, near location, original bias strength. (a) Means over the 68 bias-conflicting test subjects, drawn on one example subject: the bias support E (left), and the absolute attribution of a model trained with the bias (middle) and of one trained without it (right), one training seed each, on one shared colour scale. Cyan: 25% of the peak of mean E. The bottom row enlarges the boxed region. Both maps also put much of their attribution outside the outline. (b) Six training seeds per group (dots; bar: mean). Localisation AUROC and the partial Spearman correlation between signed attribution mass in E and reliance R (given the size of E) do not separate the groups. The twin shift, which uses no map, does, although by a small margin (lowest value with the bias 0.227, highest without it 0.210). Maps are computed on the 8 mm blocks of the VAE latent grid and drawn upsampled, so their placement on the anatomy is approximate.]) <fig:hero>

- *RQ1.* Does localisation of the bias region show that a model uses it, judged against model-free baselines, another subject's map and models trained without the bias? _Mostly not (Sections 4.2 and 4.3)._
- *RQ2.* Does the per-subject association between attribution and reliance show that a model uses the bias? _Not for the diffusion classifier at the original strength of the near location; at φ = 0.95 it is higher in biased models (Sections 4.3 and 4.4)._
- *RQ3.* Do the answers depend on the model family, the bias location and the grid on which maps are compared? _Yes for the bias location (Section 4.5); an exploratory post hoc arm suggests that they also depend on the model (Section 4.6)._

*Main findings.*

- Diffusion maps localise the bias far better than model-free baselines, but another subject's map does almost as well.
- At the near location and original strength, diffusion models never trained with the bias localise it as well and show a similar association with reliance. At φ = 0.95 the biased maps carry clearly more mass in the bias region (about 1.4 times) and their association is somewhat higher (0.70 to 0.74 against 0.60 to 0.65), much higher against a support taken from the scans (post hoc), while the controls still localise the bias almost as well.
- For a CNN on raw volumes, integrated gradients localise the bias less in models trained without it, but Grad-CAM does not separate them at the full training split, and the control association has no stable sign (exploratory: two biased seeds per cell, Table 2).
- At a second bias location (post hoc), localisation separates biased from control diffusion models, but the association with reliance does not over six seeds; this withdraws an earlier two-seed reading.
- In every audited cell the twin shift of the biased models lies above the null level of matched no-bias models.
- Exploratory: a CNN on the diffusion latent grid shows the association in biased models but not in its controls at the near location (post hoc, four seeds per arm).

*What is new.* Compared with the closest work, this paper adds three things.

- *Per-subject causal ground truth for explanations.* Benchmarks such as XAI-TRIS @clark2024xaitris, label-informed feature transfer for brain MRI @ozseker2026llift and CLEVR-XAI @arras2022clevrxai give a ground-truth region. Here every subject also has a measured reliance, so an explanation can be checked against how much the decision actually depends on the bias.
- *Matched no-bias models and another subject's map as controls for the localisation and association metrics,* with group-wise and covariate-adjusted statistics and a specification curve. These controls are what show that localisation and association appear without the bias.
- *A ground-truth audit of a diffusion classifier.* Favero et al. @favero2025cond explain diffusion classifiers without a ground-truth audit. We audit the exact decomposition of a diffusion classifier's score by voxel and noise level next to integrated gradients and Grad-CAM of a raw-volume 3D CNN and integrated gradients of a CNN on the same latent grid, at two bias locations, and report a six-seed replication that withdraws a two-seed finding.

*What was fixed in advance.* The analyses fall into three tiers, also marked in @tab:runs.

- _Primary, fixed before any map was computed:_ the twin-based ground truth, the training and checkpoint rules, the CNN subject subset and the near-location audit (two seeds per cell).
- _Post hoc:_ the far-location diffusion audit, added after the first audit. Its seeds 2 to 5, and seeds 2 to 5 at the near full split, were declared before launch.
- _Post hoc and exploratory:_ a CNN on the diffusion latent grid and a far-location audit of the raw-volume CNN. They are summarised in Section 4.6 and kept out of the headline claims.

In every tier the explanation metrics were chosen after a first look at two seeds, so every explanation result is a descriptive estimate, not a confirmatory test. The gap comparisons of Table 1 carry bootstrap intervals and are the inferential part; twin shifts are reported as ranges over runs, and all explanation-metric comparisons are descriptive.

= Related work

*SimBA and its twins.* SimBA is synthetic brain MRI with controllable morphological bias and subject-paired counterfactuals, introduced in @stanley2023framework @stanley2024simba. It has been used to study shortcut learning in a diffusion classifier @stanley2025spie and where a CNN encodes bias @stanley2025encoding, and has served as ground truth for counterfactual generators @stanley2025tea. A later extension covers user-defined causal structures @libertscott2026scar. Counterfactual invariance @veitch2021invariance is the formal counterpart of the twin shift used here.

*Evaluating explanations.* Benchmarks exist for synthetic images @clark2024xaitris, semi-synthetic brain MRI with placed lesions @ozseker2026llift and synthetic visual question answering with ground-truth masks @arras2022clevrxai. Related work proposed saliency trust criteria for medical imaging @arun2021saliency, questioned whether explanations detect spurious features @adebayo2022spurious, and meta-evaluated explanation metrics @hedstrom2023metaquantus. Others found that explanations follow feature salience rather than informativeness @clark2026salience, evaluated brain MRI maps against a known ground truth for which image modality matters @jin2022evaluating, and argued that plausibility to people is a poor criterion @jin2023stop.

*Diffusion classifiers and their explanations.* Generative classifiers have been proposed as more robust because they model the whole image distribution @li2023diffclf @li2025generative. Diffusion classifiers in medical imaging also offer difference-map explanations @favero2025cond, and self-explanatory diffusion classifiers exist for fundus images @ahsan2026retcond. Diffusion models also generate counterfactuals that detect and remove shortcuts of other classifiers @weng2024fastdime @jeanneret2022dime, and shortcut use has been measured by counterfactual analysis @vigneshwaran2026shortcut.

*Closest work.* Favero et al. @favero2025cond explain diffusion classifiers without a ground-truth audit. Vigneshwaran et al. @vigneshwaran2026shortcut measure how much a classifier uses a shortcut by counterfactual analysis. As far as we can tell, they do not audit explanation maps against per-subject reliance or against matched no-bias models, and they do not study diffusion classifiers. Apart from the original SimBA study (counterfactual set used at group level only), we know of no work that audits explanations of a diffusion classifier and a CNN against per-subject reliance.

= Data, models and statistics

== Data and bias strength

*Images.* SimBA generates synthetic T1-weighted brain MRI by deforming an atlas template with subject effects, a disease effect and, optionally, a bias effect @stanley2024simba. The disease effect is a morphological deformation of the left insular cortex @stanley2025spie. We use the published _near\_bias_ split: the bias is a morphological deformation of the left putamen, close to the disease region. The same subjects exist without the bias (the _no\_bias_ split, which provides the twins). The release has 1005 training, 498 validation and 499 test subjects (volumes zero-padded from 173 × 211 × 155 to 176 × 216 × 160).

*Bias strength φ.* φ is the correlation between bias label and class in training. In the full training split the bias label agrees with the class for 72% of subjects, so φ = 0.43. A stronger shortcut comes from subsampling the training rows to φ = 0.95 (738 subjects, 97.6% aligned). We used three random _draws_ (different random subsamples); a _seed_ changes the training randomness on the same subsample.

*Bias location.* A second bias location is the published _far\_bias_ split: the bias sits at a different brain location (full split, 1005 training subjects). Matched no-bias controls, models of the same family trained on the same rows without the bias, exist for every audited cell. Because the _no\_bias_ split is shared, the near and far controls are the same no-bias models, scored on the near or the far images.

#figure(image("paper_fig/x0_bias_locations.svg", width: 100%), caption: [*The two bias locations, on the same subject.* Coronal slices without the bias, with it, and the exact difference of the two scans, for the near location (top, next to the disease region) and the far location (bottom). The inset enlarges the boxed region; both rows use the same difference scale (−250 to 250 intensity units). R marks the subject's right.]) <fig:locations>
// src: scripts/make_brain_figures.py x0_locations (raw scans, data/simba_jamia2024 zips)

*Test groups.* _Conflicting_ test subjects pair class and bias the opposite way to the training data, the bias on a class-0 subject or no bias on a class-1 subject (136 of 499). The _gap_ is the accuracy on aligned minus conflicting test subjects, in points. _Bias subjects_ are the 248 test subjects that carry the bias (68 conflicting, 180 aligned). The CNN maps were computed on 272 test subjects fixed in advance, 135 of them with the bias; the CNN control maps cover 80 of these (@tab:runs). Pooled values are compared only within a subject set.
// src: counted from outputs/kaggle/account-a/xai-g2/outputs/xai_cnn_ctrl_full_s0/cnn_maps.npz and account-b/xai2-s0/outputs/xai_cnn_full_s0/cnn_maps.npz (bias subjects by class)

== Twins, twin shift and bias support

*Reliance and twin shift.* For a test subject with the bias, the paired twin is the same subject without it (@fig:design; worked example in Appendix A.1, @fig:twin and @fig:locations). Let $m$ be the decision margin of a classifier, the evidence for class 1: for the CNN the logit difference, for the diffusion classifier the difference of the two class-conditional errors. The subject-level _reliance_ is $R = m("own") - m("twin")$. The _twin shift_ is the mean of $R$ over bias subjects divided by the standard deviation (SD) of the twin margins. It is thus in units of each model's own twin-margin spread (in figures, $R$ is also shown divided by the SD of the twin margins). A cross-family ratio is only a rough guide, because the null levels (CNN 0.01 to 0.06, diffusion 0.15 to 0.21, Section 3.4) differ and come from different subject sets.

*Null level and placebo.* The twin shift of a matched control on the same biased images is the null level. It is not zero, because the twin differs from the own image by more than the bias (VAE re-encoding, Section 3.3), so matched controls provide the reference. The _placebo region_, $E$ mirrored across the midline, checks that a shift is not a generic image change.

*Bias support $E$.* For the diffusion classifier and the latent CNN, $E$ is the squared difference between the own and twin latents, summed over channels. For the raw-volume CNN it is the squared difference of the z-scored own and twin volumes summed over each 8 × 8 × 8 voxel block, which gives the same grid (its maps are pooled the same way). Blocks above 25% of the subject-wise peak form the support mask. The mask has a median of 11 blocks (of 11,880) for diffusion and 32 for the CNN. The raw-volume support is therefore larger and less lateralised: the exact support has 3.2 times more mass than its mirror image, against 10.8 for the latent support. So CNN and diffusion localisation numbers are not comparable. The VAE also mixes neighbouring voxels, so the latent support matches the anatomy only approximately: across the 68 conflicting bias subjects it correlates 0.48 (near) and 0.44 (far) with the squared image-twin difference of the scans averaged over the same blocks (post hoc; Section 4.3 rescores the maps against a support taken from the scans). We use $E$ for the map, the support mask for its thresholded blocks, and, as a covariate, the size of $E$ (its total amplitude over the grid); $E_"in"$ is the amplitude inside the mask.
// src: src/xai/cnn_maps.py block_energy, src/xai/run_cnn.py (bias_energy); kaggle/lcnn_xai_kernel.py (latent bias_energy); outputs/analysis/xai_cpu/baselines/summary.csv ORACLE rows (mass_over_mirror 3.1941, 10.8366)

#figure(image("paper_fig/f1_design.svg", width: 100%), caption: [*Study design.* Every biased test image is scored by the same trained classifier as its bias-free twin. The twin shift measures reliance on the bias, and $E$ marks where the bias changes the input of the explained model (the latents, as drawn, or the volumes for the raw-volume CNN). Training strength is varied by subsampling the training rows, and conflicting test subjects reverse the training correlation.]) <fig:design>

== Models

*Latent diffusion classifier.* A pretrained brain variational autoencoder (VAE, a MONAI model) maps each volume to a 3 × 22 × 27 × 20 latent. A class-conditional 3D UNet (base width 32, with a null label) is trained with a v-prediction loss on $x_t = cos(pi t / 2) x_0 + sin(pi t / 2) epsilon$ for 20,000 steps (AdamW, learning rate $10^(-4)$, weight decay $10^(-2)$, EMA (exponential moving average of weights) 0.999, global batch 16, 200 warm-up steps, label dropout 0.1). A test image is classified zero-shot @li2023diffclf. We use 64 stratified noise levels in $[0.02, 0.98]$, with noise shared across classes (and between an image and its twin). The class score is the mean squared v-error, and the prediction is the class with the lowest error (half-precision, fp16, autocast). The final EMA step is used for every cell, with no selection. Twin shifts of biased models average three scorer noise seeds (seeds of the random noise added at test time); those of diffusion controls use noise seed 0 (they agree to 0.01).

*CNN.* A 3D ResNet-18 on raw volumes: z-scored volumes, batch 8 (4 micro-batches of 2), AdamW (learning rate $10^(-4)$, weight decay $10^(-4)$), one warm-up epoch, a cosine schedule and at most 12 epochs. Early stopping (patience 4, at least 6 epochs) uses a _matched_ validation set: the validation subjects subsampled to the bias-label agreement of the training cell, so that checkpoint selection carries no anti-shortcut information. Nothing is tuned on conflicting or counterfactual test subjects.

*Latent CNN.* A narrow 3D ResNet (MONAI, widths 16, 32, 64, 128) trained on the frozen VAE latents of the same subjects with the same matched validation rule. For this audit it was trained with four seeds and a matched no-bias control per cell, so that it can be explained on the same grid as the diffusion maps (Section 4.6). It has its own optimiser, so it is not an ablation of the diffusion model.

== Reliance of the audited models

*Table 1 shows that every audited cell contains models that use the bias.* An audit of explanations needs models that are known to use the bias and models that are known not to. In every audited cell the biased models have a positive gap and a twin shift above the null level of their matched controls. The controls have a gap near −2 points, close to an oracle that uses only the disease effect (accuracy 85.2%, gap near −2). The far diffusion controls are the near controls scored on the far images (Section 3.1). There their twin shift spreads more than on the near images, from −0.40 to 0.44 over the six models, against 0.85 to 0.98 for the biased far models, so every biased model is above every control. These control values were tabulated post hoc from the saved maps of the far-location audit. Run notes and per-seed values are in Appendix A.2, and the latent CNN reaches the same pattern (Appendix A.7).

#figure(table(columns: (auto, auto, auto, auto, auto, auto), align: (left, left, right, right, right, right),
  table.header[Model family][Cell][Gap (points)][Gap minus control gap][Twin shift (SD)][Null level (SD)],
  [*Diffusion*], [Near, full], [+7.6], [+9.9 [6.4, 13.9]], [0.23 to 0.26], [0.15 to 0.21],
  [], [Near, φ = 0.95], [+24.8], [+26.7 [19.9, 33.7]], [0.72 to 0.77], [0.15 to 0.21],
  [], [Far, full], [+24.1], [+26.3 [19.9, 32.9]], [0.85 to 0.98], [−0.40 to 0.44],
  [*Raw CNN*], [Near, full], [+12.1], [+13.2 [9.4, 17.4]], [0.12 to 0.60], [0.01 to 0.06],
  [], [Near, φ = 0.95], [+89.2], [+90.5 [83.8, 97.3]], [2.2 to 3.9], [0.01 to 0.06],
  [], [Far, full], [+15.6], [+16.7 [12.5, 21.1]], [0.37 to 1.12], [0.00 to 0.03], table.hline(stroke: 0.8pt)),
  caption: [*In every audited cell the biased models rely on the bias above the null level of their no-bias controls.* Gap: mean over runs. Gap minus control gap: on the same test subjects, with a 95% bootstrap interval over the 499 test subjects. Twin shift: range over runs. Null level: twin shift of the matched no-bias models; far diffusion controls are scored on the far images (tabulated post hoc).]) <tab:context>

*Runs per cell.* The audit grew in stages, so run counts differ between cells (@tab:runs): two seeds per cell first, then six for the diffusion near full split and far location (declared before launch), and four per arm for the post hoc latent CNN. Explanation intervals resample subjects and condition on the trained models. So a cell with two seeds says little about seed-to-seed variation, and the contrasts that rest on six seeds are the diffusion contrasts at the near full split and the far location. Comparisons across cells or families use different run and subject counts and are descriptive.

#figure(table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, left, left, right, right, right, right),
  table.header[Model family][Cell][Status][Reliance runs][Localisation maps][Association maps][Bias subjects mapped],
  [*Diffusion*], [Near, full], [Primary (seeds 2 to 5 post hoc)], [6], [6 / 6], [6 / 6], [248],
  [], [Near, φ = 0.95], [Primary], [4 (3 draws)], [4 / 4], [4 / 4], [248],
  [], [Far, full], [Post hoc], [6], [6 / 6], [6 / 6], [248],
  [*Raw CNN*], [Near, full], [Primary], [6], [2 / 1], [2 / 2], [135 / 80],
  [], [Near, φ = 0.95], [Primary], [8 (3 draws)], [2 / 1], [2 / 4], [135 / 80],
  [], [Far, full], [Exploratory], [6], [4 / 4], [–], [135 / 80],
  [*Latent CNN*], [Near, full], [Exploratory], [4], [4 / 4], [4 / 4], [248],
  [], [Near, φ = 0.95], [Exploratory], [4 (draw 0)], [4 / 4], [4 / 4], [248],
  [], [Far, full], [Exploratory], [4], [4 / 4], [4 / 4], [248], table.hline(stroke: 0.8pt)),
  caption: [*Runs per cell.* Status: tier of Section 1 (post hoc: added after the first audit; exploratory: post hoc and kept out of the headline claims). Reliance runs: biased models behind @tab:context (control gaps: ten models per family). Maps: biased / matched no-bias models whose maps were audited for localisation or for the association; a dash means not reported. Bias subjects, for biased / control maps: 248 (68 conflicting, 180 aligned), 135 (68 and 67), 80 (the first 80 of the 135 in file order; 46 and 34). The raw-CNN controls of the φ = 0.95 cell are trained at the φ = 0.95 subset size.]) <tab:runs>
// src: outputs/analysis/xai_cpu/controls/summary.md (CNN localisation controls: ctrl_full_s0 and ctrl_n740_s0 only; six CNN controls with association: report_v10/control_partial.csv ctrl_full_s0, s1, ctrl_n740_s0 to s3; diffusion controls); subject counts from outputs/kaggle/account-a/xai-g2/outputs/xai_cnn_ctrl_full_s0/cnn_maps.npz and account-b/xai2-s0/outputs/xai_cnn_full_s0/cnn_maps.npz

== Statistics of the explanation audit

*Grid.* All maps are compared on the 22 × 27 × 20 latent grid, using brain blocks only. Rank-based metrics use averaged ranks for ties.

*Explanation metrics.* Localisation is scored by AUROC, the area under the receiver operating characteristic (ROC) curve of the map against the bias support $E$. The other two metrics are attribution mass in $E$ (the share of the map's total absolute attribution inside the brain that falls in the support mask) and signed mass in $E$ (the sum of signed attribution there). The _association with reliance_ is the Spearman correlation between a subject's signed mass and its reliance, partialled on the size of $E$ (and, in a second model, on class, anatomy and disease effect), with subject-bootstrap intervals.

*Chosen post hoc.* The three primary explanation metrics and every later addition were chosen after inspecting two seeds. They are descriptive estimates with intervals, not tests, and we report no Holm-adjusted p-values although the plan named them (Appendix A.10).

*Attribution methods.* For the CNN we use integrated gradients (IG) from a zero baseline with 16 steps (midpoint rule, fp16 with loss scaling), sum-pooled over 8 × 8 × 8 voxel blocks so that completeness is kept. We also use Grad-CAM (gradient-weighted class activation mapping). Our Grad-CAM is signed (not rectified, unlike the standard method) and computed at the last residual stage, a grid of about 6 × 7 × 5, then upsampled trilinearly to the latent grid, so its maps are coarse. The diffusion classifier uses the exact decomposition of Section 4.1.

*Completeness residual.* This is the gap between summed attributions and the output difference, relative to that difference. Its median is 0.3 to 1.0% for the raw CNN at the near location (all 272 mapped subjects per model) and 0.4 to 3.1% for the latent CNN. For single subjects whose output difference is near zero it can exceed the difference itself (Appendix A.7).
// src: scripts/xai_metrics.py subject_metrics (mass = abs in mask / abs total over brain blocks; signedmass = signed sum in mask); src/xai/cnn_maps.py (integrated_gradients, grad_cam); src/xai/run_cnn.py; residuals (near biased medians 0.31, 0.32, 0.79, 0.96%) recomputed from resid_own and delta_own in outputs/kaggle/*/xai2-s*/outputs/xai_cnn_*/cnn_maps.npz; outputs/analysis/lcnn_xai/extras.md (median_rel_resid); scripts/xai_metrics.py (auroc, ties averaged)

*Intervals.* Unless stated otherwise, intervals of explanation metrics are percentile bootstraps over the bias subjects, conditional on the trained models. The reliance intervals of @tab:context resample all 499 test subjects. For the far-location contrasts we also report one shared bootstrap over subjects and seeds (Appendix A.5); it estimates run variance and is not a test.
// src: outputs/analysis/two_level/24nov_six_pairs/

= Results

== Maps and sanity checks

*The diffusion maps are exact and the CNN maps nearly complete.* The diffusion score decomposes exactly into differences in denoising error per voxel and noise-level band. So the map is complete by construction (maximum deviation below $10^(-8)$ from the scorer on real checkpoints). The CNN is explained with IG (median completeness residual 0.3 to 1.0%, the share of the score change the map does not account for) and Grad-CAM. Maps cover 248 diffusion and 135 CNN bias subjects. The first audit mapped two seeds per cell at φ = 0.43 and 0.95; @tab:runs lists all mapped runs. Ground truth is the twin, which gives $R$ and $E$ (Section 3.2).

*Sanity checks pass, but patching does not show that the ranking is faithful.* Two standard checks (Appendix A.3) suggest that the maps depend on the trained weights and point at blocks that change the score. Re-initialising every CNN layer, from the output down to the first, drops the similarity of the IG map to 0.04 to 0.11. Patching the most relevant blocks with the twin's moves the score toward the twin far more than a random order does. But patching the least relevant blocks first recovers about as much in most cells. So patching shows that high-magnitude blocks matter, not that the ranking of a map is faithful, and neither check settles whether the association with reliance (Section 4.4) reflects use.

== Localisation as a population pattern (RQ1)

@fig:baselines shows that the maps localise the bias far above model-free baselines, but that another subject's map does as well. Appendix A.4 lists the values (@tab:locvalues).

#figure(image("paper_fig/f6_baselines.svg", width: 100%), caption: [*Maps and another subject's map localise the bias support similarly, far above model-free baselines.* (a) AUROC for the support mask, (b) share of attribution inside $E$, (c) that share over the share in the mirror image of $E$. Dots: runs (circles φ = 0.95, triangles full split); ticks: run mean; 248 diffusion or 135 CNN bias subjects.]) <fig:baselines>

*Baselines.* The maps localise the bias much better than maps that ignore the model. The diffusion map reaches an AUROC of 0.95 to 0.98 over all biased near runs (0.96 to 0.98 over the four runs of the first audit, @tab:locvalues), against 0.50 to 0.69 for model-free maps (smoothed random, constant, latent magnitude, local variance). The CNN maps lie in between, and gradient magnitude is below chance.

*Another subject's map.* Most of the localisation is a population pattern, not a property of the subject. Another subject's map, evaluated on this subject's support, reaches AUROC 0.90 to 0.96, and for the CNN it equals the subject's own map in AUROC and mass. For diffusion at φ = 0.95 the own map carries 0.088 of its mass in $E$ against 0.068 for another subject's, so only a modest part of the localisation is subject-specific.

*Mirror ratio.* The ratio of mass in $E$ to mass in its mirror image does not discriminate either. Another subject's map, a model trained without the bias and the exact support itself all reach ratios as high as the diffusion map. The ratio reflects the left-right asymmetry of the population pattern and does not show tracking of the bias.

*Blind test.* A permutation test asks whether the 12 most attributed blocks of the average map over the 68 conflicting subjects fall in the bias region more often than 12 randomly placed blocks. At the full split the no-bias diffusion models pass it as often as the biased ones. At φ = 0.95 it separates them, descriptively: all four biased diffusion runs reach an overlap of 0.42 against 0.00 to 0.17 for their controls. A map restricted to the low-noise bands, however, finds the bias in every control too (@tab:blind). We therefore do not read the φ = 0.95 blind-test separation as evidence of bias use.
// src: outputs/analysis/xai_cpu/baselines/blind_detection.json (native rows, 18 runs)

== Localisation without the bias (RQ1)

*@tab:ctrlmaps shows that diffusion models trained without the bias localise it as well as biased ones at the near location.* At the full split, over six seeds each, the control maps localise at least as well as the biased ones (AUROC 0.960 to 0.968 against 0.951 to 0.965). At φ = 0.95 the biased maps carry about 1.4 times more mass in $E$, so a part of the localisation does reflect use. But most of it is present in a model that never saw the bias, and at the full split the control maps even put more mass in $E$ (0.059 to 0.065 against 0.048 to 0.054). At the far location the controls localise it less (Section 4.5).

#figure(image("paper_fig/f5_brains.svg", width: 100%), caption: [*Biased and no-bias diffusion maps look alike.* Mean absolute attribution over the 68 conflicting bias subjects at the strongest near bias (φ = 0.95, seed 0), on slices through the centre of the bias support, drawn on one example subject. Left to right: bias support (cyan) and disease region (orange); diffusion classifier trained with the bias and without it; CNN integrated gradients with and without it. Each model family has one colour scale. The maps live on 8 mm blocks, so their placement on the anatomy is approximate.]) <fig:brains>
// src: scripts/make_brain_figures.py f5_brains

#figure(table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, left, right, right, right, right, right),
  table.header[Cell][Training][Runs][AUROC][Mass in $E$][Mirror ratio][Density ratio],
  [*Near, full*], [With bias], [6], [0.951 to 0.965], [0.048 to 0.054], [9.1 to 10.2], [1.0 to 1.1],
  [], [No bias], [6], [0.960 to 0.968], [0.059 to 0.065], [9.7 to 14.2], [1.3 to 1.4],
  [*Near, φ = 0.95*], [With bias], [4], [0.976 to 0.982], [0.087 to 0.093], [8.5 to 9.5], [2.2 to 2.3],
  [], [No bias], [4], [0.960 to 0.970], [0.062 to 0.064], [9.9 to 14.4], [1.3 to 1.5],
  [*Far, full*], [With bias], [6], [0.960 to 0.972], [0.056 to 0.065], [9.1 to 10.0], [1.7 to 1.9],
  [], [No bias], [6], [0.892 to 0.931], [0.029 to 0.039], [3.7 to 4.9], [0.9 to 1.3], table.hline(stroke: 0.8pt)),
  caption: [*Diffusion maps of no-bias models localise the near bias as well, the far bias less well.* Ranges over runs on the same biased images. The far no-bias models are the near no-bias models scored on the far images. Density ratio: attribution density in $E$ over that in the atlas disease region. Run details in Appendix A.4.]) <tab:ctrlmaps>
// src: outputs/kaggle/account-b/xai-tables/xai_tables/summary.csv (model:native rows, diff_full_s0-1, full_s2-5, ctrl_full_s0-5); outputs/analysis/xai_cpu/controls/summary.md and baselines/summary.csv (φ = 0.95 rows); account-a/xai-tables-far/xai_tables/summary.csv (far_full_s0-5, farctrl_full_s0-5; dens_ratio_E_over_D far biased 1.70 to 1.91, far controls 0.86 to 1.28)

*The definition of the support matters (post hoc).* $E$ is computed on the latents, the diffusion classifier's own input. As a check we rescored the same diffusion maps against a support taken from the scans: blocks above 25% of the peak squared image-twin difference (scripts/check\_image\_support.py). Localisation is then weaker for every model. At the near full split AUROC is 0.84 to 0.86 with the bias and 0.87 to 0.88 without it, against 0.95 to 0.97 on the latent support, and the conclusion is unchanged: the controls localise the bias at least as well, and the associations overlap (0.24 to 0.39 with the bias, 0.24 to 0.49 without). At φ = 0.95 the check sharpens the contrast, with an association of 0.82 to 0.87 with the bias against 0.27 to 0.49 without it. At the far location the biased maps still localise better (0.81 to 0.83 against 0.76 to 0.80), by a smaller margin, and the associations still overlap.
// src: outputs/analysis/xai_cpu/image_support/runs.csv (model:native rows)

*The twin shift does separate them.* Scored on the same biased images, a matched no-bias diffusion model has a twin shift of 0.15 to 0.21 SD, while the biased models shift 0.72 to 0.77 SD at φ = 0.95 (@tab:context; Appendix A.2, @fig:controls). The twin shift separates biased from control models at both locations (far diffusion: 0.85 to 0.98 SD against −0.40 to 0.44). Localisation alone therefore cannot show that a model uses the bias; the twin shift can.

*Control CNNs.* For the raw-volume CNN the answer depends on the attribution method. Localisation maps exist for one control CNN per cell. With integrated gradients they still localise the bias above chance, but less than the biased CNNs (@tab:cnnctrl). With Grad-CAM the full-split control comes close to the biased model (0.79 against 0.81). So for one of the two CNN methods localisation is also weak evidence of use.
// src: outputs/analysis/xai_cpu/controls/summary.md (model:ig and model:gradcam rows, 80 common subjects)

== Association with reliance (RQ2)

*For diffusion at the near location, the association with reliance is as large in models trained without the bias.* The best-powered comparison is the near full split with six seeds per arm. There, given the size of $E$, the association is 0.53 in the biased models and 0.62 in the controls, a difference of −0.09 [−0.17, −0.01] (one bootstrap over subjects and seeds). In the first audit's runs (@tab:assoc), the controls span 0.60 to 0.70 and the biased models 0.51 to 0.74, so a value in this range is not by itself evidence of use. Raw-volume CNN controls show it less and with no stable sign. The checks below qualify this result and do not replace it.
// src: outputs/kaggle/account-b/pooled4dec/pooled/xai_six_seeds.csv (partial rho (E_total), pooled: near_biased 0.533, near_ctrl 0.624, C2 -0.091 [subjects and seeds -0.173, -0.011])

#figure(table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, left, right, right, right, right, right),
  table.header[Model, cell][Training (runs)][All bias subjects][Aligned only][Conflicting only][Plus class, anatomy, disease][Another subject's map],
  [*Diffusion, near full*], [With bias (2)], [0.51 to 0.62], [0.74 to 0.80], [0.00 to 0.13], [0.17 to 0.34], [0.34 to 0.35],
  [], [No bias (2)], [0.65 to 0.70], [0.82 to 0.84], [−0.25 to 0.12], [0.32 to 0.35], [0.41 to 0.42],
  [*Diffusion, near φ = 0.95*], [With bias (4)], [0.70 to 0.74], [0.80 to 0.82], [0.06 to 0.23], [0.07 to 0.15], [0.35 to 0.37],
  [], [No bias (4)], [0.60 to 0.65], [0.76 to 0.83], [−0.22 to 0.01], [0.25 to 0.36], [0.33 to 0.47],
  [*Raw CNN, near full*], [With bias (2)], [0.31 to 0.47], [0.03 to 0.06], [0.54 to 0.86], [0.06 to 0.36], [−0.11 to 0.09],
  [], [No bias (2)], [−0.43 to 0.21], [−0.41 to 0.09], [−0.24 to 0.17], [−0.24 to −0.22], [−0.15 to 0.30],
  [*Raw CNN, near φ = 0.95*], [With bias (2)], [0.49 to 0.61], [0.64 to 0.74], [0.07 to 0.49], [0.47 to 0.59], [0.42 to 0.48],
  [], [No bias (4)], [−0.17 to 0.28], [0.10 to 0.18], [−0.20 to 0.37], [0.00 to 0.33], [0.10 to 0.41], table.hline(stroke: 0.8pt)),
  caption: [*The association with reliance is as large in no-bias diffusion models as in biased ones.* Partial Spearman correlation of signed attribution mass in $E$ with reliance $R$, range over runs. All columns adjust for the size of $E$. Seeds 0 and 1 at the near full split; the six-seed pooled values are in the text. For the biased diffusion models at φ = 0.95 the group and covariate columns cover the two seeds of draw 0 only. CNN rows use the 80 CNN-subset subjects (raw-CNN controls of the φ = 0.95 cell are trained at its subset size). Subject sets in Appendix A.6.]) <tab:assoc>
// src: outputs/analysis/xai_cpu/report_v10/control_partial.csv (diffusion controls, all CNN rows, 80 subjects); partial_multi.csv (diffusion biased seeds 0, 1 signedmass rows: E, E+label+S+D, conflicting, aligned); association_mechanism.csv (base and other subject's map rows, incl. diff_r095_d1_s0 0.702 / 0.374, diff_r095_d2_s0 0.735 / 0.358)

*Adjusting for the size of $E$ matters.* Reliance grows with the size of the bias region, especially for diffusion (Spearman 0.86 to 0.88). So every association is partialled on the size of $E$. The size of $E$ is fixed by the image pair before any model sees it (it is the bias amplitude, the same for every model), so it is not a model-dependent mediator; still, it is affected by the bias, and adjusting for it may remove part of a real association. We therefore do not read the adjusted values as unbiased effects; the separation question is answered by comparing biased and matched no-bias models under the same adjustment.
// src: outputs/analysis/xai/xai_report.md ("Like-for-like" and "R vs E" tables)

*The association depends on the subject group* (@fig:partial). For diffusion it is strong in aligned subjects and near zero in conflicting subjects, where the intervals include zero; per-subject points are in @fig:scatter. For the CNN the pattern is reversed at the full split and differs by seed at φ = 0.95 (Appendix A.6).

#figure(image("paper_fig/f7_partial_groups.svg", width: 100%), caption: [*The association with reliance depends on the covariate set and the subject group.* Partial Spearman correlation of signed mass in $E$ with reliance $R$ (a: φ = 0.95, b: full split), 95% subject-bootstrap intervals, two seeds each. Diffusion blue, CNN orange; grey diamonds: no-bias diffusion; hollow diamonds: no-bias CNN.]) <fig:partial>

*Covariates shrink it.* Aligned and conflicting subjects also differ in class. When class, anatomy and disease effect are also controlled, the diffusion association falls to 0.07 to 0.34. Adjustment may over-adjust, because $E$ is itself computed from anatomy, so we report both as bounds.

*The controls carry a similar association.* The reliance of the diffusion controls is near zero (spread 1.6 $times$ 10$""^(-4)$ in score units), yet it still correlates with the signed mass. So the association is also present without the bias and does not by itself indicate use; at φ = 0.95 it is higher in the biased models (0.70 to 0.74 against 0.60 to 0.65, ranges over runs, no interval). The six CNN controls show it less and without a stable sign. Some reach a weak positive value (up to 0.28), so they do not show a zero association either. With six controls on 80 subjects, this contrast is specific to these models and does not establish a difference between the families.

*Not a mechanical artefact.* The diffusion association is not explained by the one mechanical explanation we tested, that the signed mass is part of the subject's own score (Appendix A.6).

*Partly a population pattern.* Another subject's map reproduces a large share of it (@tab:assoc), so much of it comes from where and how large the support is. The rest is subject-specific, still present without the bias, and unexplained. One untested candidate is that any model, trained with the bias or not, responds to the image difference between a subject and its twin inside $E$. That difference includes VAE re-encoding differences, so the model's attribution there would track its own $R$.

*Unstable across seeds.* The association also depends on analysis choices and is not stable across training seeds (Appendix A.6), so subject-level audits describe a trained model and say little about the method. On the same 135 subjects the intervals of the two families overlap in every cell, so no family difference is resolved.

== A second bias location (RQ3)

*@tab:far shows that at the far location localisation separates biased from control diffusion models, but the association with reliance does not.* The audit was added after the first audit (post hoc). It uses six seeds and six matched no-bias controls on the same _far\_bias_ images; the controls are the near controls scored on the far images (details in Appendix A.5).

#figure(table(columns: (auto, auto, auto, auto), align: (left, right, right, right),
  table.header[Biased minus control][Far][Near][Far minus near],
  [Localisation AUROC], [+0.060 [+0.048, +0.070]], [−0.004 [−0.010, +0.002]], [+0.064 [+0.050, +0.076]],
  [Association given $E$], [+0.13 [−0.20, +0.47]], [−0.09 [−0.17, −0.01]], [+0.22 [−0.12, +0.58]], table.hline(stroke: 0.8pt)),
  caption: [*At the far location localisation separates biased from no-bias diffusion models; the association does not.* Six seeds per arm and location; the six controls are the same no-bias models at both locations. 95% intervals from one bootstrap over subjects and seeds.]) <tab:far>
// src: outputs/kaggle/account-b/pooled4dec/pooled/xai_six_seeds.csv (mean native|auroc_0.25 pooled: C1 0.06 [0.048, 0.07], C2 -0.004 [-0.01, 0.002], C3 0.064 [0.05, 0.076])

*Localisation.* Unlike at the near location, the far controls localise the bias less than the biased models (@tab:ctrlmaps). Pooled, AUROC is higher in biased models by +0.060 [+0.048, +0.070]. At the near location the difference is −0.004 [−0.010, +0.002]. The controls are still far above the model-free baselines, so localisation alone does not show use at either location. But at the far location it separates models that saw the bias from models that did not. This rests on one split.
// src: outputs/kaggle/account-b/xai-tables/xai_tables/summary.csv and account-a/xai-tables-far/xai_tables/summary.csv (model:native, far_full_s0-5, farctrl_full_s0-5)

*The far-location association does not hold over six seeds.* With the first two seeds the association separated the biased models from the controls (+0.45 [+0.26, +0.61], subject bootstrap). Over six seeds the difference is +0.13 [−0.20, +0.47], and three of the six seeds are negative. Every other covariate set also gives an interval that includes zero. We therefore withdraw the two-seed reading that the association separates biased from control diffusion models at the far location. Because the controls are the same models at both locations, the far contrast also depends on how the controls behave on far images: their association is lower there than on near images (−0.49 [−0.82, −0.09]).
// src: outputs/kaggle/account-b/pooled4dec/pooled/xai_six_seeds.csv (partial rho (E_total), pooled, C4 control far - control near -0.486 [subjects and seeds -0.816, -0.086])

== Post hoc arms (exploratory)

*Two exploratory arms were added after the first audit.* Neither enters the headline claims; Appendices A.5 and A.7 give the details.

*A CNN on the same latent grid.* To compare the families on one grid, we audited the latent CNN (four seeds, biased and matched no-bias control per cell) with the same 248 bias subjects, support, brain mask and metric code as the diffusion maps. Its localisation is not specific to use at the near full split either. But its association with reliance separates biased from control models there (+0.44 [0.28, 0.62]), where the diffusion association does not. This suggests that whether the association indicates use may depend on the audited model. With four seeds per arm this is a description, not a test (@tab:lcnn).

*The raw-volume CNN at the far location.* Integrated gradients localise the far bias better in each of the four biased CNNs than in its matched control (Appendix A.5). This is above the baselines but not by much, not clearly better than another subject's map, and seed variance is not in the intervals. It also depends on how the support is defined: against a support taken from the unnormalised scans the biased models' AUROC is 0.52, still above their controls at 0.30 (post hoc, different subject sets). It does not show that the prediction uses the bias.
// src: outputs/analysis/lcnn_xai/

= Discussion

*Localisation and association are weak evidence of use.* For the diffusion classifier at the near location, the maps localise the bias and track each subject's reliance. But another subject's map localises it almost as well, and at the original strength models never trained with the bias do both as well. Only at the strong bias do the biased maps carry clearly more mass in the bias region and correlate more with reliance. An audit that compared these maps only with model-free baselines would have read them as evidence of use, which the controls do not support.

*The CNN results are mixed.* Raw-volume CNNs trained without the bias localise it less with integrated gradients, but not clearly with Grad-CAM. Their association with reliance is smaller and has no stable sign. The localisation result rests on two control models and the association on six, all on 80 subjects, so we claim neither that the families differ nor which family's explanations are better.

*The answer depends on location, and perhaps on the model.* At the far location localisation separates biased from control diffusion models, while the association does not over six seeds. The exploratory latent CNN shows the association in biased models but not in controls at the near location. These are results about the audited models, not fixed properties of a family. Why the two locations differ was not tested; that the near bias lies close to the disease region is a hypothesis only.

*The twin shift separates biased from control models.* In every audited cell the twin shift of the biased models lies above the null level of matched no-bias models, for diffusion at the full split by a small margin (lowest biased value 0.227, highest control 0.210). It is the quantity the maps are audited against, not a competing method.

*What the twin shift can and cannot do.* The twin shift is reliance by definition. It is the ground-truth quantity of this audit, not a competing explanation method, so it is no surprise that it separates the models. It also needs bias-free twins, which clinical data do not have; there it would need generated counterfactuals or interventions @weng2024fastdime @jeanneret2022dime @vigneshwaran2026shortcut. So the practical message is not to replace maps by twin shifts in the clinic. It is to validate an explanation method on benchmarks with twins and matched no-bias models before its maps are trusted as evidence of use.

*Relation to other work.* Our findings agree with work showing that explanations follow feature salience rather than informativeness @clark2026salience, and that popular methods often do not beat simple baselines on ground-truth benchmarks @clark2024xaitris.

*Why this matters without group labels.* Both model families relied on the bias whenever it was present in training (@tab:context). Bias-group labels are rarely available. Where they are missing, explanation maps are the usual tool, and the results here say how far they can be trusted.

*Recommendations for explanation audits.*

- Report another subject's map and a model trained without the bias as baselines.
- Report group-wise estimates with covariate adjustment.
- Base claims about use on counterfactual quantities such as the twin shift, with the null level of matched no-bias models.
- Compare causal patching with the reverse order, not only a random one. The mirror-image placebo region and a placement-permutation test did not discriminate here (Appendix A.4).
- Check claims from two seeds with more: the far-location association here did not survive four more seeds.

= Limitations

- *Seeds and runs.* The explanation results are estimates and descriptions, not tests, and the metrics and later analyses were chosen after a first look (post hoc). Run counts differ by cell (@tab:runs): six diffusion seeds at the near full split and the far location, two seeds plus two draw replicates at φ = 0.95, two raw-CNN seeds per near cell with six CNN controls on 80 subjects (localisation maps for two of them), and four latent-CNN seeds per arm. Subject-level audits are not stable across seeds (Section 4.4), and inference is conditional on the trained models.
- *Precision.* A float32 audit of the half-precision diffusion maps (48 validation subjects) shows little change (median rank correlation 0.98; Appendix A.8).
- *Sanity checks.* They are limited to parameter randomisation (one re-initialised UNet, one cascade per CNN) and causal patching at the near location. There is no label-randomisation check and no deletion or insertion benchmark across methods. The reverse patching order recovers about as much as the map's order in most cells. Several planned primary outcomes and analyses were changed, replaced or not reported; Appendix A.10 lists them.
- *Far location.* We audited the diffusion classifier (six seeds, six controls), a latent CNN (four seeds, four controls; one architecture, integrated gradients with a baseline, worst-subject completeness residual larger than the score change) and the raw-volume CNN (four of six seeds, with four matched controls, those of seeds 2 and 3 added later). Patching curves are uninformative for the controls there.
- *Bias support and the VAE.* SimBA deformations do not correspond to controlled volume changes and carry no explicit causal model @libertscott2026scar. So we define the support per subject from the difference between the image and its twin, on the latent grid, which matches the anatomy only approximately (Section 3.2); localisation values change with this choice (Section 4.3). The VAE keeps only about 66% of the bias amplitude (reconstruction check on 36 sampled subjects, 25 with the bias; error 84 against a disease effect of 44 and 87 against a bias effect of 71, failing a criterion we fixed in advance). Latent-space statements therefore describe the bias as the latent pipeline sees it, not the bias in the raw image. This loss does not undo the main comparison: the diffusion classifier and the latent CNN see only the latents, their $R$ and $E$ are measured on those same latents, and biased and no-bias models are compared on identical images. The biased diffusion models still shift above the null level (@tab:context), so enough of the bias survives encoding to be used. The raw-volume CNN does not pass through the VAE.
- *Scope.* One bias type (a morphological deformation) at two locations (left putamen, and the _far\_bias_ split) on synthetic data, with no patients and no clinical claim. Subject anatomy in SimBA varies along one scalar, and every test subject has a training subject of almost identical anatomy. So "subject-disjoint" is nominal, and the "anatomy" covariate of the association is that scalar. Whether the twin-based measure transfers to clinical data with hidden bias, as in @to2026shift, is untested.
// src: docs/REPRODUCE.md known limitations item 1
- *Code and data.* Public at #link("https://github.com/HoussemDs/shortcut-twins"): all analysis code, the table of runs and the result tables (Appendix A.11 lists the assets). Saved maps, checkpoints and most per-subject predictions are available from the author on request. The repository names the SimBA release and the MONAI brain VAE checkpoint with md5 hashes. Not pinned: no commit hash or Kaggle dataset version is recorded in the run logs, the pinned requirements file lists older library versions than the runs used, and runs are not bit-reproducible (fp16 autocast, non-deterministic cuDNN).

= Conclusion

For the diffusion classifier with the bias next to the disease region at its original strength, localisation of the bias and its association with reliance also appear in models trained without the bias, so they are weak evidence of use. At the far location, audited post hoc, localisation does separate the two while the association does not over six seeds, so the verdict of an explanation audit depends on where the bias sits. An exploratory post hoc audit of a CNN on the same latent grid suggests that the answer may also depend on the audited model. Explanation methods should therefore be validated against twin-based reliance, with matched no-bias models, before their maps are read as evidence of use. Seed counts were limited, so we report estimates conditional on the trained models.

*Acknowledgements.* We thank Emma Stanley, Nils Forkert and Matthias Wilms for the SimBA benchmark and for the study of shortcut learning in a diffusion-based classifier on which this work builds directly. The paired bias and no-bias data made our questions possible: the twins give, for every subject, the exact bias region and the reliance against which we audit explanation maps. Our work is not a replication, because architectures and protocols differ. Any errors in this work, and in our reading of the original, are ours.

*Author contributions.* H.E. conceived and designed the study, wrote the code, ran all experiments and analyses, and wrote the manuscript.

#bibliography("refs_short.bib", style: "ieee")

= Appendix

This appendix holds supporting detail: a worked example of the twins, reliance details, the sanity checks, localisation and control details, the far-location details, the sensitivity of the association, the latent CNN, the noise bands with the float16 check, the terms used (section numbers refer to this paper and A.n to appendix subsections), the deviations from the analysis plan and the code and data assets.

== Worked example: one subject, its twin and the bias locations

@fig:twin shows one subject, its twin (same image, no bias) and the decision margins of the biased-trained and the matched no-bias model. @fig:locations shows the subject without the bias and with the bias at the near and far location.

== Reliance of the audited models: details

*Runs behind @tab:context.* Diffusion and CNN at the full split and the far location: one draw, 6 seeds each. At φ = 0.95: three draws, 4 runs (diffusion) and 8 runs (CNN). The diffusion twin shift at φ = 0.95 in @tab:context is over 3 runs (one per draw); the gap over 4. The second draw-0 model was scored with twin images in the explanation runs, so @fig:controls shows all four, inside the same range. CNN twin shifts at φ = 0.95 are ranges over 8 checkpoints. The gap minus control gap is the gap of the biased cell minus the gap of the matched no-bias model on the same test subjects (difference in differences).

*Null levels.* The diffusion control twin shift of 0.15 to 0.21 uses near-location images; the far values (−0.40 to 0.44) use the far images. The CNN control twin shift comes from the explanation runs (six models, 80-subject subset), on which the biased CNNs shift 0.31 to 0.34 SD (full split) and 2.8 to 3.3 SD (φ = 0.95). The far CNN control shift is that of the four audited controls (Appendix A.5).

*Control gaps.* Diffusion −2.4 over ten controls (individual models −1.5 to −3.3); CNN −1.3 over ten controls.

*Twin shift by run* (@fig:controls). Biased diffusion models shift 0.24 to 0.26 SD at the full split for the audited seeds 0 and 1 (0.23 to 0.26 over all six seeds, each above each of the six full-split controls, 0.15 to 0.21) and 0.72 to 0.77 at φ = 0.95 (3.4 to 5 times the control values); two further draws replicate the latter (0.72, 0.76). Raw-volume CNN controls have a twin shift of 0.01 to 0.06 SD (six models, 80 subjects each), against 0.31 and 0.34 for the biased CNN on the same 80-subject subset at the full split and 2.8 and 3.3 at φ = 0.95.
// src: outputs/analysis/xai_cpu/controls/summary.md (control twin shift)

#figure(image("paper_fig/x1_twin_triplet.svg", width: 100%), caption: [*One subject, its twin and the decision margins.* (a) Scan with the bias, its bias-free twin and their difference, in three views. (b) Decision margins of the model trained with the bias and of the matched no-bias model, for scan and twin, in SD of the twin margins (higher: more evidence for class 1); $R$ is the scan margin minus the twin margin. The subject was chosen by rule: the conflicting bias subject with median diffusion reliance at φ = 0.95.]) <fig:twin>


#figure(image("paper_fig/f4_controls.svg", width: 82%), caption: [*Biased and no-bias diffusion models differ in twin shift.* Twin shift of diffusion models trained with the bias (blue) and matched models trained without it (grey), scored on the same biased test images (draw d, seed s). Grey bars give the null level.]) <fig:controls>

== Sanity checks

Two sanity checks of the explainable-AI (XAI) maps were run on the near-location maps (two seeds per cell).

*Parameter randomisation* (cascading re-initialisation from the output layer down, brain blocks only; one random seed; the sanity IG uses 8 steps). With every layer down to the first re-initialised, the similarity (rank correlation) to the original map drops to 0.04 to 0.11 for IG and −0.14 to −0.10 for Grad-CAM, so both depend on trained weights. Re-initialising only the final layer leaves IG similar (0.36 to 0.94), as expected for a random linear head. For the diffusion classifier, one fully re-initialised denoising UNet gave −0.03 to −0.04 in four saved comparisons, all from one network. The diffusion randomisation is a single comparison, so we claim no difference between the families.
// src: src/xai/cnn_maps.py (_CASCADE, randomize_); src/xai/run_cnn.py (sanity block, steps // 2)

*Causal patching* replaces the $k$ most relevant latent blocks by those of the twin and measures the share of score change recovered. At φ = 0.95, 128 blocks (about 1% of the grid) recover 0.48 (diffusion map), 0.61 (IG) and 0.65 (Grad-CAM), against 0.01 for a random order; at the full split recovery is 0.13 to 0.30. Diffusion patching uses 32 of 64 noise pairs and the subject sets differ, so no family difference is claimed.

*Reverse order.* The patching runs also stored the reverse order: least relevant (most negative) blocks first. @tab:reverse compares the two orders as recovery area over 2 to 128 blocks (mean over 135 bias subjects); a random order gives −0.015 to 0.004. Only IG at φ = 0.95 clearly beats its reverse in both seeds. In the other cells the result differs between seeds or the two orders are close, so patching shows that blocks of large attribution matter, not that the sign or ranking of the map is faithful.
// src: outputs/analysis/xai/{diffusion,cnn}_*_per_subject.csv (patch|*:morf_signed|recovery, patch|*:lerf_signed|recovery, patch|random|recovery; scripts/xai_metrics.py recovery); seeds checked against cnn_cnn_full_s0/s1, cnn_cnn_r095_d0_s0/s1, diffusion_diff_full_s0/s1, diffusion_diff_r095_d0_s0/s1 per_subject.csv

#figure(table(columns: (auto, auto, auto, auto), align: (left, left, right, right),
  table.header[Map][Cell][Seed 0: most / least first][Seed 1: most / least first],
  [*Diffusion*], [Full], [0.069 / 0.091], [0.081 / 0.033],
  [], [φ = 0.95], [0.118 / 0.109], [0.204 / −0.174],
  [*CNN IG*], [Full], [0.055 / 0.075], [0.090 / 0.068],
  [], [φ = 0.95], [0.41 / 0.03], [0.23 / 0.02], table.hline(stroke: 0.8pt)),
  caption: [*Patching the least relevant blocks first often recovers about as much as the most relevant first; only IG at φ = 0.95 is clearly better in both seeds.* Recovery area over 2 to 128 patched blocks, mean over 135 bias subjects.]) <tab:reverse>

The maps depend on the weights, and patching the blocks they rank first moves the score toward the twin more than a random order does, though in most cells not more than the reverse order. Without matched no-bias controls for this patching (and with controls recovering as much in the latent CNN, Appendix A.7), this does not show that the models use these blocks, nor whether the association with reliance (Section 4.4) reflects use.

== Localisation and control comparisons

*Values of @fig:baselines.* @tab:locvalues lists the localisation metrics by map. AUROC and mass depend on support size (median 11 blocks for diffusion, 32 for the CNN) and are not comparable across families. The figure shows runs as dots, the range as bars and the run mean as ticks.

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, right),
  table.header[Kind of map][Map][AUROC][Mass in $E$ (φ = 0.95; full)][Mirror ratio],
  [*Model maps*], [Diffusion map], [0.96 to 0.98], [0.088; 0.054], [8.5 to 10],
  [], [CNN IG], [0.89 to 0.92], [–], [0.94 to 1.48],
  [], [CNN Grad-CAM], [0.79 to 0.86], [–], [0.96 to 1.85],
  [*Baselines*], [Another subject's map, diffusion], [0.93 to 0.96], [0.068; 0.042], [8.6 to 10.3],
  [], [Another subject's map, CNN], [0.90 to 0.92], [–], [0.95 to 1.44],
  [], [No-bias diffusion model], [–], [–], [9.7 to 14.4],
  [], [Exact support $E$, latent], [–], [–], [10.8],
  [], [Exact support $E$, raw volume], [–], [–], [3.2],
  [], [Model-free maps], [0.50 to 0.69], [–], [–],
  [], [Gradient magnitude, diffusion], [0.22], [–], [–],
  [], [Gradient magnitude, CNN], [0.35], [–], [–], table.hline(stroke: 0.8pt)),
  caption: [*Localisation of the bias support by map (values of @fig:baselines).* Ranges over the four runs of the first audit (seeds 0 and 1 at the full split and at φ = 0.95, draw 0); the six-seed diffusion values and the no-bias diffusion AUROC and mass are in @tab:ctrlmaps. Mirror ratio: mass in $E$ over mass in its mirror image. Model-free maps: smoothed random, constant, latent magnitude, local variance. A dash means not listed here.]) <tab:locvalues>
// src: outputs/analysis/xai_cpu/baselines/summary.csv (base:shuffled_subject auroc diffusion 0.9346 to 0.9604, CNN 0.8967 to 0.9156, CNN mass_over_mirror 0.9495 to 1.4396; base:grad_mag; ORACLE rows)

*Runs of @tab:ctrlmaps.* Near full: seeds 0 to 5 (seeds 2 to 5 added later, declared before launch). φ = 0.95: seeds 0 and 1 of draw 0 and one seed of draws 1 and 2. Far: seeds 0 to 5 and six matched controls. The density ratio is the attribution density in $E$ over that in the atlas region of the disease. Rounded, the near diffusion AUROC is 0.95 to 0.97 for six biased seeds against 0.96 to 0.97 for six controls at the full split, and 0.98 against 0.96 to 0.97 at φ = 0.95.

*Blind test* (@tab:blind). Overlap is the share of the 12 most attributed blocks of the mean map over the conflicting subjects that fall inside the support; $p$ is from the permutation over random block placements. The diffusion map finds the bias region at φ = 0.95 (overlap 0.42, $p$ ≤ 0.002 in all four runs) and so does CNN IG. At the full split detection is weak (overlap 0.00 to 0.08, one of 12 blocks; nominal $p$ between 0.04 and 1 for diffusion and CNN IG). The low-noise band map finds the bias in every control. Both CNN IG controls (46 conflicting subjects) reach 0.08, as high as the better of the two biased full-split CNNs.
// src: outputs/analysis/xai_cpu/baselines/blind_detection.json (native rows, 18 runs; low band rows; diffusion r095 native p_perm 0.0, 0.0012, 0.0, 0.0 with 867 placements)

#figure(table(columns: (auto, auto, auto, auto), align: (left, left, right, right),
  table.header[Map][Cell][With bias: overlap ($p$)][No bias: overlap ($p$)],
  [*Diffusion*], [Full], [0.00 to 0.08], [0.08, 0.08 (0.04)],
  [], [φ = 0.95], [0.42 in all four (≤ 0.002)], [0.08, 0.08, 0.17, 0.00],
  [*Diffusion, low noise*], [φ = 0.95], [0.25 to 0.50], [0.25 to 0.50 (≤ 0.004)],
  [*CNN IG*], [Full], [0.00 and 0.08], [0.08 (0.03 to 0.04)],
  [], [φ = 0.95], [0.25 to 0.33 (≤ 0.004)], [0.08 (0.03 to 0.04)], table.hline(stroke: 0.8pt)),
  caption: [*The blind test separates biased from no-bias diffusion models only at φ = 0.95, and not with the low-noise band map.* Overlap of the 12 most attributed blocks of the mean conflicting-subject map with the support; one value per run where listed.]) <tab:blind>

*Control CNNs* (@tab:cnnctrl). On the 80 common subjects, integrated gradients of the two control CNNs with localisation maps (one at the full split, one at the φ = 0.95 size; one model each) have 1.3 to 1.9 times less mass in $E$ than the biased models. With Grad-CAM the controls come close to the biased models in AUROC and mass.
// src: outputs/analysis/xai_cpu/controls/summary.md (model:ig and model:gradcam rows, 80 common subjects; IG mass 0.028 vs 0.021 and 0.032 vs 0.017; IG auroc_diff +0.152 [0.144, 0.159] and +0.302 [0.285, 0.319])

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, right),
  table.header[Attribution][Cell][AUROC, with / without bias][Difference][Mass in $E$, with / without bias],
  [*IG*], [Full], [0.90 / 0.75], [+0.152 [+0.144, +0.159]], [0.028 / 0.021],
  [], [φ = 0.95 size], [0.92 / 0.62], [+0.302 [+0.285, +0.319]], [0.032 / 0.017],
  [*Grad-CAM*], [Full], [0.81 / 0.79], [+0.026 [−0.004, +0.056]], [0.026 / 0.024],
  [], [φ = 0.95 size], [0.78 / 0.73], [+0.055 [+0.022, +0.086]], [0.027 / 0.019], table.hline(stroke: 0.8pt)),
  caption: [*No-bias raw-volume CNNs localise the bias less with IG, but close to the biased models with Grad-CAM.* One biased and one control model per cell, 80 common bias subjects; difference with 95% subject-bootstrap interval.]) <tab:cnnctrl>


#figure(image("paper_fig/a3_subjects.svg", width: 100%), caption: [*Three conflicting bias subjects at the 25th, 50th and 75th percentile of reliance.* Subjects were chosen by rule from those common to the CNN subset (φ = 0.95, seed 0). Columns: exact difference of scan and twin; diffusion map of the model trained with the bias and of the no-bias model; CNN integrated gradients of the biased model; diffusion map of another subject. Diffusion maps share a scale within each row; the CNN has its own. Row labels give the subject's reliance $R$ in SD of the twin margins, with the value of the no-bias model in brackets.]) <fig:subjects>

*Further checks.* @fig:brains and @fig:subjects show maps of biased and control models. Three further checks, declared before they were run and computed on the same saved maps, mostly do not separate biased from control models either (two seeds or one model per cell; descriptive).

- _Placement permutation._ The mass in the support is compared with 500 random translations of the support inside the brain (z-score). Biased diffusion models reach 4.57 and 4.40 at the full split and 7.53 to 8.24 at φ = 0.95, but their controls on the same images reach 5.34 and 5.50 (full split) and 5.50 to 5.72 (φ = 0.95 size). For CNN IG the biased models reach 3.21 to 4.22 and the two controls 3.77 and 5.28 (80 subjects). So the test is passed as easily without the bias.
- _Mirror ratio of the CNN._ CNN maps carry about as much mass in the mirror image of $E$ as in $E$ (@tab:locvalues; controls IG 1.01 and 1.75, Grad-CAM 2.24 and 2.55), against 8.5 to 10.2 for diffusion. The raw-volume exact support itself has a ratio of only 3.2 (Section 3.2).
- _Blind test by map type._ The full diffusion map separates biased from control models at φ = 0.95; the low-noise band map does not (@tab:blind).
// src: outputs/analysis/xai_cpu/baselines/summary.csv (z_place_any, mass_over_mirror; scripts/xai_baselines.py N_PLACE = 500); outputs/analysis/xai_cpu/baselines/blind_detection.json

== Far-location details

*Diffusion, six seeds.* Seeds 2 to 5 were added after the first two had been analysed (declared before launch, same settings and subjects). The biased maps localise far above a smoothed random map (AUROC 0.50) and latent magnitude (0.64); localisation values are in @tab:ctrlmaps. The pooled association contrast of @tab:far has a subject-only interval of [−0.04, +0.28]. By seed, biased minus control is +0.40, +0.49, −0.36, −0.42, −0.06 and +0.74. Other covariate sets give −0.17 to +0.10, and every interval over subjects and seeds includes zero. At the near location the biased models reach 0.53 and the controls 0.62. Randomising the diffusion UNet leaves a median absolute rank correlation of 0.07 with the original far map (near: signed median −0.03 to −0.04), both near zero.
// src: outputs/kaggle/account-a/xai-tables-far/xai_tables/summary.csv

*Raw-volume CNN (exploratory; four biased seeds and four matched controls).* We audited the raw-volume 3D ResNet-18 at the far location with IG. The four far-biased seeds were mapped on the full subset of 135 fixed in advance, the four matched no-bias controls on 80 subjects, and comparisons use the 80 they share. The controls for seeds 2 and 3 were added after the first two pairs had been analysed.

- *IG, biased against control.* IG localises the bias support better in every biased model than in its control (AUROC 0.69, 0.70, 0.71 and 0.62 against 0.48, 0.46, 0.49 and 0.52; pooled 0.68 against 0.49, paired difference +0.19, 95% interval [+0.18, +0.20], subject bootstrap). The share of attribution in $E$ is 0.036 against 0.022 pooled (mirror ratio 1.8 against 1.2), but in seed 3 the share does not differ from its control (0.026 against 0.026). Grad-CAM points the same way pooled (0.60 against 0.32, +0.28 [+0.27, +0.29]), with seed 3 near chance for both models.
- *Against diffusion and baselines.* The CNN maps localise far less sharply than the diffusion maps (AUROC 0.96 to 0.97 over six seeds); simple model-free maps reach 0.49 to 0.63. On the full 135-subject subset, IG AUROC is only 0.01 to 0.02 above another subject's map (0.61 to 0.70) in every biased seed and, in seed 3, below the gradient-magnitude baseline (0.62 against 0.63). So the far-location localisation is not clearly better than the population pattern; Grad-CAM is not stable.
- *Twin shift.* 0.36, 1.04, 0.69 and 0.55 SD for the biased CNNs against 0.03, 0.00, 0.02 and 0.03 for the controls.

Localisation separates models that saw the bias from those that did not; it does not show that the prediction uses it. Subject intervals exclude seed variance.

*Withdrawn two-seed association contrast (history; superseded by the six-seed result of Section 4.5).* With seeds 0 and 1, given the size of $E$, the association separated the biased models (partial Spearman 0.27 and 0.42) from the controls (−0.13 and −0.07). The difference was +0.45 [+0.26, +0.61] (subject bootstrap), against −0.11 [−0.18, −0.06] at the near full split, a difference in differences of +0.56 [+0.37, +0.72]; the shared two-level intervals in @tab:twolevelfar are wider. Over six seeds the difference is +0.13 [−0.20, +0.47].

*Sensitivity to the adjustment (post hoc, first two seeds; superseded, kept as history).* Reliance $R$ tracks the bias amplitude inside the support, $E_"in"$ (rank correlation 0.82 to 0.88 in six of eight runs, 0.48 and 0.79 in the far controls). Adjusting for $E_"in"$ alone, the far association difference (biased minus control) falls to +0.14 [0.00, +0.28], while its difference in differences against the near location stays +0.27 [+0.12, +0.44]. Adjusting for amplitude inside and outside the support gives +0.44 [+0.29, +0.59]. At the near location the controls keep an association of 0.56 to 0.72 after either adjustment. With six seeds the $E_"in"$-only difference is −0.17 [−0.44, +0.10] (subjects and seeds), so none of these two-seed contrasts holds. @tab:twolevelfar repeats these contrasts with one shared bootstrap. Why the locations differ was not tested (the near bias lies close to the disease region: a hypothesis only).

#figure(table(columns: (auto, auto, auto), align: (left, right, right),
  table.header[Adjusted for][Biased minus control][Difference in differences],
  [$E$ only], [+0.45 [+0.23, +0.65]], [+0.56 [+0.30, +0.78]],
  [$E_"in"$ only], [+0.14 [−0.07, +0.34]], [+0.27 [+0.02, +0.52]],
  [Plus covariates], [+0.41 [+0.16, +0.64]], [+0.47 [+0.18, +0.75]], table.hline(stroke: 0.8pt)),
  caption: [*Far-location association with reliance, first two seeds (superseded).* Diffusion, two seeds per group, 248 bias subjects; 95% intervals from one shared bootstrap over subjects and seeds (2000 replicates). Plus covariates adds class, anatomy and disease effect. Over six seeds the $E$-only difference is +0.13 [−0.20, +0.47].]) <tab:twolevelfar>
// src: outputs/analysis/two_level/24nov_six_pairs/two_level_gap_twin.md (far adjustment block)

== Association with reliance: sensitivity

*Columns of @tab:assoc.* Every column is adjusted for the size of $E$. Aligned only and Conflicting only: subject groups. Plus class, anatomy, disease adds these covariates (all covariates). Another subject's map: mass of another subject's map in this subject's support (mean of 20 random pairings), given $E$. CNN rows use the 80 CNN-subset subjects, so they differ from the all-subject values in @fig:partial and from the 135-subject CNN values below (given $E$ 0.34 to 0.63, all covariates 0.16 to 0.54).

*Seed values and groups.* Given the size of $E$, the signed attribution mass correlates with reliance (seeds 0 and 1) at 0.62 and 0.51 at the full split and 0.74 and 0.71 at φ = 0.95 for diffusion (all 248 bias subjects). For diffusion the association is 0.74 to 0.82 in aligned subjects (n = 180) and 0.00 to 0.23 in conflicting subjects (n = 68), where the intervals include zero. For the CNN the pattern is reversed at the full split (conflicting 0.66 and 0.86, aligned 0.09 and 0.08, on the 135-subject set) and differs by seed at φ = 0.95 (conflicting 0.01 and 0.55, aligned 0.79 and 0.60). Groups in @fig:partial: conflicting 68 subjects for diffusion and for the CNN, aligned 180 (diffusion) and 67 (CNN). With all covariates the CNN association is 0.16 to 0.54 (signed mass, seeds 0 and 1, 135 subjects). Reliance tracks the size of $E$ much less for the CNN (Spearman 0.15 to 0.59) than for diffusion (0.86 to 0.88).

*Same subjects for both families* (@tab:samesubj). On the 135 CNN subjects the intervals of diffusion and CNN IG overlap in every cell.
// src: outputs/analysis/xai/xai_report.md ("Like-for-like" and "R vs E" tables)

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, right),
  table.header[Cell][Seed][Diffusion, 135 subjects][CNN IG, 135 subjects][Diffusion, 248 subjects],
  [*Full*], [0], [0.42 [−0.03, 0.67]], [0.34 [0.17, 0.50]], [0.62],
  [], [1], [0.27 [−0.15, 0.58]], [0.46 [0.30, 0.59]], [0.51],
  [*φ = 0.95*], [0], [0.62 [0.25, 0.81]], [0.52 [0.38, 0.65]], [0.74],
  [], [1], [0.61 [0.24, 0.80]], [0.63 [0.52, 0.72]], [0.71], table.hline(stroke: 0.8pt)),
  caption: [*On the same subjects, the association does not resolve a family difference.* Partial Spearman correlation given $E$, 95% subject-bootstrap intervals.]) <tab:samesubj>

*CNN controls* (@tab:cnnassoc). Hollow diamonds in @fig:partial. At the full split the control at 0.21 [0.00, 0.41] is not separated from the biased CNNs, while the other is negative (−0.43 [−0.61, −0.22]). At φ = 0.95 the biased point estimates are higher than every control, but only the control at −0.17 has a separated interval; those at 0.25 and 0.28 overlap. With six controls and two biased seeds per cell, the contrast is specific to these models and does not establish a family difference. The 80 subjects are 57% conflicting (46 of 80), against 50% in the 135-subject CNN set and 27% in the 248 diffusion subjects; we did not compute the control association by group.

#figure(table(columns: (auto, auto, auto), align: (left, right, right),
  table.header[Cell][Biased CNN (seeds 0, 1)][No-bias CNN controls],
  [Full], [0.31 [0.05, 0.53]; 0.47 [0.27, 0.65]], [0.21 [0.00, 0.41]; −0.43 [−0.61, −0.22]],
  [φ = 0.95 (size)], [0.49 [0.26, 0.66]; 0.61 [0.44, 0.73]], [−0.17; 0.25; 0.28; 0.03], table.hline(stroke: 0.8pt)),
  caption: [*No-bias CNNs show the association less and with no stable sign.* Partial Spearman correlation given $E$ on the 80 CNN-subset subjects, 95% subject-bootstrap intervals.]) <tab:cnnassoc>
// src: outputs/analysis/xai_cpu/report_v10/control_partial.csv

*Mechanical explanations.* One mechanical explanation would be that the signed mass is part of the subject's own score, which $R$ contains. This does not hold for diffusion. Given $E$, the mass correlates weakly with the own score (−0.17 to 0.14) and with the twin score near zero at the full split and negatively at φ = 0.95 (−0.34 to −0.30), and its association with $R$ given $E$ and the twin score stays at 0.68 to 0.81 in the biased models. Another subject's map, put in place of the subject's own, gives 0.33 to 0.47 in the controls and 0.34 to 0.37 in the biased models, against 0.60 to 0.70 and 0.51 to 0.74 for the own map in the first audit's runs (@tab:assoc).
// src: outputs/analysis/xai_cpu/report_v10/association_mechanism.csv (x vs own score, x vs twin score, +twin, other subject's map rows)

*Analysis choices.* The 36 pre-specified pipelines per run combine three metrics, three thresholds, rank or linear partial correlation and two covariate sets (@fig:spec). The association exceeds 0.2 in 89 to 100% of the pipelines with $E$ only for diffusion (69 to 100% for the CNN), and in only 17 to 72% with all covariates; the 0.2 threshold is arbitrary.

*Stability across seeds.* Per-subject rank correlation between seeds is 0.36 to 0.86 over three methods (diffusion 0.36 and 0.40, IG 0.44 and 0.41, Grad-CAM 0.56 and 0.86; one seed pair, two values per method), so these are descriptive. Top-64 overlap is 0.80 for diffusion and 0.31 to 0.38 for IG (@fig:repeat). Diffusion split-half reliability is 0.998.

#figure(image("paper_fig/x2_assoc_scatter.svg", width: 58%), caption: [*The association with reliance also appears without training with the bias.* Per-subject association between signed attribution mass in the bias support $E$ and reliance $R$ (diffusion classifier, 248 bias subjects per panel). Left: trained with the bias; right: without; top: φ = 0.95; bottom: full split. Note. Each panel reports the partial Spearman correlation given $E$ (single models).]) <fig:scatter>

#figure(image("paper_fig/a1_multiverse.svg", width: 75%), caption: [*Specification curve of the association with reliance.* Each panel shows 36 pipelines (diffusion blue, CNN orange) sorted by partial correlation with causal reliance. Rows: full split and φ = 0.95; columns: covariate set.]) <fig:spec>

#figure(image("paper_fig/a2_repeatability_mc.svg", width: 75%), caption: [*Explanation repeatability across seeds, and 16 noise pairs stabilise the gap.* (a) Explanation repeatability across training seeds (seed 0 against 1). (b) SD of the gap over random subsets of noise pairs: with 16 pairs it is 1.5 points. Note. Panel b concerns how many noise pairs the scoring of the diffusion classifier needs, not the maps.]) <fig:repeat>

== Latent CNN on the same grid (exploratory)

*Setup.* The latent CNN (four seeds, biased and matched no-bias control, matched-validation checkpoint) was audited on the same 248 bias subjects, the same support $E$, the same brain mask and the same metric code as the diffusion maps. Maps are integrated gradients on the 22 × 27 × 20 grid, from a zero baseline in the z-scored (standardised) latent, with 16 steps; the median completeness residual is 0.4 to 3.1% in all 24 models. The analysis was post hoc relative to the original audit, but it was fixed before these maps were computed. @tab:lcnn gives the results.

#figure(table(columns: (auto, auto, auto, auto, auto), align: (left, left, right, right, right),
  table.header[Quantity][Arm][Near, full][Near, φ = 0.95][Far, full],
  [*Gap (points)*], [With bias], [+18.8 (17.9 to 19.5)], [+87.4 (85.0 to 88.2)], [+17.9 (11.3 to 22.1)],
  [], [No bias], [−2.6], [−3.8], [−2.6],
  [*Twin shift (SD)*], [With bias], [0.72 (0.66 to 0.85)], [3.06 (2.91 to 3.27)], [0.75 (0.65 to 0.90)],
  [], [No bias], [0.11], [0.14], [0.00],
  [*AUROC*], [With bias], [0.942 (0.936 to 0.950)], [0.973 (0.969 to 0.976)], [0.81 (0.79 to 0.83)],
  [], [No bias], [0.928 (0.906 to 0.946)], [0.934 (0.923 to 0.954)], [0.36 (0.34 to 0.39)],
  [], [Difference], [+0.014 [−0.004, 0.032]], [+0.039 [0.025, 0.049]], [+0.445 [0.421, 0.470]],
  [*Association given $E$*], [With bias], [0.53 (0.41 to 0.76)], [0.22 (0.05 to 0.31)], [0.40 (0.34 to 0.44)],
  [], [No bias], [0.08 (−0.13 to 0.34)], [0.06 (−0.12 to 0.33)], [−0.13 (−0.52 to 0.20)],
  [], [Difference], [+0.44 [0.28, 0.62]], [+0.15 [−0.03, 0.35]], [+0.53 [0.43, 0.63]],
  [], [Diff., all covariates], [+0.13 [0.03, 0.23]], [+0.04 [−0.10, 0.17]], [+0.40 [0.30, 0.50]],
  [*Far minus near*], [Difference, given $E$], [–], [–], [+0.09 [−0.10, 0.27]],
  [], [Diff., all covariates], [–], [–], [+0.27 [0.13, 0.41]], table.hline(stroke: 0.8pt)),
  caption: [*The latent CNN relies on the bias, and its association with reliance separates biased from control models.* Single arms: mean (min to max) over four seeds. Square brackets: 95% interval of a biased-minus-control difference (seed bootstrap for AUROC, subject bootstrap for the association). Far minus near: the far difference minus the near full-split difference (difference in differences).]) <tab:lcnn>
// src: outputs/analysis/lcnn_xai/family_table.csv and contrasts.csv ("Mean [min, max] are over seeds"; association seed ranges at far and r0.95 from its association paragraph; far AUROC difference +0.445, 0.421 to 0.470; r0.95 twin shift 3.06 [2.91, 3.27], control 0.14); r0.95 AUROC ranges from outputs/analysis/lcnn_xai/runs.csv ig|auroc (biased 0.9687 to 0.9759, controls 0.9229 to 0.954)

*Reliance.* The latent CNN reproduces the gap pattern and has a twin shift far above its controls in every latent-CNN cell.

*Localisation.* At the near full split AUROC is not specific to use in the latent CNN either (0.942 with the bias against 0.928 without; diffusion, six seeds, 0.959 against 0.963). At φ = 0.95 it is higher for biased latent-CNN models (0.973 against 0.934; diffusion 0.979 against 0.965). At the near full split the share of attribution inside $E$ is higher in the biased latent CNNs (0.046 against 0.025), which the diffusion maps do not show (0.048 to 0.054 against 0.059 to 0.065). At the far location the latent-CNN controls do not localise the support (below chance) while the biased models do; the diffusion controls do localise it (0.89 to 0.93 over six seeds). Grad-CAM of the latent CNN is near chance at the near location and not used for claims.

*Association.* Unlike for diffusion (Sections 4.4 and 4.5), the latent-CNN association separates biased from control models at the near full split, where the control association is near zero and the seed ranges do not overlap (@tab:lcnn); at φ = 0.95 the seed ranges overlap. The intervals condition on four trained models per arm. For comparison, the diffusion far-minus-near difference over six seeds is +0.22 [−0.12, +0.58] given $E$ and +0.21 [−0.14, +0.55] given all covariates.

*Secondary checks.* (Brackets in this paragraph are ranges over four seeds, not confidence intervals.) Causal patching of the most supportive 2 to 128 latent blocks recovers 0.17 [0.15, 0.18] of the own-to-twin margin change for biased models at the near full split and 0.21 [0.18, 0.23] at φ = 0.95 (random order 0.003, Grad-CAM 0.00). It is not specific to use: controls recover 0.17 [0.07, 0.34] at the full split and are unstable at φ = 0.95 (−0.68, range [−2.28, 0.25]). Nor is the ranking by sign: the least supportive blocks first recover 0.16 and 0.15, and ordering by absolute attribution 0.39 and 0.39, so patching shows that high-magnitude blocks matter.
// src: outputs/analysis/lcnn_xai/family_table.csv and contrasts.csv (causal patching); extras.md (ig:lerf_signed, ig:morf_abs)

*Blind detection and randomisation.* Blind detection (top 12 blocks of the mean map over the 68 conflicting subjects) overlaps the support by 0.23 [0.17, 0.33] for biased models at the full split against 0.06 for controls, by 0.40 against 0.13 at φ = 0.95, and not at all at the far location (0.00). Re-initialising down to the first layer lowers map similarity to the original to between 0.10 and 0.20.

*Completeness.* The completeness residual (the gap between summed attribution and score difference, relative to that difference) is 0.4 to 3.1% for the median subject. Its maximum per model ranges from 0.03 to 24.8 times the score change (largest at far, biased seed 0; 17.2 for a biased φ = 0.95 model), so for the worst subject of a model it reaches up to 25 times the score change. The relative residual is unstable when the score change is near zero. The raw-volume CNN behaves the same over its 272 mapped subjects: medians 0.3 to 1.0% at the near location and 0.1 to 1.3% at far, 95th percentiles up to 17%, maxima from 0.6 up to 4.7 times the score change at the near location and up to 14.7 at far. Single-subject CNN maps of either kind are therefore inexact, unlike the diffusion maps.
// src: outputs/analysis/lcnn_xai/extras.md (median_rel_resid, max_rel_resid up to 24.799); kaggle/lcnn_xai_kernel.py (rel = |resid| / max(|delta|, 1e-6)); raw CNN recomputed from resid_own, delta_own in outputs/kaggle/*/xai*/outputs/xai_cnn_*/cnn_maps.npz (23 Dec recheck, median |resid|/max(|delta|,1e-6): near biased 0.31 to 0.96%, far biased 0.11 to 1.30%; max near 0.63 to 4.73, far up to 14.69)

*Limits.* The latent CNN is one narrow architecture with one attribution convention (integrated gradients with a baseline, against the exact decomposition of the diffusion score), so only the qualitative pattern is compared. It has four seeds per arm and is audited at φ = 0.95 on subset draw 0 only. For comparison, diffusion has six seeds per arm at the near full split and the far location, and at φ = 0.95 two seeds plus two draw replicates, giving four biased and four control models (@tab:runs). The full-split and far runs reproduce an earlier training of the same latent CNN exactly (same epoch and gap in all 16 runs); only the φ = 0.95 runs differ, slightly (+87.4 against +83.8 earlier), of undetermined cause (library version or CPU difference).
// src: outputs/analysis/lcnn_xai/

== Noise bands and the float16 check

*Association by noise band.* The diffusion map can be split into four fixed bands of 16 of the 64 noise levels each (0 = low noise). @fig:bands shows, for each band, the gap of the band's margin (a; not analysed further here) and the partial correlation of band attribution mass with band reliance for conflicting (b) and aligned (c) subjects. The association with reliance appears in every band for aligned subjects; for conflicting subjects it is weaker and varies by band and seed.

#figure(image("paper_fig/f8_bands.svg", width: 85%), caption: [*The gap and the association vary by noise band.* Bands are fixed in advance (0 = low noise, 16 of 64 levels each): (a) gap of the band's margin; (b, c) partial correlation of band attribution mass with band reliance, conflicting and aligned subjects. Full split and φ = 0.95, seeds 0 and 1.]) <fig:bands>

*float16 check.* Against a float32 reference on 48 validation subjects, the median rank correlation of the maps is 0.98 (minimum 0.97) and the median change of the localisation AUROC is below 0.001 (largest 0.045 at the full split). Storing the maps in float16 rather than float32 changes little (median rank correlation 0.990 to 0.993, top-64 overlap 1.00, largest AUROC change 0.006). Because the stored values are small, only 11 to 15% of a subject's values are distinct, so low-relevance blocks tie; rank metrics average tied ranks.

*Agreement between explainers.* On the same CNN, IG and Grad-CAM agree only weakly (median per-subject rank correlation over bias subjects 0.23 to 0.44, top-64 overlap 0.20 to 0.27), and the low- and high-noise band maps of diffusion agree at 0.15 (full split, seed 0).
// src: outputs/analysis/xai_cpu/audit/summary.md (48 validation subjects); outputs/analysis/xai_cpu/stability/summary.md (ig_vs_gradcam, bands rows)

== Terms and abbreviations

/ SimBA: Synthetic 3D T1 brain MRI benchmark with controllable morphological bias and subject-paired counterfactuals; we use its _near\_bias_ and _far\_bias_ splits (Sections 2, 3.1).
/ Twin (bias-free twin): For a test subject with the bias, the same subject without it (the _no\_bias_ split); gives the exact bias region and a per-subject reliance (Sections 1, 3.2).
/ Decision margin $m$: Evidence for class 1: logit difference for the CNN, difference of the two class-conditional errors for diffusion (Section 3.2).
/ Reliance $R$: Own margin minus twin margin, $R = m("own") - m("twin")$, per bias subject (Section 3.2).
/ Twin shift: Mean of $R$ over bias subjects divided by the SD of the twin margins; cross-family ratios are a rough guide (Section 3.2).
/ Null level: Twin shift of a matched no-bias model on the same biased images (CNN 0.01 to 0.06, diffusion 0.15 to 0.21 on near images, −0.40 to 0.44 on far images) (Sections 3.2, 3.4).
/ Bias support $E$: Squared difference of own and twin latents summed over channels (raw-volume CNN: of the z-scored volumes summed over 8 × 8 × 8 voxel blocks); blocks above 25% of the subject-wise peak form the mask. The latent version matches the anatomy only approximately (Section 3.2).
/ $E_"in"$: The bias amplitude inside the support mask (Sections 3.2, A.5).
/ Placebo region / mirror: $E$ mirrored across the midline; checks that a shift is not a generic image change (Section 3.2).
/ φ (bias strength): Training correlation between bias label and class: 0.43 (full split, 72% aligned), 0.95 (97.6%) (Section 3.1).
/ Near / far location: Near: deformation of the left putamen, close to the disease region (left insular cortex). Far: the published _far\_bias_ split, a different brain location (Sections 3.1, 4.5).
/ Aligned / conflicting: Test subjects whose bias agrees with / is reversed relative to the class; 136 of 499 are conflicting, 68 of the 248 bias subjects (Section 3.1).
/ Gap: Accuracy on aligned minus conflicting test subjects, in points (Section 3.1).
/ Bias subjects: The 248 test subjects that carry the bias (68 conflicting, 180 aligned) (Section 3.1).
/ SD: Standard deviation (Section 3.2).
/ Matched no-bias control: Same-family model trained on the same rows without the bias; gives the null level (Section 3.1).
/ Difference in differences: Gap of a biased cell minus gap of the matched no-bias model on the same test subjects (Section 3.4, A.2); for explanation metrics, the biased-minus-control contrast at the far location minus that at the near location (Sections 4.5, A.7).
/ Draw / seed: Draw: a different random subsample of the training rows. Seed: different training randomness on the same subsample (Section 3.1).
/ VAE latent grid: Output of the pretrained MONAI brain variational autoencoder (VAE), 3 × 22 × 27 × 20; 8 mm blocks; keeps about two thirds of the bias amplitude (Sections 3.3, 6).
/ Latent diffusion classifier: Class-conditional 3D UNet on VAE latents, trained with v-prediction loss, classified zero-shot by the lowest mean squared v-error over 64 noise levels (Section 3.3).
/ fp16: Half-precision floating point, used for diffusion scoring and IG (Sections 3.3, 3.5, A.8).
/ EMA: Exponential moving average of weights (0.999); the final EMA step is used for every diffusion cell, no selection (Section 3.3).
/ Matched validation set: Validation subjects subsampled to the bias-label agreement of the training cell, so selection carries no anti-shortcut information (Section 3.3).
/ Latent CNN: Narrow 3D ResNet on the frozen VAE latents, audited on the same grid as the diffusion maps (Sections 3.3, 4.6, A.7).
/ IG / Grad-CAM: Integrated gradients (zero baseline, 16 steps) and signed gradient-weighted class activation mapping at the last residual stage, the CNN attribution methods; diffusion uses an exact voxel-by-noise-band decomposition (Sections 3.5, 4.1).
/ Completeness residual: Gap between summed attribution and score difference, relative to that difference; unstable when the difference is near zero (Sections 3.5, A.7).
/ Localisation AUROC: Area under the ROC curve of a map for the support mask $E$ (Sections 3.5, 4.2).
/ Mass in $E$ / mirror ratio: Share of attribution inside $E$; ratio of that share to the share in the mirror image of $E$ (Sections 4.2, A.4).
/ Blind test: Overlap of the 12 most attributed blocks of the mean map over conflicting subjects with the support, against random placement (Sections 4.2, A.4, A.7).
/ Other subject's map: A different subject's map evaluated on this subject's support; a baseline for localisation and association (Sections 4.2, 4.4).
/ Association with reliance: Partial Spearman correlation between a subject's signed mass in $E$ and its $R$, given the size of $E$ (and, in a second model, also given class, anatomy and disease effect) (Sections 3.5, 4.4).
/ Specification curve: The association over 36 pre-specified analysis pipelines per run (Appendix A.6).
/ Causal patching: Replacing the most relevant latent blocks by those of the twin and measuring the share of score change recovered; compared with a random and a reverse order (Sections 4.1, A.3).
/ Noise band: One of four fixed groups of 16 of the 64 noise levels (0 = low noise) (Appendix A.8).

== Deviations from the analysis plan

The study had a dated research plan and an analysis plan with dated amendments; neither was registered publicly. For this paper the following planned analyses and primary outcomes were changed, replaced or not reported.

- *Primary outcomes.* Planned: four primary outcomes with Holm correction, namely localisation AUROC against an atlas disease mask, a bias attribution ratio (mass in an approximate bias mask over mass in bias plus disease masks), the rank correlation of that ratio with reliance, and worst-group accuracy. Actual: after a first look at two seeds, the explanation metrics were replaced by localisation AUROC, mass and signed mass in the exact bias support $E$, with associations as partial Spearman correlations given the size of $E$. The reason: reliance grows with bias size, and the approximate bias mask had been tuned while looking at test data. Worst-group accuracy is a reliance outcome, not an explanation metric, and is not reported here. The amendment named Holm over three metrics per run; we report intervals only (Section 3.5).
- *Metric meta-evaluation.* Planned: Kendall tau and AUROC of about 20 metrics against reliance, as a ranked table. Not reported: raw tau was shown to be confounded by bias size and was replaced by the partial correlation; no ranked table was produced.
- *Multiplicity table.* Planned: an appendix table of every metric computed, with Benjamini-Hochberg control. Not produced.
- *Negative and positive control cells.* Planned: a placebo-bias cell and a forced-shortcut cell (φ about 0.99), and dropping any metric that moves in a negative control. Not generated; matched no-bias models, the mirror-image region and the φ = 0.95 cell take their place. The dropping rule was not applied; that localisation and association move in the controls is reported as the main finding instead.
- *Cross-family comparisons.* Planned: only on the same subjects. The main text compares families across different subject sets (248 and 135); the same-subject values are in Appendix A.6.
- *Sanity checks.* Planned: three to five re-initialisations; done: one re-initialised UNet and one cascade per CNN. A label-randomisation check was listed and not run.
- *Placement permutation.* Declared with 1000 draws; the code uses 500 translations (Appendix A.4).
- *Seeds.* Plan: two to three diffusion seeds per cell and more CNN seeds. The explanation audit used two seeds per cell, later six at the near full split and the far location (declared before launch, post hoc relative to the first look). The latent-CNN audit and the far-location raw-CNN audit were added after the first audit; the controls of raw-CNN seeds 2 and 3 were added after the first two pairs had been analysed.
- *Counterfactual faithfulness and mediation.* Planned latent counterfactuals (one model per cell) and activation patching of the denoiser are not reported in this paper.
- *Checks added while writing.* The comparison of $E$ with the scan difference (Section 3.2) and the rescoring of the diffusion maps against a support taken from the scans (Section 4.3) were added after all results had been seen, on saved maps. Neither was planned or declared.
// src: docs/analysis-plan.md (Primary outcomes; amendments 17 Nov XAI and CPU phase R2, R3, R9, R10; 4 Dec 11:45); docs/DEVIATIONS.md D4, D5; scripts/xai_baselines.py N_PLACE

== Code and data assets

- *Map and metric code.* Kernels kaggle/xai\_kernel.py and kaggle/lcnn\_xai\_kernel.py with src/xai/ (maps, patching, randomisation, fixed subject subset), and the scripts xai\_\*.py, lcnn\_xai\_\*.py and two\_level\_bootstrap.py in scripts/, which all read saved per-subject maps.
- *Figures and tests.* Figures are drawn from saved CSV and map files by scripts/make\_paper\_figures.py, make\_extra\_figures.py, make\_hero\_figures.py and make\_brain\_figures.py; the brain figures also read test scans from the SimBA release. 16 test files hold known-answer tests for the metrics, baselines, controls and stability (55 tests pass); the bootstrap scripts have none.
- *Run table and provenance.* The run table is outputs/manifest.csv, built by the script build\_manifest.py. The file docs/REPRODUCE.md gives md5 hashes of the split files, the VAE weights and the kernel code, and the library versions of the runs (Python 3.13.16, torch 2.11.0, MONAI 1.6.1, numpy 2.1.3, scipy 1.16.3). Not pinned: the run logs record no commit hash or Kaggle dataset version, and the requirements file pins older versions than the runs used.
// src: docs/REPRODUCE.md (data hashes, software line, known limitations); tests/ (pytest run 23 Dec: 55 passed); scripts/build_manifest.py
