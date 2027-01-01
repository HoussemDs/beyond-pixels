# Notices

The MIT licence in `LICENSE` covers the code written for this project. It does not cover the material below.

## SimBA data (CC BY-NC 4.0)

Source: Stanley et al., SimBA JAMIA 2024 data, Borealis, [doi:10.5683/SP3/0A1IA0](https://doi.org/10.5683/SP3/0A1IA0), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

- `src/data/splits/train.csv`, `val.csv` and `test.csv` are unmodified copies of the published split tables; `data/simba_jamia2024/` holds the same three files where the analysis scripts read them.
- `data/masks/brain_grid_test.npz` (which blocks of each test volume are brain) is derived from the SimBA volumes.
- The brain images in `docs/paper_fig/` and in the manuscripts are derived from the SimBA volumes (slices, differences and overlays). They are also CC BY-NC 4.0: non-commercial use, with attribution.

The image volumes themselves are not in this repository.

## MONAI brain VAE (Apache 2.0)

The pretrained autoencoder comes from [MONAI/brain_image_synthesis_latent_diffusion_model](https://huggingface.co/MONAI/brain_image_synthesis_latent_diffusion_model). Its weights are not redistributed here.

## Manuscripts

The PDFs in `papers/` and their sources `docs/PAPER_A.typ` and `docs/PAPER_B.typ` are copyright 2026 Houssem Eddine.
