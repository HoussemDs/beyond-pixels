# Setup

## Local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas scikit-learn matplotlib torch nibabel monai==1.6.1
for t in tests/test_*.py; do python "$t" || break; done
```

A CPU is enough for the tests. Every run prints a header with library versions (`src/utils/run_log.py`).

## Kaggle

Training and scoring ran in Kaggle kernels on two T4 GPUs; analyses that need no GPU ran in CPU kernels.

- Each GPU session uses both T4s: `torchrun --standalone --nproc_per_node=2` for diffusion, one process per GPU for the CNN.
- Set `REQUIRE_GPUS=2`. The code then stops at start if fewer than two GPUs are visible.
- Launch with `scripts/launch_kaggle.py`. The account names in that file (`account-a`, `account-b`) are placeholders: put your own there.
- Code, latents and checkpoints are passed as private Kaggle datasets.

## Secrets

Secrets go in Kaggle Secrets or environment variables, never in code.

- `HF_TOKEN` (optional): used to back up finished runs to a private Hugging Face repository, named by `HF_REPO`.

## Weights and data

- SimBA: Borealis `doi:10.5683/SP3/0A1IA0`, CC BY-NC 4.0. File ids are in `src/data/simba_files.json`.
- MONAI brain VAE: `MONAI/brain_image_synthesis_latent_diffusion_model`, Apache 2.0. Loaded by `src/models/vae.py`.
