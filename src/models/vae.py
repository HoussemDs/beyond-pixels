"""Latent encoder: MONAI brain latent-diffusion autoencoder, with a self-trained Conv3d fallback."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ID = "MONAI/brain_image_synthesis_latent_diffusion_model"
LATENT_SHAPE = (3, 20, 28, 20)
FALLBACK_SIDE = 64
AE_KWARGS = dict(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    latent_channels=3,
    num_channels=[64, 128, 128, 128],
    num_res_blocks=[2, 2, 2, 2],
    attention_levels=[False, False, False, False],
    norm_num_groups=32,
    with_encoder_nonlocal_attn=False,
    with_decoder_nonlocal_attn=False,
)


class OwnVAE3D(nn.Module):
    """Conv3d autoencoder; 64^3 input gives a (3, 8, 8, 8) latent."""

    def __init__(self, in_ch=1, latent_ch=3, base=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_ch, base, 4, 2, 1), nn.SiLU(),
            nn.Conv3d(base, base * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv3d(base * 2, base * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv3d(base * 2, latent_ch, 3, 1, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(latent_ch, base * 2, 3, 1, 1), nn.SiLU(),
            nn.ConvTranspose3d(base * 2, base * 2, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose3d(base * 2, base, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose3d(base, base, 4, 2, 1), nn.SiLU(),
            nn.Conv3d(base, in_ch, 3, 1, 1),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))


def load_own_vae(device="cuda", weights_path=None):
    model = OwnVAE3D()
    if weights_path is not None:
        model.load_state_dict(torch.load(Path(weights_path), map_location="cpu", weights_only=True))
    return model.eval().to(device)


def _find_autoencoder_weights(root):
    for p in sorted(Path(root).rglob("*")):
        if "autoencoder" in p.name.lower() and p.suffix in {".pt", ".pth", ".bin", ".safetensors"}:
            return p
    raise FileNotFoundError(f"no autoencoder weights under {root}")


def _read_weights(path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    return state


def load_brain_vae(device="cuda"):
    from huggingface_hub import snapshot_download
    from monai.networks.nets import AutoencoderKL

    root = snapshot_download(repo_id=REPO_ID)
    model = AutoencoderKL(**AE_KWARGS)
    model.load_state_dict(_read_weights(_find_autoencoder_weights(root)))
    return model.eval().to(device)


def _as_tensor(volumes):
    if torch.is_tensor(volumes):
        return volumes.float()
    return torch.from_numpy(np.asarray(volumes, dtype=np.float32))


def _encode_batch(vae, xb):
    out = vae.encode(xb)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def own_vae_encode(vae, volumes, device="cuda", batch_size=2, side=FALLBACK_SIDE):
    """Fallback: trilinear downsample to side^3, then encode. Returns (N, 3, side/8, side/8, side/8)."""
    x = _as_tensor(volumes)
    outs = []
    for i in range(0, len(x), batch_size):
        xb = F.interpolate(x[i:i + batch_size].to(device), size=(side,) * 3, mode="trilinear", align_corners=False)
        outs.append(_encode_batch(vae, xb).float().cpu())
    return torch.cat(outs)


@torch.no_grad()
def encode_volumes(vae, volumes, device="cuda", batch_size=2):
    """Encode (N, 1, 160, 224, 160) volumes to (N, 3, 20, 28, 20) mean latents."""
    if isinstance(vae, OwnVAE3D):
        return own_vae_encode(vae, volumes, device=device, batch_size=batch_size)
    x = _as_tensor(volumes)
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(_encode_batch(vae, x[i:i + batch_size].to(device)).float().cpu())
    z = torch.cat(outs)
    if tuple(z.shape[1:]) != LATENT_SHAPE:
        raise ValueError(f"expected latent shape (N,)+{LATENT_SHAPE}, got {tuple(z.shape)}")
    return z
