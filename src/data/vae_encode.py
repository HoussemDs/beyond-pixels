"""MONAI brain VAE (AutoencoderKL, 8x per side, 3 latent channels) loading and volume encoding.

The bundle checkpoint names the decoder's final convolutions `decoder.blocks.N.conv.conv.*`, while the installed
MONAI expects `decoder.blocks.N.postconv.conv.*`. Without the remap the decoder runs with random final layers.
"""

import re
from pathlib import Path

import numpy as np
import torch

PAD_SHAPE = (176, 216, 160)
INTENSITY_SCALE = 1000.0
LATENT_SHAPE = (3, 22, 27, 20)

_POSTCONV = re.compile(r"^(decoder\.blocks\.\d+)\.conv\.conv\.")


def build_autoencoder():
    from monai.networks.nets import AutoencoderKL

    return AutoencoderKL(
        spatial_dims=3, in_channels=1, out_channels=1, latent_channels=3,
        channels=[64, 128, 128, 128], num_res_blocks=2, norm_num_groups=32, norm_eps=1e-6,
        attention_levels=[False] * 4, with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False,
    )


def load_vae(weights_path, device):
    model = build_autoencoder()
    raw = torch.load(weights_path, map_location="cpu", weights_only=True)
    remapped = {_POSTCONV.sub(r"\1.postconv.conv.", k): v for k, v in raw.items()}
    result = model.load_state_dict(remapped, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"VAE checkpoint mismatch after remap: {result}")
    return model.to(device).eval()


def pad_volume(volume):
    v = np.asarray(volume, dtype=np.float32) / INTENSITY_SCALE
    out = np.zeros(PAD_SHAPE, dtype=np.float32)
    out[: v.shape[0], : v.shape[1], : v.shape[2]] = v[: PAD_SHAPE[0], : PAD_SHAPE[1], : PAD_SHAPE[2]]
    return out


@torch.no_grad()
def encode_volume(model, volume, device, amp=True):
    x = torch.from_numpy(pad_volume(volume))[None, None].to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        z_mu, _ = model.encode(x)
    return z_mu[0].float().cpu().numpy().astype(np.float16)


def weights_path(root):
    return Path(root) / "data" / "weights" / "monai_brain_vae" / "models" / "autoencoder.pt"
