"""BrainIAC-style 3D ViT-B/16 frozen feature extractor and a linear probe."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "weights" / "brainiac_vitb16.pt"
IMG_SIZE = 96


def _weights_path(weights_path=None):
    return Path(weights_path or os.environ.get("BRAINIAC_WEIGHTS", DEFAULT_WEIGHTS))


def load_brainiac_vit(device="cuda", weights_path=None):
    from monai.networks.nets import ViT

    path = _weights_path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"BrainIAC ViT-B/16 weights not found at {path}. "
            "Set BRAINIAC_WEIGHTS or pass weights_path to point at the checkpoint."
        )
    model = ViT(
        in_channels=1,
        img_size=(IMG_SIZE,) * 3,
        patch_size=(16,) * 3,
        hidden_size=768,
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        proj_type="conv",
        classification=False,
        spatial_dims=3,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    state = {k.removeprefix("module.").removeprefix("vit."): v for k, v in state.items()}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"BrainIAC checkpoint missing {len(missing)} ViT keys, e.g. {missing[:3]}")
    return model.eval().to(device)


@torch.no_grad()
def extract_brainiac_features(volumes, device="cuda", weights_path=None, batch_size=4):
    """Mean-pooled ViT token features, shape (N, 768)."""
    vit = load_brainiac_vit(device, weights_path)
    x = volumes if torch.is_tensor(volumes) else torch.from_numpy(np.asarray(volumes, dtype=np.float32))
    feats = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].float().to(device)
        xb = F.interpolate(xb, size=(IMG_SIZE,) * 3, mode="trilinear", align_corners=False)
        mean = xb.mean(dim=(1, 2, 3, 4), keepdim=True)
        std = xb.std(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
        tokens, _ = vit((xb - mean) / std)
        feats.append(tokens.mean(dim=1).float().cpu())
    return torch.cat(feats).numpy()


def fit_probe(features, labels, C=1.0):
    from sklearn.linear_model import LogisticRegression

    feats = features.detach().cpu().numpy() if torch.is_tensor(features) else np.asarray(features)
    clf = LogisticRegression(C=C, max_iter=5000)
    clf.fit(feats, np.asarray(labels).astype(int))
    return clf
