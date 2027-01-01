"""Small 3D UNet over the 3-channel brain VAE latent, conditioned on time and class."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal embedding for t of shape (N,) scaled to [0, 1000]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(emb))[:, :, None, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class LatentUNet3D(nn.Module):
    """Predicts epsilon for latents of shape (N, in_ch, D, H, W).

    y in [0, num_classes): class label. y == num_classes: unconditional (null) label,
    used for classifier-free guidance and label dropout.
    """

    def __init__(self, in_ch=3, base=32, num_classes=2):
        super().__init__()
        self.base = base
        self.num_classes = num_classes
        tdim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.class_emb = nn.Embedding(num_classes + 1, tdim)

        self.inc = nn.Conv3d(in_ch, base, 3, padding=1)
        self.enc1 = ResBlock3D(base, base, tdim)
        self.down1 = nn.Conv3d(base, base * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock3D(base * 2, base * 2, tdim)
        self.down2 = nn.Conv3d(base * 2, base * 4, 3, stride=2, padding=1)
        self.mid1 = ResBlock3D(base * 4, base * 4, tdim)
        self.mid2 = ResBlock3D(base * 4, base * 4, tdim)
        self.up2 = ResBlock3D(base * 4 + base * 2, base * 2, tdim)
        self.up1 = ResBlock3D(base * 2 + base, base, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv3d(base, in_ch, 3, padding=1))

    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.class_emb(y)
        h0 = self.enc1(self.inc(x), emb)
        h1 = self.enc2(self.down1(h0), emb)
        h = self.mid2(self.mid1(self.down2(h1), emb), emb)
        h = F.interpolate(h, size=h1.shape[2:], mode="trilinear", align_corners=False)
        h = self.up2(torch.cat([h, h1], dim=1), emb)
        h = F.interpolate(h, size=h0.shape[2:], mode="trilinear", align_corners=False)
        h = self.up1(torch.cat([h, h0], dim=1), emb)
        return self.out(h)
