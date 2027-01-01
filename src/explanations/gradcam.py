"""3D Grad-CAM for volumetric classifiers."""
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam_3d(model, target_layer, x, class_index):
    """Returns (N, D, H, W) float32 CAMs scaled to [0, 1] on the input grid."""
    store = {}

    def hook(_, __, out):
        store['act'] = out

    handle = target_layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            score = logits[:, class_index].sum()
            act = store['act']
            grad, = torch.autograd.grad(score, act)
    finally:
        handle.remove()
    weights = grad.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[2:], mode='trilinear', align_corners=False)[:, 0]
    flat = cam.flatten(1)
    mn = flat.min(dim=1).values.view(-1, 1, 1, 1)
    mx = flat.max(dim=1).values.view(-1, 1, 1, 1)
    cam = (cam - mn) / (mx - mn).clamp(min=1e-8)
    return cam.cpu().numpy().astype(np.float32)
