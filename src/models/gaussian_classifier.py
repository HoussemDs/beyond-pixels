"""Gaussian discriminant classifier with a shared pooled covariance and ridge shrinkage.

The covariance is D x D (D = 3*20*28*20 = 33600 for pilot latents), so it is never formed.
Precision is applied through the N x N Gram matrix (Woodbury identity), which is cheap
because N is the number of training latents.
"""
import numpy as np


def _flatten(latents):
    arr = latents.detach().cpu().numpy() if hasattr(latents, "detach") else np.asarray(latents)
    return arr.reshape(arr.shape[0], -1).astype(np.float64)


def fit_gaussian_classifier(latents, labels, ridge=1e-2):
    """Fit class means and a shared ridge-regularised covariance. ridge scales the mean variance."""
    if ridge <= 0:
        raise ValueError("ridge must be positive for a well-posed covariance")
    X = _flatten(latents)
    y = np.asarray(labels).astype(int)
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes], dtype=np.float64)
    means = np.stack([X[y == c].mean(axis=0) for c in classes])
    idx = np.searchsorted(classes, y)
    Xc = X - means[idx]

    n_dof = X.shape[0] - len(classes)
    if n_dof < 1:
        raise ValueError("need more samples than classes")
    D = X.shape[1]
    a = ridge * (Xc ** 2).sum() / (n_dof * D)
    b = n_dof * a
    K = Xc @ Xc.T
    M = np.linalg.solve(K + b * np.eye(K.shape[0]), np.eye(K.shape[0]))

    return {
        "classes": classes,
        "means": means,
        "Xc": Xc,
        "M": M,
        "a": a,
        "log_priors": np.log(counts / counts.sum()),
    }


def predict_proba(model, latents, chunk=256):
    """Return posterior class probabilities of shape (N, C)."""
    Z = _flatten(latents)
    Xc, M, a = model["Xc"], model["M"], model["a"]
    C = len(model["classes"])
    logits = np.empty((Z.shape[0], C))
    for start in range(0, Z.shape[0], chunk):
        zb = Z[start:start + chunk]
        for c in range(C):
            d = zb - model["means"][c]
            k = d @ Xc.T
            quad = (np.sum(d * d, axis=1) - np.sum((k @ M) * k, axis=1)) / a
            logits[start:start + chunk, c] = -0.5 * quad + model["log_priors"][c]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)
