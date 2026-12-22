"""The DCCA correlation objective; no claim of reproducing the 2013 training protocol."""

import torch
from torch import nn


def dcca_loss(h, r, n_components=None, ridge=1e-3):
    """Negative sum of regularized canonical correlations.

    Rows are paired observations. Cholesky whitening is used in place of the
    symmetric eigenvalue whitening in the lecture: their singular values agree.
    Cholesky avoids differentiating eigenvectors of repeated eigenvalues.
    Float64 covariance calculations are intentional for this small teaching lab.
    Batch statistics are computed anew; this is not a fitted test-time alignment.
    """
    if h.ndim != 2 or r.ndim != 2 or h.shape[0] != r.shape[0] or h.shape[0] < 2:
        raise ValueError("Outputs must be 2D with paired rows and at least two observations")
    if min(h.shape[1], r.shape[1]) < 1:
        raise ValueError("Outputs must have at least one feature")
    if h.device != r.device or not h.is_floating_point() or not r.is_floating_point():
        raise ValueError("Outputs must be floating point tensors on the same device")
    if not torch.isfinite(h).all() or not torch.isfinite(r).all():
        raise ValueError("Outputs must be finite")
    if not isinstance(ridge, (float, int)) or not 0 < ridge < float("inf"):
        raise ValueError("ridge must be finite and strictly positive")
    k = min(h.shape[1], r.shape[1]) if n_components is None else n_components
    if not isinstance(k, int) or not 1 <= k <= min(h.shape[1], r.shape[1]):
        raise ValueError("Invalid number of canonical components")
    h, r = h.double(), r.double()
    h, r = h - h.mean(0), r - r.mean(0)
    denominator = len(h) - 1
    sh = h.T @ h / denominator + ridge * torch.eye(h.shape[1], dtype=h.dtype, device=h.device)
    sr = r.T @ r / denominator + ridge * torch.eye(r.shape[1], dtype=r.dtype, device=r.device)
    cross = h.T @ r / denominator
    lh, lr = torch.linalg.cholesky(sh), torch.linalg.cholesky(sr)
    left = torch.linalg.solve_triangular(lh, cross, upper=False)
    whitened = torch.linalg.solve_triangular(lr, left.T, upper=False).T
    return -torch.linalg.svdvals(whitened)[:k].sum()


class Encoder(nn.Module):
    """Small modern MLP, an explicit adaptation of the historical architecture."""

    def __init__(self, input_dim, output_dim=4, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        return self.network(x)
