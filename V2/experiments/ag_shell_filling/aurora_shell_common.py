"""Common geometry utilities for AURORA shell-filling experiment.

Standalone module — no imports from AURORA src/.
All functions are autograd-compatible where positions appear.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EV_TO_KCAL = 23.0605  # 1 eV in kcal/mol


def count_valence_electrons(n_atoms: int, charge: int) -> int:
    """N_e = n_atoms * 1 - charge  (1 valence electron per Ag atom).

    charge: 0 (neutral), -1 (anion), +1 (cation)
    """
    return n_atoms * 1 - charge


def parity_projector(N_e: int) -> int:
    """Returns 1 if N_e is even, 0 if N_e is odd.

    This is a Python int (not a differentiable tensor). Parity-based
    corrections flow gradients only through geometry gates, not through N_e.
    """
    return 1 if (N_e % 2 == 0) else 0


def smooth_coordination(
    positions: torch.Tensor, r0: float = 2.8, m: int = 4
) -> torch.Tensor:
    """Mean smooth coordination number.

    z_i = sum_{j != i} exp[-(r_ij / r0)^m]
    Returns z_bar = mean(z_i) as a scalar tensor.

    autograd-compatible.
    """
    # positions: [N, 3]
    N = positions.shape[0]
    if N == 1:
        return positions.new_zeros(())

    # [N, N, 3]
    diff = positions.unsqueeze(1) - positions.unsqueeze(0)
    # [N, N]
    dist2 = (diff ** 2).sum(-1)
    # Avoid sqrt(0) on diagonal with a small eps
    eps = 1e-8
    dist = torch.sqrt(dist2 + eps)
    # Mask diagonal
    mask = 1.0 - torch.eye(N, dtype=positions.dtype, device=positions.device)
    z_ij = torch.exp(-((dist / r0) ** m)) * mask
    z_i = z_ij.sum(-1)  # [N]
    return z_i.mean()


def radius_of_gyration(positions: torch.Tensor) -> torch.Tensor:
    """Radius of gyration.

    Rg = sqrt(mean |r_i - centroid|^2)
    Returns a scalar tensor. autograd-compatible.
    """
    centroid = positions.mean(0, keepdim=True)  # [1, 3]
    d2 = ((positions - centroid) ** 2).sum(-1)  # [N]
    return torch.sqrt(d2.mean() + 1e-12)


def shape_tensor(positions: torch.Tensor) -> torch.Tensor:
    """Centered shape tensor S = R_c^T @ R_c / N, shape [3, 3].

    R_c are centered coordinates. S is symmetric positive semi-definite.
    autograd-compatible.
    """
    N = positions.shape[0]
    R_c = positions - positions.mean(0, keepdim=True)  # [N, 3]
    S = R_c.t() @ R_c / N  # [3, 3]
    return S


def principal_shape_values(positions: torch.Tensor) -> torch.Tensor:
    """Sorted eigenvalues of shape_tensor, shape [3], ascending.

    Uses torch.linalg.eigh (symmetric matrix). autograd-compatible.
    """
    S = shape_tensor(positions)
    # Use float64 for numerical stability
    S64 = S.double()
    eigvals = torch.linalg.eigh(S64)[0]  # ascending
    return eigvals.to(positions.dtype)


def cluster_gate(
    positions: torch.Tensor, z_bulk: float = 8.0, width: float = 1.0
) -> torch.Tensor:
    """Smooth gate: near 1 for small/sparse clusters, decays for bulk-like.

    g = sigmoid(-(z_bar - z_bulk) / width)

    where z_bar is the mean smooth coordination from smooth_coordination().
    autograd-compatible.
    """
    z_bar = smooth_coordination(positions)
    g = torch.sigmoid(-(z_bar - z_bulk) / width)
    return g
