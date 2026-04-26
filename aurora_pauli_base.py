"""
aurora_pauli_base.py — AURORA Component 4a: Analytic Isotropic Pauli Baseline
═════════════════════════════════════════════════════════════════════════════
Analytic Pauli repulsion between same-spin Gaussian wavepackets.

Directly follows the eFF formulation (Su & Goddard 2007, 2009):

  S_ij  = exp(-r²_ij / (s²_i + s²_j))        Gaussian overlap
  E_Pauli_base = A · Σ_{i≠j, spin_i=spin_j} S_ij

Physical rationale
──────────────────
Pauli exclusion operates only between same-spin electrons (Fermi hole).
Opposite-spin pairs do not contribute to exchange repulsion at this level
(their Pauli interaction enters only through the ML residual correction).

The prefactor A is a single learnable parameter; it absorbs the
exchange-integral magnitude and unit conversion.

This baseline is always positive (repulsive) by construction.
The ML residual (aurora_ml_pauli.py) provides anisotropic corrections
bounded by tanh — so E_Pauli_base sets the scale and the ML provides shape.
"""

import torch
import torch.nn as nn


def _pairwise_dist(x: torch.Tensor) -> torch.Tensor:
    diff = x.unsqueeze(1) - x.unsqueeze(0)          # [Ne, Ne, 3]
    return torch.sqrt((diff ** 2).sum(-1) + 1e-9)   # [Ne, Ne]


class AuroraPauliBase(nn.Module):
    """Analytic isotropic Pauli repulsion (eFF baseline).

    Parameter
    ---------
    A : scalar  prefactor (kcal/mol); initialised to 1.0
    """

    def __init__(self, device: str = 'cpu'):
        super().__init__()
        self.A = nn.Parameter(torch.tensor(1.0, device=device))

    def forward(self,
                x:    torch.Tensor,   # [Ne, 3]  electron centres
                s:    torch.Tensor,   # [Ne]     widths (already exp/clamped)
                spin: torch.Tensor,   # [Ne]     ±1
               ) -> torch.Tensor:
        """Return total analytic Pauli repulsion energy (kcal/mol)."""
        Ne  = x.shape[0]
        dev = x.device

        if Ne < 2:
            return torch.zeros(1, device=dev).squeeze()

        r    = _pairwise_dist(x)                                    # [Ne, Ne]
        s2   = s.unsqueeze(1).pow(2) + s.unsqueeze(0).pow(2)       # [Ne, Ne]

        overlap   = torch.exp(-r.pow(2) / s2.clamp(min=1e-10))     # [Ne, Ne]
        same_spin = (spin.unsqueeze(1) == spin.unsqueeze(0)).float()# [Ne, Ne]

        mask  = ~torch.eye(Ne, dtype=torch.bool, device=dev)        # off-diagonal
        E = 0.5 * (self.A * overlap * same_spin)[mask].sum()
        return E
