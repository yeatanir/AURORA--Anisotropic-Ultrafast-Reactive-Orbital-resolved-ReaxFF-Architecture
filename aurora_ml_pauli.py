"""
aurora_ml_pauli.py — AURORA Component 4b: Residual ML Pauli Predictor
═════════════════════════════════════════════════════════════════════════════
Provides a small, bounded anisotropic correction on top of the analytic
Pauli baseline (aurora_pauli_base.py).

Design constraints
──────────────────
  • Output is tanh-bounded → correction stays in (-1, +1) before λ scaling
  • λ_ml is initialised to 0.1 (aurora_net.py) so the residual starts small
  • The MLP sees (c_i, c_j, s_i, s_j): 9+9+1+1 = 20 features per pair

Equivariance note
─────────────────
Raw c_lm coefficients transform as spherical harmonics under rotation, so
this MLP is NOT SO(3)-invariant.  The tanh+λ bound keeps the symmetry
violation controlled.  A future version can replace this with an e3nn FCTP
(as in the original aurora_ml_pauli.py) if SO(3)-exactness is required.
"""

import torch
import torch.nn as nn


class AuroraMLPauliPredictor(nn.Module):
    """Tanh-bounded pairwise MLP residual Pauli correction.

    Parameters
    ----------
    hidden : int  width of hidden layers (default 64)
    device : str
    """

    def __init__(self, hidden: int = 64, device: str = 'cpu'):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        ).to(device)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self,
                x: torch.Tensor,   # [Ne, 3]  electron centres
                s: torch.Tensor,   # [Ne]     widths
                c: torch.Tensor,   # [Ne, 9]  normalised shape coefficients
               ) -> torch.Tensor:
        """Return summed tanh-bounded pairwise correction (dimensionless)."""
        Ne  = x.shape[0]
        dev = x.device

        if Ne < 2:
            return torch.zeros(1, device=dev).squeeze()

        # Build [Ne*Ne, 20] feature matrix for all ordered pairs (i,j)
        # repeat_interleave repeats each row Ne times → c_i for pair (i,j)
        # repeat copies the whole matrix Ne times  → c_j for pair (i,j)
        c_i = c.repeat_interleave(Ne, dim=0)           # [Ne*Ne, 9]
        c_j = c.repeat(Ne, 1)                          # [Ne*Ne, 9]
        s_i = s.repeat_interleave(Ne).unsqueeze(-1)    # [Ne*Ne, 1]
        s_j = s.repeat(Ne).unsqueeze(-1)               # [Ne*Ne, 1]

        features = torch.cat([c_i, c_j, s_i, s_j], dim=-1)  # [Ne*Ne, 20]

        raw  = self.net(features).view(Ne, Ne)          # [Ne, Ne]
        corr = torch.tanh(raw)                          # bounded (-1, +1)

        mask = ~torch.eye(Ne, dtype=torch.bool, device=dev)
        return corr[mask].sum()
