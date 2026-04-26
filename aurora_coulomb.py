"""
aurora_coulomb.py — AURORA Component 3: Unified O(N²) Coulomb Module
═════════════════════════════════════════════════════════════════════════════
Computes all pairwise electrostatic interactions in a single module:

  E_coul = E_NN + E_Ne + E_ee

  E_NN : nucleus–nucleus    Σ_{I<J}  Z_I Z_J / r_IJ          (unshielded)
  E_Ne : nucleus–electron   Σ_{I,α} -Z_I / r̃(R_I, x_α)      (shielded)
  E_ee : electron–electron  Σ_{α<β}  1   / r̃(x_α, x_β)       (shielded)

Shielding function (ncha=3 convention, van Duin / eReaxFF):
  r̃(r; γ) = (r³ + γ⁻³)^{1/3}
  γ is a learnable parameter (units Å⁻¹); at r→0, r̃→γ⁻¹ (finite).
  At r→∞, r̃→r (unshielded Coulomb).

All charges Z are fixed effective nuclear core charges (no EEM/ACKS2).
Units: kcal/mol.  K = 332.063 kcal·Å/(mol·e²).
"""

import torch
import torch.nn as nn
import math

_K = 332.063   # kcal·Å / (mol·e²)


def _pairwise_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise distance matrix [Na, Nb] between rows of a and b."""
    diff = a.unsqueeze(1) - b.unsqueeze(0)          # [Na, Nb, 3]
    return torch.sqrt((diff ** 2).sum(-1) + 1e-9)   # [Na, Nb]


class AuroraCoulomb(nn.Module):
    """Unified Coulomb energy for nuclei + explicit electron wavepackets.

    Parameters
    ----------
    Z      : FloatTensor [N_core]  effective nuclear core charges (e)
    log_gamma : float  log of shielding parameter γ (Å⁻¹); learnable
    device : str
    """

    def __init__(self,
                 Z:         torch.Tensor,
                 log_gamma: float = math.log(1.0),
                 device:    str   = 'cpu'):
        super().__init__()
        self.register_buffer('Z', Z.float().to(device))
        self.log_gamma = nn.Parameter(torch.tensor(log_gamma, device=device))

    def forward(self,
                R: torch.Tensor,   # [N_core, 3]  nuclear positions (Å)
                x: torch.Tensor,   # [Ne, 3]      electron centres (Å)
               ) -> torch.Tensor:
        """Return total Coulomb energy E_NN + E_Ne + E_ee (kcal/mol)."""
        gamma = torch.exp(self.log_gamma)          # Å⁻¹, always positive
        gam3  = gamma.pow(-3)                      # γ⁻³

        N  = R.shape[0]
        Ne = x.shape[0]
        dev = R.device

        # ── E_NN: nucleus–nucleus (unshielded) ────────────────────────────
        r_nn  = _pairwise_dist(R, R)               # [N, N]
        mask_nn = ~torch.eye(N, dtype=torch.bool, device=dev)
        zi_zj = self.Z.unsqueeze(1) * self.Z.unsqueeze(0)  # [N, N]
        E_NN  = 0.5 * _K * (zi_zj / r_nn.clamp(min=1e-4))[mask_nn].sum()

        # ── E_Ne: nucleus–electron (shielded) ─────────────────────────────
        r_ne   = _pairwise_dist(R, x)              # [N, Ne]
        r_ne_s = (r_ne.pow(3) + gam3).pow(1.0 / 3.0)   # shielded distances
        E_Ne   = -_K * (self.Z.unsqueeze(1) / r_ne_s).sum()

        # ── E_ee: electron–electron (shielded) ────────────────────────────
        if Ne < 2:
            E_ee = torch.zeros(1, device=dev).squeeze()
        else:
            r_ee   = _pairwise_dist(x, x)          # [Ne, Ne]
            r_ee_s = (r_ee.pow(3) + gam3).pow(1.0 / 3.0)
            mask_ee = ~torch.eye(Ne, dtype=torch.bool, device=dev)
            E_ee   = 0.5 * _K * (1.0 / r_ee_s.clamp(min=1e-4))[mask_ee].sum()

        return E_NN + E_Ne + E_ee
