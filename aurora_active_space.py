"""
aurora_active_space.py — AURORA Component 1: Global Electron Pool
═════════════════════════════════════════════════════════════════════════════
Single shared pool of Ne explicit electrons as anisotropic semiclassical
wavepackets.  Three learnable DoF per electron:

  x     [Ne, 3]  — wavepacket centre (Å)
  log_s [Ne]     — log(width); s = exp(log_s).clamp(s_min, s_max)
  c_lm  [Ne, 9]  — shape coefficients (l=0,1,2); L2-normalised on forward()

Spin is fixed at construction (alternating ↑↓) and never trained.

eFF lineage (Su & Goddard 2007)
───────────────────────────────
Setting c_lm = [1, 0, …, 0] reduces forward() to the isotropic eFF Gaussian.
The l=1,2 channels add p- and d-orbital anisotropy needed for Au/Ag d-bands.
"""

import torch
import torch.nn as nn

_S_MIN = 0.2   # Å
_S_MAX = 5.0   # Å


class AuroraActiveSpace(nn.Module):
    """Global electron pool.

    Parameters
    ----------
    num_electrons : int
    s_min, s_max  : float  width clamp (Å)
    device        : str
    """

    L_MAX    = 2
    N_COEFFS = 9   # 1(s) + 3(p) + 5(d)

    def __init__(self,
                 num_electrons: int,
                 s_min: float = _S_MIN,
                 s_max: float = _S_MAX,
                 device: str  = 'cpu'):
        super().__init__()
        self.Ne    = num_electrons
        self.s_min = s_min
        self.s_max = s_max

        self.x     = nn.Parameter(torch.randn(num_electrons, 3, device=device))
        self.log_s = nn.Parameter(torch.zeros(num_electrons, device=device))
        self.c_lm  = nn.Parameter(torch.randn(num_electrons, 9, device=device))

        spin = torch.ones(num_electrons, device=device)
        spin[1::2] = -1.0
        self.register_buffer('spin', spin)

    def forward(self):
        """Return (x, s, c, spin) with constraints applied.

        s  = exp(log_s).clamp(s_min, s_max)
        c  = c_lm / (‖c_lm‖₂ + ε)   — unit L2 norm per electron
        """
        s = torch.exp(self.log_s).clamp(self.s_min, self.s_max)
        c = self.c_lm / (self.c_lm.norm(dim=-1, keepdim=True) + 1e-8)
        return self.x, s, c, self.spin

    def extra_repr(self):
        return f"Ne={self.Ne}, s_clamp=[{self.s_min}, {self.s_max}]"
