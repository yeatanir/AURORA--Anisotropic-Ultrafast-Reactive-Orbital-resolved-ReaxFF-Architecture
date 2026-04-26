"""
aurora_active_space.py — AURORA Component 1: Anisotropic Electron Wavepackets
═══════════════════════════════════════════════════════════════════════════════
Parameterises explicit conduction/valence electrons as semiclassical wavepackets
with anisotropic angular shape coefficients up to l_max=2 (s, p, d orbitals).

  ψ_i(r) ∝ exp(-|r - x_i|² / s_i²) Σ_{l=0}^{2} Σ_{m=-l}^{l} c_lm^(i) Y_lm(r̂ - x_i)

Extended Lagrangian variables propagated by aurora_dynamics.py:
  x     [Ne, 3]  — wavepacket centres (Å)
  log_s [Ne]     — log(width);  width s_i = exp(log_s_i) > 0 always
  c_lm  [Ne, 9]  — spherical harmonic shape coefficients (l=0..2)

Static buffer:
  spin  [Ne]     — +1 or -1, fixed at construction, never trained

Irreps layout for c_lm (matches aurora_ml_pauli.py):
  index 0          : l=0, m=0    (s)
  index 1,2,3      : l=1, m=-1,0,+1  (p)
  index 4,5,6,7,8  : l=2, m=-2,-1,0,+1,+2  (d)
"""

import math
import torch
import torch.nn as nn


class AuroraActiveSpace(nn.Module):
    """Explicit electron wavepacket descriptor for Au/Ag valence/conduction electrons.

    l_max is fixed at 2 (s, p, d); the irreps string "1x0e + 1x1o + 1x2e" yields
    exactly 9 coefficients per electron.
    """

    L_MAX    = 2
    N_COEFFS = 9   # 1 (s) + 3 (p) + 5 (d)

    def __init__(self,
                 num_electrons: int,
                 device: str = 'cpu'):
        super().__init__()
        assert num_electrons > 0, "Need at least one electron"
        self.Ne       = num_electrons
        self.l_max    = self.L_MAX
        self.n_coeffs = self.N_COEFFS

        # ── Extended Lagrangian variables (all nn.Parameter → Autograd) ───────
        # x: wavepacket centres, Å
        self.x = nn.Parameter(torch.empty(self.Ne, 3, device=device))
        # log_s: log(width) keeps width positive without a clamp
        self.log_s = nn.Parameter(torch.empty(self.Ne, device=device))
        # c_lm: shape coefficients; initialised to 0 → pure isotropic Gaussian
        self.c_lm = nn.Parameter(torch.zeros(self.Ne, self.N_COEFFS, device=device))

        # ── Static spin buffer — set once, never differentiated ───────────────
        # Default: all spin-up; caller should call assign_spins() to set pairing
        self.register_buffer('spin', torch.ones(self.Ne, device=device))

        self._init_weights()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_weights(self):
        # Spread centres over a ~4 Å cube; width initialised to 1.0 Å
        nn.init.uniform_(self.x, -2.0, 2.0)
        nn.init.constant_(self.log_s, math.log(1.0))
        # c_lm stays zero → isotropic (s-only) at start; anisotropy grows during training

    # ─────────────────────────────────────────────────────────────────────────

    def widths(self) -> torch.Tensor:
        """Return s_i = exp(log_s_i), shape [Ne]. Always positive."""
        return torch.exp(self.log_s)

    def assign_spins(self, spins: torch.Tensor):
        """Copy spin values (+1/-1 integer tensor, shape [Ne]) into the buffer.

        Call this after construction to wire up the spin pairing (e.g. alternating
        up/down for a closed-shell metal).
        """
        assert spins.shape == (self.Ne,), \
            f"assign_spins: expected shape ({self.Ne},), got {spins.shape}"
        self.spin.copy_(spins.to(self.spin.dtype).to(self.spin.device))

    def alternating_spins(self):
        """Convenience: assign +1, -1, +1, -1, ... (paired closed-shell init)."""
        s = torch.ones(self.Ne, dtype=torch.float32)
        s[1::2] = -1.0
        self.assign_spins(s)

    # ─────────────────────────────────────────────────────────────────────────

    def extra_repr(self) -> str:
        return (f"Ne={self.Ne}, l_max={self.l_max}, "
                f"n_coeffs={self.n_coeffs}, "
                f"irreps='1x0e + 1x1o + 1x2e'")
