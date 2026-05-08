"""Phase M — Ne=8 jellium magic-number correction (M=8 only, no geometry gate).

Physical model
--------------
Jellium (spherical-cavity) theory predicts closed-shell stability at
electron counts Ne ∈ {2, 8, 18, 20, 34, ...}.  This module isolates the
M=8 effect which is the dominant magic-number feature in Ag₂–Ag₁₀:

    E_magic(N_e) = -A8 * exp[-(N_e - 8)^2 / (2 * sigma8^2)]   [kcal/mol]

    N_e = N_Ag - q     (1 valence electron per Ag atom)

No geometry gate (g_cluster ≡ 1).  Phase L showed that the geometry gate
(γ parameter) is a source of degenerate collapse; removing it keeps the
model identifiable with only two parameters.

EA / IP magic shifts (state-energy differences)
------------------------------------------------
    ΔEA_magic = E_magic(Ne_neutral) − E_magic(Ne_anion)
              = E_magic(N_Ag)        − E_magic(N_Ag + 1)

    ΔIP_magic = E_magic(Ne_cation)   − E_magic(Ne_neutral)
              = E_magic(N_Ag - 1)    − E_magic(N_Ag)

Key Ne=8 predictions
--------------------
    Ag7:  Ne_n=7, Ne_a=8  → ΔEA > 0  [anion closes Ne=8 shell → HIGH EA]
    Ag8:  Ne_n=8, Ne_a=9  → ΔEA < 0  [neutral is magic → LOW EA]
    Ag9:  Ne_c=8, Ne_n=9  → ΔIP < 0  [cation closes Ne=8 shell → LOW IP]

The ΔEA corrections for Ag7 and Ag8 are SYMMETRIC in sign
(equal magnitude ±Δ, opposite sign).  This is a fundamental constraint:
the best-case Ag7/Ag8 MAE floor from a single Gaussian is ~5 kcal/mol.

Trainable parameters
--------------------
    log_A8     → A8     > 0  [kcal/mol]   amplitude of magic stabilisation
    log_sigma8 → sigma8 > 0  [electrons]  shell width (determines how many
                                           Ne values are affected)
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn


class MagicNe8(nn.Module):
    """Ne=8 jellium magic-number state-energy correction.

    Parameters
    ----------
    A8_init     : initial amplitude [kcal/mol]
    sigma8_init : initial shell width [electrons]
    """

    def __init__(self, A8_init: float = 15.0, sigma8_init: float = 1.0):
        super().__init__()
        self.log_A8     = nn.Parameter(torch.tensor(math.log(A8_init)))
        self.log_sigma8 = nn.Parameter(torch.tensor(math.log(sigma8_init)))

    @property
    def A8(self) -> torch.Tensor:
        return self.log_A8.exp()

    @property
    def sigma8(self) -> torch.Tensor:
        return self.log_sigma8.exp()

    def energy(self, n_atoms: int, charge: int) -> torch.Tensor:
        """E_magic(Ne) for one charge state [kcal/mol]."""
        Ne = float(n_atoms - charge)
        return -self.A8 * torch.exp(
            -torch.tensor((Ne - 8.0) ** 2) / (2.0 * self.sigma8 ** 2)
        )

    def delta_ea(self, n_atoms: int) -> torch.Tensor:
        """ΔEA = E_magic(Ne_neutral) − E_magic(Ne_anion)."""
        return self.energy(n_atoms, 0) - self.energy(n_atoms, -1)

    def delta_ip(self, n_atoms: int) -> torch.Tensor:
        """ΔIP = E_magic(Ne_cation) − E_magic(Ne_neutral)."""
        return self.energy(n_atoms, +1) - self.energy(n_atoms, 0)

    def param_summary(self) -> str:
        return (
            f"  MagicNe8 params:\n"
            f"    A8     = {float(self.A8.detach()):7.3f} kcal/mol\n"
            f"    sigma8 = {float(self.sigma8.detach()):7.3f} e\n"
        )

    def ne_scan(self, n_range: List[int] | None = None) -> str:
        """E_magic and implied ΔEA/ΔIP if this Ne is the neutral state."""
        if n_range is None:
            n_range = list(range(1, 13))
        lines = [
            f"  {'NAg':>4}  {'Ne_n':>5}  {'E_magic(n)':>12}  "
            f"{'ΔEA(n→n+1)':>12}  {'ΔIP(n-1→n)':>12}"
        ]
        lines.append("  " + "─" * 55)
        with torch.no_grad():
            for n in n_range:
                e_n = float(self.energy(n, 0))
                dea = float(self.delta_ea(n))
                dip = float(self.delta_ip(n))
                lines.append(
                    f"  {n:>4}  {n:>5}  {e_n:>+12.3f}  {dea:>+12.3f}  {dip:>+12.3f}"
                )
        return "\n".join(lines)
