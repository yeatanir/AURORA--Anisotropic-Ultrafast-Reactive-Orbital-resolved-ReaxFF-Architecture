"""Phase K — Smooth anion delocalization backbone correction (Module 1).

Physical picture
----------------
The AURORA Coulomb backbone underestimates EA for Ag7–Ag10 by ~25–42 kcal/mol
because the charge parametrisation does not account for the growing anion
delocalization stabilisation as cluster size increases.  This correction adds
a parity-blind, charge-weighted, size-saturating term on top of AURORA:

    E_smooth_deloc(R, N, q) = -I_anion(q) * A * f_size(N) * f_compact(Rg)

Components
----------
    I_anion(q):  1.0 (q=-1), 0.5 (q=0), 0.0 (q=+1)   — anion-weighted gate
    f_size(N)  = 1 - exp(-(N-1) / Ns)                  — saturating size ramp
    f_compact  = exp(-alpha * Rg / r_ref)               — compactness penalty

Trainable parameters
--------------------
    log_A     : unconstrained; A = exp(log_A) > 0  [kcal/mol]
    log_Ns    : unconstrained; Ns = exp(log_Ns) > 0 [atoms]
    log_alpha : unconstrained; alpha = exp(log_alpha) > 0 (small by default)

EA / IP shifts
--------------
    ΔEA = E_smooth(q=0, R_n) - E_smooth(q=-1, R_a)
         = A * f_size * (fc_anion - 0.5 * fc_neutral)     > 0

    ΔIP = E_smooth(q=+1) - E_smooth(q=0, R_n)
         = 0 - (-0.5 * A * f_size * fc_neutral)
         = +0.5 * A * f_size * fc_neutral                  > 0

Both shifts are positive when A > 0.  The smooth term raises EA and IP for
larger clusters.  The oscillatory C4+ shell (Module 2) handles the even-odd
correction on top of the corrected baseline.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from aurora_shell_common import EV_TO_KCAL


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _radius_of_gyration(positions: torch.Tensor) -> torch.Tensor:
    centroid = positions.mean(0)
    rg2 = ((positions - centroid) ** 2).sum(-1).mean()
    return torch.sqrt(rg2 + 1e-8)


_I_ANION = {-1: 1.0, 0: 0.5, 1: 0.0}


# ─────────────────────────────────────────────────────────────────────────────
# Module
# ─────────────────────────────────────────────────────────────────────────────

class SmoothDelocCorrection(nn.Module):
    """Parity-blind smooth anion delocalization backbone correction.

    Parameters
    ----------
    A_init     : initial amplitude [kcal/mol] (constrained > 0 via exp)
    Ns_init    : initial size saturation scale [atoms]
    alpha_init : initial compactness gate strength (0 = no gate)
    r_ref      : reference bond length [Å] for f_compact normalisation
    N0         : threshold — correction is zero for N ≤ N0 (fixed, not trained).
                 Set to 0 to use the original f_size = 1-exp(-(N-1)/Ns).
                 Set to n_train_max (e.g. 6) to suppress corrections in the
                 training domain and activate only for larger clusters.
    """

    def __init__(
        self,
        A_init: float = 80.0,
        Ns_init: float = 4.0,
        alpha_init: float = 0.05,
        r_ref: float = 2.8,
        N0: float = 0.0,
    ):
        super().__init__()
        self.log_A     = nn.Parameter(torch.tensor(math.log(A_init)))
        self.log_Ns    = nn.Parameter(torch.tensor(math.log(Ns_init)))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha_init)))
        self.register_buffer("r_ref", torch.tensor(r_ref))
        self.register_buffer("N0", torch.tensor(float(N0)))

    # ------------------------------------------------------------------
    # Constrained accessors
    # ------------------------------------------------------------------

    @property
    def A(self) -> torch.Tensor:
        return self.log_A.exp()

    @property
    def Ns(self) -> torch.Tensor:
        return self.log_Ns.exp()

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    # ------------------------------------------------------------------
    # Component functions
    # ------------------------------------------------------------------

    def f_size(self, n_atoms: int) -> torch.Tensor:
        """Saturating size gate: 1 - exp(-(max(N-N0, 0))/Ns).

        When N0=0 this reduces to 1 - exp(-(N-1)/Ns) (original form).
        When N0>0 the correction is exactly zero for N ≤ N0, activating
        only for larger clusters.  N0 is a fixed buffer (not trained).
        """
        N_eff = max(float(n_atoms) - float(self.N0), 0.0)
        if N_eff == 0.0:
            return torch.zeros(1).squeeze()
        return 1.0 - torch.exp(-torch.tensor(N_eff) / self.Ns)

    def f_compact(self, positions: torch.Tensor) -> torch.Tensor:
        """Compactness gate: exp(-alpha * Rg / r_ref).

        Compact clusters (small Rg) get a factor close to 1;
        diffuse clusters are attenuated.  alpha ≈ 0 disables this gate.
        """
        Rg = _radius_of_gyration(positions)
        return torch.exp(-self.alpha * Rg / self.r_ref)

    # ------------------------------------------------------------------
    # Forward — single (R, N, q) state
    # ------------------------------------------------------------------

    def forward(
        self,
        positions: torch.Tensor,
        n_atoms: int,
        charge: int,
    ) -> dict:
        """Smooth delocalization energy for one cluster state [kcal/mol].

        Returns
        -------
        dict with keys:
            'energy'    : scalar float32 tensor (differentiable through A, Ns, alpha)
            'f_size'    : float diagnostic
            'f_compact' : float diagnostic
            'Rg'        : float diagnostic [Å]
        """
        ia = _I_ANION.get(charge, 0.0)
        fs = self.f_size(n_atoms)
        fc = self.f_compact(positions)
        Rg = _radius_of_gyration(positions)

        E_smooth = -ia * self.A * fs * fc

        return {
            "energy":    E_smooth.float(),
            "f_size":    float(fs.detach()),
            "f_compact": float(fc.detach()),
            "Rg":        float(Rg.detach()),
        }

    # ------------------------------------------------------------------
    # EA / IP shift helpers
    # ------------------------------------------------------------------

    def delta_ea(
        self,
        pos_neutral: torch.Tensor,
        pos_anion: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """EA shift: E_smooth(q=0) - E_smooth(q=-1)  [kcal/mol]."""
        e_n = self.forward(pos_neutral, n_atoms, 0)["energy"]
        e_a = self.forward(pos_anion,   n_atoms, -1)["energy"]
        return e_n - e_a

    def delta_ip(
        self,
        pos_cation: torch.Tensor,
        pos_neutral: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """IP shift: E_smooth(q=+1) - E_smooth(q=0)  [kcal/mol]."""
        e_c = self.forward(pos_cation,  n_atoms, +1)["energy"]
        e_n = self.forward(pos_neutral, n_atoms,  0)["energy"]
        return e_c - e_n

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def param_summary(self) -> str:
        return (
            f"  SmoothDeloc params:\n"
            f"    A     = {float(self.A.detach()):8.3f} kcal/mol\n"
            f"    Ns    = {float(self.Ns.detach()):8.3f} atoms\n"
            f"    alpha = {float(self.alpha.detach()):8.4f}\n"
            f"    N0    = {float(self.N0):8.1f} (threshold, fixed)\n"
        )

    def size_table(self, n_max: int = 12) -> str:
        lines = [
            f"  {'N':>4}  {'f_size':>8}  {'ΔEA_approx':>12}",
            f"  {'─'*4}  {'─'*8}  {'─'*12}",
        ]
        for n in range(2, n_max + 1):
            fs = float(self.f_size(n).detach())
            dea_approx = float(self.A.detach()) * fs * 0.5
            lines.append(f"  {n:>4}  {fs:>8.4f}  {dea_approx:>+12.2f} kcal/mol")
        return "\n".join(lines)
