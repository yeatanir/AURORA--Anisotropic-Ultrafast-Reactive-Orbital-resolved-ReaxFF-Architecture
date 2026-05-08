"""Phase L — Metallic charging / work-function smooth backbone correction.

Physical model
--------------
For finite metal clusters, the energy of a charged state relative to the neutral
follows a classical metallic charging model (finite-size work function):

    E_charge_smooth(R, N, q) = q * mu(R) + q^2 / (2 * C(R))

where:
    mu(R)  = mu0 + mu1 / R_eff     [kcal/mol]   — work-function analog
    C(R)   = C0 * R_eff            [kcal/mol]   — capacitance ∝ effective radius

    R_eff  = radius of gyration Rg [Angstrom]

EA / IP shifts (q=0 is the reference, E_cs(q=0) ≡ 0)
----------------------------------------------------
    ΔEA = E_cs(q=0, R_n) - E_cs(q=-1, R_a)
         = mu(Rg_a) - 1/(2*C(Rg_a))         (uses anion geometry)

    ΔIP = E_cs(q=+1, R_c) - E_cs(q=0, R_n)
         = mu(Rg_c) + 1/(2*C(Rg_c))         (uses cation geometry)

Crucially:
    ΔIP - ΔEA ≈ 1/C(Rg)    (Coulomb charging energy, size-dependent)
    ΔIP + ΔEA ≈ 2*mu        (twice the work-function correction)

Unlike Phase K (ΔEA = ΔIP by construction), here EA and IP shift by DIFFERENT
amounts, naturally capturing the asymmetry between electron attachment (EA) and
removal (IP) at the same cluster size.

Trainable parameters
--------------------
    mu0    : bulk work-function offset [kcal/mol]
    mu1    : 1/R curvature correction [kcal/mol·Å]
    log_C0 : log(capacitance prefactor), C0 = exp(log_C0) > 0
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def _rg(positions: torch.Tensor) -> torch.Tensor:
    centroid = positions.mean(0)
    rg2 = ((positions - centroid) ** 2).sum(-1).mean()
    return torch.sqrt(rg2 + 1e-8)


class ChargeSmooth(nn.Module):
    """Metallic charging / work-function energy correction.

    Parameters
    ----------
    mu0_init   : initial bulk work-function offset [kcal/mol]
    mu1_init   : initial 1/R curvature coefficient [kcal/mol·Å]
    C0_init    : initial capacitance prefactor [kcal/mol / Å] (constrained > 0)
    rg_eps     : regularisation for small Rg to avoid 1/Rg singularity [Å]
    """

    def __init__(
        self,
        mu0_init: float = 0.0,
        mu1_init: float = 5.0,
        C0_init: float = 1.0,
        rg_eps: float = 0.1,
    ):
        super().__init__()
        self.mu0    = nn.Parameter(torch.tensor(mu0_init))
        self.mu1    = nn.Parameter(torch.tensor(mu1_init))
        self.log_C0 = nn.Parameter(torch.tensor(math.log(C0_init)))
        self.register_buffer("rg_eps", torch.tensor(rg_eps))

    @property
    def C0(self) -> torch.Tensor:
        return self.log_C0.exp()

    def mu(self, positions: torch.Tensor) -> torch.Tensor:
        """Work-function correction: mu0 + mu1 / (Rg + eps)."""
        Rg = _rg(positions)
        return self.mu0 + self.mu1 / (Rg + self.rg_eps)

    def C(self, positions: torch.Tensor) -> torch.Tensor:
        """Capacitance: C0 * Rg."""
        return self.C0 * _rg(positions)

    # ------------------------------------------------------------------
    # Forward — single state
    # ------------------------------------------------------------------

    def forward(
        self,
        positions: torch.Tensor,
        n_atoms: int,
        charge: int,
    ) -> dict:
        """Charge-smooth energy for one state [kcal/mol].

        E_cs(q=0) ≡ 0 (neutral is the reference).
        E_cs(q=-1) = -mu + 1/(2C)
        E_cs(q=+1) = +mu + 1/(2C)

        Returns dict with 'energy' (scalar tensor), 'mu', 'C', 'Rg'.
        """
        q   = float(charge)
        Rg  = _rg(positions)
        mu  = self.mu0 + self.mu1 / (Rg + self.rg_eps)
        Cap = self.C0 * Rg

        if charge == 0:
            E_cs = torch.zeros(1).squeeze()
        else:
            E_cs = q * mu + (q ** 2) / (2.0 * Cap)

        return {
            "energy": E_cs.float(),
            "mu":     float(mu.detach()),
            "C":      float(Cap.detach()),
            "Rg":     float(Rg.detach()),
        }

    # ------------------------------------------------------------------
    # EA / IP helpers
    # ------------------------------------------------------------------

    def delta_ea(
        self,
        pos_neutral: torch.Tensor,
        pos_anion: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """ΔEA = E_cs(q=0, R_n) - E_cs(q=-1, R_a) = mu(R_a) - 1/(2*C(R_a))."""
        e_n = self.forward(pos_neutral, n_atoms,  0)["energy"]
        e_a = self.forward(pos_anion,   n_atoms, -1)["energy"]
        return e_n - e_a

    def delta_ip(
        self,
        pos_cation: torch.Tensor,
        pos_neutral: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """ΔIP = E_cs(q=+1, R_c) - E_cs(q=0, R_n) = mu(R_c) + 1/(2*C(R_c))."""
        e_c = self.forward(pos_cation,  n_atoms, +1)["energy"]
        e_n = self.forward(pos_neutral, n_atoms,  0)["energy"]
        return e_c - e_n

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def param_summary(self) -> str:
        return (
            f"  ChargeSmooth params:\n"
            f"    mu0  = {float(self.mu0.detach()):+8.3f} kcal/mol\n"
            f"    mu1  = {float(self.mu1.detach()):+8.3f} kcal/mol·Å\n"
            f"    C0   = {float(self.C0.detach()):+8.4f} kcal/mol/Å\n"
        )

    def size_table(self, rg_range: list | None = None) -> str:
        """ΔEA and ΔIP vs Rg (approximation, assuming Rg_a=Rg_c=Rg_n=Rg)."""
        if rg_range is None:
            rg_range = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        lines = [
            f"  {'Rg':>6}  {'mu':>8}  {'1/C':>8}  {'ΔEA≈':>8}  {'ΔIP≈':>8}",
            f"  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}",
        ]
        with torch.no_grad():
            for rg in rg_range:
                rg_t = torch.tensor(rg)
                mu   = float(self.mu0 + self.mu1 / (rg_t + self.rg_eps))
                inv_c = float(1.0 / (self.C0 * rg_t))
                lines.append(
                    f"  {rg:>6.2f}  {mu:>+8.2f}  {inv_c:>8.2f}  "
                    f"{mu - inv_c/2:>+8.2f}  {mu + inv_c/2:>+8.2f}"
                )
        return "\n".join(lines)
