"""Phase L — Magic-number-aware shell correction (Module 2).

Physical picture
----------------
Jellium model (spherical metallic cavity) produces closed shells at electron
counts Ne ∈ {2, 8, 18, 20, 34, 40, ...}.  Clusters with Ne at or near a magic
number are anomalously stable; others are not.  We model this as Gaussian wells
in Ne-space:

    E_magic_shell(N_e, R) = -g_cluster(R) * Σ_M A_M * exp[-(N_e - M)^2 / (2*σ_M^2)]

where:
    M  ∈ {2, 8, 18, 20, 34}           — jellium magic numbers (extensible)
    A_M > 0                            — stabilisation amplitude [kcal/mol]
    σ_M > 0                            — shell width [electrons]
    g_cluster(R) = exp(-γ * Rg / r0)  — compact clusters get larger correction

    N_e = N_Ag − q   (1 valence e per Ag atom)

EA / IP magic shifts (from state energy differences)
----------------------------------------------------
    ΔEA_magic = E_ms(N_e_neutral, R_n) - E_ms(N_e_anion, R_a)
                where N_e_neutral = N_Ag, N_e_anion = N_Ag + 1

    ΔIP_magic = E_ms(N_e_cation, R_c) - E_ms(N_e_neutral, R_n)
                where N_e_cation = N_Ag - 1

Key physics predictions (M=8 shell)
-------------------------------------
    Ag7:  neutral Ne=7 (non-magic), anion Ne=8  (magic!)  → ΔEA > 0  [HIGH EA]
    Ag8:  neutral Ne=8 (magic!),    anion Ne=9  (non-magic) → ΔEA < 0  [LOW  EA]
    Ag9:  cation Ne=8  (magic!),    neutral Ne=9 (non-magic) → ΔIP < 0  [LOW  IP]

    Ag2:  neutral Ne=2 (magic!),    anion Ne=3  (non-magic) → ΔEA < 0  [contributes to low EA]

These match the observed DFT trends.

Trainable parameters
--------------------
    log_A_{M}     → A_M  > 0 per magic number  [kcal/mol]
    log_sigma_{M} → σ_M  > 0 per magic number  [electrons]
    log_gamma     → γ    > 0 geometry gate      [dimensionless]
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn

MAGIC_NUMBERS: List[int] = [2, 8, 18, 20, 34]

_A_INIT: Dict[int, float]     = {2: 15.0, 8: 25.0, 18: 2.0, 20: 2.0, 34: 1.0}
_SIGMA_INIT: Dict[int, float] = {m: 1.5 for m in MAGIC_NUMBERS}


def _rg(positions: torch.Tensor) -> torch.Tensor:
    centroid = positions.mean(0)
    return torch.sqrt(((positions - centroid) ** 2).sum(-1).mean() + 1e-8)


class MagicShell(nn.Module):
    """Magic-number-aware shell correction.

    Parameters
    ----------
    magic_numbers : list of int  — shell closing electron counts
    r_ref         : reference bond length for geometry gate [Å]
    gamma_init    : initial geometry gate strength (0 = no gate)
    """

    def __init__(
        self,
        magic_numbers: List[int] = MAGIC_NUMBERS,
        r_ref: float = 2.8,
        gamma_init: float = 0.1,
    ):
        super().__init__()
        self.magic_numbers = list(magic_numbers)
        self.register_buffer("r_ref", torch.tensor(r_ref))

        self.log_A     = nn.ParameterDict({
            str(m): nn.Parameter(torch.tensor(math.log(_A_INIT[m])))
            for m in self.magic_numbers
        })
        self.log_sigma = nn.ParameterDict({
            str(m): nn.Parameter(torch.tensor(math.log(_SIGMA_INIT[m])))
            for m in self.magic_numbers
        })
        self.log_gamma = nn.Parameter(torch.tensor(math.log(gamma_init)))

    # ------------------------------------------------------------------
    # Constrained accessors
    # ------------------------------------------------------------------

    def A(self, m: int) -> torch.Tensor:
        return self.log_A[str(m)].exp()

    def sigma(self, m: int) -> torch.Tensor:
        return self.log_sigma[str(m)].exp()

    @property
    def gamma(self) -> torch.Tensor:
        return self.log_gamma.exp()

    def g_cluster(self, positions: torch.Tensor) -> torch.Tensor:
        Rg = _rg(positions)
        return torch.exp(-self.gamma * Rg / self.r_ref)

    # ------------------------------------------------------------------
    # Core function: Gaussian sum over magic numbers
    # ------------------------------------------------------------------

    def _gaussian_sum(
        self,
        N_e: int,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Returns (E_magic_state, per-M contribution dict)."""
        g = self.g_cluster(positions)
        E = torch.tensor(0.0)
        contribs = {}
        for m in self.magic_numbers:
            A_m     = self.A(m)
            sigma_m = self.sigma(m)
            # Gaussian centred on magic number m
            gauss_m = A_m * torch.exp(
                -torch.tensor(float(N_e - m) ** 2 / 2.0) / sigma_m ** 2
            )
            E = E - g * gauss_m
            contribs[m] = float((-g * gauss_m).detach())
        return E, contribs

    # ------------------------------------------------------------------
    # Forward — single state
    # ------------------------------------------------------------------

    def forward(
        self,
        positions: torch.Tensor,
        n_atoms: int,
        charge: int,
    ) -> dict:
        """Magic shell energy for one cluster state [kcal/mol].

        N_e = n_atoms - charge  (1 valence e per Ag)

        Returns dict with 'energy', 'N_e', 'g_cluster', 'contributions'.
        """
        N_e = n_atoms - charge
        E_ms, contribs = self._gaussian_sum(N_e, positions)
        return {
            "energy":        E_ms.float(),
            "N_e":           N_e,
            "g_cluster":     float(self.g_cluster(positions).detach()),
            "contributions": contribs,   # {M: energy contribution [kcal/mol]}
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
        """ΔEA_magic = E_ms(Ne_neutral, R_n) - E_ms(Ne_anion, R_a)."""
        e_n, _ = self._gaussian_sum(n_atoms,     pos_neutral)
        e_a, _ = self._gaussian_sum(n_atoms + 1, pos_anion)
        return e_n - e_a

    def delta_ip(
        self,
        pos_cation: torch.Tensor,
        pos_neutral: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """ΔIP_magic = E_ms(Ne_cation, R_c) - E_ms(Ne_neutral, R_n)."""
        e_c, _ = self._gaussian_sum(n_atoms - 1, pos_cation)
        e_n, _ = self._gaussian_sum(n_atoms,     pos_neutral)
        return e_c - e_n

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def param_summary(self) -> str:
        lines = ["  MagicShell params:"]
        for m in self.magic_numbers:
            lines.append(
                f"    M={m:2d}: A={float(self.A(m).detach()):7.3f} kcal/mol  "
                f"σ={float(self.sigma(m).detach()):.3f} e"
            )
        lines.append(f"    γ = {float(self.gamma.detach()):.4f}")
        return "\n".join(lines)

    def ne_table(self, ne_max: int = 14) -> str:
        """E_magic vs Ne (geometry-gate g=1 for clarity)."""
        lines = [
            f"  {'Ne':>4}  {'E_magic(g=1)':>14}  " +
            "  ".join(f"{'M='+str(m):>10}" for m in self.magic_numbers),
        ]
        lines.append("  " + "─" * (4 + 16 + 12 * len(self.magic_numbers)))
        with torch.no_grad():
            for Ne in range(1, ne_max + 1):
                total = 0.0
                per_m = []
                for m in self.magic_numbers:
                    A_m = float(self.A(m))
                    s_m = float(self.sigma(m))
                    c_m = -A_m * math.exp(-(Ne - m) ** 2 / (2 * s_m ** 2))
                    per_m.append(f"  {c_m:>+10.2f}")
                    total += c_m
                lines.append(
                    f"  {Ne:>4}  {total:>+14.3f}  " + "  ".join(per_m)
                )
        return "\n".join(lines)
