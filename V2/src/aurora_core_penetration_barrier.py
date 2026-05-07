"""G3 — Core-penetration domain-of-validity barrier.

This is NOT a physical interaction term. It is a constraint that makes the
Ag nuclear core region physically inaccessible to injected electrons.

Distinction from G1 d-core Pauli:
  G1: physical Pauli/orthogonality repulsion in the VALENCE region (r ~ 0.8–2 Å).
      Models the overlap between injected electron and Ag 4d¹⁰ shell density.
      Has real physics behind it — enters the energy for correctly relaxed states.

  G3: domain-of-validity barrier in the CORE region (r < r_c ~ 0.6–0.8 Å).
      Frozen Ag model: the 4d¹⁰ shell is not deformable, so an injected
      electron cannot enter the core without requiring a full many-body QM
      treatment that is outside this model's scope. G3 enforces that constraint.

Functional form (smooth wall, differentiable at r=0):

  E_barrier = A_c × Σ_{α:inj_e} Σ_I softplus((r_c − r_Iα) / δ)²

  where:
    A_c > 0 : amplitude (kcal/mol) — energy scale of the wall at the boundary
    r_c > 0 : exclusion radius (Å) — core boundary; typically 0.65–0.80 Å
    δ   > 0 : wall sharpness (Å) — transition width; small δ → steep wall
    I       : Ag nucleus index
    α       : injected electron index only
    r_Iα    : |R_I − x_α|

  When r_Iα >> r_c: softplus((r_c − r_Iα)/δ) ≈ 0 → barrier inactive
  When r_Iα = r_c:  softplus(0)² = ln(2)² ≈ 0.480 kcal/mol per site per A_c
  When r_Iα << r_c: barrier grows proportional to (r_c − r_Iα)/δ

Parameter initialisation (analytically motivated):
  A_c_init   = 500 kcal/mol  — enough to penalise collapse at r~0.59 Å by ~1000 kcal
  r_c_init   = 0.70 Å        — boundary between core and valence
  delta_init = 0.10 Å        — steep wall (< 0.1 Å transition region)

MPS note: uses float masking throughout (not boolean indexing) to avoid MPS
autograd gradient-zeroing bug.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_coulomb import inv_softplus

try:
    from aurora_carrier_offset import CARRIER_TYPE_INJECTED_ELECTRON
except ImportError:
    CARRIER_TYPE_INJECTED_ELECTRON = 2


class AuroraCorePenetrationBarrier(nn.Module):
    """Domain-of-validity smooth wall for injected electrons.

    E_barrier = A_c × Σ_{α:inj_e} Σ_I softplus((r_c − r_Iα) / δ)²

    Parameters A_c, r_c, δ are trainable via softplus.
    Injected holes and mobile carriers are unaffected (float mask).
    """

    def __init__(
        self,
        A_c_init: float = 500.0,
        r_c_init: float = 0.70,
        delta_init: float = 0.10,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        kwargs: dict = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device

        self.raw_A_c    = nn.Parameter(inv_softplus(torch.tensor(A_c_init,   **kwargs)))
        self.raw_r_c    = nn.Parameter(inv_softplus(torch.tensor(r_c_init,   **kwargs)))
        self.raw_delta  = nn.Parameter(inv_softplus(torch.tensor(delta_init, **kwargs)))

    @property
    def A_c(self) -> torch.Tensor:
        return F.softplus(self.raw_A_c) + 1e-6

    @property
    def r_c(self) -> torch.Tensor:
        return F.softplus(self.raw_r_c) + 1e-4

    @property
    def delta(self) -> torch.Tensor:
        return F.softplus(self.raw_delta) + 1e-4

    def forward(
        self,
        R: torch.Tensor,
        x: torch.Tensor,
        carrier_type_id: torch.Tensor,
    ) -> dict:
        """Compute core-penetration barrier energy for injected electrons.

        Args:
            R:               [n_atoms, 3]    Ag nuclear positions (Å)
            x:               [n_carriers, 3] carrier positions (Å)
            carrier_type_id: [n_carriers]    integer type IDs

        Returns dict with:
            E_core_barrier : scalar total energy (kcal/mol) — always ≥ 0
            wall_per_pair  : [n_atoms, n_carriers] softplus² values (detached)
            min_r          : float minimum r_Iα across injected electrons (detached)
            n_inj_e        : int
            A_c            : float
            r_c            : float
            delta          : float
        """
        inj_e_mask = carrier_type_id == CARRIER_TYPE_INJECTED_ELECTRON
        n_inj_e    = int(inj_e_mask.sum())
        zero       = R.sum() * 0.0

        if n_inj_e == 0:
            n_atoms = R.shape[0]; n_car = x.shape[0]
            return {
                "E_core_barrier": zero,
                "wall_per_pair":  torch.zeros(n_atoms, n_car, dtype=R.dtype, device=R.device),
                "min_r":          float("inf"),
                "n_inj_e":        0,
                "A_c":            float(self.A_c.detach()),
                "r_c":            float(self.r_c.detach()),
                "delta":          float(self.delta.detach()),
            }

        # Float mask — MPS-safe
        mask_float = inj_e_mask.to(dtype=R.dtype)          # [n_carriers]

        # r_Iα = ||R_I − x_α||  shape [n_atoms, n_carriers]
        diff  = R[:, None, :] - x[None, :, :]              # [n_atoms, n_carriers, 3]
        r2_Ia = (diff * diff).sum(dim=-1)                   # [n_atoms, n_carriers]
        r_Ia  = r2_Ia.add(1e-12).sqrt()                    # [n_atoms, n_carriers] — safe sqrt

        # Smooth wall: softplus((r_c − r_Iα) / δ)²
        r_c   = self.r_c
        delta = self.delta
        wall  = F.softplus((r_c - r_Ia) / delta) ** 2      # [n_atoms, n_carriers]

        # Mask non-injected-electron carriers
        wall_masked = wall * mask_float[None, :]            # [n_atoms, n_carriers]

        E_total = self.A_c * wall_masked.sum()

        # Diagnostics (detached)
        with torch.no_grad():
            r_Ia_inj = r_Ia * mask_float[None, :] + 1e6 * (1.0 - mask_float[None, :])
            min_r = float(r_Ia_inj.min())

        return {
            "E_core_barrier": E_total,
            "wall_per_pair":  wall_masked.detach(),
            "min_r":          min_r,
            "n_inj_e":        n_inj_e,
            "A_c":            float(self.A_c.detach()),
            "r_c":            float(self.r_c.detach()),
            "delta":          float(self.delta.detach()),
        }
