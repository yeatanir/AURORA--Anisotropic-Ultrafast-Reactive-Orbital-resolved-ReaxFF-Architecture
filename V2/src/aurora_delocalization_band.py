"""Injected-electron multi-center delocalization stabilization.

Physics motivation:
  In metallic clusters, electrons are stabilized by delocalization across
  multiple atomic centers — the second-moment tight-binding / Finnis–Sinclair
  picture. The band energy scales as −A√(Σ φ_ij) where φ is a hopping/overlap
  measure. For an injected electron at position x_α, the overlap with each
  Ag site I is a Gaussian, and the "band strength" is the root-sum-square of
  those overlaps over all centers.

  This stabilizes the delocalized state (large Σ_I S²_Iα) relative to the
  localized state (S²_Iα peaked at one site). It does NOT apply to holes (the
  d-band quenches them differently).

Functional form:

  S_Iα = exp( −r²_Iα / (s²_α + σ²_deloc) )

  E_deloc = −A_deloc × Σ_{α: inj_e} sqrt( ε + Σ_I S²_Iα )

  where:
    A_deloc   > 0   : amplitude (kcal/mol), softplus-parameterised
    σ_deloc   > 0   : delocalization width (Å), softplus-parameterised
    I               : Ag nucleus index
    α               : injected electron index only
    s_α             : injected electron Gaussian width from active_space.s
    r_Iα            : |R_I − x_α| (nucleus–carrier distance)
    ε = 1e-8        : numerical stabilizer inside sqrt

  Because the sign is negative: a carrier with overlap across MANY atoms
  (delocalized) has larger Σ_I S²_Iα → larger band_strength → more negative
  E_deloc → lower total energy. Delocalized states are preferred.

  A localized carrier (large S²_Iα for one I, ~0 for all others) has a smaller
  Σ_I S²_Iα than a delocalized carrier at the same mean distance from all Ag.
  The sqrt further dampens the relative gain from localization vs. delocalization.

Parameters:
  A_deloc_init   = 20 kcal/mol   (modest stabilization; does not swamp d-core)
  sigma_deloc_init = 1.5 Å       (wider than d-core σ_d=0.8; captures multi-site overlap)

MPS autograd note:
  Uses float masking (not boolean indexing) to preserve gradient paths on MPS.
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

_EPS = 1e-8  # sqrt stabilizer


class AuroraDelocalizationBand(nn.Module):
    """Second-moment / Finnis-Sinclair delocalization for injected electrons.

    E_deloc = −A_deloc × Σ_{α:inj_e} sqrt( ε + Σ_I S²_Iα )

    S_Iα = exp(−r²_Iα / (s²_α + σ²_deloc))

    A_deloc and σ_deloc are trainable via softplus.
    When A_deloc = 0, this module contributes nothing.
    """

    def __init__(
        self,
        A_deloc_init: float = 20.0,
        sigma_deloc_init: float = 1.5,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        kwargs: dict = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device

        self.raw_A_deloc = nn.Parameter(
            inv_softplus(torch.tensor(A_deloc_init, **kwargs))
        )
        self.raw_sigma_deloc = nn.Parameter(
            inv_softplus(torch.tensor(sigma_deloc_init, **kwargs))
        )

    @property
    def A_deloc(self) -> torch.Tensor:
        return F.softplus(self.raw_A_deloc) + 1e-6

    @property
    def sigma_deloc(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma_deloc) + 1e-4

    def forward(
        self,
        R: torch.Tensor,
        x: torch.Tensor,
        s: torch.Tensor,
        carrier_type_id: torch.Tensor,
    ) -> dict:
        """Compute delocalization band energy for injected electrons.

        Args:
            R:               [n_atoms, 3]    Ag nuclear positions (Å)
            x:               [n_carriers, 3] carrier positions (Å)
            s:               [n_carriers]    carrier widths (Å) from active.s
            carrier_type_id: [n_carriers]    integer type IDs

        Returns dict with:
            E_deloc_band        : scalar total energy (kcal/mol, negative = stabilizing)
            band_strength_per_e : [n_inj_e] per-carrier sqrt(ε + Σ_I S²) (detached)
            S2_sum_per_e        : [n_inj_e] per-carrier Σ_I S²_Iα (detached)
            overlap_sum_per_e   : [n_inj_e] per-carrier Σ_I S_Iα (detached)
            n_inj_e             : int
            A_deloc             : float
            sigma_deloc         : float
        """
        inj_e_mask = carrier_type_id == CARRIER_TYPE_INJECTED_ELECTRON
        n_inj_e    = int(inj_e_mask.sum())
        zero       = R.sum() * 0.0
        n_atoms    = R.shape[0]

        if n_inj_e == 0:
            return {
                "E_deloc_band":        zero,
                "band_strength_per_e": torch.zeros(0, dtype=R.dtype, device=R.device),
                "S2_sum_per_e":        torch.zeros(0, dtype=R.dtype, device=R.device),
                "overlap_sum_per_e":   torch.zeros(0, dtype=R.dtype, device=R.device),
                "n_inj_e":             0,
                "A_deloc":             float(self.A_deloc.detach()),
                "sigma_deloc":         float(self.sigma_deloc.detach()),
            }

        # Float masking — avoids MPS boolean-indexing autograd bug.
        mask_float  = inj_e_mask.to(dtype=R.dtype)  # [n_carriers]

        # Pairwise squared distances: [n_atoms, n_carriers]
        diff   = R[:, None, :] - x[None, :, :]       # [n_atoms, n_carriers, 3]
        r2_Ia  = (diff * diff).sum(dim=-1)            # [n_atoms, n_carriers]

        # Gaussian overlap S_Iα with combined width (s²_α + σ²_deloc)
        sigma_deloc = self.sigma_deloc
        width2  = s[None, :] ** 2 + sigma_deloc ** 2  # [1, n_carriers], broadcast
        S_Ia    = torch.exp(-r2_Ia / width2)           # [n_atoms, n_carriers]

        # S²_Iα summed over atoms for each carrier: Σ_I S²_Iα → [n_carriers]
        S2_sum  = (S_Ia ** 2).sum(dim=0)              # [n_carriers]

        # Band strength per carrier: sqrt(ε + Σ_I S²_Iα)
        band_strength = torch.sqrt(S2_sum + _EPS)     # [n_carriers]

        # Apply injected-electron mask and sum
        # E_deloc = -A_deloc × Σ_{α:inj_e} band_strength_α
        E_total = -self.A_deloc * (band_strength * mask_float).sum()

        # Diagnostics — use boolean index only on detached tensors (read-only)
        with torch.no_grad():
            bs_per_e   = band_strength[inj_e_mask].detach()
            S2_per_e   = S2_sum[inj_e_mask].detach()
            ov_per_e   = S_Ia.sum(dim=0)[inj_e_mask].detach()

        return {
            "E_deloc_band":        E_total,
            "band_strength_per_e": bs_per_e,
            "S2_sum_per_e":        S2_per_e,
            "overlap_sum_per_e":   ov_per_e,
            "n_inj_e":             n_inj_e,
            "A_deloc":             float(self.A_deloc.detach()),
            "sigma_deloc":         float(self.sigma_deloc.detach()),
        }
