"""Inverse-participation-ratio (IPR) delocalization penalty for injected carriers.

Motivation (Phase F0 audit findings):
  For Ag5 and Ag6, the injected electron (anion) or hole (cation) collapses
  to ONE nucleus with Q_eff spread ≈ 1.0.  This creates a massive Coulomb
  (de)stabilization that the model cannot fix by re-weighting existing channels —
  E_aniso_ne and E_corr are both INACTIVE in the Phase D checkpoint.

  The fix: add an energy PENALTY that scales with carrier localization.

Physics:
  IPR_I = Σ_α w²_{I,α}   (Inverse Participation Ratio of carrier I)

    IPR = 1.0  ↔  fully localized on one atom   (maximum penalty)
    IPR = 1/N  ↔  uniformly delocalized over N   (minimum penalty, decreases with n)

  E_redox_deloc = a_e * Σ_{I: injected_e} IPR_I
                + a_h * Σ_{I: injected_h} IPR_I

  a_e, a_h ≥ 0: increasing these penalizes localization, forcing the carrier
  outward.  Initialized to zero → Phase D behaviour unchanged.

  Only applied to injected carriers.  D-band and conduction carriers are
  unaffected (they always localize near their respective nuclei by design).

Integration in AuroraNet.forward():
    deloc_info = self.redox_deloc(overlap_info["ownership"],
                                   self.active.carrier_type_id)
    E_total += deloc_info["E_redox_deloc"]
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_carrier_offset import (
    CARRIER_TYPE_INJECTED_ELECTRON,
    CARRIER_TYPE_INJECTED_HOLE,
)


class AuroraRedoxDelocalization(nn.Module):
    """IPR-based delocalization penalty for injected carriers.

    Parameters
    ----------
    init_a_e, init_a_h : float
        Initial (physical-space) values of the IPR coefficients.
        Default 0.0 → no penalty, Phase D equivalent.
        Positive values penalize carrier localization.
    device : optional
    """

    def __init__(self,
                 init_a_e: float = 0.0,
                 init_a_h: float = 0.0,
                 device: Optional[torch.device | str] = None):
        super().__init__()
        kwargs: dict = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = torch.device(device)

        # Store in raw (unconstrained) space; physical a = softplus(raw_a) ≥ 0.
        # We need to invert softplus for the initial value.
        def _inv_sp(x: float) -> float:
            if x <= 0.0:
                return -10.0   # softplus(-10) ≈ 4.5e-5 ≈ 0
            import math
            return math.log(math.exp(x) - 1.0)

        self.raw_a_e = nn.Parameter(torch.tensor(_inv_sp(init_a_e), **kwargs))
        self.raw_a_h = nn.Parameter(torch.tensor(_inv_sp(init_a_h), **kwargs))

    @property
    def a_e(self) -> torch.Tensor:
        return F.softplus(self.raw_a_e)

    @property
    def a_h(self) -> torch.Tensor:
        return F.softplus(self.raw_a_h)

    def forward(self,
                ownership: torch.Tensor,
                carrier_type_id: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute delocalization penalty.

        Parameters
        ----------
        ownership      : (N_atoms, N_carriers) — softmax-normalised ownership weights
        carrier_type_id: (N_carriers,) int      — carrier type IDs

        Returns
        -------
        dict with keys: E_redox_deloc, E_deloc_e, E_deloc_h, ipr_e_mean, ipr_h_mean
        """
        zero = ownership.sum() * 0.0  # scalar, same device/dtype, with grad_fn

        if ownership.shape[1] == 0:
            return {
                "E_redox_deloc": zero,
                "E_deloc_e": zero,
                "E_deloc_h": zero,
                "ipr_e_mean": zero,
                "ipr_h_mean": zero,
            }

        # IPR per carrier: Σ_α w²_{I,α}  — shape (N_carriers,)
        ipr = (ownership ** 2).sum(dim=0)

        mask_e = carrier_type_id == CARRIER_TYPE_INJECTED_ELECTRON
        mask_h = carrier_type_id == CARRIER_TYPE_INJECTED_HOLE

        if mask_e.any():
            ipr_e_sum = ipr[mask_e].sum()
            E_deloc_e = self.a_e.to(ownership.device, ownership.dtype) * ipr_e_sum
            ipr_e_mean = ipr_e_sum / mask_e.sum().float()
        else:
            E_deloc_e = zero
            ipr_e_mean = zero

        if mask_h.any():
            ipr_h_sum = ipr[mask_h].sum()
            E_deloc_h = self.a_h.to(ownership.device, ownership.dtype) * ipr_h_sum
            ipr_h_mean = ipr_h_sum / mask_h.sum().float()
        else:
            E_deloc_h = zero
            ipr_h_mean = zero

        return {
            "E_redox_deloc": E_deloc_e + E_deloc_h,
            "E_deloc_e":     E_deloc_e,
            "E_deloc_h":     E_deloc_h,
            "ipr_e_mean":    ipr_e_mean,
            "ipr_h_mean":    ipr_h_mean,
        }
