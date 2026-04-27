"""Soft constraints for AURORA carrier widths, shapes, and localization."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_coulomb import pairwise_vectors
from aurora_coulomb import inv_softplus


class AuroraConstraints(nn.Module):
    def __init__(self,
                 elements: List[str],
                 k_s: float = 5.0,
                 k0: float = 0.5,
                 k1: float = 0.2,
                 k2: float = 0.2,
                 k_loc_default: float = 0.0,
                 C_kin: float = 14.394,
                 device: Optional[torch.device | str] = None):
        """
        C_kin: kinetic pressure coefficient (kcal·Å²/mol).  Default 14.394 matches
               the eFF kinetic energy scale ħ²/(2mₑ) in kcal/mol when s is in Å.
               Frozen initially (register_buffer); unfreeze only after wall is stable.
        """
        super().__init__()
        device = torch.device(device) if device is not None else None
        self.elements = list(elements)
        kwargs = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = device
        self.raw_k_s = nn.Parameter(inv_softplus(torch.tensor(k_s, **kwargs)))
        self.raw_k0 = nn.Parameter(inv_softplus(torch.tensor(k0, **kwargs)))
        self.raw_k1 = nn.Parameter(inv_softplus(torch.tensor(k1, **kwargs)))
        self.raw_k2 = nn.Parameter(inv_softplus(torch.tensor(k2, **kwargs)))
        self.register_buffer("k_loc_Z", torch.full((len(elements),), k_loc_default, **kwargs))
        # Kinetic pressure: frozen at physical eFF value until wall is validated.
        self.register_buffer("C_kin", torch.tensor(C_kin, **kwargs))

    @property
    def k_s(self) -> torch.Tensor:
        return F.softplus(self.raw_k_s) + 1e-8

    @property
    def k0(self) -> torch.Tensor:
        return F.softplus(self.raw_k0) + 1e-8

    @property
    def k1(self) -> torch.Tensor:
        return F.softplus(self.raw_k1) + 1e-8

    @property
    def k2(self) -> torch.Tensor:
        return F.softplus(self.raw_k2) + 1e-8

    def forward(self,
                R: torch.Tensor,
                x: torch.Tensor,
                s: torch.Tensor,
                s0: torch.Tensor,
                c0: torch.Tensor,
                c1: torch.Tensor,
                C2: torch.Tensor,
                ownership: torch.Tensor,
                loc: torch.Tensor,
                q: Optional[torch.Tensor] = None,
                raw_c1: Optional[torch.Tensor] = None,
                 raw_C2: Optional[torch.Tensor] = None,
                 lmax: Optional[torch.Tensor] = None,
                 mobile: Optional[torch.Tensor] = None,
                 x_ref: Optional[torch.Tensor] = None,
                 log_s: Optional[torch.Tensor] = None,
                 log_s_ref: Optional[torch.Tensor] = None,
                 c0_ref: Optional[torch.Tensor] = None,
                 c1_ref: Optional[torch.Tensor] = None,
                 C2_raw_ref: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        zero = R.sum() * 0.0
        if x.shape[0] == 0:
            return {"E_s": zero, "E_c": zero, "E_loc": zero, "E_kin_width": zero,
                    "E_forbidden_l": zero, "E_mobile_lock": zero, "E_constraints": zero}
        # Width kinetic pressure: E = C_kin * q² / s²  (eFF kinetic energy scale).
        # Penalizes narrow carriers; provides a hard floor against collapse regardless
        # of the Coulomb wall height.  q defaults to all-(-1) if not supplied.
        q_kin = q if q is not None else torch.full_like(s, -1.0)
        E_kin_width = (self.C_kin.to(R.device, R.dtype)
                       * (q_kin.pow(2) / s.clamp(min=1e-4).pow(2))).sum()
        E_s = self.k_s * (s - s0).pow(2).sum()
        E_c = (
            self.k0 * (c0 - 1.0).pow(2).sum()
            + self.k1 * c1.pow(2).sum()
            + self.k2 * C2.pow(2).sum()
        )
        E_forbidden = zero
        if lmax is not None:
            if raw_c1 is not None:
                forbid_c1 = (lmax < 1).to(dtype=R.dtype, device=R.device)[:, None]
                E_forbidden = E_forbidden + 1.0e4 * (forbid_c1 * raw_c1).pow(2).sum()
            if raw_C2 is not None:
                forbid_C2 = (lmax < 2).to(dtype=R.dtype, device=R.device)[:, None, None]
                E_forbidden = E_forbidden + 1.0e4 * (forbid_C2 * raw_C2).pow(2).sum()
        E_mobile = zero
        if mobile is not None:
            frozen = (~mobile).to(dtype=R.dtype, device=R.device)
            if x_ref is not None:
                E_mobile = E_mobile + 1.0e6 * (frozen[:, None] * (x - x_ref)).pow(2).sum()
            if log_s is not None and log_s_ref is not None:
                E_mobile = E_mobile + 1.0e6 * (frozen * (log_s - log_s_ref)).pow(2).sum()
            if c0_ref is not None:
                E_mobile = E_mobile + 1.0e6 * (frozen * (c0 - c0_ref)).pow(2).sum()
            if raw_c1 is not None and c1_ref is not None:
                E_mobile = E_mobile + 1.0e6 * (frozen[:, None] * (raw_c1 - c1_ref)).pow(2).sum()
            if raw_C2 is not None and C2_raw_ref is not None:
                E_mobile = E_mobile + 1.0e6 * (frozen[:, None, None] * (raw_C2 - C2_raw_ref)).pow(2).sum()
        _, r = pairwise_vectors(R, x)
        k_loc = self.k_loc_Z.to(R.device, R.dtype)[:, None] + loc[None, :]
        E_loc = (ownership * k_loc.clamp(min=0.0) * r.pow(2)).sum()
        E_constraints = E_s + E_c + E_forbidden + E_mobile + E_loc + E_kin_width
        return {
            "E_s": E_s,
            "E_c": E_c,
            "E_forbidden_l": E_forbidden,
            "E_mobile_lock": E_mobile,
            "E_loc": E_loc,
            "E_kin_width": E_kin_width,
            "E_constraints": E_constraints,
        }
