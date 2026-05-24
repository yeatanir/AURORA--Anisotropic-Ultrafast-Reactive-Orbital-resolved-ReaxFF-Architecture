"""Experimental cubic B-spline kernels for V2_Spline trials.

This module is intentionally isolated from AuroraNet.  Coefficients are zero
initialised, so adding one of these modules to a trial script leaves the current
energy unchanged until the trial explicitly trains/enables it.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from aurora_coulomb import pairwise_vectors
from aurora_overlap import project_d, project_p


class CubicBSplineBasis(nn.Module):
    """Uniform clamped cubic B-spline basis on a finite interval."""

    def __init__(
        self,
        r_min: float = 0.0,
        r_max: float = 6.0,
        n_basis: int = 16,
        degree: int = 3,
        dtype=torch.float32,
    ):
        super().__init__()
        if degree != 3:
            raise ValueError("V2_Spline currently supports cubic splines only")
        if n_basis < degree + 1:
            raise ValueError("n_basis must be at least degree + 1")
        if r_max <= r_min:
            raise ValueError("r_max must be greater than r_min")

        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.n_basis = int(n_basis)
        self.degree = int(degree)

        n_internal = n_basis - degree - 1
        if n_internal > 0:
            internal = torch.linspace(r_min, r_max, n_internal + 2, dtype=dtype)[1:-1]
            knots = torch.cat([
                torch.full((degree + 1,), float(r_min), dtype=dtype),
                internal,
                torch.full((degree + 1,), float(r_max), dtype=dtype),
            ])
        else:
            knots = torch.cat([
                torch.full((degree + 1,), float(r_min), dtype=dtype),
                torch.full((degree + 1,), float(r_max), dtype=dtype),
            ])
        self.register_buffer("knots", knots)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """Return basis values with shape ``r.shape + (n_basis,)``."""
        x = r.clamp(min=self.r_min, max=self.r_max)
        knots = self.knots.to(device=r.device, dtype=r.dtype)
        n0 = knots.numel() - 1

        left = knots[:-1]
        right = knots[1:]
        x_exp = x[..., None]
        basis = ((x_exp >= left) & (x_exp < right)).to(r.dtype)

        # Make the right endpoint evaluate to the last basis function rather
        # than all zeros.  Equality is OK here because x was clamped to r_max.
        last = torch.zeros((n0,), dtype=r.dtype, device=r.device)
        last[-1] = 1.0
        basis = torch.where((x_exp == self.r_max), last, basis)

        for d in range(1, self.degree + 1):
            cols = n0 - d
            b_i = basis[..., :cols]
            b_ip1 = basis[..., 1:cols + 1]

            den_l = knots[d:d + cols] - knots[:cols]
            den_r = knots[d + 1:d + 1 + cols] - knots[1:cols + 1]
            safe_l = torch.where(den_l.abs() > 0, den_l, torch.ones_like(den_l))
            safe_r = torch.where(den_r.abs() > 0, den_r, torch.ones_like(den_r))

            left_term = ((x_exp - knots[:cols]) / safe_l) * b_i
            right_term = ((knots[d + 1:d + 1 + cols] - x_exp) / safe_r) * b_ip1
            left_term = torch.where(den_l.abs() > 0, left_term, torch.zeros_like(left_term))
            right_term = torch.where(den_r.abs() > 0, right_term, torch.zeros_like(right_term))
            basis = left_term + right_term

        return basis


class AuroraNESplineCorrection(nn.Module):
    """Carrier-type-aware electron/nucleus spline correction.

    Energy form:

        sum_Ia basis(r_Ia) dot coeff[type_a, channel] * channel_value

    Channels are scalar `c0`, p projection `P_Ia`, and d projection `D_Ia`.
    Coefficients are stored directly in kcal/mol and are zero-initialised.
    """

    def __init__(
        self,
        r_min: float = 0.0,
        r_max: float = 6.0,
        n_basis: int = 16,
        n_carrier_types: int = 4,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        self.basis = CubicBSplineBasis(r_min=r_min, r_max=r_max, n_basis=n_basis, dtype=dtype)
        coeff = torch.zeros((int(n_carrier_types), 3, int(n_basis)), dtype=dtype)
        if device is not None:
            coeff = coeff.to(device)
            self.basis.to(device)
        self.coeff = nn.Parameter(coeff)

    def forward(
        self,
        R: torch.Tensor,
        x: torch.Tensor,
        c0: torch.Tensor,
        c1: torch.Tensor,
        C2: torch.Tensor,
        carrier_type_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zero = R.sum() * 0.0
        if x.shape[0] == 0:
            return {"E_ne_spline": zero}

        diff, r = pairwise_vectors(R, x)
        r_hat = diff / r[..., None].clamp(min=1e-8)
        B = self.basis(r)
        P = project_p(c1, r_hat)
        D = project_d(C2, r_hat)
        channels = torch.stack([c0[None, :].expand_as(P), P, D], dim=-1)

        type_ids = carrier_type_id.to(device=R.device, dtype=torch.long)
        coeff = self.coeff.to(device=R.device, dtype=R.dtype)
        pair_coeff = coeff[type_ids]  # [Ne, 3, K]
        radial = torch.einsum("iak,ack->iac", B, pair_coeff)
        E = (radial * channels).sum()
        return {"E_ne_spline": E}
