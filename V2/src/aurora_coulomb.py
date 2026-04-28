"""Shielded Coulomb interactions for explicit AURORA carriers."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

K_COULOMB = 332.063


def pairwise_vectors(a: torch.Tensor, b: torch.Tensor):
    diff = a[:, None, :] - b[None, :, :]
    r = diff.norm(dim=-1).clamp(min=1e-8)
    return diff, r


def shielded_radius(r: torch.Tensor, gamma: torch.Tensor | float) -> torch.Tensor:
    """Use r_sh = (r^3 + gamma)^1/3 with gamma in Angstrom^3."""
    return (r.pow(3) + torch.as_tensor(gamma, dtype=r.dtype, device=r.device)).clamp(min=1e-12).pow(1.0 / 3.0)


def inv_softplus(y: torch.Tensor) -> torch.Tensor:
    y = y.clamp(min=1e-8)
    return y + torch.log(-torch.expm1(-y))


class AuroraCoulomb(nn.Module):
    def __init__(self,
                 elements: List[str],
                 gamma_nn: float = 0.08,
                 gamma_ne: float = 0.04,
                 gamma_ee: float = 0.08,
                 wall_A_default: float = 2500.0,
                 wall_B_default: float = 3.0,
                 s_core_default: float = 0.35,
                 device: Optional[torch.device | str] = None,
                 core_widths=None):
        """
        core_widths: optional AuroraCoreWidths instance shared with AuroraOverlap.
            When provided, raw_s_core is NOT created here; s_core is read from
            core_widths.  Only one raw_s_core will appear in the model state dict.
        """
        super().__init__()
        device = torch.device(device) if device is not None else None
        self.elements = list(elements)
        self.gamma_nn = float(gamma_nn)
        n = len(elements)
        kwargs = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = device
        self.raw_gamma_ne = nn.Parameter(inv_softplus(torch.tensor(gamma_ne, **kwargs)))
        self.raw_gamma_ee = nn.Parameter(inv_softplus(torch.tensor(gamma_ee, **kwargs)))
        self.raw_wall_A = nn.Parameter(inv_softplus(torch.full((n,), wall_A_default, **kwargs)))
        self.raw_wall_B = nn.Parameter(inv_softplus(torch.full((n,), wall_B_default, **kwargs)))
        # Class-level wall scale multipliers (trainable in Phase A of Ag2 sanity trainer).
        # They multiply the per-carrier wall_scale buffer: d-band carriers always use
        # wall_scale=1.0 and are unaffected; mobile/injected use 0.02/0.002.
        self.raw_ws_mobile   = nn.Parameter(inv_softplus(torch.tensor(1.0, **kwargs)))
        self.raw_ws_injected = nn.Parameter(inv_softplus(torch.tensor(1.0, **kwargs)))
        # Create own raw_s_core only when no shared core_widths is provided.
        if core_widths is None:
            self.raw_s_core = nn.Parameter(inv_softplus(torch.full((n,), s_core_default, **kwargs)))
        # Bypass nn.Module.__setattr__ so this reference is NOT registered as a
        # child module and does not appear in this module's state_dict.
        object.__setattr__(self, '_ext_core_widths', core_widths)

    @property
    def gamma_ne(self) -> torch.Tensor:
        return F.softplus(self.raw_gamma_ne) + 1e-6

    @property
    def gamma_ee(self) -> torch.Tensor:
        return F.softplus(self.raw_gamma_ee) + 1e-6

    @property
    def wall_A(self) -> torch.Tensor:
        return F.softplus(self.raw_wall_A)

    @property
    def wall_B(self) -> torch.Tensor:
        return F.softplus(self.raw_wall_B)

    @property
    def s_core(self) -> torch.Tensor:
        if self._ext_core_widths is not None:
            return self._ext_core_widths.s_core
        return F.softplus(self.raw_s_core) + 1e-4

    def forward(self,
                R: torch.Tensor,
                x: torch.Tensor,
                s: torch.Tensor,
                Z_coul: torch.Tensor,
                q: torch.Tensor,
                wall_scale: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        zero = R.sum() * 0.0
        N = R.shape[0]
        Ne = x.shape[0]

        if N > 1:
            _, r_nn = pairwise_vectors(R, R)
            mask_nn = torch.triu(torch.ones((N, N), dtype=torch.bool, device=R.device), diagonal=1)
            zprod = Z_coul[:, None] * Z_coul[None, :]
            E_NN = K_COULOMB * (zprod / shielded_radius(r_nn, self.gamma_nn))[mask_nn].sum()
        else:
            E_NN = zero

        if Ne > 0 and N > 0:
            _, r_ne = pairwise_vectors(R, x)
            E_Ne = K_COULOMB * (Z_coul[:, None] * q[None, :] / shielded_radius(r_ne, self.gamma_ne)).sum()
            s_core = self.s_core.to(R.device, R.dtype)
            denom = s[None, :].pow(2) + s_core[:, None].pow(2)

            # Effective per-carrier wall scale:
            #   wall_scale buffer encodes carrier class:
            #     d-band: 1.0, mobile/conduction: 0.15, injected e⁻/h⁺: 0.25
            #   multiplied by trainable class-level multipliers (raw_ws_mobile/injected).
            # Threshold: ws >= 0.5 → d-band, 0.20 <= ws < 0.5 → injected, else → mobile
            if wall_scale is None:
                ws = torch.ones(Ne, dtype=R.dtype, device=R.device)
            else:
                ws = wall_scale.to(R.device, R.dtype)
                ws_m = F.softplus(self.raw_ws_mobile)
                ws_i = F.softplus(self.raw_ws_injected)
                is_injected = (ws >= 0.20) & (ws < 0.5)
                is_mobile   = (ws >= 0.005) & (ws < 0.20)
                ws = ws * torch.where(is_injected, ws_i,
                           torch.where(is_mobile,   ws_m,
                                       torch.ones_like(ws)))

            wall = (self.wall_A.to(R.device, R.dtype)[:, None]
                    * Z_coul.abs().to(R.dtype)[:, None]
                    * q.abs().to(R.dtype)[None, :]
                    * ws[None, :]
                    * torch.exp(-self.wall_B.to(R.device, R.dtype)[:, None]
                                * r_ne.pow(2) / denom.clamp(min=1e-8)))
            E_wall_Ne = wall.sum()

            # Split breakdown by carrier class for diagnostics.
            if wall_scale is not None:
                ws_raw = wall_scale.to(R.device, R.dtype)
                d_mask   = (ws_raw >= 0.5)[None, :]
                mob_mask = ((ws_raw >= 0.005) & (ws_raw < 0.20))[None, :]
                inj_mask = ((ws_raw >= 0.20) & (ws_raw < 0.5))[None, :]
                E_wall_d        = (wall * d_mask).sum()
                E_wall_mobile   = (wall * mob_mask).sum()
                E_wall_injected = (wall * inj_mask).sum()
            else:
                E_wall_d = E_wall_mobile = E_wall_injected = zero
        else:
            E_Ne = zero
            E_wall_Ne = zero
            E_wall_d = E_wall_mobile = E_wall_injected = zero

        if Ne > 1:
            _, r_ee = pairwise_vectors(x, x)
            mask_ee = torch.triu(torch.ones((Ne, Ne), dtype=torch.bool, device=x.device), diagonal=1)
            qprod = q[:, None] * q[None, :]
            E_ee = K_COULOMB * (qprod / shielded_radius(r_ee, self.gamma_ee))[mask_ee].sum()
        else:
            E_ee = zero

        E_coul = E_NN + E_Ne + E_ee + E_wall_Ne
        return {
            "E_coul": E_coul,
            "E_NN": E_NN,
            "E_Ne": E_Ne,
            "E_ee": E_ee,
            "E_wall_Ne": E_wall_Ne,
            "E_wall_d": E_wall_d,
            "E_wall_mobile": E_wall_mobile,
            "E_wall_injected": E_wall_injected,
        }
