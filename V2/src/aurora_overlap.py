"""Anisotropic signed-overlap terms and ownership observables."""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_coulomb import pairwise_vectors
from aurora_coulomb import inv_softplus


def smooth_cutoff(r: torch.Tensor, r_cut: float) -> torch.Tensor:
    x = (r / r_cut).clamp(min=0.0, max=1.0)
    return torch.where(r < r_cut, 1.0 - 10.0 * x.pow(3) + 15.0 * x.pow(4) - 6.0 * x.pow(5), torch.zeros_like(r))


def project_p(c1: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Project carrier p-vectors onto pair directions.

    c1:    [Ne, 3]
    r_hat: [N, Ne, 3] or [Ne, Ne, 3]  (broadcast over atom/carrier axis 0)
    Returns projection with the leading two axes of r_hat.
    """
    return (c1[None, :, :] * r_hat).sum(dim=-1)


def project_d(C2: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Project carrier d-tensors onto pair directions as bilinear form r^T C2 r.

    C2:    [Ne, 3, 3]  (symmetric traceless)
    r_hat: [N, Ne, 3]  (N = number of atoms or other carriers)
    Returns: [N, Ne]
    """
    # D[i,a] = sum_{j,k} r_hat[i,a,j] * C2[a,j,k] * r_hat[i,a,k]
    # Equivalent via einsum with index e as second spatial dim.
    return torch.einsum("iaj,aej,iae->ia", r_hat, C2, r_hat)


class AuroraOverlap(nn.Module):
    def __init__(self,
                 elements: List[str],
                 r_cut_ee: float = 8.0,
                 r_cut_ne: float = 6.0,
                 kappa_owner: float = 1.0,
                 s_core_default: float = 0.35,
                 device: Optional[torch.device | str] = None,
                 core_widths=None):
        """
        core_widths: optional AuroraCoreWidths instance shared with AuroraCoulomb.
            When provided, raw_s_core is NOT created here; s_core is read from
            core_widths.  Only one raw_s_core will appear in the model state dict.
        """
        super().__init__()
        device = torch.device(device) if device is not None else None
        self.elements = list(elements)
        self.r_cut_ee = float(r_cut_ee)
        self.r_cut_ne = float(r_cut_ne)
        n = len(elements)
        kwargs = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = device
        self.raw_kappa_owner = nn.Parameter(inv_softplus(torch.tensor(kappa_owner, **kwargs)))
        # Create own raw_s_core only when no shared core_widths is provided.
        if core_widths is None:
            self.raw_s_core = nn.Parameter(inv_softplus(torch.full((n,), s_core_default, **kwargs)))
        self.raw_B_ne = nn.Parameter(inv_softplus(torch.full((n,), 0.2, **kwargs)))
        # Bypass nn.Module.__setattr__ so this reference is NOT registered as a
        # child module and does not appear in this module's state_dict.
        object.__setattr__(self, '_ext_core_widths', core_widths)

        self.b_s = nn.Parameter(torch.tensor(0.2, **kwargs))
        self.b_p = nn.Parameter(torch.tensor(0.2, **kwargs))
        self.b_d = nn.Parameter(torch.tensor(0.1, **kwargs))
        self.w_s = nn.Parameter(torch.tensor(1.0, **kwargs))
        self.w_p = nn.Parameter(torch.tensor(0.5, **kwargs))
        self.w_d = nn.Parameter(torch.tensor(0.25, **kwargs))
        self.w_pd = nn.Parameter(torch.tensor(0.0, **kwargs))
        self.u_s = nn.Parameter(torch.tensor(0.5, **kwargs))
        self.u_p = nn.Parameter(torch.tensor(0.25, **kwargs))
        self.u_d = nn.Parameter(torch.tensor(0.1, **kwargs))
        self.A_same = nn.Parameter(torch.tensor(8.0, **kwargs))
        self.A_opp = nn.Parameter(torch.tensor(4.0, **kwargs))
        self.C_same = nn.Parameter(torch.tensor(0.5, **kwargs))
        self.C_opp = nn.Parameter(torch.tensor(1.0, **kwargs))
        self.B_same = nn.Parameter(torch.tensor(0.0, **kwargs))
        self.B_opp = nn.Parameter(torch.tensor(0.0, **kwargs))
        self.l_corr = nn.Parameter(torch.tensor(2.0, **kwargs))

    @property
    def kappa_owner(self) -> torch.Tensor:
        return F.softplus(self.raw_kappa_owner) + 1e-6

    @property
    def s_core(self) -> torch.Tensor:
        if self._ext_core_widths is not None:
            return self._ext_core_widths.s_core
        return F.softplus(self.raw_s_core) + 1e-4

    @property
    def B_ne(self) -> torch.Tensor:
        return F.softplus(self.raw_B_ne)

    def ownership(self,
                  R: torch.Tensor,
                  x: torch.Tensor,
                  c0: torch.Tensor,
                  c1: torch.Tensor,
                  C2: torch.Tensor) -> torch.Tensor:
        N = R.shape[0]
        Ne = x.shape[0]
        if Ne == 0:
            return torch.empty((N, 0), dtype=R.dtype, device=R.device)
        diff, r = pairwise_vectors(R, x)
        r_hat = diff / r[..., None].clamp(min=1e-8)
        P = project_p(c1, r_hat)
        D = project_d(C2, r_hat)
        omega = F.softplus(1.0 + self.b_s * c0[None, :] + self.b_p * P + self.b_d * D)
        raw = torch.exp(-self.kappa_owner * r.pow(2)) * omega
        return raw / raw.sum(dim=0, keepdim=True).clamp(min=1e-12)

    def effective_atomic_charge(self,
                                Z_coul: torch.Tensor,
                                q: torch.Tensor,
                                w: torch.Tensor) -> torch.Tensor:
        return Z_coul + (w * q[None, :]).sum(dim=1)

    def electron_population(self, q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (w * (-q)[None, :]).sum(dim=1)

    def forward(self,
                R: torch.Tensor,
                x: torch.Tensor,
                s: torch.Tensor,
                c0: torch.Tensor,
                c1: torch.Tensor,
                C2: torch.Tensor,
                spin: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        zero = R.sum() * 0.0
        Ne = x.shape[0]
        if Ne == 0:
            w = torch.empty((R.shape[0], 0), dtype=R.dtype, device=R.device)
            return {
                "E_exchange": zero,
                "E_corr": zero,
                "E_signed_bonding": zero,
                "E_aniso_ne": zero,
                "ownership": w,
            }

        if spin is None:
            warnings.warn(
                "AuroraOverlap.forward received spin=None; falling back to index-based "
                "spin assignment which is not physically meaningful. "
                "Pass model.active.spin for correct same-spin/opposite-spin exchange.",
                stacklevel=2,
            )
            spin = torch.arange(Ne, device=x.device) % 2

        E_exchange = zero
        E_corr = zero
        E_signed = zero
        if Ne > 1:
            diff_ee, r_ee = pairwise_vectors(x, x)
            r_hat_ee = diff_ee / r_ee[..., None].clamp(min=1e-8)
            denom = s[:, None].pow(2) + s[None, :].pow(2)
            S = torch.exp(-r_ee.pow(2) / denom.clamp(min=1e-8)) * smooth_cutoff(r_ee, self.r_cut_ee)
            P = (c1[:, None, :] * r_hat_ee).sum(-1)
            D = torch.einsum("abk,akl,abl->ab", r_hat_ee, C2, r_hat_ee)
            O = S * (
                self.w_s * c0[:, None] * c0[None, :]
                + self.w_p * P * P.transpose(0, 1)
                + self.w_d * D * D.transpose(0, 1)
                + self.w_pd * (P * D.transpose(0, 1) + P.transpose(0, 1) * D)
            )
            mask = torch.triu(torch.ones((Ne, Ne), dtype=torch.bool, device=x.device), diagonal=1)
            same = spin[:, None] == spin[None, :]
            A = torch.where(same, self.A_same, self.A_opp)
            C = torch.where(same, self.C_same, self.C_opp)
            B = torch.where(same, self.B_same, self.B_opp)
            damp = 1.0 - torch.exp(-r_ee.pow(2) / self.l_corr.clamp(min=1e-4).pow(2))
            E_exchange = (A * O.pow(2))[mask].sum()
            E_corr = -(C * O.pow(2) * damp)[mask].sum()
            E_signed = -(B * O)[mask].sum()

        diff_ne, r_ne = pairwise_vectors(R, x)
        r_hat_ne = diff_ne / r_ne[..., None].clamp(min=1e-8)
        s_core = self.s_core.to(R.device, R.dtype)
        denom_ne = s[None, :].pow(2) + s_core[:, None].pow(2)
        S_ne = torch.exp(-r_ne.pow(2) / denom_ne.clamp(min=1e-8)) * smooth_cutoff(r_ne, self.r_cut_ne)
        P_ne = project_p(c1, r_hat_ne)
        D_ne = project_d(C2, r_hat_ne)
        O_ne = S_ne * (self.u_s * c0[None, :] + self.u_p * P_ne + self.u_d * D_ne)
        E_aniso_ne = -(self.B_ne.to(R.device, R.dtype)[:, None] * O_ne).sum()
        w = self.ownership(R, x, c0, c1, C2)
        return {
            "E_exchange": E_exchange,
            "E_corr": E_corr,
            "E_signed_bonding": E_signed,
            "E_aniso_ne": E_aniso_ne,
            "ownership": w,
        }
