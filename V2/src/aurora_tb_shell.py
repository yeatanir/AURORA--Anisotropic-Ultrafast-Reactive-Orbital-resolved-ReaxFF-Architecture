"""Differentiable tight-binding shell correction for AURORA V2 trials."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

EV_TO_KCAL = 23.0605


def count_ag_valence_electrons(n_atoms: int, charge: int) -> int:
    """One Ag 5s-like electron per atom, adjusted by cluster charge."""
    return int(n_atoms) - int(charge)


def parity_projector(n_electrons: int) -> int:
    return 1 if int(n_electrons) % 2 == 0 else 0


def cosine_cutoff(r: torch.Tensor, r_on: float, r_cut: float) -> torch.Tensor:
    tr = 0.5 * (1.0 + torch.cos(math.pi * (r - r_on) / (r_cut - r_on + 1e-8)))
    return torch.where(
        r <= r_on,
        torch.ones_like(r),
        torch.where(r < r_cut, tr, torch.zeros_like(r)),
    )


def radius_of_gyration(R: torch.Tensor) -> torch.Tensor:
    centered = R - R.mean(dim=0, keepdim=True)
    return torch.sqrt((centered.pow(2).sum(dim=-1)).mean() + 1e-12)


class AuroraTBShell(nn.Module):
    """Ag-only, one-orbital tight-binding shell correction.

    The TB spectrum is used to produce charge-aware shell features.  The linear
    shell weights are zero-initialized, so this module is a no-op until trained.
    """

    feature_names = (
        "E_band/100",
        "gap_eV",
        "P_even",
        "q",
        "q*P_even",
        "NAg*P_even",
        "Rg*P_even",
        "1_cation",
        "q+*P_even",
        "q+*gap_eV",
        "q+*NAg*P_even",
    )

    def __init__(
        self,
        eps_s: float = -5.0,
        t0: float = -1.0,
        beta: float = 1.2,
        eta: float = 0.5,
        lambda_env: float = -0.2,
        r_ref: float = 2.8,
        r_on: float = 4.0,
        r_cut: float = 6.0,
        kT: float = 0.1,
        dtype=torch.float32,
        device=None,
    ):
        super().__init__()
        kwargs = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device
        self.register_buffer("eps_s", torch.tensor(float(eps_s), **kwargs))
        self.register_buffer("t0", torch.tensor(float(t0), **kwargs))
        self.register_buffer("beta", torch.tensor(float(beta), **kwargs))
        self.register_buffer("eta", torch.tensor(float(eta), **kwargs))
        self.register_buffer("lambda_env", torch.tensor(float(lambda_env), **kwargs))
        self.register_buffer("r_ref", torch.tensor(float(r_ref), **kwargs))
        self.r_on = float(r_on)
        self.r_cut = float(r_cut)
        self.kT = float(kT)
        self.weights = nn.Parameter(torch.zeros((len(self.feature_names),), **kwargs))
        self.bias = nn.Parameter(torch.zeros((), **kwargs))

    def build_hamiltonian(self, R: torch.Tensor) -> torch.Tensor:
        pos = R.double()
        n = pos.shape[0]
        diff = pos[:, None, :] - pos[None, :, :]
        dist = diff.pow(2).sum(dim=-1).add(1e-12).sqrt()
        off_mask = 1.0 - torch.eye(n, dtype=torch.float64, device=R.device)

        r_ref = self.r_ref.double()
        fc = cosine_cutoff(dist, self.r_on, self.r_cut).double()
        hopping = self.t0.double() * torch.exp(-self.beta.double() * (dist - r_ref)) * fc * off_mask
        env = (
            self.lambda_env.double()
            * torch.exp(-self.eta.double() * (dist - r_ref))
            * fc
            * off_mask
        ).sum(dim=-1)
        diag = self.eps_s.double() + env
        return hopping + torch.diag(diag)

    def occupations(self, eigenvalues: torch.Tensor, n_electrons: int) -> Tuple[torch.Tensor, float]:
        """Finite-temperature occupations with spin degeneracy 2."""
        if n_electrons <= 0:
            return torch.zeros_like(eigenvalues), float(eigenvalues.min().detach()) - 1.0

        evals = eigenvalues.detach().cpu()
        mu_lo = float(evals.min()) - 10.0 * max(self.kT, 0.01)
        mu_hi = float(evals.max()) + 10.0 * max(self.kT, 0.01)

        def total_occ(mu_val: float) -> float:
            x = ((evals - mu_val) / max(self.kT, 1e-10)).clamp(-50, 50)
            return float((2.0 / (1.0 + torch.exp(x))).sum())

        mu = 0.5 * (mu_lo + mu_hi)
        for _ in range(200):
            mid = 0.5 * (mu_lo + mu_hi)
            occ_mid = total_occ(mid)
            if abs(occ_mid - n_electrons) < 1e-8:
                mu = mid
                break
            if occ_mid < n_electrons:
                mu_lo = mid
            else:
                mu_hi = mid
            mu = mid

        x = ((eigenvalues - mu) / max(self.kT, 1e-10)).clamp(-50, 50)
        occ = 2.0 / (1.0 + torch.exp(x))
        return occ, mu

    def band_energy(self, H: torch.Tensor, n_electrons: int) -> Dict[str, torch.Tensor | float]:
        evals = torch.linalg.eigh(0.5 * (H + H.T))[0]
        occ, mu = self.occupations(evals, n_electrons)
        e_band = (occ * evals).sum()
        n_levels = evals.shape[0]
        homo_idx = max(0, math.ceil(max(n_electrons, 1) / 2) - 1)
        lumo_idx = min(n_levels - 1, math.ceil(max(n_electrons, 1) / 2))
        gap = evals[lumo_idx] - evals[homo_idx]
        return {
            "E_band_eV": e_band,
            "eigenvalues": evals,
            "occ": occ,
            "mu_eV": mu,
            "gap_eV": gap,
        }

    def features(self, R: torch.Tensor, charge: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        n_atoms = int(R.shape[0])
        n_e = count_ag_valence_electrons(n_atoms, int(charge))
        p_even = float(parity_projector(n_e))
        q = float(charge)
        q_plus = 1.0 if int(charge) == 1 else 0.0

        H = self.build_hamiltonian(R)
        band = self.band_energy(H, n_e)
        e_band_kcal = band["E_band_eV"].to(R.dtype) * EV_TO_KCAL
        gap = band["gap_eV"].to(R.dtype)
        rg = radius_of_gyration(R)

        const = lambda v: torch.tensor(float(v), dtype=R.dtype, device=R.device)
        features = torch.stack([
            e_band_kcal / 100.0,
            gap,
            const(p_even),
            const(q),
            const(q * p_even),
            const(n_atoms * p_even),
            rg * p_even,
            const(q_plus),
            const(q_plus * p_even),
            gap * q_plus,
            const(q_plus * n_atoms * p_even),
        ])
        info = {
            "NAg": float(n_atoms),
            "N_e": float(n_e),
            "charge": float(charge),
            "P_even": p_even,
            "E_band_kcal": float(e_band_kcal.detach()),
            "gap_eV": float(gap.detach()),
            "Rg_ang": float(rg.detach()),
            "occ_sum": float(band["occ"].sum().detach()),
        }
        return features, info

    def forward(self, R: torch.Tensor, charge: int = 0) -> Dict[str, torch.Tensor | Dict[str, float]]:
        features, info = self.features(R, int(charge))
        energy = self.bias.to(R.device, R.dtype) + (self.weights.to(R.device, R.dtype) * features).sum()
        return {"E_tb_shell": energy, "features": features, "info": info}
