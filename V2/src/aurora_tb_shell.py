"""Differentiable tight-binding shell correction for AURORA V2 trials."""

from __future__ import annotations

import math
import warnings
from typing import Dict, Tuple

import torch
import torch.nn as nn

EV_TO_KCAL = 23.0605


def count_ag_valence_electrons(n_atoms: int, charge: int) -> int:
    """One Ag 5s-like electron per atom, adjusted by cluster charge."""
    return int(n_atoms) - int(charge)


def parity_projector(n_electrons: int) -> int:
    return 1 if int(n_electrons) % 2 == 0 else 0


def seventh_order_taper(r: torch.Tensor, r_on: float, r_cut: float) -> torch.Tensor:
    """Compact taper with zero first/second/third derivatives at endpoints.

    The transition uses the seventh-order smootherstep polynomial
    S(x)=35x^4-84x^5+70x^6-20x^7, then returns 1-S(x).
    """
    x = ((r - r_on) / (r_cut - r_on + 1e-8)).clamp(0.0, 1.0)
    smooth = 35.0 * x.pow(4) - 84.0 * x.pow(5) + 70.0 * x.pow(6) - 20.0 * x.pow(7)
    tr = 1.0 - smooth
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
        dos_sigma_ev: float = 0.25,
        dense_warn_n: int = 512,
        bo_c: float = 0.05,
        bo_scale: float = 1.0,
        lambda_qeff: float = 0.0,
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
        self.dos_sigma_ev = float(dos_sigma_ev)
        self.dense_warn_n = int(dense_warn_n)
        self._dense_warned = False
        self.register_buffer("bo_c", torch.tensor(float(bo_c), **kwargs))
        self.register_buffer("bo_scale", torch.tensor(float(bo_scale), **kwargs))
        self.lambda_qeff = nn.Parameter(torch.tensor(float(lambda_qeff), **kwargs))
        self.lambda_qeff.requires_grad_(False)
        self.weights = nn.Parameter(torch.zeros((len(self.feature_names),), **kwargs))
        self.bias = nn.Parameter(torch.zeros((), **kwargs))

    def _prepare_bo(self, bo_full: torch.Tensor | None, mode: str, n: int, device) -> torch.Tensor | None:
        if mode not in {"off", "detached", "full"}:
            raise ValueError(f"bo_mode must be off|detached|full, got {mode!r}")
        if mode == "off" or bo_full is None:
            return None
        if bo_full.shape != (n, n):
            raise ValueError(f"bo_full shape must be {(n, n)}, got {tuple(bo_full.shape)}")
        bo = bo_full.to(device=device, dtype=torch.float64).clamp(min=0.0)
        return bo.detach() if mode == "detached" else bo

    def _prepare_qeff(self, Q_eff: torch.Tensor | None, mode: str, n: int, device) -> torch.Tensor | None:
        if mode not in {"off", "detached"}:
            raise ValueError(f"qeff_mode must be off|detached, got {mode!r}")
        if mode == "off" or Q_eff is None:
            return None
        if Q_eff.shape != (n,):
            raise ValueError(f"Q_eff shape must be {(n,)}, got {tuple(Q_eff.shape)}")
        return Q_eff.to(device=device, dtype=torch.float64).detach()

    def build_hamiltonian(
        self,
        R: torch.Tensor,
        bo_full: torch.Tensor | None = None,
        Q_eff: torch.Tensor | None = None,
        bo_mode: str = "off",
        qeff_mode: str = "off",
    ) -> torch.Tensor:
        pos = R.double()
        n = pos.shape[0]
        if n > self.dense_warn_n and not self._dense_warned:
            warnings.warn(
                f"AuroraTBShell is using dense diagonalization for n={n}; "
                "this is intended for diagnostic clusters, not production-scale 2D metals.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._dense_warned = True
        diff = pos[:, None, :] - pos[None, :, :]
        dist = diff.pow(2).sum(dim=-1).add(1e-12).sqrt()
        off_mask = 1.0 - torch.eye(n, dtype=torch.float64, device=R.device)

        r_ref = self.r_ref.double()
        fc = seventh_order_taper(dist, self.r_on, self.r_cut).double()
        bo = self._prepare_bo(bo_full, bo_mode, n, R.device)
        if bo is None:
            topology = off_mask
        else:
            bo_gate = bo / (bo + self.bo_c.double()).clamp(min=1e-12)
            topology = (1.0 + self.bo_scale.double() * bo_gate) * off_mask
        spatial = torch.exp(-self.beta.double() * (dist - r_ref)) * fc
        hopping = self.t0.double() * spatial * topology

        env_spatial = torch.exp(-self.eta.double() * (dist - r_ref)) * fc
        env = (self.lambda_env.double() * env_spatial * topology).sum(dim=-1)
        q_tb = self._prepare_qeff(Q_eff, qeff_mode, n, R.device)
        if q_tb is not None:
            env = env + self.lambda_qeff.double() * q_tb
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
        evals, evecs = torch.linalg.eigh(0.5 * (H + H.T))
        occ, mu = self.occupations(evals, n_electrons)
        e_band = (occ * evals).sum()
        n_levels = evals.shape[0]
        homo_idx = max(0, math.ceil(max(n_electrons, 1) / 2) - 1)
        lumo_idx = min(n_levels - 1, math.ceil(max(n_electrons, 1) / 2))
        gap = evals[lumo_idx] - evals[homo_idx]
        frontier = evecs[:, homo_idx]
        frontier_ipr = frontier.pow(2).pow(2).sum()
        mu_t = torch.tensor(float(mu), dtype=evals.dtype, device=evals.device)
        sigma = max(self.dos_sigma_ev, 1e-8)
        dos_proxy = torch.exp(-0.5 * ((evals - mu_t) / sigma).pow(2)).sum()
        return {
            "E_band_eV": e_band,
            "eigenvalues": evals,
            "eigenvectors": evecs,
            "occ": occ,
            "mu_eV": mu,
            "gap_eV": gap,
            "frontier_ipr": frontier_ipr,
            "dos_proxy": dos_proxy,
        }

    def features(
        self,
        R: torch.Tensor,
        charge: int,
        bo_full: torch.Tensor | None = None,
        Q_eff: torch.Tensor | None = None,
        bo_mode: str = "off",
        qeff_mode: str = "off",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        n_atoms = int(R.shape[0])
        n_e = count_ag_valence_electrons(n_atoms, int(charge))
        p_even = float(parity_projector(n_e))
        q = float(charge)
        q_plus = 1.0 if int(charge) == 1 else 0.0

        H = self.build_hamiltonian(R, bo_full=bo_full, Q_eff=Q_eff,
                                   bo_mode=bo_mode, qeff_mode=qeff_mode)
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
            "frontier_ipr": float(band["frontier_ipr"].detach()),
            "dos_proxy": float(band["dos_proxy"].detach()),
            "bo_mode": bo_mode,
            "qeff_mode": qeff_mode,
        }
        return features, info

    def forward(
        self,
        R: torch.Tensor,
        charge: int = 0,
        bo_full: torch.Tensor | None = None,
        Q_eff: torch.Tensor | None = None,
        bo_mode: str = "off",
        qeff_mode: str = "off",
    ) -> Dict[str, torch.Tensor | Dict[str, float]]:
        features, info = self.features(R, int(charge), bo_full=bo_full, Q_eff=Q_eff,
                                       bo_mode=bo_mode, qeff_mode=qeff_mode)
        energy = self.bias.to(R.device, R.dtype) + (self.weights.to(R.device, R.dtype) * features).sum()
        return {"E_tb_shell": energy, "features": features, "info": info}
