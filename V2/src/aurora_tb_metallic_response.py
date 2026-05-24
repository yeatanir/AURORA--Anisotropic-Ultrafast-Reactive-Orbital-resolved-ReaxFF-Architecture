"""Intensive TB/geometric metallic-response correction for AURORA V2 trials."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from aurora_tb_shell import AuroraTBShell, EV_TO_KCAL, radius_of_gyration


def geometry_shape_descriptors(R: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return differentiable extent and shape descriptors without explicit size."""
    centered = R - R.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(int(R.shape[0]), 1)
    evals = torch.linalg.eigvalsh(cov).clamp(min=1e-10)
    l1, l2, l3 = evals[0], evals[1], evals[2]
    rg = torch.sqrt(evals.sum() + 1e-12)
    linear_extent = torch.sqrt(l3 + 1e-12)
    planar_extent = torch.sqrt((l2 + l3) + 1e-12)
    anisotropy = (l3 - l1) / (evals.sum() + 1e-10)
    flatness = l1 / (evals.sum() + 1e-10)
    return {
        "Rg": rg,
        "linear_extent": linear_extent,
        "planar_extent": planar_extent,
        "anisotropy": anisotropy,
        "flatness": flatness,
        "cov_eval_min": l1,
        "cov_eval_mid": l2,
        "cov_eval_max": l3,
    }


class AuroraTBMetallicResponse(nn.Module):
    """Metallic charging/softness correction from intensive TB and shape signals.

    This is a stricter successor to ``AuroraTBCharging``. It intentionally avoids
    explicit cluster-size features such as N or NAg. Size can enter only through
    physical observables: extent/capacitance proxies, DOS softness, frontier
    localization, and HOMO-LUMO gap.
    """

    feature_names = (
        "q",
        "q^2",
        "q*E_band/100",
        "q*gap_eV",
        "q^2*gap_eV",
        "q/(1+DOS)",
        "q^2/(1+DOS)",
        "q*frontier_ipr",
        "q^2*frontier_ipr",
        "q^2/(1+Rg)",
        "q^2/(1+linear_extent)",
        "q^2/(1+planar_extent)",
        "q^2*anisotropy",
        "q^2*flatness",
    )

    def __init__(
        self,
        tb: AuroraTBShell | None = None,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        if tb is None:
            tb = AuroraTBShell(device=device, dtype=dtype)
        object.__setattr__(self, "_tb", tb)
        kwargs = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device
        self.weights = nn.Parameter(torch.zeros((len(self.feature_names),), **kwargs))
        self.bias = nn.Parameter(torch.zeros((), **kwargs))

    def _observables(self, R: torch.Tensor, charge: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        n_e = int(R.shape[0]) - int(charge)
        H = self._tb.build_hamiltonian(R)
        band = self._tb.band_energy(H, n_e)
        geom = geometry_shape_descriptors(R)
        obs = {
            "E_band_kcal": band["E_band_eV"].to(R.dtype) * EV_TO_KCAL,
            "gap_eV": band["gap_eV"].to(R.dtype),
            "DOS_proxy": band["dos_proxy"].to(R.dtype).clamp(min=1e-6),
            "frontier_ipr": band["frontier_ipr"].to(R.dtype).clamp(min=1e-6),
            **geom,
        }
        info = {k: float(v.detach()) for k, v in obs.items()}
        info["charge"] = float(charge)
        info["N_e"] = float(n_e)
        return obs, info

    def features(self, R: torch.Tensor, charge: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        obs, info = self._observables(R, int(charge))
        q = torch.tensor(float(charge), dtype=R.dtype, device=R.device)
        q2 = q.pow(2)
        features = torch.stack([
            q,
            q2,
            q * obs["E_band_kcal"] / 100.0,
            q * obs["gap_eV"],
            q2 * obs["gap_eV"],
            q / (1.0 + obs["DOS_proxy"]),
            q2 / (1.0 + obs["DOS_proxy"]),
            q * obs["frontier_ipr"],
            q2 * obs["frontier_ipr"],
            q2 / (1.0 + obs["Rg"]),
            q2 / (1.0 + obs["linear_extent"]),
            q2 / (1.0 + obs["planar_extent"]),
            q2 * obs["anisotropy"],
            q2 * obs["flatness"],
        ])
        return features, info

    def forward(self, R: torch.Tensor, charge: int = 0) -> Dict[str, torch.Tensor | Dict[str, float]]:
        features, info = self.features(R, int(charge))
        E = self.bias.to(R.device, R.dtype) + (self.weights.to(R.device, R.dtype) * features).sum()
        return {"E_tb_metallic_response": E, "features": features, "info": info}
