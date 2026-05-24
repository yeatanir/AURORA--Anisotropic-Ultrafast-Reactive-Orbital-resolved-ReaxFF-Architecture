"""TB-derived metallic charging correction for AURORA V2 trials."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from aurora_tb_shell import AuroraTBShell, EV_TO_KCAL, radius_of_gyration


class AuroraTBCharging(nn.Module):
    """Geometry/TB-derived charging correction.

    This module intentionally avoids explicit cluster-size features.  Size can
    only enter through physical proxies such as TB DOS softness and geometric
    extent.  Weights are zero-initialized and frozen by default in AuroraNet.
    """

    feature_names = (
        "q",
        "q^2",
        "q*E_band/100",
        "q*gap_eV",
        "q^2*gap_eV",
        "q^2/DOS_proxy",
        "q^2/extent",
    )

    def __init__(
        self,
        tb: AuroraTBShell | None = None,
        dos_sigma_ev: float = 0.25,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        if tb is None:
            tb = AuroraTBShell(device=device, dtype=dtype)
        object.__setattr__(self, "_tb", tb)
        self.dos_sigma_ev = float(dos_sigma_ev)
        kwargs = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device
        self.weights = nn.Parameter(torch.zeros((len(self.feature_names),), **kwargs))
        self.bias = nn.Parameter(torch.zeros((), **kwargs))

    def _tb_observables(self, R: torch.Tensor, charge: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        n_e = int(R.shape[0]) - int(charge)
        H = self._tb.build_hamiltonian(R)
        band = self._tb.band_energy(H, n_e)
        evals = band["eigenvalues"].to(R.dtype)
        gap = band["gap_eV"].to(R.dtype)
        e_band_kcal = band["E_band_eV"].to(R.dtype) * EV_TO_KCAL
        mu = torch.tensor(float(band["mu_eV"]), dtype=R.dtype, device=R.device)
        sigma = max(self.dos_sigma_ev, 1e-6)
        dos = torch.exp(-0.5 * ((evals - mu) / sigma).pow(2)).sum().clamp(min=1e-6)
        extent = radius_of_gyration(R).clamp(min=1e-4)
        tensors = {
            "E_band_kcal": e_band_kcal,
            "gap_eV": gap,
            "DOS_proxy": dos,
            "extent": extent,
        }
        info = {k: float(v.detach()) for k, v in tensors.items()}
        info["charge"] = float(charge)
        info["N_e"] = float(n_e)
        return tensors, info

    def features(self, R: torch.Tensor, charge: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        obs, info = self._tb_observables(R, int(charge))
        q = torch.tensor(float(charge), dtype=R.dtype, device=R.device)
        q2 = q.pow(2)
        features = torch.stack([
            q,
            q2,
            q * obs["E_band_kcal"] / 100.0,
            q * obs["gap_eV"],
            q2 * obs["gap_eV"],
            q2 / (1.0 + obs["DOS_proxy"]),
            q2 / (1.0 + obs["extent"]),
        ])
        return features, info

    def forward(self, R: torch.Tensor, charge: int = 0) -> Dict[str, torch.Tensor | Dict[str, float]]:
        features, info = self.features(R, int(charge))
        E = self.bias.to(R.device, R.dtype) + (self.weights.to(R.device, R.dtype) * features).sum()
        return {"E_tb_charging": E, "features": features, "info": info}
