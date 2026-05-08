"""Path C — Differentiable Tight-Binding Shell Residual.

Standalone module, no AURORA src/ imports.

Physics:
  s-only orthogonal tight-binding Hamiltonian.
  H_ii = eps_s + lambda_env * sum_{j!=i} exp[-eta*(r_ij-r_ref)] * f_cut(r_ij)
  H_ij = t0 * exp[-beta*(r_ij-r_ref)] * f_cut(r_ij)   (i != j)

  f_cut: smooth cosine cutoff from r_on to r_cut
  Eigenvalues: torch.linalg.eigh (float64 for stability)
  Fill N_e electrons with Fermi smearing (default kT=0.1 eV)
  or T=0 Aufbau (zero_T=True)

  Shell residuals:
    C1 (local curvature): E_band(N_e) - 0.5*(E_band(N_e-1) + E_band(N_e+1))
    C2 (poly subtraction): E_band(N_e) - E_smooth_poly(N_e)
      poly_coeffs [a0,a1,a2,a3]: E_smooth = a0+a1*N_e+a2*N_e^(4/3)+a3*N_e^2

  E_shell = w_tb * g_cluster(R) * E_shell_residual   [kcal/mol]

Units:
  TB params: eps_s, t0 in eV; distances in Angstrom
  Output converted to kcal/mol: 1 eV = EV_TO_KCAL

Note on autograd:
  - torch.linalg.eigh is differentiable w.r.t. H
  - H is differentiable w.r.t. positions
  - Fermi smearing bisection is NOT differentiable through mu
    (standard approach: gradient flows through eigenvalues, not mu)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_shell_common import (
    count_valence_electrons,
    cluster_gate,
    EV_TO_KCAL,
)


# ─────────────────────────────────────────────────────────────────────────────
# Smooth cosine cutoff
# ─────────────────────────────────────────────────────────────────────────────

def cosine_cutoff(r: torch.Tensor, r_on: float, r_cut: float) -> torch.Tensor:
    """Smooth cosine cutoff: 1 for r <= r_on, 0 for r >= r_cut, smooth between.

    f(r) = 0.5 * (1 + cos(pi * (r - r_on) / (r_cut - r_on)))  for r_on < r < r_cut

    Works on tensors of any shape (no masked indexing to avoid broadcast issues).
    """
    # Compute transition value everywhere
    tr_val = 0.5 * (1.0 + torch.cos(
        math.pi * (r - r_on) / (r_cut - r_on + 1e-8)
    ))
    # Blend: use inner=1, transition=tr_val, outer=0
    # inner: r <= r_on
    # transition: r_on < r < r_cut
    # outer: r >= r_cut
    f = torch.where(r <= r_on,
                    torch.ones_like(r),
                    torch.where(r < r_cut, tr_val, torch.zeros_like(r)))
    return f


# ─────────────────────────────────────────────────────────────────────────────
# TBShellCorrection
# ─────────────────────────────────────────────────────────────────────────────

class TBShellCorrection(nn.Module):
    """s-only tight-binding shell residual correction.

    Parameters (eV unless noted)
    ----------------------------
    eps_s     : on-site energy (eV)
    t0        : hopping prefactor (eV, should be negative for bonding)
    beta      : hopping decay (Angstrom^-1)
    eta       : environmental shift decay (Angstrom^-1)
    lambda_env: environmental shift prefactor (eV, negative = shifts down in bonding)
    r_ref     : reference bond length (Angstrom)
    r_on      : cutoff onset (Angstrom)
    r_cut     : hard cutoff (Angstrom)
    kT        : Fermi smearing width (eV)
    w_tb      : weight on shell residual (trainable)
    """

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
        w_tb: float = 1.0,
    ):
        super().__init__()
        # Trainable
        self.w_tb = nn.Parameter(torch.tensor(float(w_tb)))
        # Fixed TB parameters (stored as buffers — not optimized in default setup)
        # They can be made Parameters if desired.
        self.register_buffer("eps_s",     torch.tensor(float(eps_s)))
        self.register_buffer("t0",        torch.tensor(float(t0)))
        self.register_buffer("beta",      torch.tensor(float(beta)))
        self.register_buffer("eta",       torch.tensor(float(eta)))
        self.register_buffer("lambda_env",torch.tensor(float(lambda_env)))
        self.register_buffer("r_ref",     torch.tensor(float(r_ref)))
        self.r_on  = float(r_on)
        self.r_cut = float(r_cut)
        self.kT    = float(kT)
        # Polynomial coefficients for C2 residual (set via fit_shell_residuals.py)
        self.poly_coeffs: Optional[List[float]] = None

    def build_hamiltonian(self, positions: torch.Tensor) -> torch.Tensor:
        """Build tight-binding Hamiltonian H [N, N] in eV.

        Internally uses float64 for numerical stability.
        Returns float64 tensor on positions.device.
        """
        pos64 = positions.double()  # eigh needs float64 for stability
        N = pos64.shape[0]

        # Pairwise distances [N, N]
        diff = pos64.unsqueeze(1) - pos64.unsqueeze(0)  # [N, N, 3]
        dist2 = (diff ** 2).sum(-1)
        eps = 1e-8
        dist = torch.sqrt(dist2 + eps)  # [N, N]
        mask_off = 1.0 - torch.eye(N, dtype=torch.float64, device=pos64.device)

        r_ref64 = self.r_ref.double()
        t0_64   = self.t0.double()
        beta64  = self.beta.double()
        eta64   = self.eta.double()
        lenv64  = self.lambda_env.double()
        eps_s64 = self.eps_s.double()

        # Cutoff function [N, N]
        fc = cosine_cutoff(dist, self.r_on, self.r_cut).double()

        # Off-diagonal hopping: H_ij = t0 * exp[-beta*(r_ij - r_ref)] * f_cut
        H_off = t0_64 * torch.exp(-beta64 * (dist - r_ref64)) * fc * mask_off

        # Environmental shift: lambda_env * sum_{j!=i} exp[-eta*(r_ij-r_ref)] * fc
        env_shift = (lenv64 * torch.exp(-eta64 * (dist - r_ref64)) * fc * mask_off).sum(-1)

        # On-site: eps_s + env_shift [N]
        H_diag = eps_s64 + env_shift
        H = H_off + torch.diag(H_diag)

        return H  # float64, [N, N]

    def fermi_smearing(
        self, eigenvalues: torch.Tensor, N_e: int, kT: float
    ) -> Tuple[torch.Tensor, float]:
        """Fermi-Dirac smearing with bisection mu finder.

        Bisection is NOT differentiable through mu. Gradient flows
        through eigenvalues only.

        Returns
        -------
        occ : torch.Tensor [N] occupations in [0, 2]  (spin degeneracy 2)
        mu  : float chemical potential (eV)

        Bisection convention:
          total_occ(mu) is monotonically increasing in mu.
          We bracket: total_occ(mu_lo) < N_e < total_occ(mu_hi)
          then bisect to find the crossing.
        """
        evals_np = eigenvalues.detach().cpu().numpy()

        # Start bracket well below/above the spectrum
        mu_lo = float(evals_np.min()) - 10.0 * max(kT, 0.01)
        mu_hi = float(evals_np.max()) + 10.0 * max(kT, 0.01)

        # total_occ is increasing in mu; ensure bracket straddles N_e
        # (mu_lo gives near-0 occ, mu_hi gives near-2N occ)

        def total_occ(mu_val: float) -> float:
            x = (evals_np - mu_val) / max(kT, 1e-10)
            occ_i = 2.0 / (1.0 + _safe_exp(x))
            return float(occ_i.sum())

        mu = 0.5 * (mu_lo + mu_hi)
        for _ in range(200):
            mid = 0.5 * (mu_lo + mu_hi)
            occ_mid = total_occ(mid)
            if abs(occ_mid - N_e) < 1e-8:
                mu = mid
                break
            if occ_mid < N_e:
                # Need more electrons → raise mu
                mu_lo = mid
            else:
                # Need fewer electrons → lower mu
                mu_hi = mid
            mu = mid

        # Compute differentiable occupations using found mu
        x = (eigenvalues - mu) / max(kT, 1e-10)
        occ = 2.0 / (1.0 + torch.exp(x.clamp(-50, 50)))
        return occ, mu

    def band_energy(
        self, H: torch.Tensor, N_e: int, zero_T: bool = False
    ) -> dict:
        """Compute band energy by filling N_e electrons into TB spectrum.

        Parameters
        ----------
        H : [N, N] float64 Hamiltonian
        N_e : int, number of electrons
        zero_T : bool, use T=0 Aufbau if True

        Returns
        -------
        dict with E_band (eV, differentiable tensor), occ, eigenvalues,
        mu, homo_e, lumo_e, gap_eV
        """
        # Symmetrize for safety
        H_sym = 0.5 * (H + H.t())
        eigenvalues, _ = torch.linalg.eigh(H_sym)  # ascending, float64

        n_levels = eigenvalues.shape[0]

        if zero_T:
            # T=0 Aufbau filling
            occ = torch.zeros_like(eigenvalues)
            electrons_left = N_e
            for i in range(n_levels):
                if electrons_left <= 0:
                    break
                n_fill = min(2, electrons_left)
                occ[i] = float(n_fill)
                electrons_left -= n_fill
            mu = float(eigenvalues[int(occ.sum().round().clamp(0, n_levels-1) // 2)].detach())
        else:
            occ, mu = self.fermi_smearing(eigenvalues, N_e, self.kT)

        E_band = (occ * eigenvalues).sum()

        # HOMO/LUMO for diagnostics using Aufbau ordering.
        # For N_e electrons with spin degeneracy 2:
        #   HOMO = level ceil(N_e/2) - 1   (0-indexed, eigenvalues sorted ascending)
        #   LUMO = level ceil(N_e/2)
        # This gives a well-defined gap even at finite T.
        homo_idx = max(0, math.ceil(N_e / 2) - 1)
        lumo_idx = min(n_levels - 1, math.ceil(N_e / 2))
        homo_e = float(eigenvalues[homo_idx].detach())
        lumo_e = float(eigenvalues[lumo_idx].detach())

        return {
            "E_band": E_band,
            "eigenvalues": eigenvalues,
            "occ": occ,
            "mu": mu,
            "homo_e": homo_e,
            "lumo_e": lumo_e,
            "gap_eV": lumo_e - homo_e,
        }

    def forward(
        self,
        positions: torch.Tensor,
        n_atoms: int,
        charge: int,
        residual_mode: str = "C1",
        zero_T: bool = False,
    ) -> dict:
        """Compute TB shell residual correction.

        Parameters
        ----------
        positions : [N, 3] Angstrom, float32 or float64
        n_atoms : int
        charge : int
        residual_mode : 'C1' or 'C2'
        zero_T : bool

        Returns
        -------
        dict: 'energy' (kcal/mol scalar), 'diagnostics'
        """
        N_e = count_valence_electrons(n_atoms, charge)
        H = self.build_hamiltonian(positions)
        band_info = self.band_energy(H, N_e, zero_T=zero_T)

        E_band = band_info["E_band"]   # eV, float64, differentiable

        if residual_mode == "C1":
            # Local curvature: E_band(N_e) - 0.5*(E(N_e-1) + E(N_e+1))
            if N_e > 1:
                band_m = self.band_energy(H, N_e - 1, zero_T=zero_T)["E_band"]
            else:
                band_m = E_band.new_zeros(())
            band_p = self.band_energy(H, N_e + 1, zero_T=zero_T)["E_band"]
            E_residual = E_band - 0.5 * (band_m + band_p)
        elif residual_mode == "C2":
            # Polynomial background
            if self.poly_coeffs is not None:
                a0, a1, a2, a3 = self.poly_coeffs
                Ne_f = float(N_e)
                E_smooth_ev = (
                    a0 + a1 * Ne_f + a2 * (Ne_f ** (4.0/3.0)) + a3 * (Ne_f**2)
                )
            else:
                # Default: use rough linear fit
                E_smooth_ev = float(N_e) * float(self.eps_s.detach()) * 0.5
            E_residual = E_band - E_band.new_tensor(E_smooth_ev)
        else:
            raise ValueError(f"residual_mode must be 'C1' or 'C2', got {residual_mode!r}")

        # Convert to kcal/mol (E_residual is float64, w_tb is float32)
        E_residual_kcal = E_residual.to(self.w_tb.dtype) * EV_TO_KCAL

        # Cluster gate
        g_cluster = cluster_gate(positions.float())

        # Final shell energy
        E_shell = self.w_tb * g_cluster * E_residual_kcal

        # Diagnostics
        tb_gap = band_info["gap_eV"]
        diagnostics = {
            "N_e": N_e,
            "charge": charge,
            "residual_mode": residual_mode,
            "E_band_eV": float(E_band.detach()),
            "E_residual_eV": float(E_residual.detach()),
            "E_residual_kcal": float(E_residual_kcal.detach()),
            "E_shell_kcal": float(E_shell.detach()),
            "mu_eV": band_info["mu"],
            "homo_e": band_info["homo_e"],
            "lumo_e": band_info["lumo_e"],
            "tb_gap": tb_gap,
            "gap_eV": tb_gap,
            "occ_sum": float(band_info["occ"].sum().detach()),
            "g_cluster": float(g_cluster.detach()),
            "w_tb": float(self.w_tb.detach()),
        }

        return {"energy": E_shell, "diagnostics": diagnostics}


def _safe_exp(x):
    """numpy-safe exp with clamping."""
    import numpy as np
    return np.exp(np.clip(x, -500, 500))
