"""Path B — Differentiable Jellium/Shape Shell Correction.

Standalone module, no AURORA src/ imports.

Physics:
  Treat the cluster as an anisotropic harmonic oscillator whose frequencies
  are derived from the shape tensor eigenvalues. Fill N_e electrons (spin
  degeneracy 2) at T=0. The shell energy is the difference between the
  actual band sum and a smooth polynomial background.

  E_shell_raw = w_shell * (E_sp - E_smooth) * g_cluster(R)
  E_pair_opt  = -Delta_pair * P_even(N_e) * f_small(N) * g_cluster(R)
  E_jellium   = E_shell_raw + E_pair_opt

Frequencies from shape tensor eigenvalues:
  lambda_i = sorted eigenvalues of S = R_c^T R_c / N  (ascending)
  a, b, c  = sqrt(lambda_i + eps)   (smooth principal radii)
  geo_mean = (a * b * c)^(1/3)
  omega_x = geo_mean / a,  omega_y = geo_mean / b,  omega_z = geo_mean / c
  (product of omega_i = 1 by construction)

Quantum levels: eps_{nx,ny,nz} = omega_x*(nx+0.5) + omega_y*(ny+0.5) + omega_z*(nz+0.5)
  Pre-generated for nx+ny+nz <= N_SHELLS, giving well over 100 levels.

Trainable parameters: w_shell, Delta_pair, omega0 (global scale)
Fixed (not nn.Parameters): a_bg, b_bg
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_shell_common import (
    count_valence_electrons,
    parity_projector,
    principal_shape_values,
    cluster_gate,
    smooth_coordination,
)

# ─────────────────────────────────────────────────────────────────────────────
# Pre-generate quantum number table
# ─────────────────────────────────────────────────────────────────────────────

N_SHELLS = 12  # nx+ny+nz <= N_SHELLS gives >300 levels (enough for Ag20 anion)

def _gen_quantum_numbers(n_shells: int) -> List[Tuple[int, int, int]]:
    levels = []
    for nx in range(n_shells + 1):
        for ny in range(n_shells + 1 - nx):
            for nz in range(n_shells + 1 - nx - ny):
                levels.append((nx, ny, nz))
    return levels

_QUANTUM_NUMBERS: List[Tuple[int, int, int]] = _gen_quantum_numbers(N_SHELLS)

# Convert to tensors for vectorized computation
_QN_TENSOR: torch.Tensor = torch.tensor(
    _QUANTUM_NUMBERS, dtype=torch.float32
)  # [M, 3], stored at module level; moved to device on first use

def _get_qn_tensor(device, dtype) -> torch.Tensor:
    return _QN_TENSOR.to(device=device, dtype=dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Background energy smooth fit (fixed at init, not nn.Parameters)
# ─────────────────────────────────────────────────────────────────────────────

# E_smooth = a_bg * N_e + b_bg * N_e^(4/3)
# Rough fit to an ideal 3D harmonic oscillator average energy:
#   <E_osc>/N_e ~ 1.5 * hbar*omega ~ O(1) eV
# In kcal/mol units and normalized to typical cluster omega ≈ 0.15 eV:
#   a_bg ≈ 0.15 * 23.06 = 3.46 kcal/mol  (per electron linear term)
#   b_bg ≈ 0.02 * 23.06 = 0.46 kcal/mol  (N^4/3 Weizacker-like term)
_A_BG_DEFAULT = 3.46   # kcal/mol per electron
_B_BG_DEFAULT = 0.46   # kcal/mol per electron^(4/3)


class JelliumShellCorrection(nn.Module):
    """Anisotropic harmonic jellium shell correction.

    Parameters
    ----------
    w_shell : float
        Weight on the shell oscillation term (trainable).
    Delta_pair : float
        Pairing energy magnitude (kcal/mol, trainable).
    omega0 : float
        Global frequency scale factor (eV, trainable). Scales all omega_i.
    a_bg, b_bg : float
        Fixed background polynomial coefficients (not nn.Parameters).
    """

    def __init__(
        self,
        w_shell: float = 1.0,
        Delta_pair: float = 5.0,
        omega0: float = 0.15,
        a_bg: float = _A_BG_DEFAULT,
        b_bg: float = _B_BG_DEFAULT,
    ):
        super().__init__()
        self.w_shell = nn.Parameter(torch.tensor(float(w_shell)))
        self.Delta_pair = nn.Parameter(torch.tensor(float(Delta_pair)))
        self.log_omega0 = nn.Parameter(torch.tensor(math.log(float(omega0))))

        # Fixed background: store as buffers so they move with .to(device)
        self.register_buffer("a_bg", torch.tensor(float(a_bg)))
        self.register_buffer("b_bg", torch.tensor(float(b_bg)))

    @property
    def omega0(self) -> torch.Tensor:
        return torch.exp(self.log_omega0)

    def _compute_frequencies(
        self, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (omega_x, omega_y, omega_z, shape_vals) from positions."""
        # shape_vals: sorted ascending eigenvalues of S, [3]
        shape_vals = principal_shape_values(positions)
        eps = 1e-6
        a, b, c = torch.sqrt(shape_vals + eps).unbind()
        geo_mean = (a * b * c).pow(1.0 / 3.0)
        omega_x = self.omega0 * geo_mean / (a + 1e-8)
        omega_y = self.omega0 * geo_mean / (b + 1e-8)
        omega_z = self.omega0 * geo_mean / (c + 1e-8)
        return omega_x, omega_y, omega_z, shape_vals

    def _level_energies(
        self,
        omega_x: torch.Tensor,
        omega_y: torch.Tensor,
        omega_z: torch.Tensor,
        device,
        dtype,
    ) -> torch.Tensor:
        """Compute level energies eps = omega_x*(nx+0.5)+... for all levels, [M]."""
        qn = _get_qn_tensor(device, dtype)  # [M, 3]
        # (qn + 0.5) . omega_vec
        omega_vec = torch.stack([omega_x, omega_y, omega_z])  # [3]
        eps = ((qn + 0.5) * omega_vec.unsqueeze(0)).sum(-1)   # [M]
        return eps

    def _fill_electrons(
        self, eps_sorted: torch.Tensor, N_e: int
    ) -> Tuple[torch.Tensor, List[int], float, float]:
        """Fill N_e electrons (spin degeneracy 2) at T=0.

        Returns (occupied_level_indices, E_sp, homo_e, lumo_e).
        E_sp is a Python float (we use tensor ops to keep autograd alive).
        """
        # Sort levels ascending (already sorted since qn is sorted by shell)
        # Build cumulative electron count: 2 per level
        n_levels = eps_sorted.shape[0]
        E_sp = eps_sorted.new_zeros(())
        occupied_indices = []
        electrons_left = N_e
        for i in range(n_levels):
            if electrons_left <= 0:
                break
            # Fill 2 electrons (or 1 if only 1 left)
            n_fill = min(2, electrons_left)
            E_sp = E_sp + n_fill * eps_sorted[i]
            occupied_indices.append(int(i))
            electrons_left -= n_fill

        homo_idx = occupied_indices[-1] if occupied_indices else 0
        lumo_idx = homo_idx + 1 if homo_idx + 1 < n_levels else homo_idx
        homo_e = float(eps_sorted[homo_idx].detach())
        lumo_e = float(eps_sorted[lumo_idx].detach())

        return occupied_indices, E_sp, homo_e, lumo_e

    def forward(
        self,
        positions: torch.Tensor,
        n_atoms: int,
        charge: int,
    ) -> dict:
        """Compute jellium shell correction.

        Parameters
        ----------
        positions : torch.Tensor [N, 3] Angstrom
        n_atoms : int
        charge : int (0, -1, +1)

        Returns
        -------
        dict: 'energy' (kcal/mol scalar), 'diagnostics' dict
        """
        N = n_atoms
        N_e = count_valence_electrons(N, charge)
        P_even = parity_projector(N_e)

        # Frequencies from shape tensor
        omega_x, omega_y, omega_z, shape_vals = self._compute_frequencies(positions)

        # Level energies (in eV via omega0)
        eps_all = self._level_energies(
            omega_x, omega_y, omega_z,
            positions.device, positions.dtype
        )
        # Sort levels
        eps_sorted, sort_idx = torch.sort(eps_all)

        # Fill electrons
        occ_idxs, E_sp, homo_e, lumo_e = self._fill_electrons(eps_sorted, N_e)

        # Smooth background (fixed params, not trainable)
        Ne_f = float(N_e)
        E_smooth_val = (
            self.a_bg * Ne_f + self.b_bg * (Ne_f ** (4.0 / 3.0))
        )

        # Cluster gate (geometry-based suppression for bulk-like)
        g_cluster = cluster_gate(positions)

        # Shell energy (in kcal/mol via EV_TO_KCAL implicit in omega0 units)
        # omega0 is in eV; E_sp is in eV. Convert to kcal/mol.
        from aurora_shell_common import EV_TO_KCAL
        E_sp_kcal = E_sp * EV_TO_KCAL
        E_smooth_kcal = E_smooth_val  # already in kcal/mol (fitted in kcal/mol units)

        E_shell_raw = self.w_shell * (E_sp_kcal - E_smooth_kcal) * g_cluster

        # Pairing term
        N_decay = 2.0  # fixed, not trainable here
        f_small = torch.exp(
            -torch.tensor(float(N - 2), dtype=positions.dtype, device=positions.device)
            / N_decay
        )
        E_pair_opt = -(self.Delta_pair * float(P_even) * f_small * g_cluster)

        E_total_shell = E_shell_raw + E_pair_opt

        gap_eV = lumo_e - homo_e

        diagnostics = {
            "N_e": N_e,
            "P_even": P_even,
            "principal_shape_values": [float(v.detach()) for v in shape_vals],
            "omega_x": float(omega_x.detach()),
            "omega_y": float(omega_y.detach()),
            "omega_z": float(omega_z.detach()),
            "omega0": float(self.omega0.detach()),
            "occupied_levels": occ_idxs,
            "homo_e": homo_e,
            "lumo_e": lumo_e,
            "gap_eV": gap_eV,
            "E_sp_eV": float(E_sp.detach()),
            "E_sp_kcal": float(E_sp_kcal.detach()),
            "E_smooth_kcal": float(E_smooth_kcal),
            "E_shell_raw": float(E_shell_raw.detach()),
            "E_pair_opt": float(E_pair_opt.detach()),
            "E_total_shell": float(E_total_shell.detach()),
            "g_cluster": float(g_cluster.detach()),
        }

        return {"energy": E_total_shell, "diagnostics": diagnostics}
