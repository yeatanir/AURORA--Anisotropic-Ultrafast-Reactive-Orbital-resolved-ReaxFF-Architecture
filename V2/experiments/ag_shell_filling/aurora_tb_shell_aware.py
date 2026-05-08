"""Phase I — Charge-aware tight-binding shell residual (C4).

C4 model:
    E_shell = a0 + a1*(E_band/100) + a2*gap_eV + a3*P_even
            + a4*q + a5*(q*P_even) + a6*(NAg*P_even) + a7*(Rg*P_even)

Key distinguishing property:
    Ag3⁻ (NAg=3, q=-1, Ne=4, P=1): q*P = -1, NAg*P = 3
    Ag4⁰ (NAg=4, q=0,  Ne=4, P=1): q*P =  0, NAg*P = 4

    Both have P_even(Ne=4)=1, but different q and NAg, so the linear model
    can apply different corrections to them.

Also includes C3 (gap-weighted parity) as a simpler reference model.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from aurora_shell_common import (
    count_valence_electrons,
    parity_projector,
    cluster_gate,
    EV_TO_KCAL,
)
from aurora_tb_shell import TBShellCorrection


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _radius_of_gyration(positions: torch.Tensor) -> torch.Tensor:
    """Differentiable radius of gyration (Angstrom)."""
    centroid = positions.mean(0)
    rg2 = ((positions - centroid) ** 2).sum(-1).mean()
    return torch.sqrt(rg2 + 1e-8)


def _tb_spectrum(tb: TBShellCorrection, positions: torch.Tensor, N_e: int) -> dict:
    """Build TB Hamiltonian and return band-energy diagnostics."""
    H   = tb.build_hamiltonian(positions)
    bd  = tb.band_energy(H, N_e, zero_T=False)
    return bd


def _homo_lumo_gap(eigenvalues: torch.Tensor, N_e: int) -> torch.Tensor:
    """Differentiable HOMO-LUMO gap from eigh eigenvalues (float64)."""
    n_levels = eigenvalues.shape[0]
    homo_idx = max(0, math.ceil(N_e / 2) - 1)
    lumo_idx = min(n_levels - 1, math.ceil(N_e / 2))
    return (eigenvalues[lumo_idx] - eigenvalues[homo_idx]).float()


# ─────────────────────────────────────────────────────────────────────────────
# C4 — Charge-aware TB shell residual
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "E_band/100",    # [0] kcal/mol / 100
    "gap_eV",        # [1] HOMO-LUMO gap in eV (differentiable through eigh)
    "P_even",        # [2] parity of N_e
    "q",             # [3] charge
    "q*P_even",      # [4] charge × parity interaction
    "NAg*P_even",    # [5] size × parity interaction
    "Rg*P_even",     # [6] radius-of-gyration × parity
]
N_FEATURES = 7


class ChargeAwareTBShell(nn.Module):
    """C4: charge-aware TB shell residual.

    E_shell = bias + weights · features

    Features per (positions, n_atoms, charge) state:
        [E_band/100, gap_eV, P_even, q, q*P_even, NAg*P_even, Rg*P_even]

    Parameters
    ----------
    All keyword arguments passed to TBShellCorrection (TB parameters are
    stored as buffers — not trained by default).  The C4 linear weights
    and bias are the only trained parameters.
    """

    N_FEATURES = N_FEATURES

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
    ):
        super().__init__()
        # TB spectrum engine — all parameters are buffers (fixed)
        self._tb = TBShellCorrection(
            eps_s=eps_s, t0=t0, beta=beta, eta=eta,
            lambda_env=lambda_env, r_ref=r_ref, r_on=r_on, r_cut=r_cut,
            kT=kT, w_tb=1.0,  # w_tb unused — we use our own linear model
        )
        # Freeze w_tb so it is not accidentally optimised
        self._tb.w_tb.requires_grad_(False)

        # C4 linear model (trainable)
        self.weights = nn.Parameter(torch.zeros(self.N_FEATURES))
        self.bias    = nn.Parameter(torch.zeros(1))

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def extract_features(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> tuple[torch.Tensor, dict]:
        """Compute C4 feature vector for one cluster state.

        Returns
        -------
        features : float32 tensor [N_FEATURES]
            E_band and gap are differentiable w.r.t. positions.
            P_even, q, NAg are discrete constants.
        info : dict with scalar diagnostics
        """
        N_e = count_valence_electrons(n_atoms, charge)
        P_e = float(parity_projector(N_e))

        # TB spectrum
        bd   = _tb_spectrum(self._tb, positions, N_e)
        E_band_kcal = bd["E_band"].float() * EV_TO_KCAL   # differentiable
        gap         = _homo_lumo_gap(bd["eigenvalues"], N_e)  # differentiable

        # Radius of gyration: differentiable through positions
        Rg = _radius_of_gyration(positions)

        # Scalar constant tensors for discrete quantities
        P_t = torch.tensor(P_e,          dtype=torch.float32)
        q_t = torch.tensor(float(charge), dtype=torch.float32)
        N_t = torch.tensor(float(n_atoms), dtype=torch.float32)

        features = torch.stack([
            E_band_kcal / 100.0,   # [0] E_band_norm
            gap,                   # [1] gap_eV
            P_t,                   # [2] P_even
            q_t,                   # [3] q
            q_t * P_t,             # [4] q*P_even
            N_t * P_t,             # [5] NAg*P_even
            Rg  * P_t,             # [6] Rg*P_even
        ])

        info = {
            "E_band_kcal": float(E_band_kcal.detach()),
            "gap_eV":      float(gap.detach()),
            "P_even":      int(P_e),
            "q":           int(charge),
            "NAg":         int(n_atoms),
            "N_e":         N_e,
            "Rg_ang":      float(Rg.detach()),
            "eigenvalues": [float(e) for e in bd["eigenvalues"].detach()],
        }
        return features, info

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> dict:
        """Shell energy for one cluster state [kcal/mol].

        Args:
            positions: [N, 3] float32 coordinates
            n_atoms:   Ag cluster size
            charge:    0 neutral, -1 anion, +1 cation

        Returns dict:
            'energy':   scalar tensor [kcal/mol], differentiable
            'features': feature vector [N_FEATURES]
            'info':     diagnostic dict
        """
        features, info = self.extract_features(positions, n_atoms, charge)
        E_shell = self.bias[0] + (self.weights * features).sum()
        return {"energy": E_shell, "features": features, "info": info}

    def feature_table(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> str:
        """Human-readable feature table for diagnostics."""
        features, info = self.extract_features(positions, n_atoms, charge)
        lines = [f"  Features for Ag{n_atoms} q={charge:+d} (Ne={info['N_e']}, P={info['P_even']}):"]
        for name, val, w in zip(FEATURE_NAMES, features, self.weights):
            lines.append(
                f"    {name:<14} = {float(val):+8.3f}   w={float(w):+8.4f}   contrib={float(val*w):+8.3f} kcal/mol"
            )
        lines.append(f"    {'bias':<14}               bias={float(self.bias[0]):+8.4f}   contrib={float(self.bias[0]):+8.3f} kcal/mol")
        e = float(self.bias[0] + (self.weights * features).sum())
        lines.append(f"    E_shell = {e:+.3f} kcal/mol")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# C4+ — Charge-aware TB shell with cation-specific features (IP treatment)
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES_PLUS = FEATURE_NAMES + [
    "1_cation",        # [7]  indicator: 1 if q=+1 else 0
    "q+*P_even",       # [8]  cation-parity interaction
    "q+*gap_eV",       # [9]  cation-gap interaction
    "q+*NAg*P_even",   # [10] cation-size-parity interaction
]
N_FEATURES_PLUS = 11


class ChargeAwareTBShellPlus(ChargeAwareTBShell):
    """C4+: C4 extended with cation-specific features for IP treatment.

    Additional features beyond C4:
        1_cation        = 1 if q==+1, else 0
        q+*P_even       = 1_cation * P_even
        q+*gap_eV       = 1_cation * gap_eV   (differentiable through eigh)
        q+*NAg*P_even   = 1_cation * NAg * P_even

    The cation indicator allows the model to assign independent coefficients to
    IP-relevant (cation) states without conflating with EA-relevant (anion) states.

    Example:
        Ag3⁺ (NAg=3, q=+1, Ne=2, P=1):  1_cation=1, q+*P=1, q+*NAg*P=3
        Ag4⁰ (NAg=4, q=0,  Ne=4, P=1):  1_cation=0, q+*P=0, q+*NAg*P=0
    """

    N_FEATURES = N_FEATURES_PLUS

    def __init__(self, **tb_kwargs):
        # Call nn.Module.__init__ directly to avoid double-registering _tb
        nn.Module.__init__(self)
        self._tb = TBShellCorrection(w_tb=1.0, **tb_kwargs)
        self._tb.w_tb.requires_grad_(False)
        self.weights = nn.Parameter(torch.zeros(self.N_FEATURES))
        self.bias    = nn.Parameter(torch.zeros(1))

    def extract_features(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> tuple[torch.Tensor, dict]:
        """C4 features plus cation-specific features."""
        # Base C4 features (first 7)
        f_base, info = super().extract_features(positions, n_atoms, charge)

        gap = f_base[1]  # gap_eV (differentiable)
        P_t = torch.tensor(float(info["P_even"]), dtype=torch.float32)
        N_t = torch.tensor(float(n_atoms), dtype=torch.float32)
        q_plus = torch.tensor(1.0 if charge == +1 else 0.0, dtype=torch.float32)

        f_extra = torch.stack([
            q_plus,              # [7]  1_cation
            q_plus * P_t,        # [8]  q+*P_even
            q_plus * gap,        # [9]  q+*gap_eV
            q_plus * N_t * P_t,  # [10] q+*NAg*P_even
        ])

        features = torch.cat([f_base, f_extra])
        info["1_cation"] = int(charge == +1)
        return features, info


# ─────────────────────────────────────────────────────────────────────────────
# C3 — Gap-weighted parity shell (simpler reference model)
# ─────────────────────────────────────────────────────────────────────────────

class GapWeightedParityShell(nn.Module):
    """C3: gap-weighted parity shell correction.

    E_shell = -Delta0 * P_even(N_e) * sigmoid(k_gap * (gap_eV - gap0))

    For closed-shell even-electron states, the correction amplitude is
    modulated by the HOMO-LUMO gap.  Larger gap = stronger pairing energy.

    Warning: for Ag3⁻ (gap ≈ 0.36 eV), this gives a SMALL correction,
    which is counter to what is needed.  C4 is preferred.  This class is
    retained for diagnostic comparison only.
    """

    def __init__(
        self,
        Delta0: float = 15.0,
        k_gap: float = 2.0,
        gap0: float = 1.0,
        eps_s: float = -5.0,
        t0: float = -1.0,
        beta: float = 1.2,
        r_ref: float = 2.8,
        r_on: float = 4.0,
        r_cut: float = 6.0,
        kT: float = 0.1,
    ):
        super().__init__()
        self._tb = TBShellCorrection(
            eps_s=eps_s, t0=t0, beta=beta, r_ref=r_ref, r_on=r_on,
            r_cut=r_cut, kT=kT, w_tb=1.0,
        )
        self._tb.w_tb.requires_grad_(False)
        self.Delta0 = nn.Parameter(torch.tensor(float(Delta0)))
        self.k_gap  = nn.Parameter(torch.tensor(float(k_gap)))
        self.gap0   = nn.Parameter(torch.tensor(float(gap0)))

    def forward(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> dict:
        N_e = count_valence_electrons(n_atoms, charge)
        P_e = float(parity_projector(N_e))

        bd  = _tb_spectrum(self._tb, positions, N_e)
        gap = _homo_lumo_gap(bd["eigenvalues"], N_e)

        G_gap = torch.sigmoid(self.k_gap * (gap - self.gap0))
        E_shell = -self.Delta0 * P_e * G_gap

        return {"energy": E_shell, "gap_eV": float(gap.detach()), "G_gap": float(G_gap.detach())}
