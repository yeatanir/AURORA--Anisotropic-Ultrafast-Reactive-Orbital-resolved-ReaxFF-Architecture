"""Tests for Phase I: ChargeAwareTBShell (C4) and fit_phase_i utilities."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT   = Path(__file__).resolve().parents[3]
EXP    = Path(__file__).resolve().parents[1]
for p in (str(EXP), str(ROOT / "src"), str(ROOT / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aurora_shell_common import count_valence_electrons, parity_projector
from aurora_tb_shell_aware import ChargeAwareTBShell, GapWeightedParityShell, FEATURE_NAMES


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _ag_dimer(bond: float = 2.53) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, 0.0], [bond, 0.0, 0.0]])


def _ag_trimer(r: float = 2.70) -> torch.Tensor:
    return torch.tensor([
        [0.0, 0.0, 0.0],
        [r,   0.0, 0.0],
        [r / 2, r * math.sqrt(3) / 2, 0.0],
    ])


def _ag4() -> torch.Tensor:
    return torch.tensor([
        [0.0, 0.0, 0.0],
        [2.6, 0.0, 0.0],
        [1.3, 2.3, 0.0],
        [1.3, 0.8, 2.0],
    ])


# ─────────────────────────────────────────────────────────────────────────────
# C4 basic properties
# ─────────────────────────────────────────────────────────────────────────────

class TestC4Features:
    def test_feature_length(self):
        c4 = ChargeAwareTBShell()
        R = _ag_dimer()
        f, _ = c4.extract_features(R, 2, 0)
        assert f.shape == (ChargeAwareTBShell.N_FEATURES,)

    def test_parity_zero_for_odd_Ne(self):
        c4 = ChargeAwareTBShell()
        # Ag2 neutral: Ne=2, P=1
        R = _ag_dimer()
        f_n, info_n = c4.extract_features(R, 2, 0)
        assert info_n["P_even"] == 1
        # Ag2 anion: Ne=3, P=0
        f_a, info_a = c4.extract_features(R, 2, -1)
        assert info_a["P_even"] == 0

    def test_c4_distinguishes_ag3anion_vs_ag4neutral(self):
        """Ag3⁻ and Ag4⁰ both have Ne=4 (P=1) but different q*P and NAg*P."""
        c4 = ChargeAwareTBShell()
        R3 = _ag_trimer()
        R4 = _ag4()
        f3a, i3a = c4.extract_features(R3, 3, -1)   # Ag3 anion
        f4n, i4n = c4.extract_features(R4, 4, 0)    # Ag4 neutral
        assert i3a["P_even"] == 1 == i4n["P_even"]  # same parity
        # q*P_even (feature index 4)
        assert float(f3a[4]) == pytest.approx(-1.0)  # q=-1, P=1
        assert float(f4n[4]) == pytest.approx(0.0)   # q=0,  P=1
        # NAg*P_even (feature index 5)
        assert float(f3a[5]) == pytest.approx(3.0)   # 3*1
        assert float(f4n[5]) == pytest.approx(4.0)   # 4*1

    def test_q_feature_correct(self):
        c4 = ChargeAwareTBShell()
        R = _ag_dimer()
        _, i0 = c4.extract_features(R, 2, 0)
        _, ia = c4.extract_features(R, 2, -1)
        _, ic = c4.extract_features(R, 2, +1)
        assert i0["q"] == 0
        assert ia["q"] == -1
        assert ic["q"] == 1

    def test_rg_positive(self):
        c4 = ChargeAwareTBShell()
        R = _ag4()
        f, info = c4.extract_features(R, 4, 0)
        assert info["Rg_ang"] > 0.0

    def test_forward_returns_scalar(self):
        c4 = ChargeAwareTBShell()
        R = _ag_trimer()
        out = c4.forward(R, 3, -1)
        assert "energy" in out
        assert out["energy"].shape == ()


class TestC4Invariances:
    def test_translation_invariant(self):
        c4 = ChargeAwareTBShell()
        R  = _ag_trimer()
        t  = torch.tensor([5.0, -3.0, 1.0])
        e1 = float(c4(R, 3, 0)["energy"].detach())
        e2 = float(c4(R + t, 3, 0)["energy"].detach())
        assert abs(e1 - e2) < 1e-3

    def test_rotation_invariant(self):
        c4 = ChargeAwareTBShell()
        R  = _ag4()
        # 90-degree rotation around z-axis
        theta = math.pi / 2
        Rz = torch.tensor([
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta),  math.cos(theta), 0.0],
            [0.0,              0.0,              1.0],
        ])
        R_rot = (Rz @ R.t()).t()
        e1 = float(c4(R, 4, 0)["energy"].detach())
        e2 = float(c4(R_rot, 4, 0)["energy"].detach())
        assert abs(e1 - e2) < 1e-2

    def test_permutation_invariant(self):
        c4 = ChargeAwareTBShell()
        R  = _ag_trimer()
        perm = torch.tensor([2, 0, 1])
        R_perm = R[perm]
        e1 = float(c4(R, 3, 0)["energy"].detach())
        e2 = float(c4(R_perm, 3, 0)["energy"].detach())
        assert abs(e1 - e2) < 1e-3


class TestC4Autograd:
    def test_gradient_wrt_weights(self):
        c4 = ChargeAwareTBShell()
        R  = _ag_dimer()
        out = c4(R, 2, 0)
        out["energy"].backward()
        assert c4.weights.grad is not None
        assert c4.bias.grad is not None

    def test_gradient_wrt_positions(self):
        c4 = ChargeAwareTBShell()
        # Weights must be non-zero for gradient to flow through positions
        with torch.no_grad():
            c4.weights.fill_(1.0)
        R  = _ag_dimer().requires_grad_(True)
        out = c4(R, 2, 0)
        out["energy"].backward()
        assert R.grad is not None
        assert not torch.all(R.grad == 0)


# ─────────────────────────────────────────────────────────────────────────────
# C4 shell correction sign convention
# ─────────────────────────────────────────────────────────────────────────────

class TestC4SignConvention:
    """EA = E_neutral - E_anion.  Shell correction adds to each state.
    Lowering E_anion (more negative E_shell_a) raises EA.
    """

    def test_even_parity_anion_has_lower_shell_if_a3_negative(self):
        """If a3 (P_even weight) is negative and anion P=1, then E_shell_a < E_shell_n."""
        c4 = ChargeAwareTBShell()
        # Set only the P_even weight to be negative
        with torch.no_grad():
            c4.weights.zero_()
            c4.weights[2] = -10.0   # a3 = -10 on P_even feature
            c4.bias.zero_()

        R = _ag_trimer()
        # Ag3 neutral: Ne=3, P=0 → E_shell = -10*0 = 0
        # Ag3 anion:   Ne=4, P=1 → E_shell = -10*1 = -10
        e_n = float(c4(R, 3, 0)["energy"].detach())
        e_a = float(c4(R, 3, -1)["energy"].detach())
        # EA_shift = E_shell_n - E_shell_a = 0 - (-10) = +10 → EA increases ✓
        ea_shift = e_n - e_a
        assert ea_shift > 0, f"Expected EA to increase, got ea_shift={ea_shift:.3f}"


# ─────────────────────────────────────────────────────────────────────────────
# C4 ability to differentiate Ag3⁻ and Ag4⁰
# ─────────────────────────────────────────────────────────────────────────────

class TestC4Expressiveness:
    def test_q_parity_term_differentiates_ag3a_ag4n(self):
        """The q*P_even term gives -a5 to Ag3⁻ and 0 to Ag4⁰ (assuming P=1 for both)."""
        c4 = ChargeAwareTBShell()
        with torch.no_grad():
            c4.weights.zero_()
            c4.weights[4] = 5.0  # a5 = 5 on q*P_even
            c4.bias.zero_()

        R3 = _ag_trimer()
        R4 = _ag4()

        e_ag3a = float(c4(R3, 3, -1)["energy"].detach())  # q=-1, P=1 → q*P=-1 → contrib=-5
        e_ag4n = float(c4(R4, 4, 0)["energy"].detach())   # q=0,  P=1 → q*P=0  → contrib=0
        assert e_ag3a < e_ag4n, (
            f"Ag3⁻ should have lower E_shell than Ag4⁰ when a5>0 "
            f"(got {e_ag3a:.3f} vs {e_ag4n:.3f})"
        )

    def test_nag_parity_term_differentiates(self):
        """The NAg*P_even term gives 3*a6 to Ag3⁻ and 4*a6 to Ag4⁰."""
        c4 = ChargeAwareTBShell()
        with torch.no_grad():
            c4.weights.zero_()
            c4.weights[5] = -2.0  # a6 = -2 on NAg*P_even
            c4.bias.zero_()

        R3 = _ag_trimer()
        R4 = _ag4()

        e_ag3a = float(c4(R3, 3, -1)["energy"].detach())  # 3*(-2) = -6
        e_ag4n = float(c4(R4, 4, 0)["energy"].detach())   # 4*(-2) = -8
        # Ag3 anion should be less negative than Ag4 neutral here
        assert e_ag3a > e_ag4n, (
            f"With a6<0: Ag3⁻ NAg*P=3 > Ag4⁰ NAg*P=4 (less negative), "
            f"got {e_ag3a:.3f} vs {e_ag4n:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# C3 (GapWeightedParityShell)
# ─────────────────────────────────────────────────────────────────────────────

class TestC3:
    def test_c3_returns_scalar(self):
        c3 = GapWeightedParityShell()
        R = _ag_trimer()
        out = c3(R, 3, -1)
        assert "energy" in out
        assert out["energy"].shape == ()

    def test_c3_zero_for_odd_ne(self):
        c3 = GapWeightedParityShell()
        R = _ag_trimer()
        # Ag3 neutral has Ne=3 (odd, P=0) → E_shell = 0
        out = c3(R, 3, 0)
        assert abs(float(out["energy"].detach())) < 1e-6

    def test_c3_negative_for_even_ne(self):
        c3 = GapWeightedParityShell()
        R = _ag_dimer()
        # Ag2 neutral: Ne=2, P=1, Delta0>0 → E_shell < 0
        out = c3(R, 2, 0)
        assert float(out["energy"].detach()) < 0


# ─────────────────────────────────────────────────────────────────────────────
# Fit utilities (smoke tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestFitUtilities:
    def test_precompute_features_shape(self):
        from fit_phase_i import precompute_features
        c4 = ChargeAwareTBShell()
        feats = precompute_features(c4, [2, 3])
        assert (2, 0) in feats
        assert (2, -1) in feats
        assert (3, +1) in feats
        assert feats[(2, 0)].shape == (ChargeAwareTBShell.N_FEATURES,)

    def test_predict_ea_ip_shapes(self):
        from fit_phase_i import precompute_features, predict_ea_ip, EA_BASE, IP_BASE
        c4 = ChargeAwareTBShell()
        feats = precompute_features(c4, [2, 3])
        w = c4.weights.detach()
        b = c4.bias.detach()
        dea = torch.tensor(0.0)
        dip = torch.tensor(0.0)
        ea_pred, ip_pred = predict_ea_ip(feats, w, b, dea, dip, EA_BASE, IP_BASE, [2, 3])
        assert 2 in ea_pred and 3 in ea_pred
        assert 2 in ip_pred and 3 in ip_pred

    def test_loss_finite(self):
        from fit_phase_i import precompute_features, predict_ea_ip, compute_loss, EA_BASE, IP_BASE
        from ag_clusters_dft import ea_kcal, ip_kcal
        refs = {n: {"EA_ref": ea_kcal(n), "IP_ref": ip_kcal(n)} for n in [2, 3]}
        c4 = ChargeAwareTBShell()
        feats = precompute_features(c4, [2, 3])
        dea = torch.tensor(0.0, requires_grad=True)
        dip = torch.tensor(0.0, requires_grad=True)
        ea_pred, ip_pred = predict_ea_ip(feats, c4.weights, c4.bias, dea, dip, EA_BASE, IP_BASE, [2, 3])
        loss, diag = compute_loss(
            ea_pred, ip_pred, refs, [2, 3],
            c4.weights, dea, dip, feats,
        )
        assert torch.isfinite(loss)
        assert diag["MAE_EA"] >= 0
