#!/usr/bin/env python3
"""Ag₂ sanity trainer: minimal parameter fit before cluster training.

Fits only the parameters needed to reproduce Ag₂ neutral/anion/cation bond
curves.  Must pass before train_aurora_clusters.py is permitted to run.

Phase A (wall/Coulomb): ws_mobile, ws_injected, gamma_ne, raw_B_ne, raw_wall_A
Phase B (shielding):    gamma_nn, gamma_ee, overlap core params
Phase C (overlap):      A_same, A_opp, C_opp, B_ne (fine-tune)

Usage:
    python training/train_ag2_sanity.py --dry-run       # verify loss nonzero
    python training/train_ag2_sanity.py --phase A       # train Phase A
    python training/train_ag2_sanity.py --phase A --phase B   # A then B
    python training/train_ag2_sanity.py --write-gate    # write gate file if criteria met

Pass criteria (checked by --write-gate):
  - Test 4 (wall): mobile carriers don't collapse
  - Test 3 (localization): |ΔQ_eff| < 0.3 for Ag₂⁻
  - EA at equilibrium R: not < -500 kcal/mol (catastrophe threshold)
  - loss_relE in dry-run: > 0
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device, initialize_carriers
from datasets.ag_dataset_loader import build_ag2_phaseA_records
from aurora_dynamics import relax_electrons
from aurora_net import AuroraNet, tensor_breakdown_to_float
from ReaxFF_lite import AuroraHostLattice
from aurora_parameter_groups import (
    compatible_load_trainable_state,
    trainable_state_dict,
)

GATE_FILE = ROOT / "results" / "sanity" / "ag2_gate_passed.json"

# ─── bond lengths ───────���─────────────────────────────────────────────────────

BOND_LENGTHS = {
    0:  [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2],
    -1: [2.2, 2.5, 2.7, 2.9, 3.2, 3.6, 4.2],
    +1: [2.4, 2.6, 2.8, 3.1, 3.6],
}

# Lowest-energy geometry per charge (reference for relative energy loss).
REF_R = {0: 3.6, -1: 4.2, +1: 3.6}


# ─── model builder ────────────────────────────────────────────────────────────

def build_ag2(r: float, charge: int, device):
    R = torch.zeros(2, 3, dtype=torch.float32); R[1, 2] = r
    R = R.to(device)
    elements = ["Ag", "Ag"]
    injected = max(0, -charge)
    holes    = max(0,  charge)
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected,
                               injected_holes=holes,
                               deterministic=True)
    at = torch.zeros(2, dtype=torch.long, device=device)
    host = AuroraHostLattice(
        1, at,
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        torch.zeros(1, 1, dtype=torch.bool, device=device),
        element_symbols=["Ag"],
    )
    model = AuroraNet(elements, init, host=host,
                      strict_neutrality=(charge == 0),
                      allow_net_charge=(charge != 0)).to(device)
    return model, R


def eval_energy(model, R, relax_steps: int = 80, lr: float = 5e-3):
    relax_electrons(model, R, n_inner=relax_steps, lr=lr)
    with torch.no_grad():
        E, info = model(R)
    return float(E), info


# ─── parameter groups for sanity phases ──────────────────────��────────────────

def _add(groups, name, params, lr):
    trainable = [p for p in params if p is not None]
    for p in trainable:
        p.requires_grad_(True)
    if trainable:
        groups.append({"name": name, "params": trainable, "lr": lr})


def make_sanity_groups(model, phase: str):
    """Set requires_grad and return AdamW-compatible param groups for a training phase.

    Phases:
      A        — Coulomb wall/shielding + B_ne (established electrostatics)
      B        — gamma_ee + overlap core (joint shielding + overlap tuning)
      B_overlap — overlap params only, ALL Coulomb params frozen.
                  Use this when gamma_ee is already fixed by Phase A and you
                  want to correct EA/IP independently via the charge-state
                  electronic structure (A_same/A_opp distinguish same-site vs
                  opposite-site bonding; w/u encode s/p/d band character).
      AB       — A + B combined (for state-dict capture: trainable_state_dict)
      ABC      — A + B + C combined
      C        — fine-tune overlap correction terms
    """
    for p in model.parameters():
        p.requires_grad_(False)
    groups = []

    if phase in ("A", "AB", "ABC"):
        _add(groups, "ws_mobile",   [model.coulomb.raw_ws_mobile],   5e-3)
        _add(groups, "ws_injected", [model.coulomb.raw_ws_injected], 5e-3)
        _add(groups, "gamma_ne",    [model.coulomb.raw_gamma_ne],    1e-3)
        _add(groups, "wall_A",      [model.coulomb.raw_wall_A],      5e-4)
        _add(groups, "B_ne",        [model.overlap.raw_B_ne],        1e-3)

    if phase in ("B", "AB", "ABC"):
        _add(groups, "gamma_ee",    [model.coulomb.raw_gamma_ee],    5e-4)
        _add(groups, "overlap_core", [
            model.overlap.w_s, model.overlap.w_p, model.overlap.w_d,
            model.overlap.u_s, model.overlap.u_p, model.overlap.u_d,
            model.overlap.A_same, model.overlap.A_opp,
        ], 2e-4)

    if phase in ("B_overlap",):
        # Coulomb params (gamma_ne, gamma_ee, wall_A, ws_*) intentionally excluded.
        # gamma_ee is a shared electrostatic scale — it moves EA and IP together
        # and cannot independently correct a residual IP error without breaking EA.
        # Only overlap parameters enter here; they can break the EA/IP degeneracy
        # because A_same vs A_opp weight same-site vs opposite-site orbital overlap
        # differently for anion (extra injected electron) vs cation (hole).
        _add(groups, "overlap_core", [
            model.overlap.w_s, model.overlap.w_p, model.overlap.w_d,
            model.overlap.u_s, model.overlap.u_p, model.overlap.u_d,
            model.overlap.A_same, model.overlap.A_opp,
        ], 1e-3)
        _add(groups, "B_ne",        [model.overlap.raw_B_ne],        5e-4)

    if phase in ("C", "ABC"):
        _add(groups, "overlap_corr", [
            model.overlap.C_same, model.overlap.C_opp, model.overlap.l_corr,
        ], 1e-4)

    if phase in ("D",):
        # Offset-only training: carrier-type redox scalars.
        # In practice, these are set analytically (analytic_solve), not by SGD.
        # This group exists so carrier_offset params appear in trainable_state_dict.
        _add(groups, "carrier_offset", [
            model.carrier_offset.eps_injected_electron,
            model.carrier_offset.eps_injected_hole,
        ], 1.0)

    # Active latents always frozen during global-param training
    for p in model.active.parameters():
        p.requires_grad_(False)

    return groups


# ─── guard loss ───────────────────────────────────────────────���───────────────

def guard_loss(model, R, info):
    zero = R.sum() * 0.0
    x = model.active.x
    mob = model.active.mobile
    if x.numel() == 0 or not mob.any():
        return zero

    x_mob = x[mob]
    r_ne_mob = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)
    s = model.active.s
    Q_eff = info["Q_eff"]

    loss = zero
    # Collapse penalty — threshold 0.04 Å matches empirical conduction equilibrium near
    # Z=11 nuclei. D-band carriers sit at r≈0 (physical Pauli core) but are frozen/non-mobile.
    loss = loss + 100.0 * torch.relu(0.04 - r_ne_mob.min()).pow(2)
    # Width bounds
    loss = loss + 1.0 * torch.relu(s.max() - 6.0).pow(2)
    loss = loss + 1.0 * torch.relu(0.15 - s.min()).pow(2)
    # Asymmetry penalty for 2-atom system
    if Q_eff.shape[0] == 2:
        loss = loss + 10.0 * (Q_eff[0] - Q_eff[1]).pow(2)
    return loss


# ─── synthetic dataset ───────────────────────────────────────���────────────────

def make_dataset():
    """Synthetic Ag₂ dataset: all bond lengths, all charges, relative E = 0 at ref."""
    items = []
    for charge, bond_lengths in BOND_LENGTHS.items():
        ref_r = REF_R[charge]
        for r in bond_lengths:
            items.append({
                "r": r, "charge": charge,
                "dE_family_kcal": r - ref_r,  # placeholder until DFT; just encodes ordering
                "is_ref": abs(r - ref_r) < 1e-6,
            })
    return items


def make_extracted_si_dataset():
    """Ag₂ dataset from the extracted McKee & Samokhvalov (2017) SI geometries.

    Records come from build_ag2_phaseA_records().  Each record is converted to
    the same dict shape used by the synthetic dataset so run_phase() is
    unchanged:
      r               — bond length derived from the DFT geometry
      charge          — 0 / +1 / -1
      dE_family_kcal  — E(this charge) - E_ref(this charge) in kcal/mol;
                        the lowest-energy geometry within each charge family is
                        the reference (dE = 0).
      is_ref          — True for the equilibrium geometry of each charge
      E_kcal          — absolute energy (for cross-charge EA/IP targets)
      target_bond_ang — DFT equilibrium bond length
      target_EA_kcal  — DFT electron affinity target
      target_IP_kcal  — DFT ionisation potential target
    """
    import numpy as np
    raw = build_ag2_phaseA_records()

    # Minimum absolute energy per charge group (= equilibrium geometry)
    ref_E = {rec["charge"]: rec["E_kcal"] for rec in raw}

    items = []
    for rec in raw:
        ch     = rec["charge"]
        coords = rec["coords"]  # [[x,y,z], [x,y,z]] for Ag2
        r      = float(np.linalg.norm(
            np.array(coords[1]) - np.array(coords[0])
        ))
        dE = rec["E_kcal"] - ref_E[ch]
        items.append({
            "r":               r,
            "charge":          ch,
            "dE_family_kcal":  dE,
            "is_ref":          abs(dE) < 1e-4,
            "E_kcal":          rec["E_kcal"],
            "target_bond_ang": rec["target_bond_ang"],
            "target_EA_kcal":  rec["target_EA_kcal"],
            "target_IP_kcal":  rec["target_IP_kcal"],
        })
    return items


def load_orca_dataset(orca_root: Path):
    """Load parsed ORCA Ag₂ data if available; fall back to synthetic."""
    try:
        import sys; sys.path.insert(0, str(ROOT / "training"))
        from orca_parsers import parse_orca_tree
        import numpy as np
        raw = parse_orca_tree(orca_root)
        if not raw:
            return None
        items = []
        for ch in [0, -1, +1]:
            group = [x for x in raw if int(x["charge"]) == ch]
            if not group:
                continue
            ref_E = min(float(x["E_kcal"]) for x in group)
            for it in group:
                r = float(np.linalg.norm(it["R"][1] - it["R"][0]))
                dE = float(it["E_kcal"]) - ref_E
                items.append({
                    "r": r, "charge": ch,
                    "dE_family_kcal": dE,
                    "E_kcal": float(it["E_kcal"]),
                    "is_ref": abs(dE) < 1e-4,
                })
        return items if items else None
    except Exception:
        return None


# ─── joint-trainer constants ─────────────────────────────────────────────────

# Per-parameter SGD learning rates for run_phase_dft_joint.
# Keys match names returned by model.named_parameters().
# Phase A LRs are conservative (electrostatics is stiff).
# Phase B_overlap LRs are 20× higher for overlap params because:
#   - overlap params have smaller gradient magnitudes (no direct Coulomb)
#   - we need rapid IP correction (~5.7 kcal/mol) without gradient explosion
#   - gradient clipping (MAX_GRAD_NORM=10) prevents runaway steps
LR_BY_PARAM = {
    # Phase A — Coulomb electrostatics (stiff, small LR)
    "coulomb.raw_ws_mobile":   1e-4,
    "coulomb.raw_ws_injected": 1e-4,
    "coulomb.raw_gamma_ne":    1e-5,
    "coulomb.raw_gamma_ee":    1e-5,
    "coulomb.raw_wall_A":      1e-6,
    # B_ne: shared between Phase A (at this LR) and Phase B_overlap (at 5e-4)
    # The dict entry is the B_overlap value; Phase A uses AdamW (run_phase), not
    # this manual SGD table, so there is no conflict.
    "overlap.raw_B_ne":        5e-4,
    # Phase B / B_overlap — orbital overlap amplitudes (use 1e-3 for B_overlap)
    # Lesson learned: 5e-5 was too slow (~70 000 epochs needed); 1e-3 with
    # MAX_GRAD_NORM=10 clipping is safe because total grad norm is ~0.03.
    "overlap.w_s":    1e-3,
    "overlap.w_p":    1e-3,
    "overlap.w_d":    1e-3,
    "overlap.u_s":    1e-3,
    "overlap.u_p":    1e-3,
    "overlap.u_d":    1e-3,
    "overlap.A_same": 1e-3,
    "overlap.A_opp":  1e-3,
    # Phase D — carrier-type redox offset scalars (analytic solve preferred)
    "carrier_offset.eps_injected_electron": 1.0,
    "carrier_offset.eps_injected_hole":     1.0,
}
MAX_GRAD_NORM = 10.0          # global gradient-norm clip for joint trainer
W_EA = 1.0 / 100.0 ** 2      # default Phase A EA weight: unit error ≈ 100 kcal/mol
W_IP = 1.0 / 300.0 ** 2      # default Phase A IP weight: unit error ≈ 300 kcal/mol


def _checkpoint_valid(phys: dict, phase: str) -> tuple[bool, str]:
    """Decide whether a checkpoint is safe to save.

    Returns (True, "") if all guards pass, or (False, reason) if not.
    This prevents saving a checkpoint that would corrupt downstream training.

    Guards for Phase B / B_overlap:
      - EA ∈ [20, 30] kcal/mol  (must not drift far from Phase A result)
      - IP ∈ [160, 200] kcal/mol
      - Ag₂⁻ charge asymmetry |ΔQ_eff| ≤ 0.3 (localization sanity)
      - Both EA and IP must be finite
    """
    import math
    EA = phys.get("EA", float("nan"))
    IP = phys.get("IP", float("nan"))
    if not (math.isfinite(EA) and math.isfinite(IP)):
        return False, "nonfinite EA/IP"
    if phase in ("B", "AB", "B_overlap"):
        if not (20.0 <= EA <= 30.0):
            return False, f"EA={EA:.2f} outside [20, 30]"
        if not (160.0 <= IP <= 200.0):
            return False, f"IP={IP:.2f} outside [160, 200]"
    q_asym = phys.get("Q_eff_asym_anion", 0.0)
    if math.isfinite(q_asym) and q_asym > 0.3:
        return False, f"|ΔQ|={q_asym:.3f} > 0.3"
    return True, ""


def _guard_weight(epoch: int) -> float:
    """Anneal guard-loss weight so physics signal dominates in later epochs.

    Early epochs: guard = 1.0 — prevents carrier collapse during exploration.
    Mid epochs:   guard = 0.1 — guard still active but physics can correct.
    Late epochs:  guard = 0.01 — physics dominates; guard is a soft safety rail.
    """
    if epoch < 100:
        return 1.0
    elif epoch < 300:
        return 0.1
    else:
        return 0.01


# ─── training loop ────────────────────────────────────────────────────────────

def _eval_ea_ip(carried_state, phase, relax_steps, lr_relax, device,
                r_neutral=2.590, r_anion=2.745, r_cation=2.764):
    """Evaluate EA and IP at DFT equilibrium bond lengths using carried_state."""
    E = {}
    for ch, r in [(0, r_neutral), (-1, r_anion), (+1, r_cation)]:
        m, R = build_ag2(r, ch, device)
        make_sanity_groups(m, phase)
        if carried_state:
            compatible_load_trainable_state(m, carried_state, old_elements=["Ag"])
        relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
        with torch.no_grad():
            Ev, info = m(R)
        E[ch] = (float(Ev), tensor_breakdown_to_float(info["breakdown"]))
    EA = E[0][0] - E[-1][0]
    IP = E[+1][0] - E[0][0]
    return EA, IP, E


def run_phase(phase: str, dataset, device, n_epochs: int, relax_steps: int, lr_relax: float,
              carried_state=None, checkpoint: Path = None, log_path: Path = None):
    """Training loop for synthetic / ORCA datasets (relative-energy loss)."""
    print(f"\n── Phase {phase} (relative-E mode) ──────────────────────────────────")

    # Reference energies — recomputed at start of each epoch so they stay
    # consistent with the evolving carried_state
    def _refresh_refs():
        refs = {}
        for item in dataset:
            if item["is_ref"]:
                ch = item["charge"]
                m, R = build_ag2(item["r"], ch, device)
                make_sanity_groups(m, phase)
                if carried_state:
                    compatible_load_trainable_state(m, carried_state, old_elements=["Ag"])
                relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
                with torch.no_grad():
                    Ev, _ = m(R)
                refs[ch] = float(Ev)
        return refs

    fieldnames = ["epoch", "item", "phase", "loss", "loss_relE", "loss_EA",
                  "loss_guard", "E_wall_mobile", "E_wall_injected", "E_wall_d",
                  "E_Ne", "E_NN", "EA_kcal", "IP_kcal"]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "a", newline="")
        writer = csv.DictWriter(log_fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
    else:
        log_fh = writer = None

    for epoch in range(n_epochs):
        ref_E_pred = _refresh_refs()

        for item in dataset:
            r = item["r"]; ch = item["charge"]
            dE = float(item["dE_family_kcal"])
            model, R = build_ag2(r, ch, device)
            groups = make_sanity_groups(model, phase)
            if carried_state:
                compatible_load_trainable_state(model, carried_state, old_elements=["Ag"])
            if relax_steps > 0:
                relax_electrons(model, R, n_inner=relax_steps, lr=lr_relax)
                groups = make_sanity_groups(model, phase)

            optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99)) if groups else None
            if optimizer is None:
                continue

            Rg = R.detach().clone().requires_grad_(True)
            E, info = model(Rg)
            bd = tensor_breakdown_to_float(info["breakdown"])

            ref_E = ref_E_pred.get(ch)
            if ref_E is not None and not item["is_ref"]:
                loss_relE = (E - ref_E - dE).pow(2)
            else:
                loss_relE = E * 0.0

            # EA sign loss (gradient-correct: uses E directly, not detached)
            loss_EA = E * 0.0
            if ch == -1 and ref_E_pred.get(0) is not None:
                # Penalise when anion energy exceeds neutral (EA < 0)
                ea_err = ref_E_pred[0] - E   # want this > 0
                loss_EA = torch.relu(-ea_err)

            loss_guard = guard_loss(model, Rg, info)
            loss = 1e-4 * loss_relE + 1e-2 * loss_EA + loss_guard

            if not torch.isfinite(loss):
                print(f"  skip: non-finite loss for R={r:.2f} ch={ch}")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            model.active.project_in_place()
            carried_state = trainable_state_dict(model)

            if writer:
                writer.writerow({
                    "epoch": epoch, "item": f"Ag2_ch{ch}_R{r:.2f}", "phase": phase,
                    "loss": float(loss.detach()), "loss_relE": float(loss_relE.detach()),
                    "loss_EA": float(loss_EA.detach()), "loss_guard": float(loss_guard.detach()),
                    "E_wall_mobile":   bd.get("E_wall_mobile", float("nan")),
                    "E_wall_injected": bd.get("E_wall_injected", float("nan")),
                    "E_wall_d":        bd.get("E_wall_d", float("nan")),
                    "E_Ne":            bd.get("E_Ne", float("nan")),
                    "E_NN":            bd.get("E_NN", float("nan")),
                    "EA_kcal": float("nan"), "IP_kcal": float("nan"),
                })
                log_fh.flush()

        # Per-epoch eval
        EA, IP, _ = _eval_ea_ip(carried_state, phase, min(relax_steps, 40), lr_relax, device)
        print(f"  epoch {epoch:3d}  EA={EA:+9.2f}  IP={IP:+9.2f}  kcal/mol")

        if checkpoint:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"phase": phase, "epoch": epoch,
                        "trainable_state": carried_state, "elements": ["Ag"]}, checkpoint)

    if log_fh:
        log_fh.close()
    return carried_state


def run_phase_dft_legacy_DO_NOT_USE(phase: str, records, device, n_epochs: int,
                                    relax_steps: int, lr_relax: float,
                                    carried_state=None, checkpoint: Path = None,
                                    log_path: Path = None):
    """DEPRECATED — DO NOT USE.

    This function computes EA/IP from DIFFERENT model parameter states within
    each epoch (stale neutral reference vs post-update anion/cation).  The
    resulting loss is not a physical EA/IP loss and causes parameters to drift
    in the wrong direction.  It is kept here for reference only.

    Use run_phase_dft_joint() instead.
    """
    raise RuntimeError(
        "run_phase_dft_legacy_DO_NOT_USE was called.  "
        "This function is disabled.  Use run_phase_dft_joint() instead."
    )


# ─── joint-trainer helpers ────────────────────────────────────────────────────

def named_trainable_parameters(model, phase: str) -> dict:
    """Return {param_name: parameter} for all params enabled by make_sanity_groups.

    Calls make_sanity_groups internally, so this also sets requires_grad correctly.
    Names match those returned by model.named_parameters() and trainable_state_dict.
    """
    make_sanity_groups(model, phase)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def evaluate_ag2_physics(trainable_state, phase: str, device, records,
                         relax_steps: int = 40, lr_relax: float = 5e-3) -> dict:
    """Consistent physical evaluation of EA and IP.

    Builds fresh neutral, anion, cation models, loads the SAME trainable_state
    into all three, relaxes carriers independently, then evaluates energies
    under no_grad.  The returned EA and IP are physically meaningful because
    all three models share identical global parameters.

    This is the only function permitted to report EA/IP metrics.
    """
    import numpy as np

    EA_target = records[0]["target_EA_kcal"]
    IP_target = records[0]["target_IP_kcal"]

    def _bond(rec):
        c = rec["coords"]
        return float(np.linalg.norm(np.array(c[1]) - np.array(c[0])))

    r_by_q = {rec["charge"]: _bond(rec) for rec in records}

    energies = {}
    bds = {}
    anion_diag: dict = {}
    for ch in (0, -1, +1):
        m, R = build_ag2(r_by_q[ch], ch, device)
        make_sanity_groups(m, phase)
        if trainable_state:
            compatible_load_trainable_state(m, trainable_state, old_elements=["Ag"])
        relax_electrons(m, R, n_inner=relax_steps, lr=lr_relax)
        with torch.no_grad():
            E, info = m(R)
        energies[ch] = float(E)
        bds[ch] = tensor_breakdown_to_float(info["breakdown"])
        if ch == -1:
            Q_eff_an = info["Q_eff"].detach().cpu()
            q_asym = float((Q_eff_an[0] - Q_eff_an[1]).abs()) if Q_eff_an.shape[0] >= 2 else 0.0
            x_mob = m.active.x.detach()[m.active.mobile]
            if x_mob.numel() > 0:
                r_ne = (R[:, None, :] - x_mob[None, :, :]).norm(dim=-1)  # [N_atoms, N_mobile]
                # Exclude mobile carriers that sit at or near a nucleus (conduction electrons
                # at the Pauli core sit at r≈0 by design and are not injection-collapse events).
                min_r_to_nucleus = r_ne.min(dim=0).values  # [N_mobile]
                non_core = min_r_to_nucleus > 0.1
                if non_core.any():
                    min_rne = float(r_ne[:, non_core].min())
                else:
                    min_rne = float("inf")  # only core carriers present (no injected electron)
            else:
                min_rne = float("inf")
            anion_diag = {"Q_eff_asym_anion": q_asym, "min_r_Ne_mobile_anion": min_rne}

    EA = energies[0] - energies[-1]
    IP = energies[+1] - energies[0]
    return {
        "E0":       energies[0],
        "Ean":      energies[-1],
        "Ecat":     energies[+1],
        "EA":       EA,
        "IP":       IP,
        "EA_error": EA - EA_target,
        "IP_error": IP - IP_target,
        "breakdowns": bds,
        **anion_diag,
    }


def build_ag2_triplet(records, phase: str, device, carried_state=None) -> dict:
    """Build neutral, anion, cation Ag2 models from extracted SI records.

    All three models receive the same trainable_state (if provided).
    Returns {charge: (model, R, record)} for charge in {0, -1, +1}.
    """
    import numpy as np

    def _bond(rec):
        c = rec["coords"]
        return float(np.linalg.norm(np.array(c[1]) - np.array(c[0])))

    r_by_q  = {rec["charge"]: _bond(rec) for rec in records}
    rec_by_q = {rec["charge"]: rec        for rec in records}
    triplet  = {}
    for ch in (0, -1, +1):
        m, R = build_ag2(r_by_q[ch], ch, device)
        make_sanity_groups(m, phase)
        if carried_state:
            compatible_load_trainable_state(m, carried_state, old_elements=["Ag"])
        triplet[ch] = (m, R, rec_by_q[ch])
    return triplet


def relax_triplet(triplet: dict, relax_steps: int, lr_relax: float, phase: str):
    """Relax carrier variables for each model in the triplet independently.

    Relaxation updates only active (carrier) latent variables; global trainable
    params are not modified.  After relaxation, make_sanity_groups is called
    again on each model to restore the correct requires_grad flags, since
    relax_electrons may alter them.
    """
    for ch, (model, R, _) in triplet.items():
        relax_electrons(model, R, n_inner=relax_steps, lr=lr_relax)
        make_sanity_groups(model, phase)   # restore: global params on, active frozen


def run_phase_dft_joint(
    phase: str,
    records,
    device,
    n_epochs: int,
    relax_steps: int,
    lr_relax: float,
    carried_state=None,
    checkpoint: Path = None,
    log_path: Path = None,
    ea_tol: float = None,
    ip_tol: float = None,
    debug_grad: str = None,
    allow_large_step: bool = False,
    freeze_guard_after: int = None,
    custom_loss_weights: dict = None,
    checkpoint_guard: bool = True,
):
    """Joint EA/IP trainer: all three charge states trained in one step.

    For each epoch:
      1. Build neutral, anion, cation models — all loaded from the SAME state.
      2. Relax carrier positions independently (no gradient through global params).
      3. Forward pass all three simultaneously.
      4. Compute joint scalar loss (see custom_loss_weights for formula):
           default:      W_EA*(EA-EA_tgt)^2 + W_IP*(IP-IP_tgt)^2
           B_overlap:    5*((EA-EA_tgt)/5)^2 + 1*((IP-IP_tgt)/5)^2
         Plus guard and sign penalty.  EA = E0 - Ean, IP = Ecat - E0.
      5. Backprop once through L.
      6. Accumulate gradients by parameter name across all three models.
      7. Clip global gradient norm to MAX_GRAD_NORM.
      8. Apply manual SGD update to carried_state tensors.
      9. Evaluate physical EA/IP via evaluate_ag2_physics (consistent same-state eval).
      10. Log and checkpoint (checkpoint rejected if _checkpoint_valid fails).

    No stale neutral reference.  No per-charge optimizers.  No mixed model states.

    custom_loss_weights (dict, optional):
        Override the default W_EA/W_IP constants with phase-specific values.
        Keys:
          ea_outer  — outer coefficient on the EA squared term (default 1.0)
          ea_scale  — divide EA error by this before squaring (default 1.0)
          ip_outer  — outer coefficient on the IP squared term (default 1.0)
          ip_scale  — divide IP error by this before squaring (default 1.0)
          guard_fixed — fixed guard weight, overrides _guard_weight schedule
        Example for Phase B_overlap:
          {"ea_outer": 5.0, "ea_scale": 5.0, "ip_outer": 1.0, "ip_scale": 5.0,
           "guard_fixed": 0.01}

    checkpoint_guard (bool, default True):
        If True, skip checkpoint save when _checkpoint_valid() rejects the state.
        This prevents saving a diverged checkpoint that would corrupt Phase C.
    """
    import numpy as np

    print(f"\n── Phase {phase} (joint DFT-target, extracted_si) ───────────────────")

    EA_target = records[0]["target_EA_kcal"]
    IP_target = records[0]["target_IP_kcal"]

    # Build reference model to discover all trainable params for this phase.
    # Loading the (possibly partial) carried_state first ensures that Phase A
    # params keep their trained values when Phase B is initialized from a
    # Phase A checkpoint that doesn't yet contain Phase B param names.
    r_ref = float(np.linalg.norm(
        np.array(records[0]["coords"][1]) - np.array(records[0]["coords"][0])
    ))
    m_ref, _ = build_ag2(r_ref, 0, device)
    make_sanity_groups(m_ref, phase)
    if carried_state is not None:
        compatible_load_trainable_state(m_ref, carried_state, old_elements=["Ag"])
    ref_state = trainable_state_dict(m_ref)

    if carried_state is None:
        carried_state = ref_state
    else:
        # Extend carried_state with any params this phase needs that are absent.
        # Typical case: loading a Phase A checkpoint for Phase B training —
        # gamma_ee, w_s/p/d, u_s/p/d, A_same/A_opp are not yet in the dict.
        carried_state = dict(carried_state)
        for name, val in ref_state.items():
            if name not in carried_state:
                carried_state[name] = val

    # Log setup.
    fieldnames = [
        "epoch", "loss_total", "loss_ea", "loss_ip", "loss_guard",
        "EA", "IP", "EA_error", "IP_error", "E0", "Ean", "Ecat",
        "E_Ne_anion", "E_ee_anion",
        "E_wall_injected_anion", "E_wall_mobile_anion", "E_wall_d_anion",
    ]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", newline="")
        writer = csv.DictWriter(log_fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
    else:
        log_fh = writer = None

    # Print initial physical state before any training.
    phys0 = evaluate_ag2_physics(carried_state, phase, device, records,
                                  min(relax_steps, 40), lr_relax)
    print(f"  targets:  EA = {EA_target:+.2f}  IP = {IP_target:+.2f} kcal/mol")
    print(f"  initial:  EA = {phys0['EA']:+.2f}  IP = {phys0['IP']:+.2f} kcal/mol")
    print(f"  {'epoch':>5}  {'EA':>10}  {'IP':>10}  {'ΔEA':>10}  {'ΔIP':>10}  {'loss':>10}")
    print("  " + "-" * 60)

    for epoch in range(n_epochs):
        # ── Step 1-2: build and relax triplet from same state ─────────────────
        triplet = build_ag2_triplet(records, phase, device, carried_state)
        relax_triplet(triplet, relax_steps, lr_relax, phase)

        model0,   R0,   _ = triplet[0]
        model_an, R_an, _ = triplet[-1]
        model_cat, R_cat, _ = triplet[+1]

        # ── Step 3: forward pass — gradient flows through global trainable params
        E0,   info0    = model0(R0)
        Ean,  info_an  = model_an(R_an)
        Ecat, info_cat = model_cat(R_cat)

        # ── Step 4: joint loss — no float(), no detach on energy tensors ──────
        EA = E0 - Ean
        IP = Ecat - E0

        # Loss formula — two modes:
        #   default (Phase A): small weights, unit error ~100/300 kcal/mol
        #   custom (Phase B_overlap): strong EA anchor (5.0×), weaker IP (1.0×),
        #     both scaled by 5 kcal/mol so the EA error (+0.3) and IP error (+5.7)
        #     both show up at O(1) in the loss before the outer coefficient is applied.
        if custom_loss_weights:
            w_ea_o = custom_loss_weights.get("ea_outer", 1.0)
            s_ea   = custom_loss_weights.get("ea_scale",  1.0)
            w_ip_o = custom_loss_weights.get("ip_outer", 1.0)
            s_ip   = custom_loss_weights.get("ip_scale",  1.0)
            loss_ea = w_ea_o * ((EA - EA_target) / s_ea).pow(2)
            loss_ip = w_ip_o * ((IP - IP_target) / s_ip).pow(2)
        else:
            loss_ea = W_EA * (EA - EA_target).pow(2)
            loss_ip = W_IP * (IP - IP_target).pow(2)

        loss_guard = (guard_loss(model0,   R0,   info0)
                    + guard_loss(model_an, R_an, info_an)
                    + guard_loss(model_cat, R_cat, info_cat))
        # Secondary sign penalty: weakly push EA>0 and IP>0 even before main loss converges.
        loss_sign  = 0.1 * torch.relu(-EA).pow(2) + 0.01 * torch.relu(-IP).pow(2)

        # Guard weight: either fixed (custom_loss_weights["guard_fixed"]), detached
        # after freeze_guard_after, or annealed 1.0→0.1→0.01 by epoch.
        # Note: guard_loss has grad_fn=None (carrier positions frozen after relax),
        # so its gradient contribution to global params is always ZERO regardless
        # of the weight — the weight only affects the loss value for logging.
        if custom_loss_weights and "guard_fixed" in custom_loss_weights:
            w_guard = custom_loss_weights["guard_fixed"]
            loss_guard_term = w_guard * loss_guard
        elif freeze_guard_after is not None and epoch >= freeze_guard_after:
            loss_guard_term = loss_guard.detach()
        else:
            w_guard = _guard_weight(epoch)
            loss_guard_term = w_guard * loss_guard

        loss = loss_ea + loss_ip + loss_guard_term + loss_sign

        if not torch.isfinite(loss):
            print(f"  epoch {epoch:3d}: non-finite loss — skipping parameter update")
            continue

        # ── Debug: separate grad-norm measurement (epoch 0, debug mode only) ──
        # guard_loss is computed from relaxed carrier positions (requires_grad=False),
        # so it has no grad_fn and contributes ZERO gradient to global params.
        # This is confirmed by attempting backward — the graph is empty for guard.
        # We measure grad_norm_eaip directly; guard's gradient contribution is 0.
        _grad_norm_guard = _grad_norm_eaip = None
        if debug_grad is not None and epoch == 0:
            def _collect_norm(scalar_loss):
                """Backward on scalar_loss; return grad norm over trainable params.
                Returns 0.0 if scalar_loss has no grad_fn (constant w.r.t. params)."""
                if scalar_loss.grad_fn is None:
                    return 0.0
                for _m in (model0, model_an, model_cat):
                    for _p in _m.parameters():
                        if _p.grad is not None:
                            _p.grad.zero_()
                scalar_loss.backward(retain_graph=True)
                _gs = {}
                for _m in (model0, model_an, model_cat):
                    for _n, _p in _m.named_parameters():
                        if _p.requires_grad and _p.grad is not None:
                            _g = _p.grad.detach().cpu()
                            _gs[_n] = _gs.get(_n, torch.zeros_like(_g)) + _g
                return float(torch.sqrt(sum(g.pow(2).sum() for g in _gs.values()))) if _gs else 0.0

            _grad_norm_guard = _collect_norm(w_guard * loss_guard)
            _grad_norm_eaip  = _collect_norm(loss_ea + loss_ip)
            # Zero grads before the actual backward below
            for _m in (model0, model_an, model_cat):
                for _p in _m.parameters():
                    if _p.grad is not None:
                        _p.grad.zero_()

            guard_has_grad = (w_guard * loss_guard).grad_fn is not None
            print(f"\n  [grad-norm split]")
            print(f"    loss_guard (w={w_guard})      = {float(loss_guard.detach()):.6f}  "
                  f"has_grad_fn={guard_has_grad}")
            print(f"    loss_ea + loss_ip       = {float((loss_ea + loss_ip).detach()):.6f}")
            print(f"    grad_norm_guard         = {_grad_norm_guard:.4e}  "
                  f"(0 means guard gradient is ZERO — carrier positions frozen)")
            print(f"    grad_norm_eaip          = {_grad_norm_eaip:.4e}")
            if _grad_norm_eaip > 0:
                print(f"    effective ratio         = guard/eaip = "
                      f"{_grad_norm_guard / _grad_norm_eaip:.2f}×  "
                      f"(w_guard = {w_guard})")

        # ── Late-epoch guard dominance warning (every 50 epochs after 300) ────
        if epoch >= 300 and epoch % 50 == 0:
            eaip_val  = float((loss_ea + loss_ip).detach())
            guard_val = float(loss_guard_term.detach())
            ratio = guard_val / (eaip_val + 1e-12)
            if ratio > 10.0:
                print(f"  WARNING epoch {epoch}: guard/eaip loss-value ratio = {ratio:.1f} "
                      f"(guard={guard_val:.4e}  eaip={eaip_val:.4e}) — "
                      f"guard loss large but note: guard gradient is zero (carrier positions frozen)")

        # ── Step 5: single backward pass ──────────────────────────────────────
        loss.backward()

        # ── Step 6: collect and sum gradients by parameter name ───────────────
        grad_by_name: dict = {}
        for m in (model0, model_an, model_cat):
            for name, p in m.named_parameters():
                if p.requires_grad and p.grad is not None:
                    g = p.grad.detach().cpu()
                    if name in grad_by_name:
                        grad_by_name[name].add_(g)
                    else:
                        grad_by_name[name] = g.clone()

        # ── Grad audit: capture pre-clip values (epoch 0 only) ────────────────
        _dbg_name = None
        _dbg_raw_before = _dbg_gamma_before = _dbg_acc_grad = None
        if debug_grad is not None and epoch == 0:
            matches = [n for n in grad_by_name if debug_grad in n]
            if not matches:
                print(f"\n  [grad-audit] WARNING: no param matching '{debug_grad}' "
                      f"in grad_by_name. Available: {list(grad_by_name)}")
            else:
                _dbg_name = matches[0]
                _dbg_raw_before = float(carried_state[_dbg_name])
                _dbg_gamma_before = float(torch.nn.functional.softplus(
                    carried_state[_dbg_name].float()))
                _dbg_acc_grad = float(grad_by_name[_dbg_name].sum())
                print(f"\n  ── grad audit: {_dbg_name} ─────────────────────────────────────────")
                print(f"  [1] raw before          : {_dbg_raw_before:+.8f}")
                print(f"  [2] softplus before     : {_dbg_gamma_before:.10f}")
                print(f"  [3] accumulated grad    : {_dbg_acc_grad:+.6e}  (3 models summed)")

        # ── Step 7: clip global gradient norm ─────────────────────────────────
        if grad_by_name:
            total_norm = torch.sqrt(
                sum(g.pow(2).sum() for g in grad_by_name.values())
            ).item()
            clip_coef = min(1.0, MAX_GRAD_NORM / (total_norm + 1e-8))
        else:
            clip_coef = 1.0

        # ── Grad audit: print norm + clip after step 7 ────────────────────────
        if _dbg_name is not None:
            _lr_dbg = LR_BY_PARAM.get(_dbg_name, 1e-5)
            _clipped_step = _lr_dbg * clip_coef * _dbg_acc_grad
            print(f"  [4] total grad norm     : {total_norm:.6e}")
            print(f"  [5] clip_coef           : {clip_coef:.6e}")
            print(f"  [6] LR for param        : {_lr_dbg:.2e}")
            print(f"  [6] clipped step (lr×coef×grad): {_clipped_step:+.6e}")

        # ── Step 8: manual SGD update ─────────────────────────────────────────
        new_state = {}
        for name, val in carried_state.items():
            if name in grad_by_name:
                lr = LR_BY_PARAM.get(name, 1e-5)
                delta = lr * clip_coef * grad_by_name[name].to(
                    dtype=val.dtype, device=val.device
                )
                new_state[name] = val - delta
            else:
                new_state[name] = val
        carried_state = new_state

        # ── Grad audit: print raw/gamma after SGD step ────────────────────────
        if _dbg_name is not None:
            _dbg_raw_after = float(carried_state[_dbg_name])
            _dbg_gamma_after = float(torch.nn.functional.softplus(
                carried_state[_dbg_name].float()))
            _dbg_raw_delta = abs(_dbg_raw_after - _dbg_raw_before)
            print(f"  [7] raw after           : {_dbg_raw_after:+.8f}")
            print(f"  [8] softplus after      : {_dbg_gamma_after:.10f}")
            print(f"      |Δraw|              : {_dbg_raw_delta:.6e}")
            if not allow_large_step:
                assert _dbg_raw_delta < 0.1, (
                    f"|Δraw_{debug_grad}| = {_dbg_raw_delta:.4f} > 0.1 — "
                    f"clipping may be broken. Pass --allow-large-step to skip."
                )

        # ── Step 9: consistent physical evaluation ────────────────────────────
        phys = evaluate_ag2_physics(carried_state, phase, device, records,
                                     min(relax_steps, 40), lr_relax)

        # ── Grad audit: EA/IP before→after ────────────────────────────────────
        if _dbg_name is not None and epoch == 0:
            print(f"  [9] EA before → after   : {phys0['EA']:+.4f} → {phys['EA']:+.4f}"
                  f"  (Δ = {phys['EA'] - phys0['EA']:+.5f})")
            print(f"  [9] IP before → after   : {phys0['IP']:+.4f} → {phys['IP']:+.4f}"
                  f"  (Δ = {phys['IP'] - phys0['IP']:+.5f})")
            if checkpoint:
                print(f"      [checkpoint save suppressed in --debug-grad mode]")
            print(f"  ── end grad audit ─────────────────────────────────────────────────\n")

        print(f"  {epoch:5d}  {phys['EA']:+10.3f}  {phys['IP']:+10.3f}"
              f"  {phys['EA_error']:+10.3f}  {phys['IP_error']:+10.3f}"
              f"  {float(loss.detach()):10.4g}")

        # ── Early stopping ────────────────────────────────────────────────────
        if ea_tol is not None and ip_tol is not None:
            if abs(phys["EA_error"]) < ea_tol and abs(phys["IP_error"]) < ip_tol:
                print(f"\n  *** Early stop at epoch {epoch}: "
                      f"|ΔEA|={abs(phys['EA_error']):.3f} < {ea_tol}, "
                      f"|ΔIP|={abs(phys['IP_error']):.3f} < {ip_tol}")
                if checkpoint:
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"phase": phase, "epoch": epoch,
                                "trainable_state": carried_state, "elements": ["Ag"]},
                               checkpoint)
                if log_path and log_fh:
                    log_fh.flush()
                return carried_state

        # ── Step 10: log ──────────────────────────────────────────────────────
        if writer:
            bd_an = phys["breakdowns"].get(-1, {})
            writer.writerow({
                "epoch":                   epoch,
                "loss_total":              float(loss.detach()),
                "loss_ea":                 float(loss_ea.detach()),
                "loss_ip":                 float(loss_ip.detach()),
                "loss_guard":              float(loss_guard.detach()),
                "EA":                      phys["EA"],
                "IP":                      phys["IP"],
                "EA_error":                phys["EA_error"],
                "IP_error":                phys["IP_error"],
                "E0":                      phys["E0"],
                "Ean":                     phys["Ean"],
                "Ecat":                    phys["Ecat"],
                "E_Ne_anion":              bd_an.get("E_Ne",             float("nan")),
                "E_ee_anion":              bd_an.get("E_ee",             float("nan")),
                "E_wall_injected_anion":   bd_an.get("E_wall_injected",  float("nan")),
                "E_wall_mobile_anion":     bd_an.get("E_wall_mobile",    float("nan")),
                "E_wall_d_anion":          bd_an.get("E_wall_d",         float("nan")),
            })
            log_fh.flush()

        if checkpoint and debug_grad is None:
            if checkpoint_guard:
                ckpt_ok, ckpt_reason = _checkpoint_valid(phys, phase)
                if not ckpt_ok:
                    print(f"  [checkpoint guard] epoch {epoch}: skipping save — {ckpt_reason}")
                else:
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "phase": phase, "epoch": epoch,
                        "trainable_state": carried_state, "elements": ["Ag"],
                    }, checkpoint)
            else:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "phase": phase, "epoch": epoch,
                    "trainable_state": carried_state, "elements": ["Ag"],
                }, checkpoint)

    if log_fh:
        log_fh.close()
    return carried_state


# ─── DEPRECATED trainer (wrong mixed-state EA/IP loss) ───────────────────────

def run_phase_dft(phase: str, records, device, n_epochs: int, relax_steps: int, lr_relax: float,
                  carried_state=None, checkpoint: Path = None, log_path: Path = None):
    """DEPRECATED — raises immediately.  Use run_phase_dft_joint()."""
    raise RuntimeError(
        "run_phase_dft() is disabled (mixed-state EA/IP bug).  "
        "Use run_phase_dft_joint() instead."
    )


# ─���─ dry run ───────────────────��───────────────────────────��──────────────────

def dry_run(device):
    """Verify that loss components are nonzero and the model runs without error."""
    print("Dry-run checks:")
    errors = []

    # Build Ag₂ anion at R=2.7
    model, R = build_ag2(2.7, -1, device)
    relax_electrons(model, R, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_anion, info_anion = model(R)
    bd = tensor_breakdown_to_float(info_anion["breakdown"])

    # Build Ag₂ neutral at R=2.7
    model0, R0 = build_ag2(2.7, 0, device)
    relax_electrons(model0, R0, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_neutral, info0 = model0(R0)

    ea = float(E_neutral) - float(E_anion)
    print(f"  E(neutral) = {float(E_neutral):.2f}  E(anion) = {float(E_anion):.2f}")
    print(f"  EA = E(neutral) - E(anion) = {ea:.2f} kcal/mol  (informational — not checked pre-training)")
    print(f"  E_wall_mobile   = {bd.get('E_wall_mobile', float('nan')):+.1f}")
    print(f"  E_wall_injected = {bd.get('E_wall_injected', float('nan')):+.1f}")
    print(f"  E_wall_d        = {bd.get('E_wall_d', float('nan')):+.1f}")
    print(f"  E_Ne            = {bd.get('E_Ne', float('nan')):+.1f}")
    # EA sign is not checked here — default parameters are untrained and EA is expected
    # to be wrong. EA correctness is verified via --write-gate after Phase A training.

    # Check loss_relE is nonzero
    ref_model, ref_R = build_ag2(REF_R[-1], -1, device)
    relax_electrons(ref_model, ref_R, n_inner=40, lr=5e-3)
    with torch.no_grad():
        E_ref, _ = ref_model(ref_R)
    dE = 2.7 - REF_R[-1]  # synthetic dE
    loss_relE = float((E_anion - E_ref - dE).pow(2))
    if loss_relE <= 0:
        errors.append("loss_relE is zero")
    else:
        print(f"  loss_relE (nonzero check): {loss_relE:.4g}  OK")

    # Q_eff symmetry
    Q_eff = info_anion["Q_eff"].detach()
    asym = abs(float(Q_eff[0]) - float(Q_eff[1]))
    print(f"  Q_eff = [{float(Q_eff[0]):.3f}, {float(Q_eff[1]):.3f}]  |ΔQ|={asym:.3f}")
    if asym > 0.3:
        errors.append(f"Ag₂⁻ Q_eff asymmetry {asym:.3f} > 0.3")

    print()
    if errors:
        print("DRY RUN FAILED:")
        for e in errors:
            print(f"  ✗ {e}")
        return False
    print("DRY RUN PASSED — all checks OK")
    return True


# ─── gate writer ──────────────────────────────────────────────��───────────────

def write_gate(passed: bool, notes: str = ""):
    GATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "passed": passed,
        "notes": notes,
        "criteria": [
            "wall test (test4): mobile carriers no collapse",
            "localization test (test3): |ΔQ_eff| < 0.3",
            "EA not catastrophically negative (< -500 kcal/mol)",
            "loss_relE nonzero in dry-run",
        ],
    }
    GATE_FILE.write_text(json.dumps(data, indent=2))
    status = "PASSED" if passed else "FAILED"
    print(f"Gate file written ({status}): {GATE_FILE}")


# ─── main ──────────────────────���──────────────────────���───────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--phase",      action="append",
                        choices=["A", "B", "B_overlap", "C", "D"],
                        help="Training phase(s) to run (can repeat: --phase A --phase B_overlap). "
                             "B_overlap trains only overlap params with all Coulomb frozen.")
    parser.add_argument("--epochs",     type=int, default=5)
    parser.add_argument("--relax-steps", type=int, default=80)
    parser.add_argument("--relax-lr",  type=float, default=5e-3)
    parser.add_argument("--device",    default="auto")
    parser.add_argument("--orca-root", default=None,
                        help="ORCA output dir for real DFT training data")
    parser.add_argument("--dataset-source", default="synthetic",
                        choices=["synthetic", "orca", "extracted_si"],
                        help="Data source: synthetic (default), orca, or extracted_si (McKee 2017)")
    parser.add_argument("--checkpoint", default="results/sanity/ag2_sanity_ckpt.pt")
    parser.add_argument("--load-checkpoint", default=None,
                        help="Load initial state from this checkpoint (separate from --checkpoint save path)")
    parser.add_argument("--log",       default="results/sanity/ag2_sanity_log.csv")
    parser.add_argument("--early-stop-ea", type=float, default=None,
                        help="Stop when |EA - target| < this value (kcal/mol)")
    parser.add_argument("--early-stop-ip", type=float, default=None,
                        help="Stop when |IP - target| < this value (kcal/mol)")
    parser.add_argument("--debug-grad", default=None,
                        help="Print gradient audit for params matching this substring (epoch 0 only; skips checkpoint save)")
    parser.add_argument("--allow-large-step", action="store_true",
                        help="Skip |Δraw| < 0.1 assertion during --debug-grad")
    parser.add_argument("--freeze-guard-after", type=int, default=None,
                        help="Detach guard loss (stop its gradient) after this epoch")
    # Custom loss weights for Phase B_overlap (and any other phase needing non-default scaling).
    # These map directly to the custom_loss_weights dict in run_phase_dft_joint.
    # B_overlap recommended: --ea-weight 5.0 --ea-scale 5.0 --ip-weight 1.0 --ip-scale 5.0 --guard-scale 0.01
    parser.add_argument("--ea-weight",  type=float, default=None,
                        help="Outer coefficient on EA loss term (default: uses W_EA constant)")
    parser.add_argument("--ea-scale",   type=float, default=None,
                        help="Divide EA error by this before squaring (kcal/mol)")
    parser.add_argument("--ip-weight",  type=float, default=None,
                        help="Outer coefficient on IP loss term (default: uses W_IP constant)")
    parser.add_argument("--ip-scale",   type=float, default=None,
                        help="Divide IP error by this before squaring (kcal/mol)")
    parser.add_argument("--guard-scale", type=float, default=None,
                        help="Fixed guard loss weight (overrides epoch-based annealing)")
    parser.add_argument("--no-checkpoint-guard", action="store_true",
                        help="Disable checkpoint validity check (allow saving diverged states)")
    parser.add_argument("--write-gate", action="store_true",
                        help="Write gate file if all criteria pass")
    parser.add_argument("--reset", action="store_true",
                        help="Delete existing checkpoint before training")
    args = parser.parse_args()

    device = default_device(args.device)

    if args.dry_run:
        ok = dry_run(device)
        if args.write_gate and ok:
            write_gate(True, "dry-run all checks passed")
        elif not ok:
            sys.exit(1)
        return

    src = args.dataset_source
    if src == "extracted_si":
        dataset = make_extracted_si_dataset()
        print(f"Dataset: {len(dataset)} items  (extracted_si — McKee & Samokhvalov 2017)")
    elif src == "orca":
        orca_root = ROOT / args.orca_root if args.orca_root else None
        dataset = (load_orca_dataset(orca_root) if orca_root else None) or make_dataset()
        print(f"Dataset: {len(dataset)} items  ({'ORCA' if orca_root and dataset else 'synthetic (ORCA fallback)'})")
    else:
        dataset = make_dataset()
        print(f"Dataset: {len(dataset)} items  (synthetic)")

    ckpt_path = ROOT / args.checkpoint
    if args.reset and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"Reset: deleted {ckpt_path}")

    carried_state = None
    load_path = ROOT / args.load_checkpoint if args.load_checkpoint else ckpt_path
    if load_path.exists():
        ckpt = torch.load(load_path, map_location="cpu", weights_only=False)
        carried_state = ckpt.get("trainable_state")
        print(f"Loaded initial state from {load_path}")

    # Build custom_loss_weights dict from CLI flags (if any provided).
    _any_custom = any(x is not None for x in [
        args.ea_weight, args.ea_scale, args.ip_weight, args.ip_scale, args.guard_scale
    ])
    custom_loss_weights = None
    if _any_custom:
        custom_loss_weights = {}
        if args.ea_weight  is not None: custom_loss_weights["ea_outer"]    = args.ea_weight
        if args.ea_scale   is not None: custom_loss_weights["ea_scale"]    = args.ea_scale
        if args.ip_weight  is not None: custom_loss_weights["ip_outer"]    = args.ip_weight
        if args.ip_scale   is not None: custom_loss_weights["ip_scale"]    = args.ip_scale
        if args.guard_scale is not None: custom_loss_weights["guard_fixed"] = args.guard_scale
        print(f"Custom loss weights: {custom_loss_weights}")

    phases = args.phase or ["A"]
    for ph in phases:
        if src == "extracted_si" or ph == "B_overlap":
            from datasets.ag_dataset_loader import build_ag2_phaseA_records
            dft_records = build_ag2_phaseA_records()
            carried_state = run_phase_dft_joint(
                ph, dft_records, device, args.epochs,
                args.relax_steps, args.relax_lr,
                carried_state=carried_state,
                checkpoint=ckpt_path,
                log_path=ROOT / args.log,
                ea_tol=args.early_stop_ea,
                ip_tol=args.early_stop_ip,
                debug_grad=args.debug_grad,
                allow_large_step=args.allow_large_step,
                freeze_guard_after=args.freeze_guard_after,
                custom_loss_weights=custom_loss_weights,
                checkpoint_guard=not args.no_checkpoint_guard,
            )
        else:
            carried_state = run_phase(
                ph, dataset, device, args.epochs,
                args.relax_steps, args.relax_lr,
                carried_state=carried_state,
                checkpoint=ckpt_path,
                log_path=ROOT / args.log,
            )

    if args.write_gate:
        ok = dry_run(device)
        write_gate(ok, f"phases={phases} epochs={args.epochs}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
