#!/usr/bin/env python3
"""Phase B-MC: multi-cluster overlap + gamma_ee training on Ag2–Ag6.

Extends Phase A-MC by adding Phase B parameters (gamma_ee, A_same/A_opp,
w_s/w_p/w_d, u_s/u_p/u_d) to break the EA/IP degeneracy that Phase A-MC
could not resolve.

Why Phase B can break the degeneracy that Phase A cannot:
  Phase A Coulomb params (gamma_ne, ws_*, wall_A) shift EA and IP in the
  same direction — they set the overall electrostatic scale but cannot move
  EA and IP independently. A_same vs A_opp weight same-site vs opposite-site
  orbital overlap differently for anion (extra injected electron) vs cation
  (hole), which has different spatial character. This gives an independent
  handle on EA vs IP.

Trainable parameters (Phase AB combined):
  Coulomb scalar:    raw_gamma_ne, raw_ws_mobile, raw_ws_injected, raw_gamma_ee
  Coulomb per-atom:  raw_wall_A
  Overlap per-atom:  raw_B_ne
  Overlap scalar:    A_same, A_opp, w_s, w_p, w_d, u_s, u_p, u_d

Frozen:
  carrier_offset.eps_*     (Phase D values)
  overlap C_same/C_opp     (Phase C, not trained here)
  all carrier (active space) parameters — frozen, no relaxation

Checkpoint flow:
  Input:  results/ag_phaseA_multicluster.pt
  Output: results/ag_phaseB_multicluster.pt

Usage:
    python training/train_phase_b_multicluster.py \\
        --checkpoint results/ag_phaseA_multicluster.pt \\
        --epochs 500

    python training/train_phase_b_multicluster.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch

ROOT     = Path(__file__).resolve().parents[1]
SRC      = ROOT / "src"
TRAINING = ROOT / "training"
for p in (SRC, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aurora_active_space import default_device, initialize_carriers
from aurora_net import AuroraNet, tensor_breakdown_to_float
from datasets.ag_dataset_loader import build_cluster_records, ea_kcal, ip_kcal
from ReaxFF_lite import AuroraHostLattice
from train_ag2_sanity import make_sanity_groups

# ─── training configuration ──────────────────────────────────────────────────

TRAIN_SIZES = [2, 3, 4, 5, 6]
VAL_SIZES   = [7, 8, 9, 10]
SCALE       = 20.0
L2_REG      = 1e-4
MAX_GRAD_NORM = 20.0

# Per-parameter SGD learning rates matching make_sanity_groups('AB') structure.
LR_BY_PARAM: dict[str, float] = {
    # Phase A — Coulomb
    "coulomb.raw_gamma_ne":    1e-3,
    "coulomb.raw_ws_mobile":   5e-3,
    "coulomb.raw_ws_injected": 5e-3,
    "coulomb.raw_wall_A":      5e-4,
    "overlap.raw_B_ne":        1e-3,
    # Phase B — gamma_ee
    "coulomb.raw_gamma_ee":    5e-4,
    # Phase B — overlap core (tighter LR: these change EA/IP independently)
    "overlap.A_same":          2e-4,
    "overlap.A_opp":           2e-4,
    "overlap.w_s":             2e-4,
    "overlap.w_p":             2e-4,
    "overlap.w_d":             2e-4,
    "overlap.u_s":             2e-4,
    "overlap.u_p":             2e-4,
    "overlap.u_d":             2e-4,
}

# Scalar params: single value, same shape for all cluster sizes.
SCALAR_TRAINABLE: list[str] = [
    "coulomb.raw_gamma_ne",
    "coulomb.raw_ws_mobile",
    "coulomb.raw_ws_injected",
    "coulomb.raw_gamma_ee",
    "overlap.A_same",
    "overlap.A_opp",
    "overlap.w_s",
    "overlap.w_p",
    "overlap.w_d",
    "overlap.u_s",
    "overlap.u_p",
    "overlap.u_d",
]

# Per-atom params: shape (n_atoms,) in each model — stored/updated as scalar,
# broadcast to all n atoms on load.
PER_ATOM_TRAINABLE: list[str] = [
    "coulomb.raw_wall_A",
    "overlap.raw_B_ne",
]

ALL_TRAINABLE = SCALAR_TRAINABLE + PER_ATOM_TRAINABLE


# ─── parameter helpers ────────────────────────────────────────────────────────

def _get_param(model, name: str):
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, torch.nn.Parameter) else None


def _init_master_state(ckpt_path: Path, device) -> dict[str, torch.Tensor]:
    """Load Phase A-MC checkpoint → extract scalar master state."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src: dict = dict(ckpt.get("trainable_state", ckpt))

    # Defaults from a fresh Ag2 model for any keys not in checkpoint
    from train_ag2_sanity import build_ag2
    m_ref, _ = build_ag2(2.590, 0, device)
    make_sanity_groups(m_ref, "AB")
    ref_state = {name: p.detach().cpu() for name, p in m_ref.named_parameters()}

    master: dict[str, torch.Tensor] = {}

    for name in SCALAR_TRAINABLE:
        val = src.get(name, ref_state.get(name))
        if val is None:
            raise KeyError(f"Cannot find {name} in checkpoint or defaults")
        master[name] = val.float().squeeze().clone()

    for name in PER_ATOM_TRAINABLE:
        val = src.get(name, ref_state.get(name))
        if val is None:
            raise KeyError(f"Cannot find {name} in checkpoint or defaults")
        master[name] = val.float().mean().clone()

    # Keep frozen params for loading into models
    for name, val in src.items():
        if name not in master:
            master[name] = val.float().clone()

    return master


def _load_state_into_model(model, master: dict[str, torch.Tensor]):
    """Copy master state into a model of any cluster size."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in SCALAR_TRAINABLE:
            if name in master and name in params:
                params[name].copy_(master[name].to(params[name].device))

        for name in PER_ATOM_TRAINABLE:
            if name in master and name in params:
                scalar_val = master[name].float().mean().item()
                params[name].fill_(scalar_val)

        for name, val in master.items():
            if name in ALL_TRAINABLE:
                continue
            if name in params and val.shape == params[name].shape:
                params[name].copy_(val.to(params[name].device))


# ─── model builder ────────────────────────────────────────────────────────────

def build_agn(coords: list, charge: int, device) -> tuple[AuroraNet, torch.Tensor]:
    n = len(coords)
    R = torch.tensor(coords, dtype=torch.float32, device=device)
    elements = ["Ag"] * n
    injected = max(0, -charge)
    holes    = max(0,  charge)
    init = initialize_carriers(elements, R, mode="metal-explicit",
                               injected_electrons=injected,
                               injected_holes=holes,
                               deterministic=True)
    at   = torch.zeros(n, dtype=torch.long, device=device)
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


# ─── training step ────────────────────────────────────────────────────────────

def _train_step_cluster(
    n: int,
    records: dict,
    master: dict[str, torch.Tensor],
    device,
) -> tuple[float, float, float, dict[str, float]] | None:
    """Forward-backward step for cluster Agₙ with frozen carriers.

    Uses make_sanity_groups('AB') which enables Phase A + Phase B params while
    keeping active space (carrier positions) frozen.
    """
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    E_ch: dict[int, torch.Tensor] = {}
    ch_models: dict[int, AuroraNet] = {}

    for ch in [0, -1, +1]:
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None
        m, R = build_agn(coords, ch, device)
        _load_state_into_model(m, master)
        make_sanity_groups(m, "AB")   # Phase A + B, carriers frozen

        E, _ = m(R)
        if not torch.isfinite(E):
            return None
        E_ch[ch] = E
        ch_models[ch] = m

    EA = E_ch[0] - E_ch[-1]
    IP = E_ch[+1] - E_ch[0]

    ea_ref = ea_kcal(n)
    ip_ref = ip_kcal(n)

    loss_n = ((EA - ea_ref) / SCALE) ** 2 + ((IP - ip_ref) / SCALE) ** 2
    loss_n.backward()

    grads: dict[str, float] = {}
    for ch, m in ch_models.items():
        for name in SCALAR_TRAINABLE:
            p = _get_param(m, name)
            if p is not None and p.grad is not None:
                grads[name] = grads.get(name, 0.0) + p.grad.item()

        for name in PER_ATOM_TRAINABLE:
            p = _get_param(m, name)
            if p is not None and p.grad is not None:
                grads[name] = grads.get(name, 0.0) + p.grad.sum().item()

    return loss_n.item(), float(EA.detach()), float(IP.detach()), grads


# ─── evaluation ──────────────────────────────────────────────────────────────

def eval_cluster(n: int, records: dict, master: dict, device) -> dict | None:
    """Evaluate EA/IP with frozen carriers."""
    for ch in [0, -1, +1]:
        if (n, ch) not in records:
            return None

    E_ch: dict[int, float] = {}
    offsets: dict[int, float] = {}

    for ch in [0, -1, +1]:
        coords = records[(n, ch)]["coords"]
        if coords is None:
            return None
        m, R = build_agn(coords, ch, device)
        _load_state_into_model(m, master)
        make_sanity_groups(m, "AB")

        with torch.no_grad():
            E, info = m(R)
        if not torch.isfinite(E):
            return None
        E_ch[ch] = float(E)
        bd = tensor_breakdown_to_float(info["breakdown"])
        offsets[ch] = bd.get("E_carrier_offset", 0.0)

    EA = E_ch[0] - E_ch[-1]
    IP = E_ch[+1] - E_ch[0]

    return {
        "n": n,
        "EA_pred": EA,
        "IP_pred": IP,
        "EA_ref": ea_kcal(n),
        "IP_ref": ip_kcal(n),
        "EA_error": EA - ea_kcal(n),
        "IP_error": IP - ip_kcal(n),
        "E_offset_anion":  offsets.get(-1, 0.0),
        "E_offset_cation": offsets.get(+1, 0.0),
    }


# ─── main training loop ───────────────────────────────────────────────────────

def run_phase_B_multicluster(
    ckpt_path: Path,
    out_ckpt: Path,
    device,
    n_epochs: int = 500,
    eval_every: int = 20,
    log_csv: Path | None = None,
    dry_run: bool = False,
) -> dict[str, torch.Tensor]:
    print(f"\n── Phase B-MC: overlap + gamma_ee training (Ag2–Ag6, frozen carriers) ──")
    print(f"  Checkpoint:  {ckpt_path}")
    print(f"  Output:      {out_ckpt}")
    print(f"  Epochs:      {n_epochs}")
    print(f"  Train set:   Ag{TRAIN_SIZES[0]}–Ag{TRAIN_SIZES[-1]}")
    print(f"  Val set:     Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]}")

    master = _init_master_state(ckpt_path, device)

    import torch.nn.functional as F
    print(f"\nInitial parameter values:")
    for name in SCALAR_TRAINABLE + PER_ATOM_TRAINABLE:
        raw = master[name].item()
        # Overlap A_same/A_opp/w_*/u_* are direct values, not softplus-gated
        is_raw = name.startswith("overlap.A") or name.startswith("overlap.w") or name.startswith("overlap.u")
        if is_raw:
            print(f"  {name:40s}  val={raw:+.6f}")
        else:
            phys = float(F.softplus(torch.tensor(raw)))
            print(f"  {name:40s}  raw={raw:+.4f}  phys={phys:.4f}")

    all_records_list = build_cluster_records(n_min=2, n_max=max(TRAIN_SIZES + VAL_SIZES))
    records: dict[tuple[int, int], dict] = {
        (r["n"], r["charge"]): r for r in all_records_list
        if r["coords"] is not None
    }

    available_train = [n for n in TRAIN_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]
    available_val   = [n for n in VAL_SIZES
                       if all((n, ch) in records for ch in [0, -1, +1])]
    print(f"\nAvailable train: {available_train}")
    print(f"Available val:   {available_val}")

    if not available_train:
        print("ERROR: no training data available")
        return master

    print(f"\nPre-training evaluation:")
    for n in available_train:
        res = eval_cluster(n, records, master, device)
        if res:
            print(f"  Ag{n}: EA={res['EA_pred']:+.2f} (ref {res['EA_ref']:+.2f})  "
                  f"IP={res['IP_pred']:+.2f} (ref {res['IP_ref']:+.2f})  "
                  f"|dEA|={abs(res['EA_error']):.1f}  |dIP|={abs(res['IP_error']):.1f}")

    log_rows: list[dict] = []
    fieldnames = ["epoch", "n", "EA_ref", "EA_pred", "EA_error",
                  "IP_ref", "IP_pred", "IP_error", "grad_norm", "clip_coef"]

    best_mean_mae = float("inf")

    print(f"\n{'Epoch':>6}  {'Loss':>8}  {'GradN':>7}  {'Clip':>5}  "
          + "  ".join(f"Ag{n}|ΔEA/ΔIP" for n in available_train[:3]))
    print("─" * 90)

    for epoch in range(1, n_epochs + 1):
        epoch_grads: dict[str, float] = {}
        epoch_loss = 0.0
        epoch_results: dict[int, tuple[float, float, float]] = {}
        n_done = 0

        for n in available_train:
            result = _train_step_cluster(n, records, master, device)
            if result is None:
                continue
            loss_n, EA_n, IP_n, grads_n = result
            epoch_loss += loss_n
            epoch_results[n] = (EA_n, IP_n, loss_n)
            n_done += 1
            for name, g in grads_n.items():
                epoch_grads[name] = epoch_grads.get(name, 0.0) + g

        if n_done == 0:
            print(f"  Epoch {epoch}: all clusters skipped")
            continue

        epoch_loss /= n_done
        for name in epoch_grads:
            epoch_grads[name] /= n_done

        for name in ALL_TRAINABLE:
            if name in master:
                epoch_grads[name] = epoch_grads.get(name, 0.0) + L2_REG * 2 * master[name].item()

        total_norm_sq = sum(g ** 2 for g in epoch_grads.values())
        total_norm = math.sqrt(total_norm_sq + 1e-30)
        clip_coef = min(1.0, MAX_GRAD_NORM / (total_norm + 1e-6))

        for name, g in epoch_grads.items():
            lr = LR_BY_PARAM.get(name, 0.0)
            if lr > 0.0 and name in master:
                master[name] = master[name] - lr * clip_coef * g

        cluster_str = "  ".join(
            f"{EA - ea_kcal(n):+.1f}/{IP - ip_kcal(n):+.1f}"
            for n, (EA, IP, _) in sorted(epoch_results.items())[:3]
        )
        print(f"  {epoch:>5}  {epoch_loss:>8.4f}  {total_norm:>7.3f}  "
              f"{clip_coef:>5.3f}  {cluster_str}")

        if not math.isfinite(epoch_loss):
            print(f"  ABORT: NaN loss at epoch {epoch}")
            break

        if epoch % eval_every == 0 or epoch == n_epochs:
            print(f"\n  ── Epoch {epoch} evaluation ──")
            mae_ea, mae_ip = [], []
            for n in available_train:
                res = eval_cluster(n, records, master, device)
                if res is None:
                    continue
                print(f"    Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                      f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                      f"  |ΔEA|={abs(res['EA_error']):5.1f}  |ΔIP|={abs(res['IP_error']):5.1f}")
                mae_ea.append(abs(res["EA_error"]))
                mae_ip.append(abs(res["IP_error"]))
                log_rows.append({
                    "epoch": epoch, "n": n,
                    "EA_ref": res["EA_ref"], "EA_pred": res["EA_pred"],
                    "EA_error": res["EA_error"], "IP_ref": res["IP_ref"],
                    "IP_pred": res["IP_pred"], "IP_error": res["IP_error"],
                    "grad_norm": total_norm, "clip_coef": clip_coef,
                })

            if mae_ea:
                mean_mae = (sum(mae_ea) / len(mae_ea) + sum(mae_ip) / len(mae_ip)) / 2
                print(f"    Train MAE: EA={sum(mae_ea)/len(mae_ea):.2f}  "
                      f"IP={sum(mae_ip)/len(mae_ip):.2f} kcal/mol")

                # Tension diagnostic: flag if Ag2 diverges while others improve
                if 2 in {r["n"] for r in log_rows[-len(available_train):]}:
                    ag2_res = next((r for r in log_rows[-len(available_train):]
                                    if r["n"] == 2), None)
                    if ag2_res and abs(ag2_res["EA_error"]) > 40:
                        print(f"    WARNING: Ag2 EA error {ag2_res['EA_error']:+.1f} — "
                              f"Ag2/Ag3 structural tension persists")

                if mean_mae < best_mean_mae:
                    best_mean_mae = mean_mae
                    _save_checkpoint(master, out_ckpt, epoch, mean_mae)
                    print(f"    ✓ Checkpoint saved (mean MAE={mean_mae:.2f})")
            print()

        if dry_run and epoch >= 2:
            print("  [dry-run] stopping after 2 epochs")
            break

    _save_checkpoint(master, out_ckpt, n_epochs, best_mean_mae, tag="final")

    if log_csv and log_rows:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(log_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in log_rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        print(f"Training log → {log_csv}")

    print(f"\n── Transfer evaluation (Ag{VAL_SIZES[0]}–Ag{VAL_SIZES[-1]}) ──")
    all_records_list2 = build_cluster_records(n_min=2, n_max=max(TRAIN_SIZES + VAL_SIZES))
    records2 = {(r["n"], r["charge"]): r for r in all_records_list2
                if r["coords"] is not None}
    transfer_results = []
    for n in available_val:
        res = eval_cluster(n, records2, master, device)
        if res:
            transfer_results.append(res)
            print(f"  Ag{n:2d}: EA={res['EA_pred']:+7.2f} (ref {res['EA_ref']:+6.2f})"
                  f"  IP={res['IP_pred']:+7.2f} (ref {res['IP_ref']:+6.2f})"
                  f"  |ΔEA|={abs(res['EA_error']):6.1f}  |ΔIP|={abs(res['IP_error']):6.1f}")

    if transfer_results:
        t_mae_ea = sum(abs(r["EA_error"]) for r in transfer_results) / len(transfer_results)
        t_mae_ip = sum(abs(r["IP_error"]) for r in transfer_results) / len(transfer_results)
        print(f"\n  Transfer MAE: EA={t_mae_ea:.2f}  IP={t_mae_ip:.2f} kcal/mol")

    return master


def _save_checkpoint(master: dict, path: Path, epoch: int, mean_mae: float,
                     tag: str = "best"):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "phase": "B-MC",
        "epoch": epoch,
        "trainable_state": master,
        "elements": ["Ag"],
        "meta": {"mean_mae": mean_mae, "tag": tag},
    }, path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "results" / "ag_phaseA_multicluster.pt")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "ag_phaseB_multicluster.pt")
    ap.add_argument("--epochs",     type=int,   default=500)
    ap.add_argument("--eval-every", type=int,   default=20)
    ap.add_argument("--device",     type=str,   default="auto")
    ap.add_argument("--log-csv",    type=Path,
                    default=ROOT / "results" / "ag_phaseB_multicluster_log.csv")
    ap.add_argument("--dry-run",    action="store_true")
    args = ap.parse_args()

    device = default_device(args.device)
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_phase_B_multicluster(
        ckpt_path  = args.checkpoint,
        out_ckpt   = args.output,
        device     = device,
        n_epochs   = args.epochs,
        eval_every = args.eval_every,
        log_csv    = args.log_csv,
        dry_run    = args.dry_run,
    )


if __name__ == "__main__":
    main()
