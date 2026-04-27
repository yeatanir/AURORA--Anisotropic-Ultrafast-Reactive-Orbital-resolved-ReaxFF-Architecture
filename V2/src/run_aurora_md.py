#!/usr/bin/env python3
"""Run AURORA MD or built-in smoke tests."""

from __future__ import annotations

import argparse
import os
import tempfile

import torch

from aurora_active_space import default_device, initialize_carriers
from aurora_dynamics import make_dynamics_state, minimize_electrons_lbfgs, minimize_fire, run
from aurora_host_lattice import AuroraHostLattice
from aurora_io import AuroraIO
from aurora_net import AuroraNet, tensor_breakdown_to_float


def build_host(elements, R):
    unique_elements = sorted(set(elements))
    element_to_type = {el: i for i, el in enumerate(unique_elements)}
    atom_types = torch.tensor([element_to_type[e] for e in elements], dtype=torch.long, device=R.device)
    n_elem = len(unique_elements)
    has_pi = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    has_pi2 = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    return AuroraHostLattice(n_elem, atom_types, has_pi, has_pi2, device=str(R.device), element_symbols=unique_elements)


def build_model(elements, R, args):
    init = initialize_carriers(
        elements=elements,
        R=R,
        mode=args.carrier_mode,
        config=None if args.carrier_config in {None, "", "none"} else args.carrier_config,
        injected_electrons=args.inject_electrons,
        injected_holes=args.inject_holes,
    )
    if args.carrier_mode == "metal-explicit":
        print("WARNING: metal-explicit mode may require ReaxFF metallic bonding reparameterization or reduced host weights.")
    model = AuroraNet(
        elements,
        init,
        host=build_host(elements, R),
        strict_neutrality=args.strict_neutrality,
        allow_net_charge=args.allow_net_charge,
    ).to(R.device)
    model.check_charge_policy()
    return model


def _assert_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains non-finite values")


def rotation_matrix(dtype, device):
    theta = torch.tensor(0.73, dtype=dtype, device=device)
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.stack([
        torch.stack([c, -s, torch.zeros_like(c)]),
        torch.stack([s, c, torch.zeros_like(c)]),
        torch.stack([torch.zeros_like(c), torch.zeros_like(c), torch.ones_like(c)]),
    ])


def smoke_tests(args):
    device = default_device(args.device)
    dtype = torch.float32
    R = torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]], dtype=dtype, device=device)
    elements = ["Au", "Au"]
    args.carrier_mode = "auto-mobile"
    args.inject_electrons = 0
    args.inject_holes = 0
    args.strict_neutrality = True
    args.allow_net_charge = False
    model = build_model(elements, R, args)

    E, info = model(R)
    _assert_finite("E_total", E)
    print(f"smoke finite energy: {float(E.detach().cpu()):.6f} kcal/mol")

    variables = [R.requires_grad_(True), model.active.x, model.active.log_s, model.active.c0, model.active.c1, model.active.C2_raw]
    E2, _ = model(variables[0])
    grads = torch.autograd.grad(E2, variables, allow_unused=False)
    for name, grad in zip(["R", "x", "log_s", "c0", "c1", "C2_raw"], grads):
        _assert_finite(f"grad {name}", grad)
    print("smoke finite forces: ok")

    shift = torch.tensor([1.2, -0.4, 0.7], dtype=dtype, device=device)
    with torch.no_grad():
        old_x = model.active.x.clone()
        model.active.x.add_(shift)
    Et, _ = model(R + shift)
    with torch.no_grad():
        model.active.x.copy_(old_x)
    if torch.abs(E - Et) > 1e-3:
        raise RuntimeError(f"translation invariance failed: dE={float((Et - E).detach().cpu())}")
    print("smoke translation invariance: ok")

    Q = rotation_matrix(dtype, device)
    with torch.no_grad():
        old_x = model.active.x.clone()
        old_c1 = model.active.c1.clone()
        old_C2 = model.active.C2_raw.clone()
        model.active.x.copy_(model.active.x @ Q.T)
        model.active.c1.copy_(model.active.c1 @ Q.T)
        model.active.C2_raw.copy_(torch.einsum("ij,ajk,lk->ail", Q, model.active.C2_raw, Q))
    Er, _ = model(R @ Q.T)
    with torch.no_grad():
        model.active.x.copy_(old_x)
        model.active.c1.copy_(old_c1)
        model.active.C2_raw.copy_(old_C2)
    if torch.abs(E - Er) > 1e-3:
        raise RuntimeError(f"rotation invariance failed: dE={float((Er - E).detach().cpu())}")
    print("smoke rotation invariance: ok")

    w = info["ownership"]
    if w.numel() and not torch.allclose(w.sum(dim=0), torch.ones((w.shape[1],), dtype=w.dtype, device=w.device), atol=1e-5):
        raise RuntimeError("ownership columns do not normalize to 1")
    print("smoke ownership normalization: ok")

    qtot = model.check_charge_policy()
    print(f"smoke charge neutrality: Q={qtot:.6g}")

    min_r_ne = torch.cdist(R, model.active.x).min()
    _assert_finite("min electron-nucleus distance", min_r_ne)
    _assert_finite("wall energy", info["breakdown"]["E_wall_Ne"])
    print(f"smoke no collapse observable: min_r_Ne={float(min_r_ne.detach().cpu()):.6f} A")

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "roundtrip.bgf")
        AuroraIO.write_bgf(path, R, elements, charges=info["Q_eff"])
        reader = AuroraIO.read_bgf_full(path, device=str(device))
        if reader.N != len(elements) or reader.elements != elements:
            raise RuntimeError("BGF round trip failed")
    print("smoke BGF round trip: ok")

    state = make_dynamics_state(model, R.detach())
    energies = []
    def cb(step, state, breakdown, info):
        energies.append(breakdown["E_total"])
    run(model, state, steps=10, dt=min(args.dt, 0.02), mode="extended", callback=cb)
    if not all(torch.isfinite(torch.tensor(v)) for v in energies):
        raise RuntimeError("short NVE smoke produced non-finite energy")
    print("smoke short stability: ok")
    print("all smoke tests passed")


def verify_mps(args):
    if not torch.backends.mps.is_available():
        print("MPS verification skipped: torch.backends.mps.is_available() is False in this environment.")
        return
    old_device = args.device
    args.device = "mps"
    try:
        smoke_tests(args)
    finally:
        args.device = old_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bgf", default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--mode", choices=["extended", "relaxed", "fire", "lbfgs", "smoke"], default="extended")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--carrier-mode", choices=["auto-mobile", "metal-explicit", "custom-json", "full-valence-debug"], default="auto-mobile")
    parser.add_argument("--carrier-config", default="none")
    parser.add_argument("--inject-electrons", type=int, default=0)
    parser.add_argument("--inject-holes", type=int, default=0)
    parser.add_argument("--traj", default="traj.xyz")
    parser.add_argument("--log", default="energies.csv")
    parser.add_argument("--out-bgf", default="final.bgf")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--debug-energy", action="store_true")
    parser.add_argument("--debug-forces", action="store_true")
    parser.add_argument("--debug-charge", action="store_true")
    parser.add_argument("--debug-invariance", action="store_true")
    parser.add_argument("--debug-nve", action="store_true")
    parser.add_argument("--strict-neutrality", action="store_true")
    parser.add_argument("--allow-net-charge", action="store_true")
    parser.add_argument("--fail-on-nan", action="store_true")
    parser.add_argument("--thermostat", choices=["none", "langevin", "berendsen", "csvr"], default="none")
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--thermostat-tau", type=float, default=100.0)
    parser.add_argument("--minimize", choices=["none", "fire", "lbfgs"], default="none")
    parser.add_argument("--minimize-steps", type=int, default=200)
    parser.add_argument("--verify-mps", action="store_true")
    args = parser.parse_args()

    if args.verify_mps:
        verify_mps(args)
        return

    if args.smoke_test or args.mode == "smoke":
        smoke_tests(args)
        return

    if args.bgf is None:
        raise SystemExit("--bgf is required unless --smoke-test or --mode smoke is used")

    device = default_device(args.device)
    reader = AuroraIO.read_bgf_full(args.bgf, device=str(device))
    R = reader.R.detach().clone().requires_grad_(True)
    model = build_model(reader.elements, R, args)
    state = make_dynamics_state(model, R)

    if args.minimize == "fire":
        minimize_fire(model, state, steps=args.minimize_steps, dt=min(args.dt, 0.05))
    elif args.minimize == "lbfgs":
        minimize_electrons_lbfgs(model, state.R, max_iter=args.minimize_steps)

    traj = args.traj
    log_path = args.log
    if os.path.exists(log_path):
        os.remove(log_path)

    def callback(step, state, breakdown, info):
        if args.fail_on_nan and not torch.isfinite(torch.tensor(list(breakdown.values()))).all():
            raise RuntimeError(f"non-finite energy at step {step}")
        AuroraIO.write_traj(traj, step, state.R, reader.elements, x_elec=model.active.x, charges=info["Q_eff"], energies=breakdown)
        AuroraIO.log_results(log_path, step, breakdown)
        if args.debug_energy:
            print(step, breakdown)

    run(
        model,
        state,
        steps=args.steps,
        dt=args.dt,
        mode=args.mode,
        callback=callback,
        thermostat=args.thermostat,
        temperature=args.temperature,
        thermostat_tau=args.thermostat_tau,
    )
    _, final_info = model(state.R)
    AuroraIO.write_bgf(args.out_bgf, state.R, reader.elements, charges=final_info["Q_eff"], cell=reader.cell)
    print(f"finished {args.steps} steps on {device}; wrote {traj}, {log_path}, {args.out_bgf}")


if __name__ == "__main__":
    main()
