"""Simple AURORA propagators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch

from aurora_net import tensor_breakdown_to_float

FORCE_TO_ACCEL = 0.04184
KB_KCAL_PER_MOL_K = 0.00198720425864083


@dataclass
class DynamicsState:
    R: torch.Tensor
    v_R: torch.Tensor
    v_x: torch.Tensor
    v_log_s: torch.Tensor
    v_c0: torch.Tensor
    v_c1: torch.Tensor
    v_C2_raw: torch.Tensor


def make_dynamics_state(model, R: torch.Tensor) -> DynamicsState:
    return DynamicsState(
        R=R.detach().clone().requires_grad_(True),
        v_R=torch.zeros_like(R),
        v_x=torch.zeros_like(model.active.x),
        v_log_s=torch.zeros_like(model.active.log_s),
        v_c0=torch.zeros_like(model.active.c0),
        v_c1=torch.zeros_like(model.active.c1),
        v_C2_raw=torch.zeros_like(model.active.C2_raw),
    )


def _energy_and_grads(model, R: torch.Tensor):
    if R.grad is not None:
        R.grad.zero_()
    for p in model.active.parameters():
        if p.grad is not None:
            p.grad.zero_()
    E, info = model(R)
    variables = [R, model.active.x, model.active.log_s, model.active.c0, model.active.c1, model.active.C2_raw]
    raw_grads = torch.autograd.grad(E, variables, create_graph=False, retain_graph=False, allow_unused=True)
    grads = tuple(torch.zeros_like(v) if g is None else g for v, g in zip(variables, raw_grads))
    return E.detach(), info, grads


def _active_motion_masks(model):
    active = model.active
    if active.x.shape[0] == 0:
        return (
            torch.zeros_like(active.x),
            torch.zeros_like(active.log_s),
            torch.zeros_like(active.c0),
            torch.zeros_like(active.c1),
            torch.zeros_like(active.C2_raw),
        )
    mob = active.mobile_f
    return (
        mob[:, None],
        mob,
        mob,
        mob[:, None] * active.c1_mask,
        mob[:, None, None] * active.C2_mask,
    )


def _mask_active_grads(model):
    mx, ms, mc0, mc1, mC2 = _active_motion_masks(model)
    pairs = [
        (model.active.x, mx),
        (model.active.log_s, ms),
        (model.active.c0, mc0),
        (model.active.c1, mc1),
        (model.active.C2_raw, mC2),
    ]
    for p, mask in pairs:
        if p.grad is not None:
            p.grad.mul_(mask)


def _assign_active(model, x, log_s, c0, c1, C2_raw):
    with torch.no_grad():
        model.active.x.copy_(x)
        model.active.log_s.copy_(log_s)
        model.active.c0.copy_(c0)
        model.active.c1.copy_(c1)
        model.active.C2_raw.copy_(C2_raw)
    model.active.project_in_place()


def step_extended(model,
                  state: DynamicsState,
                  dt: float = 0.1,
                  masses: Optional[torch.Tensor] = None,
                  mu_x: float = 1.0,
                  mu_s: float = 0.1,
                  mu_c0: float = 0.1,
                  mu_c1: float = 0.1,
                  mu_C2: float = 0.1):
    if masses is None:
        masses = torch.ones((state.R.shape[0],), dtype=state.R.dtype, device=state.R.device)
    E, info, grads = _energy_and_grads(model, state.R)
    g_R, g_x, g_log_s, g_c0, g_c1, g_C2 = grads
    mx, ms, mc0, mc1, mC2 = _active_motion_masks(model)
    g_x = g_x * mx
    g_log_s = g_log_s * ms
    g_c0 = g_c0 * mc0
    g_c1 = g_c1 * mc1
    g_C2 = g_C2 * mC2
    a_R = -FORCE_TO_ACCEL * g_R / masses[:, None].clamp(min=1e-8)
    a_x = -FORCE_TO_ACCEL * g_x / mu_x
    a_s = -g_log_s / mu_s
    a_c0 = -g_c0 / mu_c0
    a_c1 = -g_c1 / mu_c1
    a_C2 = -g_C2 / mu_C2

    with torch.no_grad():
        state.v_x.mul_(mx)
        state.v_log_s.mul_(ms)
        state.v_c0.mul_(mc0)
        state.v_c1.mul_(mc1)
        state.v_C2_raw.mul_(mC2)
        R_new = (state.R + dt * state.v_R + 0.5 * dt * dt * a_R).detach().requires_grad_(True)
        x_new = model.active.x + dt * state.v_x + 0.5 * dt * dt * a_x
        log_s_new = model.active.log_s + dt * state.v_log_s + 0.5 * dt * dt * a_s
        c0_new = model.active.c0 + dt * state.v_c0 + 0.5 * dt * dt * a_c0
        c1_new = model.active.c1 + dt * state.v_c1 + 0.5 * dt * dt * a_c1
        C2_new = model.active.C2_raw + dt * state.v_C2_raw + 0.5 * dt * dt * a_C2
    _assign_active(model, x_new, log_s_new, c0_new, c1_new, C2_new)

    E2, info2, grads2 = _energy_and_grads(model, R_new)
    g_R2, g_x2, g_log_s2, g_c02, g_c12, g_C22 = grads2
    g_x2 = g_x2 * mx
    g_log_s2 = g_log_s2 * ms
    g_c02 = g_c02 * mc0
    g_c12 = g_c12 * mc1
    g_C22 = g_C22 * mC2
    a_R2 = -FORCE_TO_ACCEL * g_R2 / masses[:, None].clamp(min=1e-8)
    a_x2 = -FORCE_TO_ACCEL * g_x2 / mu_x
    a_s2 = -g_log_s2 / mu_s
    a_c02 = -g_c02 / mu_c0
    a_c12 = -g_c12 / mu_c1
    a_C22 = -g_C22 / mu_C2
    with torch.no_grad():
        state.v_R = state.v_R + 0.5 * dt * (a_R + a_R2)
        state.v_x = state.v_x + 0.5 * dt * (a_x + a_x2)
        state.v_log_s = state.v_log_s + 0.5 * dt * (a_s + a_s2)
        state.v_c0 = state.v_c0 + 0.5 * dt * (a_c0 + a_c02)
        state.v_c1 = state.v_c1 + 0.5 * dt * (a_c1 + a_c12)
        state.v_C2_raw = state.v_C2_raw + 0.5 * dt * (a_C2 + a_C22)
        state.v_x.mul_(mx)
        state.v_log_s.mul_(ms)
        state.v_c0.mul_(mc0)
        state.v_c1.mul_(mc1)
        state.v_C2_raw.mul_(mC2)
    state.R = R_new
    return E2, info2


def relax_electrons(model, R: torch.Tensor, n_inner: int = 20, lr: float = 1e-2):
    params = [model.active.x, model.active.log_s, model.active.c0, model.active.c1, model.active.C2_raw]
    opt = torch.optim.Adam(params, lr=lr)
    last_info = None
    for _ in range(n_inner):
        opt.zero_grad(set_to_none=True)
        E, last_info = model(R)
        E.backward()
        _mask_active_grads(model)
        opt.step()
        model.active.project_in_place()
    return last_info


def step_relaxed(model, state: DynamicsState, dt: float = 0.1, masses: Optional[torch.Tensor] = None, n_inner: int = 20):
    relax_electrons(model, state.R, n_inner=n_inner)
    E, info, grads = _energy_and_grads(model, state.R)
    g_R = grads[0]
    if masses is None:
        masses = torch.ones((state.R.shape[0],), dtype=state.R.dtype, device=state.R.device)
    a_R = -FORCE_TO_ACCEL * g_R / masses[:, None].clamp(min=1e-8)
    with torch.no_grad():
        R_new = (state.R + dt * state.v_R + 0.5 * dt * dt * a_R).detach().requires_grad_(True)
    relax_electrons(model, R_new, n_inner=n_inner)
    E2, info2, grads2 = _energy_and_grads(model, R_new)
    a_R2 = -FORCE_TO_ACCEL * grads2[0] / masses[:, None].clamp(min=1e-8)
    with torch.no_grad():
        state.v_R = state.v_R + 0.5 * dt * (a_R + a_R2)
    state.R = R_new
    return E2, info2


def kinetic_temperature(state: DynamicsState, masses: Optional[torch.Tensor] = None) -> torch.Tensor:
    if masses is None:
        masses = torch.ones((state.R.shape[0],), dtype=state.R.dtype, device=state.R.device)
    ke_like = 0.5 * (masses[:, None] * state.v_R.pow(2)).sum()
    dof = max(int(state.v_R.numel()), 1)
    return (ke_like / (0.5 * dof * KB_KCAL_PER_MOL_K)).clamp(min=0.0)


def apply_thermostat(state: DynamicsState,
                     thermostat: str = "none",
                     temperature: float = 300.0,
                     dt: float = 0.1,
                     tau: float = 100.0,
                     masses: Optional[torch.Tensor] = None):
    if thermostat == "none":
        return
    T = kinetic_temperature(state, masses=masses)
    target = torch.as_tensor(float(temperature), dtype=state.R.dtype, device=state.R.device).clamp(min=1e-12)
    if thermostat == "berendsen":
        scale2 = 1.0 + dt / max(tau, 1e-12) * (target / T.clamp(min=1e-12) - 1.0)
        scale = scale2.clamp(min=0.0).sqrt()
        state.v_R = state.v_R * scale
    elif thermostat == "langevin":
        gamma = 1.0 / max(tau, 1e-12)
        damp = torch.exp(torch.as_tensor(-gamma * dt, dtype=state.R.dtype, device=state.R.device))
        if masses is None:
            masses = torch.ones((state.R.shape[0],), dtype=state.R.dtype, device=state.R.device)
        sigma = ((1.0 - damp.pow(2)) * KB_KCAL_PER_MOL_K * target / masses[:, None].clamp(min=1e-8)).sqrt()
        state.v_R = damp * state.v_R + sigma * torch.randn_like(state.v_R)
    elif thermostat == "csvr":
        # Deterministic CSVR-like rescaling fallback; stochastic Bussi noise can
        # be added once reproducibility policy is settled.
        scale = (target / T.clamp(min=1e-12)).sqrt()
        mix = min(max(dt / max(tau, 1e-12), 0.0), 1.0)
        state.v_R = state.v_R * ((1.0 - mix) + mix * scale)
    else:
        raise ValueError(f"unknown thermostat: {thermostat}")


def minimize_electrons_lbfgs(model, R: torch.Tensor, max_iter: int = 50, lr: float = 0.5):
    params = [model.active.x, model.active.log_s, model.active.c0, model.active.c1, model.active.C2_raw]
    opt = torch.optim.LBFGS(params, lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")
    last = {"info": None}

    def closure():
        opt.zero_grad(set_to_none=True)
        E, info = model(R)
        E.backward()
        _mask_active_grads(model)
        last["info"] = info
        return E

    opt.step(closure)
    model.active.project_in_place()
    return last["info"]


def minimize_fire(model,
                  state: DynamicsState,
                  steps: int = 200,
                  dt: float = 0.05,
                  masses: Optional[torch.Tensor] = None,
                  force_tol: float = 1e-4):
    if masses is None:
        masses = torch.ones((state.R.shape[0],), dtype=state.R.dtype, device=state.R.device)
    alpha = 0.1
    finc = 1.1
    fdec = 0.5
    falpha = 0.99
    dt_max = dt * 20.0
    n_pos = 0
    info = None
    for _ in range(steps):
        E, info, grads = _energy_and_grads(model, state.R)
        F = -grads[0]
        if F.norm() < force_tol:
            break
        with torch.no_grad():
            acc = FORCE_TO_ACCEL * F / masses[:, None].clamp(min=1e-8)
            state.v_R = state.v_R + dt * acc
            P = (state.v_R * F).sum()
            vnorm = state.v_R.norm()
            fnorm = F.norm()
            if vnorm > 0 and fnorm > 0:
                state.v_R = (1.0 - alpha) * state.v_R + alpha * F / fnorm * vnorm
            if P > 0:
                n_pos += 1
                if n_pos > 5:
                    dt = min(dt * finc, dt_max)
                    alpha *= falpha
            else:
                n_pos = 0
                dt *= fdec
                alpha = 0.1
                state.v_R.zero_()
            state.R = (state.R + dt * state.v_R).detach().requires_grad_(True)
    return info


def run(model,
        state: DynamicsState,
        steps: int,
        dt: float,
        mode: str = "extended",
        callback=None,
        thermostat: str = "none",
        temperature: float = 300.0,
        thermostat_tau: float = 100.0):
    for step in range(steps):
        if mode == "extended":
            E, info = step_extended(model, state, dt=dt)
        elif mode == "relaxed":
            E, info = step_relaxed(model, state, dt=dt)
        elif mode == "fire":
            info = minimize_fire(model, state, steps=1, dt=dt)
            E, info = model(state.R)
        elif mode == "lbfgs":
            info = minimize_electrons_lbfgs(model, state.R, max_iter=5)
            E, info = model(state.R)
        else:
            raise ValueError(f"unknown dynamics mode: {mode}")
        apply_thermostat(state, thermostat=thermostat, temperature=temperature, dt=dt, tau=thermostat_tau)
        if callback is not None:
            callback(step + 1, state, tensor_breakdown_to_float(info["breakdown"]), info)
    return state
