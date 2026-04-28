"""Phase-aware parameter selection and safe checkpoint loading for AURORA Au/Ag training."""

from __future__ import annotations

import torch


# ─────────────────────────────────────────────────────────────────────────────
# Parameter grad helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_all_requires_grad(model, flag: bool):
    for p in model.parameters():
        p.requires_grad_(flag)


def freeze_active_latents(model):
    for p in model.active.parameters():
        p.requires_grad_(False)


def thaw_active_latents(model):
    for p in model.active.parameters():
        p.requires_grad_(True)


# ─────────────────────────────────────────────────────────────────────────────
# Phase-aware parameter groups
# ─────────────────────────────────────────────────────────────────────────────

def make_parameter_groups(model, phase: int):
    set_all_requires_grad(model, False)
    groups = []

    def add(name, params, lr, wd=0.0):
        trainable = []
        for p in params:
            p.requires_grad_(True)
            trainable.append(p)
        if trainable:
            groups.append({"name": name, "params": trainable, "lr": lr, "weight_decay": wd})

    host_bond = [model.host.rob1, model.host.bop1, model.host.de1, model.host.psi_be]
    host_angle = [model.host.th0, model.host.vka]
    host_safe = [model.host.vdw_eps, model.host.vdw_sig, model.host.k_ov, model.host.k_un]
    coulomb_core = [
        model.coulomb.raw_gamma_ne,
        model.coulomb.raw_gamma_ee,
        model.coulomb.raw_wall_A,
        model.coulomb.raw_wall_B,
    ]
    coulomb_wall_scales = [
        model.coulomb.raw_ws_mobile,
        model.coulomb.raw_ws_injected,
    ]
    overlap_core = [
        model.overlap.w_s,
        model.overlap.w_p,
        model.overlap.w_d,
        model.overlap.u_s,
        model.overlap.u_p,
        model.overlap.u_d,
        model.overlap.A_same,
        model.overlap.A_opp,
        model.overlap.raw_B_ne,
    ]
    overlap_owner = [
        model.overlap.b_s,
        model.overlap.b_p,
        model.overlap.b_d,
        model.overlap.raw_kappa_owner,
    ]
    overlap_corr = [model.overlap.C_same, model.overlap.C_opp, model.overlap.l_corr]
    overlap_late = [model.overlap.w_pd, model.overlap.B_same, model.overlap.B_opp]
    constraints = [
        model.constraints.raw_k_s,
        model.constraints.raw_k0,
        model.constraints.raw_k1,
        model.constraints.raw_k2,
    ]
    valence = [model.valence.k_val]
    # Shared core widths — train alongside Coulomb/overlap core.
    core_widths_params = [model.core_widths.raw_s_core]

    if phase == 1:
        add("host_bond", host_bond, 1e-3)
        add("host_angle", host_angle, 2e-4)
        add("host_safe", host_safe, 1e-4)
    elif phase == 2:
        add("coulomb_wall_scales", coulomb_wall_scales, 5e-4)
        add("coulomb_core", coulomb_core, 2e-4)
        add("core_widths", core_widths_params, 2e-4)
        add("overlap_core", overlap_core, 5e-4)
        add("overlap_owner", overlap_owner, 2e-4)
        add("constraints", constraints, 1e-4)
    elif phase == 3:
        add("coulomb_core", coulomb_core, 1e-4)
        add("core_widths", core_widths_params, 1e-4)
        add("overlap_corr", overlap_corr, 2e-4)
        add("overlap_late", [model.overlap.w_pd], 5e-5)
        add("overlap_core", overlap_core, 1e-4)
        add("constraints", constraints, 5e-5)
    elif phase == 4:
        add("host_bond", host_bond, 1e-5)
        add("overlap_core", overlap_core, 1e-4)
        add("overlap_corr", overlap_corr, 5e-5)
        add("valence", valence, 1e-5)
    else:
        raise ValueError(f"unsupported training phase: {phase}")

    freeze_active_latents(model)
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint state helpers
# ─────────────────────────────────────────────────────────────────────────────

def trainable_state_dict(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


# ─────────────────────────────────────────────────────────────────────────────
# Element-aware parameter remapping
# ─────────────────────────────────────────────────────────────────────────────

def remap_element_vector(src: torch.Tensor, target: torch.Tensor,
                         old_elements: list, new_elements: list) -> torch.Tensor:
    """Remap a [n_old_elem] tensor to [n_new_elem] by element symbol.

    Elements present in old_elements are copied; new elements keep target (default) values.
    """
    out = target.clone()
    old_index = {e: i for i, e in enumerate(old_elements)}
    for j, e in enumerate(new_elements):
        if e in old_index:
            out[j] = src[old_index[e]].to(dtype=target.dtype)
    return out


def remap_element_matrix(src: torch.Tensor, target: torch.Tensor,
                         old_elements: list, new_elements: list) -> torch.Tensor:
    """Remap a [n_old_elem, n_old_elem] tensor to [n_new_elem, n_new_elem] by element pair."""
    out = target.clone()
    old_index = {e: i for i, e in enumerate(old_elements)}
    for i_new, ei in enumerate(new_elements):
        for j_new, ej in enumerate(new_elements):
            if ei in old_index and ej in old_index:
                out[i_new, j_new] = src[old_index[ei], old_index[ej]].to(dtype=target.dtype)
    return out


def remap_element_triple(src: torch.Tensor, target: torch.Tensor,
                         old_elements: list, new_elements: list) -> torch.Tensor:
    """Remap a [n_old, n_old, n_old] tensor to [n_new, n_new, n_new] by element triple."""
    out = target.clone()
    old_index = {e: i for i, e in enumerate(old_elements)}
    for i_new, ei in enumerate(new_elements):
        for j_new, ej in enumerate(new_elements):
            for k_new, ek in enumerate(new_elements):
                if ei in old_index and ej in old_index and ek in old_index:
                    out[i_new, j_new, k_new] = src[
                        old_index[ei], old_index[ej], old_index[ek]
                    ].to(dtype=target.dtype)
    return out


def compatible_load_trainable_state(model, state, old_elements=None):
    """Load trainable state into model with element-aware remapping for shape mismatches.

    Policy (in order):
    1. Exact shape match → copy directly.
    2. Shape matches [n_old_elem] → [n_new_elem]: remap by element symbol.
    3. Shape matches [n_old_elem, n_old_elem] → [n_new_elem, n_new_elem]: remap by element pair.
    4. Shape matches [n_old_elem]^3 → [n_new_elem]^3: remap by element triple.
    5. All other mismatches → warn and skip.

    Mean-broadcasting (the previous behavior) is explicitly forbidden.
    Carrier-indexed tensors are skipped if carrier metadata is absent.
    """
    new_n_elem = getattr(model.host, "n_elem", None)
    new_elements = (sorted(set(model.elements))
                    if hasattr(model, "elements") else None)

    # Determine old element count from old_elements list if provided.
    old_n_elem = len(old_elements) if old_elements is not None else None

    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if name not in params:
                continue
            target = params[name]
            src = value.to(device=target.device, dtype=target.dtype)

            if src.shape == target.shape:
                target.copy_(src)
                continue

            # Attempt element-aware remap only when element information is available.
            remapped = False
            if (old_elements is not None and new_elements is not None
                    and old_n_elem is not None and new_n_elem is not None
                    and old_n_elem != new_n_elem):

                on, nn = old_n_elem, new_n_elem
                if src.shape == (on,) and target.shape == (nn,):
                    target.copy_(remap_element_vector(src, target, old_elements, new_elements))
                    print(f"  remap [1-D element vector] {name}: {src.shape} → {target.shape}")
                    remapped = True
                elif src.shape == (on, on) and target.shape == (nn, nn):
                    target.copy_(remap_element_matrix(src, target, old_elements, new_elements))
                    print(f"  remap [2-D element matrix] {name}: {src.shape} → {target.shape}")
                    remapped = True
                elif src.shape == (on, on, on) and target.shape == (nn, nn, nn):
                    target.copy_(remap_element_triple(src, target, old_elements, new_elements))
                    print(f"  remap [3-D element triple] {name}: {src.shape} → {target.shape}")
                    remapped = True

            if not remapped:
                print(
                    f"  WARNING: shape mismatch for '{name}': "
                    f"checkpoint {tuple(src.shape)} → model {tuple(target.shape)}; skipping."
                )
