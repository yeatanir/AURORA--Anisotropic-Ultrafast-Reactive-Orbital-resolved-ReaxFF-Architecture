"""Phase-aware parameter selection for AURORA Au/Ag training."""

from __future__ import annotations


def set_all_requires_grad(model, flag: bool):
    for p in model.parameters():
        p.requires_grad_(flag)


def freeze_active_latents(model):
    for p in model.active.parameters():
        p.requires_grad_(False)


def thaw_active_latents(model):
    for p in model.active.parameters():
        p.requires_grad_(True)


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

    if phase == 1:
        add("host_bond", host_bond, 1e-3)
        add("host_angle", host_angle, 2e-4)
        add("host_safe", host_safe, 1e-4)
    elif phase == 2:
        add("coulomb_core", coulomb_core, 2e-4)
        add("overlap_core", overlap_core, 5e-4)
        add("overlap_owner", overlap_owner, 2e-4)
        add("constraints", constraints, 1e-4)
    elif phase == 3:
        add("coulomb_core", coulomb_core + [model.coulomb.raw_s_core], 1e-4)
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


def trainable_state_dict(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def compatible_load_trainable_state(model, state):
    with __import__("torch").no_grad():
        params = dict(model.named_parameters())
        for name, value in state.items():
            if name not in params:
                continue
            target = params[name]
            src = value.to(device=target.device, dtype=target.dtype)
            if src.shape == target.shape:
                target.copy_(src)
            elif src.numel() == 1:
                target.copy_(src.expand_as(target))
            else:
                target.copy_(src.mean().expand_as(target))
