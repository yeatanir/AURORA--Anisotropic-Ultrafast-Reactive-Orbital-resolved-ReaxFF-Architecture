"""Top-level AURORA energy model."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_active_space import AuroraActiveSpace, CarrierInitialization
from aurora_carrier_offset import AuroraCarrierOffset
from aurora_constraints import AuroraConstraints
from aurora_coulomb import AuroraCoulomb, inv_softplus
from aurora_dcore_pauli import AuroraDCorePauli
from aurora_core_penetration_barrier import AuroraCorePenetrationBarrier
from aurora_delocalization_band import AuroraDelocalizationBand
from aurora_overlap import AuroraOverlap
from aurora_redox_delocalization import AuroraRedoxDelocalization
from aurora_spline import AuroraNESplineCorrection
from aurora_tb_charging import AuroraTBCharging
from aurora_tb_metallic_response import AuroraTBMetallicResponse
from aurora_tb_shell import AuroraTBShell
from aurora_valence import AuroraValenceCorrection


def tensor_breakdown_to_float(breakdown: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in breakdown.items():
        if torch.is_tensor(v) and v.ndim == 0:
            out[k] = float(v.detach().cpu())
    return out


class AuroraCoreWidths(nn.Module):
    """Shared electron-nucleus Gaussian core widths, [n_sites].

    Instantiated once in AuroraNet and passed to both AuroraCoulomb and
    AuroraOverlap so that a single raw_s_core parameter appears in the model
    state dict rather than two independent copies.
    """

    def __init__(self, n_sites: int, init: float = 0.35,
                 device=None, dtype=torch.float32):
        super().__init__()
        x = torch.full((n_sites,), float(init), dtype=dtype)
        if device is not None:
            x = x.to(device)
        self.raw_s_core = nn.Parameter(inv_softplus(x))

    @property
    def s_core(self) -> torch.Tensor:
        return F.softplus(self.raw_s_core) + 1e-4


class ZeroHost(nn.Module):
    def forward_lite(self, R, valence_shift=None, debug=False):
        zero = R.sum() * 0.0
        return zero, {
            "E_bond": zero,
            "E_lp": zero,
            "E_ovcor": zero,
            "E_angle": zero,
            "E_torsion": zero,
            "E_vdW": zero,
            "bo_s": torch.zeros((R.shape[0], R.shape[0]), dtype=R.dtype, device=R.device),
            "bo_p": torch.zeros((R.shape[0], R.shape[0]), dtype=R.dtype, device=R.device),
            "bo_p2": torch.zeros((R.shape[0], R.shape[0]), dtype=R.dtype, device=R.device),
            "bo_full": torch.zeros((R.shape[0], R.shape[0]), dtype=R.dtype, device=R.device),
            "bo_mask": torch.zeros((R.shape[0], R.shape[0]), dtype=torch.bool, device=R.device),
            "abo": torch.zeros((R.shape[0],), dtype=R.dtype, device=R.device),
            "vlp": torch.zeros((R.shape[0],), dtype=R.dtype, device=R.device),
            "active_terms": {"ovcor": False, "vdw": False},
        }


class AuroraNet(nn.Module):
    def __init__(self,
                 elements: List[str],
                 carrier_init: CarrierInitialization,
                 host: Optional[nn.Module] = None,
                 strict_neutrality: bool = False,
                 allow_net_charge: bool = False,
                 cluster_charge: int = 0):
        super().__init__()
        self.elements = list(elements)
        self.cluster_charge = int(cluster_charge)
        self.active = AuroraActiveSpace(carrier_init)
        self.register_buffer("Z_coul", carrier_init.Z_coul.clone())
        self.host = host if host is not None else ZeroHost()
        device = carrier_init.Z_coul.device
        n_sites = len(elements)
        self.core_widths = AuroraCoreWidths(n_sites, device=device)
        self.coulomb = AuroraCoulomb(elements, device=device, core_widths=self.core_widths)
        self.overlap = AuroraOverlap(elements, device=device, core_widths=self.core_widths)
        self.constraints = AuroraConstraints(elements, device=device)
        self.valence = AuroraValenceCorrection(elements, device=device)
        # Minimal carrier-type redox offset: one scalar per injected carrier type.
        # Initialised to 0 so the model is equivalent to the pre-offset version
        # until train_ag2_offsets.py sets them via analytic_solve().
        self.carrier_offset = AuroraCarrierOffset(device=device)
        # IPR-based delocalization penalty: penalises injected-carrier localization.
        # Initialised to a_e = a_h = 0 → no effect until train_redox_deloc.py runs.
        self.redox_deloc = AuroraRedoxDelocalization(device=device)
        # d-core Pauli repulsion from Ag 4d¹⁰ shell — injected electrons only.
        # Gaussian density-overlap form: A_d=100, sigma_d=0.8 Å init.
        self.dcore_pauli = AuroraDCorePauli(device=device)
        # Multi-center delocalization band stabilization — injected electrons only.
        # Finnis-Sinclair form: A_deloc=20, sigma_deloc=1.5 Å init.
        self.deloc_band = AuroraDelocalizationBand(device=device)
        # G3 core-penetration domain-of-validity barrier — injected electrons only.
        # Smooth wall: A_c=500, r_c=0.70 Å, delta=0.10 Å init.
        # Prevents electrons from entering the frozen Ag core (r < r_c).
        self.core_barrier = AuroraCorePenetrationBarrier(device=device)
        # V2_Spline trial: optional carrier-type-aware Ne residual.  Coefficients
        # are zero and frozen by default, so existing checkpoints/evaluations are
        # unchanged unless a trial explicitly thaws and enables this channel.
        self.ne_spline = AuroraNESplineCorrection(device=device)
        self.ne_spline.coeff.requires_grad_(False)
        # V2_TB_Shell trial: cheap MO/electron-filling correction.  Zero and
        # frozen by default; enable explicitly in trial phases.
        self.tb_shell = AuroraTBShell(device=device)
        self.tb_shell.weights.requires_grad_(False)
        self.tb_shell.bias.requires_grad_(False)
        # V2_TB_Charging trial: charge/capacitance-like correction derived from
        # TB spectrum and geometric extent, with no explicit size feature.
        self.tb_charging = AuroraTBCharging(tb=self.tb_shell, device=device)
        self.tb_charging.weights.requires_grad_(False)
        self.tb_charging.bias.requires_grad_(False)
        # V2_TB_MetallicResponse trial: stronger no-explicit-size charging
        # layer from TB softness/IPR and geometric capacitance proxies.
        self.tb_metallic_response = AuroraTBMetallicResponse(tb=self.tb_shell, device=device)
        self.tb_metallic_response.weights.requires_grad_(False)
        self.tb_metallic_response.bias.requires_grad_(False)
        self.strict_neutrality = bool(strict_neutrality)
        self.allow_net_charge = bool(allow_net_charge)

    def explicit_charge(self) -> torch.Tensor:
        return self.Z_coul.sum() + self.active.q.sum()

    def validate_charge_policy(self) -> float:
        """Check explicit-carrier charge neutrality. Raises on policy violation.

        Call this after model construction and at the start of MD/training
        scripts.  Do NOT call inside forward() — it performs a device sync.
        """
        qtot = float(self.explicit_charge().detach().cpu())
        if self.strict_neutrality and abs(qtot) > 1e-6:
            raise ValueError(f"explicit carrier subsystem is not neutral: Q={qtot:.8g}")
        if abs(qtot) > 1e-6 and not self.allow_net_charge:
            raise ValueError(f"explicit carrier subsystem has net charge Q={qtot:.8g}; pass --allow-net-charge")
        return qtot

    # Keep old name as alias so existing callers (run_aurora_md.py) don't break.
    check_charge_policy = validate_charge_policy

    def forward(self, R: torch.Tensor, debug: bool = False,
                enable_aniso_ne: bool = True, enable_corr: bool = True,
                enable_pauli: bool = True, enable_carrier_offset: bool = True,
                enable_wall: bool = True, enable_kin_width: bool = True,
                enable_dcore_pauli: bool = False,
                enable_deloc_band: bool = False,
                enable_core_barrier: bool = False,
                enable_ne_spline: bool = False,
                enable_tb_shell: bool = False,
                enable_tb_charging: bool = False,
                enable_tb_metallic_response: bool = False,
                cluster_charge: Optional[int] = None,
                tb_bo_mode: str = "off",
                tb_qeff_mode: str = "off"):
        """Forward pass with optional energy-channel toggles for ablation studies.

        Phase G modules (dcore_pauli, deloc_band, core_barrier) default to False:
        their default parameters are non-zero and contaminate Phase A-F checkpoint
        evaluations until explicitly trained. All other enable_* flags default True.
        When a flag is False, that channel's energy contribution is zeroed.
        """
        active = self.active
        s = active.s
        c1 = active.c1_effective
        C2 = active.C2
        overlap_info = self.overlap(R, active.x, s, active.c0, c1, C2, spin=active.spin)
        w = overlap_info["ownership"]
        val_info = self.valence(active.q, w)
        E_host, host_info = self.host.forward_lite(R, valence_shift=val_info["valence_shift"], debug=debug)
        coul_info = self.coulomb(R, active.x, s, self.Z_coul.to(R.device, R.dtype), active.q,
                                wall_scale=active.wall_scale)
        con_info = self.constraints(
            R,
            active.x,
            s,
            active.s0,
            active.c0,
            c1,
            C2,
            w,
            active.loc,
            q=active.q,
            raw_c1=active.c1,
            raw_C2=active.C2_raw,
            lmax=active.lmax,
            mobile=active.mobile,
            x_ref=active.x_ref,
            log_s=active.log_s,
            log_s_ref=active.log_s_ref,
            c0_ref=active.c0_ref,
            c1_ref=active.c1_ref,
            C2_raw_ref=active.C2_raw_ref,
        )
        Q_eff = self.overlap.effective_atomic_charge(self.Z_coul.to(R.device, R.dtype), active.q, w)
        n_e = self.overlap.electron_population(active.q, w)

        # Carrier-type redox offset — constant w.r.t. carrier positions,
        # so it does not alter carrier relaxation dynamics or forces.
        offset_info = self.carrier_offset(active.carrier_type_id)

        # IPR delocalization penalty — differentiable w.r.t. carrier positions
        # (ownership weights depend on x).  Active only when a_e/a_h > 0.
        deloc_info = self.redox_deloc(w, active.carrier_type_id)

        # d-core Pauli repulsion from 4d¹⁰ shell — injected electrons only.
        dcore_info = self.dcore_pauli(R, active.x, active.s, active.carrier_type_id)

        # Multi-center delocalization band — injected electrons only.
        deloc_band_info = self.deloc_band(R, active.x, active.s, active.carrier_type_id)

        # G3 core-penetration barrier — domain-of-validity, injected electrons only.
        core_barrier_info = self.core_barrier(R, active.x, active.carrier_type_id)

        # V2_Spline Ne residual — disabled by default and zero-initialised.
        ne_spline_info = self.ne_spline(R, active.x, active.c0, c1, C2, active.carrier_type_id)

        # V2_TB_Shell electron-filling residual — disabled by default.
        q_cluster = self.cluster_charge if cluster_charge is None else int(cluster_charge)
        bo_for_tb = host_info.get("bo_full", None) if hasattr(host_info, "get") else None
        tb_shell_info = self.tb_shell(
            R,
            charge=q_cluster,
            bo_full=bo_for_tb,
            Q_eff=Q_eff,
            bo_mode=tb_bo_mode,
            qeff_mode=tb_qeff_mode,
        )
        tb_charging_info = self.tb_charging(R, charge=q_cluster)
        tb_metallic_info = self.tb_metallic_response(R, charge=q_cluster)

        # ── Energy assembly with ablation toggles ─────────────────────────────
        zero = R.sum() * 0.0

        E_coul = coul_info["E_coul"]
        if not enable_wall:
            # E_wall_Ne is the total wall term included in E_coul.
            # E_wall_d/mobile/injected are sub-breakdowns of E_wall_Ne, not separate.
            E_coul = E_coul - coul_info["E_wall_Ne"]

        E_con = con_info["E_constraints"]
        if not enable_kin_width:
            E_con = E_con - con_info["E_kin_width"]

        E_total = (
            E_host
            + E_coul
            + (overlap_info["E_exchange"] if enable_pauli else zero)
            + (overlap_info["E_corr"] if enable_corr else zero)
            + overlap_info["E_signed_bonding"]
            + (overlap_info["E_aniso_ne"] if enable_aniso_ne else zero)
            + val_info["E_valence_corr"]
            + E_con
            + (offset_info["E_carrier_offset"] if enable_carrier_offset else zero)
            + deloc_info["E_redox_deloc"]
            + (dcore_info["E_dcore_pauli"] if enable_dcore_pauli else zero)
            + (deloc_band_info["E_deloc_band"] if enable_deloc_band else zero)
            + (core_barrier_info["E_core_barrier"] if enable_core_barrier else zero)
            + (ne_spline_info["E_ne_spline"] if enable_ne_spline else zero)
            + (tb_shell_info["E_tb_shell"] if enable_tb_shell else zero)
            + (tb_charging_info["E_tb_charging"] if enable_tb_charging else zero)
            + (tb_metallic_info["E_tb_metallic_response"] if enable_tb_metallic_response else zero)
        )
        breakdown = {
            "E_host": E_host,
            "E_coul": coul_info["E_coul"],
            "E_NN": coul_info["E_NN"],
            "E_Ne": coul_info["E_Ne"],
            "E_ee": coul_info["E_ee"],
            "E_wall_Ne": coul_info["E_wall_Ne"],
            "E_wall_d": coul_info["E_wall_d"],
            "E_wall_mobile": coul_info["E_wall_mobile"],
            "E_wall_injected": coul_info["E_wall_injected"],
            "E_exchange": overlap_info["E_exchange"],
            "E_corr": overlap_info["E_corr"],
            "E_signed_bonding": overlap_info["E_signed_bonding"],
            "E_aniso_ne": overlap_info["E_aniso_ne"],
            "E_valence_corr": val_info["E_valence_corr"],
            "E_constraints": con_info["E_constraints"],
            "E_kin_width": con_info["E_kin_width"],
            "E_forbidden_l": con_info["E_forbidden_l"],
            "E_mobile_lock": con_info["E_mobile_lock"],
            "E_carrier_offset":           offset_info["E_carrier_offset"],
            "E_offset_injected_electron": offset_info["E_offset_injected_electron"],
            "E_offset_injected_hole":     offset_info["E_offset_injected_hole"],
            "E_redox_deloc":              deloc_info["E_redox_deloc"],
            "E_deloc_e":                  deloc_info["E_deloc_e"],
            "E_deloc_h":                  deloc_info["E_deloc_h"],
            "ipr_e_mean":                 deloc_info["ipr_e_mean"],
            "ipr_h_mean":                 deloc_info["ipr_h_mean"],
            "E_dcore_pauli":              dcore_info["E_dcore_pauli"],
            "E_deloc_band":               deloc_band_info["E_deloc_band"],
            "E_core_barrier":             core_barrier_info["E_core_barrier"],
            "E_ne_spline":                ne_spline_info["E_ne_spline"],
            "E_tb_shell":                 tb_shell_info["E_tb_shell"],
            "E_tb_charging":              tb_charging_info["E_tb_charging"],
            "E_tb_metallic_response":     tb_metallic_info["E_tb_metallic_response"],
            "E_total": E_total,
        }
        info = {
            "breakdown": breakdown,
            "host": host_info,
            "ownership": w,
            "Q_eff": Q_eff,
            "n_e": n_e,
            "valence_shift": val_info["valence_shift"],
            "tb_shell": tb_shell_info["info"],
            "tb_charging": tb_charging_info["info"],
            "tb_metallic_response": tb_metallic_info["info"],
        }
        return E_total, info
