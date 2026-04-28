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
from aurora_overlap import AuroraOverlap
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
                 allow_net_charge: bool = False):
        super().__init__()
        self.elements = list(elements)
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

    def forward(self, R: torch.Tensor, debug: bool = False):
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

        E_total = (
            E_host
            + coul_info["E_coul"]
            + overlap_info["E_exchange"]
            + overlap_info["E_corr"]
            + overlap_info["E_signed_bonding"]
            + overlap_info["E_aniso_ne"]
            + val_info["E_valence_corr"]
            + con_info["E_constraints"]
            + offset_info["E_carrier_offset"]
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
            "E_total": E_total,
        }
        info = {
            "breakdown": breakdown,
            "host": host_info,
            "ownership": w,
            "Q_eff": Q_eff,
            "n_e": n_e,
            "valence_shift": val_info["valence_shift"],
        }
        return E_total, info
