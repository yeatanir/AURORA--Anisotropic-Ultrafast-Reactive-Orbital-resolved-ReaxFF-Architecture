"""Explicit carrier state and initialization policy for AURORA."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from aurora_carrier_offset import carrier_type_ids_from_names


@dataclass
class CarrierInitialization:
    x0: torch.Tensor
    q: torch.Tensor
    s0: torch.Tensor
    Z_coul: torch.Tensor
    owner_atom: torch.Tensor
    lmax: torch.Tensor
    loc: torch.Tensor
    mobile: torch.Tensor
    spin: torch.Tensor          # [Ne] — values +1 or -1; physically assigned
    wall_scale: torch.Tensor    # [Ne] — per-carrier wall amplitude scaling factor
    names: List[str]
    metadata: List[Dict[str, Any]]
    carrier_type_id: torch.Tensor  # [Ne] — explicit type IDs from carrier names:
                                   #   0=d_band, 1=conduction, 2=injected_electron,
                                   #   3=injected_hole.  Never inferred from wall_scale.


def default_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def _as_tensor(values, *, dtype, device):
    return torch.tensor(values, dtype=dtype, device=device)


def _append_carrier(rows, owner, name, charge, s0, lmax, loc, mobile, pos, spin,
                    wall_scale: float = 1.0):
    rows.append({
        "owner_atom": int(owner),
        "name": str(name),
        "charge": float(charge),
        "s0": float(s0),
        "lmax": int(lmax),
        "loc": float(loc),
        "mobile": bool(mobile),
        "x0": pos,
        "spin": int(spin),
        "wall_scale": float(wall_scale),
    })


def initialize_carriers(
    elements: List[str],
    R: torch.Tensor,
    mode: str = "auto-mobile",
    config: Optional[str | Dict[str, Any]] = None,
    injected_electrons: int = 0,
    injected_holes: int = 0,
    seed: int = 17,
    deterministic: bool = False,
) -> CarrierInitialization:
    """Build explicit carriers and Coulomb core charges from policy metadata.

    The default policy does not create full valence carriers for ordinary
    covalent elements.  `Z_coul` is the effective core charge for the explicit
    carrier subsystem, not the atomic number.  Each carrier receives a physical
    spin label (+1 or -1) based on its role, not its index in the list.
    """
    if mode not in {"auto-mobile", "metal-explicit", "custom-json", "full-valence-debug"}:
        raise ValueError(f"unknown carrier mode: {mode}")

    device = R.device
    dtype = R.dtype
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    rows: List[Dict[str, Any]] = []
    Z = torch.zeros((len(elements),), dtype=dtype, device=device)

    cfg: Dict[str, Any] = {}
    if mode == "custom-json":
        if config is None:
            raise ValueError("custom-json carrier mode requires --carrier-config")
        if isinstance(config, str):
            with open(config, "r") as fh:
                cfg = json.load(fh)
        else:
            cfg = dict(config)

    def jitter(scale: float):
        if deterministic:
            return torch.zeros((3,), dtype=dtype, device=device)
        return torch.randn((3,), generator=gen, dtype=dtype).to(device) * scale

    # Global alternating spin counter for conduction / mobile carriers.
    spin_state = [0]

    def alt_spin() -> int:
        s = 1 if spin_state[0] % 2 == 0 else -1
        spin_state[0] += 1
        return s

    if mode == "custom-json":
        z_map = cfg.get("Z_coul", {})
        for i, el in enumerate(elements):
            Z[i] = float(z_map.get(el, 0.0))
        for c in cfg.get("carriers", []):
            owner = int(c.get("owner_atom", -1))
            if "x0" in c:
                pos = _as_tensor(c["x0"], dtype=dtype, device=device)
            elif owner >= 0:
                pos = R[owner] + jitter(float(c.get("jitter", 0.05)))
            else:
                pos = R.mean(dim=0) + jitter(float(c.get("jitter", 0.5)))
            raw_spin = c.get("spin", None)
            sp = int(raw_spin) if raw_spin is not None else alt_spin()
            _append_carrier(
                rows, owner, c.get("name", "custom"), c.get("charge", -1.0),
                c.get("s0", 1.0), c.get("lmax", 0), c.get("loc", 0.1),
                c.get("mobile", True), pos, spin=sp,
                wall_scale=float(c.get("wall_scale", 1.0)),
            )
    else:
        for i, el in enumerate(elements):
            key = el.strip()
            if mode == "auto-mobile":
                if key in {"Au", "Ag"}:
                    Z[i] = 1.0
                    _append_carrier(rows, i, "conduction", -1.0, 2.2, 1, 0.02, True,
                                    R[i] + jitter(0.15), spin=alt_spin(), wall_scale=0.02)
                elif key == "Li":
                    Z[i] = 1.0
                    _append_carrier(rows, i, "donor", -1.0, 1.8, 0, 0.04, True,
                                    R[i] + jitter(0.12), spin=alt_spin(), wall_scale=0.02)
                elif key in {"Li+"}:
                    Z[i] = 1.0
            elif mode == "metal-explicit":
                if key in {"Au", "Ag"}:
                    Z[i] = 11.0
                    # d_band_1 always spin-up, d_band_2 always spin-down per atom.
                    _append_carrier(rows, i, "d_band_1", -5.0, 0.55, 2, 2.0, False,
                                    R[i] + jitter(0.03), spin=1, wall_scale=1.0)
                    _append_carrier(rows, i, "d_band_2", -5.0, 0.55, 2, 2.0, False,
                                    R[i] + jitter(0.03), spin=-1, wall_scale=1.0)
                    _append_carrier(rows, i, "conduction", -1.0, 2.2, 1, 0.02, True,
                                    R[i] + jitter(0.15), spin=alt_spin(), wall_scale=0.15)
            elif mode == "full-valence-debug":
                valence = {"H": 1, "C": 4, "N": 5, "O": 6, "F": 7, "Si": 4, "Au": 11, "Ag": 11, "Li": 1}
                n = valence.get(key, 0)
                Z[i] = float(n)
                for j in range(n):
                    _append_carrier(rows, i, f"debug_valence_{j+1}", -1.0, 0.9, 0, 0.5, False,
                                    R[i] + jitter(0.05), spin=alt_spin(), wall_scale=1.0)

    center = R.mean(dim=0)

    # For injected holes: initialize at the midpoint of the nearest-neighbor pair
    # rather than the cluster centroid.  The centroid places the hole in a shallow
    # Coulomb basin that relaxation drags into a fully-localized state on one apex
    # nucleus (IPR→1, IP error +1100 kcal/mol for Ag5).  The nearest-bond midpoint
    # sits equidistant from two bonded atoms — relaxation finds the delocalized
    # polaron minimum (IPR≈0.5, IP error <1 kcal/mol for Ag5).
    # For Ag2 the midpoint equals the centroid, so this is backward-compatible.
    if R.shape[0] >= 2:
        with torch.no_grad():
            diff = R.unsqueeze(0) - R.unsqueeze(1)             # (N, N, 3)
            dist = diff.norm(dim=-1)                            # (N, N)
            mids = (R.unsqueeze(0) + R.unsqueeze(1)) * 0.5     # (N, N, 3)
            d_from_cen = (mids - center).norm(dim=-1)           # (N, N)
            # Consider only bonded pairs (cutoff 4.5 Å); exclude diagonal.
            bonded = (dist < 4.5) & (dist > 0.1)
            if bonded.any():
                # Pick the bond whose midpoint is closest to the cluster centroid.
                # Interior bonds (e.g., central-atom–to–outer-atom in a star cluster)
                # have midpoints near the centroid; peripheral bonds (equatorial pairs)
                # have midpoints far from the centroid.  Starting the hole near the
                # centroid avoids the peripheral Coulomb basin on a single apex atom.
                d_masked = torch.where(bonded, d_from_cen,
                                       torch.full_like(d_from_cen, 1e9))
                flat = int(d_masked.reshape(-1).argmin().item())
                i0, j0 = flat // R.shape[0], flat % R.shape[0]
                hole_start = (R[i0] + R[j0]) * 0.5
            else:
                hole_start = center
    else:
        hole_start = center

    # Electron: use centroid by default, but fall back to the interior bond midpoint
    # if any nucleus sits within 1.2 Å of the centroid.  In that case the centroid
    # is inside a Coulomb well of one atom and the electron collapses there
    # (IPR → 1, EA error → hundreds of kcal/mol).
    with torch.no_grad():
        min_d_to_cen = float((R - center).norm(dim=-1).min())
    electron_start = hole_start if min_d_to_cen < 1.2 else center

    for j in range(int(injected_electrons)):
        # ws=0.25: the midpoint is a stable equilibrium only when wall d²E/dz² >
        # |Coulomb d²E/dz²| at r/2; analysis gives ws > 0.22 for Ag₂ geometry.
        pos = electron_start if deterministic else electron_start + jitter(0.5)
        _append_carrier(rows, -1, f"injected_electron_{j+1}", -1.0, 2.5, 1, 0.0, True,
                        pos, spin=alt_spin(), wall_scale=0.25)
    for j in range(int(injected_holes)):
        pos = hole_start if deterministic else hole_start + jitter(0.5)
        _append_carrier(rows, -1, f"injected_hole_{j+1}", +1.0, 2.5, 1, 0.0, True,
                        pos, spin=alt_spin(), wall_scale=0.25)

    if rows:
        x0 = torch.stack([r["x0"] for r in rows], dim=0)
        q = _as_tensor([r["charge"] for r in rows], dtype=dtype, device=device)
        s0 = _as_tensor([r["s0"] for r in rows], dtype=dtype, device=device)
        owner = _as_tensor([r["owner_atom"] for r in rows], dtype=torch.long, device=device)
        lmax = _as_tensor([r["lmax"] for r in rows], dtype=torch.long, device=device)
        loc = _as_tensor([r["loc"] for r in rows], dtype=dtype, device=device)
        mobile = _as_tensor([r["mobile"] for r in rows], dtype=torch.bool, device=device)
        spin_vals = [r["spin"] for r in rows]
        for sv in spin_vals:
            if sv not in (1, -1):
                raise ValueError(f"spin must be +1 or -1, got {sv}")
        spin = _as_tensor(spin_vals, dtype=torch.long, device=device)
        wall_scale = _as_tensor([r["wall_scale"] for r in rows], dtype=dtype, device=device)
        names = [r["name"] for r in rows]
    else:
        x0 = torch.empty((0, 3), dtype=dtype, device=device)
        q = torch.empty((0,), dtype=dtype, device=device)
        s0 = torch.empty((0,), dtype=dtype, device=device)
        owner = torch.empty((0,), dtype=torch.long, device=device)
        lmax = torch.empty((0,), dtype=torch.long, device=device)
        loc = torch.empty((0,), dtype=dtype, device=device)
        mobile = torch.empty((0,), dtype=torch.bool, device=device)
        spin = torch.empty((0,), dtype=torch.long, device=device)
        wall_scale = torch.empty((0,), dtype=dtype, device=device)
        names = []

    # Derive carrier type IDs from names — not from wall_scale.
    # This is the canonical source of carrier-type identity used by AuroraCarrierOffset.
    type_ids = carrier_type_ids_from_names(names).to(device=device)

    return CarrierInitialization(x0, q, s0, Z, owner, lmax, loc, mobile, spin,
                                 wall_scale, names, rows, type_ids)


class AuroraActiveSpace(nn.Module):
    """Trainable/propagated explicit carrier variables."""

    def __init__(self, init: CarrierInitialization):
        super().__init__()
        self.x = nn.Parameter(init.x0.clone())
        self.log_s = nn.Parameter(init.s0.clamp(min=1e-4).log())
        ne = init.x0.shape[0]
        dtype = init.x0.dtype
        device = init.x0.device
        self.c0 = nn.Parameter(torch.ones((ne,), dtype=dtype, device=device))
        self.c1 = nn.Parameter(torch.zeros((ne, 3), dtype=dtype, device=device))
        self.C2_raw = nn.Parameter(torch.zeros((ne, 3, 3), dtype=dtype, device=device))
        self.register_buffer("x_ref", init.x0.clone())
        self.register_buffer("log_s_ref", init.s0.clamp(min=1e-4).log().clone())
        self.register_buffer("c0_ref", torch.ones((ne,), dtype=dtype, device=device))
        self.register_buffer("c1_ref", torch.zeros((ne, 3), dtype=dtype, device=device))
        self.register_buffer("C2_raw_ref", torch.zeros((ne, 3, 3), dtype=dtype, device=device))
        self.register_buffer("q", init.q.clone())
        self.register_buffer("s0", init.s0.clone())
        self.register_buffer("owner_atom", init.owner_atom.clone())
        self.register_buffer("lmax", init.lmax.clone())
        self.register_buffer("loc", init.loc.clone())
        self.register_buffer("mobile", init.mobile.clone())
        self.register_buffer("spin", init.spin.clone())
        self.register_buffer("wall_scale", init.wall_scale.clone())
        # carrier_type_id is derived from carrier names at construction time.
        # It is a buffer (not a parameter) because the carrier topology is fixed.
        # NEVER infer carrier type from wall_scale — that classification caused bugs.
        self.register_buffer("carrier_type_id", init.carrier_type_id.clone())
        self.names = list(init.names)
        self.metadata = list(init.metadata)

    @property
    def s(self) -> torch.Tensor:
        return torch.exp(self.log_s).clamp(min=0.05, max=20.0)

    @property
    def mobile_f(self) -> torch.Tensor:
        return self.mobile.to(dtype=self.x.dtype, device=self.x.device)

    @property
    def c1_mask(self) -> torch.Tensor:
        return (self.lmax >= 1).to(dtype=self.x.dtype, device=self.x.device)[:, None]

    @property
    def C2_mask(self) -> torch.Tensor:
        return (self.lmax >= 2).to(dtype=self.x.dtype, device=self.x.device)[:, None, None]

    @property
    def c1_effective(self) -> torch.Tensor:
        return self.c1 * self.c1_mask

    @property
    def C2(self) -> torch.Tensor:
        C2_raw = self.C2_raw * self.C2_mask
        sym = 0.5 * (C2_raw + C2_raw.transpose(-1, -2))
        tr = sym.diagonal(dim1=-1, dim2=-2).sum(-1) / 3.0
        eye = torch.eye(3, dtype=sym.dtype, device=sym.device).unsqueeze(0)
        return sym - tr[:, None, None] * eye

    def project_in_place(self):
        """Enforce immutable carriers and angular-momentum shape masks."""
        with torch.no_grad():
            if self.x.shape[0] == 0:
                return
            mob = self.mobile_f
            self.x.copy_(mob[:, None] * self.x + (1.0 - mob)[:, None] * self.x_ref)
            self.log_s.copy_(mob * self.log_s + (1.0 - mob) * self.log_s_ref)
            self.c0.copy_(mob * self.c0 + (1.0 - mob) * self.c0_ref)
            self.c1.copy_(mob[:, None] * self.c1 + (1.0 - mob)[:, None] * self.c1_ref)
            self.C2_raw.copy_(mob[:, None, None] * self.C2_raw + (1.0 - mob)[:, None, None] * self.C2_raw_ref)
            self.c1.mul_(self.c1_mask)
            self.C2_raw.mul_(self.C2_mask)
