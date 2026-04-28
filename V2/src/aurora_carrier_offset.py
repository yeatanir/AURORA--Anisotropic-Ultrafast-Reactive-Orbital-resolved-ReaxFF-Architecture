"""Minimal carrier-type redox offset for AURORA.

Adds a constant energy term per injected carrier:

    E_offset = eps_e * N_injected_electron + eps_h * N_injected_hole

where N counts carriers from the explicit carrier_type_id buffer (not from
total charge or wall_scale).  For Ag2:
  neutral:  N_e=0, N_h=0  → E_offset=0
  anion:    N_e=1, N_h=0  → E_offset=eps_e
  cation:   N_e=0, N_h=1  → E_offset=eps_h

Physical role:
  eps_e tunes EA  (EA = E0 − (E_an + eps_e) = EA_old − eps_e)
  eps_h tunes IP  (IP = (E_cat + eps_h) − E0 = IP_old + eps_h)

This term is constant w.r.t. carrier positions, so it contributes zero force
and does not alter carrier relaxation dynamics.  It is a calibration parameter
for the reference chemical potential of injected carriers, not a geometry term.

Falsifiability: fit eps_e/eps_h on Ag2 only, then evaluate Ag3–Ag10 without
refitting.  If transfer errors increase rather than decrease, reject this term.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

# ─── carrier type IDs ─────────────────────────────────────────────────────────
# These are the canonical integer IDs stored in active.carrier_type_id.
# They are determined from carrier name strings at initialization time.

CARRIER_TYPE_D_BAND            = 0
CARRIER_TYPE_CONDUCTION        = 1
CARRIER_TYPE_INJECTED_ELECTRON = 2
CARRIER_TYPE_INJECTED_HOLE     = 3

# Maps name prefixes (lowercase) to type IDs.
# The first matching prefix wins, so order matters: specific before general.
_NAME_PREFIX_TO_TYPE: list[tuple[str, int]] = [
    ("d_band",            CARRIER_TYPE_D_BAND),
    ("injected_electron", CARRIER_TYPE_INJECTED_ELECTRON),
    ("injected_hole",     CARRIER_TYPE_INJECTED_HOLE),
    ("conduction",        CARRIER_TYPE_CONDUCTION),
    ("donor",             CARRIER_TYPE_CONDUCTION),
]


def carrier_type_from_name(name: str) -> int:
    """Map a single carrier name to its integer type ID.

    Classification is based on the name string alone — never on wall_scale.
    Unrecognised names are classified as CONDUCTION (a safe fallback).
    """
    nl = name.lower()
    for prefix, type_id in _NAME_PREFIX_TO_TYPE:
        if nl.startswith(prefix):
            return type_id
    return CARRIER_TYPE_CONDUCTION


def carrier_type_ids_from_names(names: List[str]) -> torch.Tensor:
    """Return a LongTensor of type IDs for a list of carrier names.

    This is called once during model construction and stored as a buffer.
    The result is deterministic and independent of wall_scale.
    """
    ids = [carrier_type_from_name(n) for n in names]
    return torch.tensor(ids, dtype=torch.long)


# ─── offset module ────────────────────────────────────────────────────────────

class AuroraCarrierOffset(nn.Module):
    """Trainable constant energy offset per injected-carrier type.

    Parameters
    ----------
    eps_injected_electron : scalar parameter, kcal/mol
        Energy offset added per injected electron.
        Positive eps_e increases E_anion → decreases EA.
    eps_injected_hole : scalar parameter, kcal/mol
        Energy offset added per injected hole.
        Positive eps_h increases E_cation → increases IP.

    Both are initialised to 0.0 so a freshly built model is equivalent to
    the pre-offset model.  They are set analytically by train_ag2_offsets.py.
    """

    def __init__(self, device=None, dtype=torch.float32):
        super().__init__()
        self.eps_injected_electron = nn.Parameter(
            torch.zeros((), dtype=dtype)
        )
        self.eps_injected_hole = nn.Parameter(
            torch.zeros((), dtype=dtype)
        )
        if device is not None:
            self.to(device)

    def forward(self, carrier_type_id: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute carrier-type offset energy.

        Parameters
        ----------
        carrier_type_id : LongTensor [Ne]
            Per-carrier type IDs from active.carrier_type_id buffer.

        Returns dict with scalar tensors:
          E_carrier_offset, E_offset_injected_electron, E_offset_injected_hole,
          N_injected_electron, N_injected_hole.
        """
        # Cast type_id to float for summation (keeps gradient clean)
        is_e = (carrier_type_id == CARRIER_TYPE_INJECTED_ELECTRON).to(
            dtype=self.eps_injected_electron.dtype,
            device=self.eps_injected_electron.device,
        )
        is_h = (carrier_type_id == CARRIER_TYPE_INJECTED_HOLE).to(
            dtype=self.eps_injected_hole.dtype,
            device=self.eps_injected_hole.device,
        )
        N_e = is_e.sum()
        N_h = is_h.sum()
        E_e = self.eps_injected_electron * N_e
        E_h = self.eps_injected_hole     * N_h
        return {
            "E_carrier_offset":              E_e + E_h,
            "E_offset_injected_electron":    E_e,
            "E_offset_injected_hole":        E_h,
            "N_injected_electron":           N_e,
            "N_injected_hole":               N_h,
        }

    def analytic_solve(self, EA_current: float, IP_current: float,
                       EA_target: float,  IP_target: float) -> None:
        """Set eps_e and eps_h to exactly hit EA/IP targets from current values.

        Derivation (no approximation):
            EA_new = EA_current - eps_e   →  eps_e = EA_current - EA_target
            IP_new = IP_current + eps_h   →  eps_h = IP_target  - IP_current

        Modifies parameters in-place.  Call model.eval() before this.
        """
        eps_e = EA_current - EA_target
        eps_h = IP_target  - IP_current
        with torch.no_grad():
            self.eps_injected_electron.fill_(eps_e)
            self.eps_injected_hole.fill_(eps_h)
