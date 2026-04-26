"""
aurora_constraints.py — AURORA Component 5: Element-Dependent Constraint Engine
═════════════════════════════════════════════════════════════════════════════════
Soft constraints that enforce physically motivated electron behaviour based on
the nearest nuclear site.  Replaces the implicit per-atom electron assignment
with a differentiable, energy-based localisation.

Three constraint terms
──────────────────────
1. Localisation  E_loc  = w_loc · d²_near
   Penalises electrons that drift far from the nearest atom.
   w_loc is large for light atoms (C, Si: tightly bound core electrons)
   and small for metals (Au, Ag: delocalised d/s-band electrons).

2. Width          E_wid  = w_s · (s − s₀)²
   Penalises deviation of the wavepacket width from the element-specific
   equilibrium width s₀.  For Au, s₀ ≈ 2.0 Å (diffuse d-band).
   For C/Si, s₀ ≈ 0.8–1.0 Å (compact core).

3. Angular         E_ang  = w_ang · ‖c[l>0]‖²
   Penalises p- and d-orbital anisotropy for light atoms where the
   semiclassical wavepacket ansatz is less justified.  For metals, w_ang
   is small (anisotropy is physical for d-bands).

Total:  E_con = E_loc + E_wid + E_ang

Element parameter dict schema
──────────────────────────────
element_params = {
    elem_type_int: {
        "w_loc": float,   # kcal/mol/Å²   localisation stiffness
        "s0":    float,   # Å              equilibrium width
        "w_s":   float,   # kcal/mol/Å²   width stiffness
        "w_ang": float,   # kcal/mol       angular penalty weight
    },
    ...
}

Example (Au=0, C=1, Si=2):
  element_params = {
      0: dict(w_loc=0.1, s0=2.0, w_s=0.01, w_ang=0.01),  # Au — diffuse
      1: dict(w_loc=5.0, s0=0.8, w_s=0.10, w_ang=1.00),  # C  — compact
      2: dict(w_loc=5.0, s0=1.0, w_s=0.10, w_ang=1.00),  # Si — compact
  }
"""

import torch
import torch.nn as nn


class AuroraConstraints(nn.Module):
    """Element-dependent soft constraints on the global electron pool.

    Parameters
    ----------
    atom_types     : LongTensor [N_core]  element type index per atom
    element_params : dict  {int → {"w_loc", "s0", "w_s", "w_ang"}}
    device         : str
    """

    def __init__(self,
                 atom_types:     torch.Tensor,
                 element_params: dict,
                 device:         str = 'cpu'):
        super().__init__()
        self.element_params = element_params
        self.register_buffer('atom_types', atom_types.long().to(device))

    def forward(self,
                R: torch.Tensor,   # [N_core, 3]  nuclear positions (Å)
                x: torch.Tensor,   # [Ne, 3]      electron centres (Å)
                s: torch.Tensor,   # [Ne]         widths (clamped)
                c: torch.Tensor,   # [Ne, 9]      normalised shape coeffs
               ) -> torch.Tensor:
        """Return total constraint energy (kcal/mol)."""
        dev = x.device

        # Distance from each electron to each nucleus: [Ne, N_core]
        d_all   = torch.cdist(x, R)
        d_min, nearest_idx = d_all.min(dim=1)          # [Ne], [Ne]

        # Map each electron to the element type of its nearest atom
        elem_idx = self.atom_types[nearest_idx]        # [Ne] LongTensor

        # Build per-electron parameter tensors from the dict
        w_loc = torch.tensor(
            [self.element_params[t.item()]["w_loc"] for t in elem_idx],
            dtype=x.dtype, device=dev)
        s0    = torch.tensor(
            [self.element_params[t.item()]["s0"]    for t in elem_idx],
            dtype=x.dtype, device=dev)
        w_s   = torch.tensor(
            [self.element_params[t.item()]["w_s"]   for t in elem_idx],
            dtype=x.dtype, device=dev)
        w_ang = torch.tensor(
            [self.element_params[t.item()]["w_ang"] for t in elem_idx],
            dtype=x.dtype, device=dev)

        # 1. Localisation penalty
        E_loc = (w_loc * d_min.pow(2)).sum()

        # 2. Width penalty
        E_wid = (w_s * (s - s0).pow(2)).sum()

        # 3. Angular penalty: penalise l>0 components (indices 1..8)
        #    c is already L2-normalised; c[:,0] is the s-component
        c_angular = c[:, 1:]                           # [Ne, 8]  p+d components
        E_ang = (w_ang.unsqueeze(-1) * c_angular.pow(2)).sum()

        return E_loc + E_wid + E_ang
