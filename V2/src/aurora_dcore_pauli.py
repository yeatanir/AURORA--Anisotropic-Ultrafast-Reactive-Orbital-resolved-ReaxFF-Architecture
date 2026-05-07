"""Injected-electron-only Gaussian core-overlap Pauli repulsion from Ag 4d¹⁰ shell.

Physics motivation:
  The Ag 4d¹⁰ closed shell excludes added electrons via Pauli/orthogonality
  repulsion. The natural representation is as an overlap between:
    - the compact Ag d-core density  (Gaussian width σ_d)
    - the injected electron density  (Gaussian width s_α per carrier)

  Holes are quenched by the 4d shell (they receive electron density), so this
  repulsion is ASYMMETRIC: injected electrons ONLY.

  This asymmetry breaks the gamma_ne Pareto deadlock from Phase F3:
    - EA too high → d-core adds +E to anion → raises anion E → lowers EA ✓
    - IP unaffected → no d-core on holes → IP stays flat ✓

Functional form (Gaussian density-overlap Pauli):

  ρ_I = Σ_{α: inj_e} exp(−r²_Iα / (s²_α + σ²_d))

  E_dcore = A_d × Σ_I ρ²_I

  where:
    A_d  > 0   : amplitude (kcal/mol), trainable via softplus(raw_A_d)
    σ_d  > 0   : compact d-core width (Å), trainable via softplus(raw_sigma_d)
    I          : Ag nucleus index
    α          : injected electron index only
    s_α        : injected electron Gaussian width (from aurora_active_space)
    r_Iα       : |R_I − x_α| (nucleus–carrier distance)

  Squaring ρ_I gives many-body character: sites where multiple electron
  densities overlap with the d-core are penalized quadratically.

  Versus the old linear exponential form (exp(−r/r_d)):
    - Gaussian form is physically motivated (s-dependence couples to training)
    - Squaring gives superlinear penalty for close approach
    - σ_d ↔ s_α coupling means the term is geometry and width dependent,
      not just a radial wall that behaves like a constant offset

Parameter initialisation:
  A_d_init    = 100 kcal/mol  (tunable; ~10–50% of EA error range)
  sigma_d_init = 0.8 Å        (compact d-core; 4d shell ≈ 0.5–1.0 Å)

MPS autograd note:
  Boolean indexing x[bool_mask] on MPS silently zeroes gradients.
  This module uses float masking throughout to avoid that bug.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from aurora_coulomb import inv_softplus

try:
    from aurora_carrier_offset import CARRIER_TYPE_INJECTED_ELECTRON
except ImportError:
    CARRIER_TYPE_INJECTED_ELECTRON = 2


class AuroraDCorePauli(nn.Module):
    """Gaussian core-overlap Pauli repulsion from Ag 4d¹⁰ shell.

    E_dcore = A_d × Σ_I [Σ_{α:inj_e} exp(−r²_Iα / (s²_α + σ²_d))]²

    A_d and σ_d are trainable via softplus.
    When A_d = 0, this module contributes nothing.
    """

    def __init__(
        self,
        A_d_init: float = 100.0,
        sigma_d_init: float = 0.8,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        kwargs: dict = {"dtype": dtype}
        if device is not None:
            kwargs["device"] = device

        self.raw_A_d = nn.Parameter(
            inv_softplus(torch.tensor(A_d_init, **kwargs))
        )
        self.raw_sigma_d = nn.Parameter(
            inv_softplus(torch.tensor(sigma_d_init, **kwargs))
        )

    @property
    def A_d(self) -> torch.Tensor:
        return F.softplus(self.raw_A_d) + 1e-6

    @property
    def sigma_d(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma_d) + 1e-4

    def forward(
        self,
        R: torch.Tensor,
        x: torch.Tensor,
        s: torch.Tensor,
        carrier_type_id: torch.Tensor,
    ) -> dict:
        """Compute Gaussian d-core Pauli repulsion for injected electrons.

        Args:
            R:               [n_atoms, 3]    Ag nuclear positions (Å)
            x:               [n_carriers, 3] carrier positions (Å)
            s:               [n_carriers]    carrier widths (Å) from active.s
            carrier_type_id: [n_carriers]    integer type IDs

        Returns dict with:
            E_dcore_pauli : scalar total energy (kcal/mol)
            rho_I         : [n_atoms] per-site density overlap (detached)
            rho2_sum      : scalar Σ_I ρ²_I (detached, for diagnostics)
            overlap_sum   : scalar total raw overlap before squaring (detached)
            n_inj_e       : int
            A_d           : float (current value)
            sigma_d       : float (current value)
        """
        inj_e_mask = carrier_type_id == CARRIER_TYPE_INJECTED_ELECTRON
        n_inj_e = int(inj_e_mask.sum())
        zero = R.sum() * 0.0

        if n_inj_e == 0:
            n_atoms = R.shape[0]
            return {
                "E_dcore_pauli": zero,
                "rho_I":         torch.zeros(n_atoms, dtype=R.dtype, device=R.device),
                "rho2_sum":      zero.detach(),
                "overlap_sum":   zero.detach(),
                "n_inj_e":       0,
                "A_d":           float(self.A_d.detach()),
                "sigma_d":       float(self.sigma_d.detach()),
            }

        # Float masking — avoids MPS boolean-indexing autograd bug.
        mask_float = inj_e_mask.to(dtype=R.dtype)  # [n_carriers]

        # Pairwise squared distances: r²_Iα  shape [n_atoms, n_carriers]
        diff   = R[:, None, :] - x[None, :, :]        # [n_atoms, n_carriers, 3]
        r2_Ia  = (diff * diff).sum(dim=-1)             # [n_atoms, n_carriers]

        # Gaussian overlap with combined width (s²_α + σ²_d) per carrier
        sigma_d = self.sigma_d
        width2  = s[None, :] ** 2 + sigma_d ** 2      # [1, n_carriers]  broadcast
        overlap = torch.exp(-r2_Ia / width2)           # [n_atoms, n_carriers]

        # Mask non-injected-electron carriers to zero
        overlap_masked = overlap * mask_float[None, :] # [n_atoms, n_carriers]

        # ρ_I = Σ_{α:inj_e} overlap_Iα
        rho_I   = overlap_masked.sum(dim=1)            # [n_atoms]

        # E_dcore = A_d × Σ_I ρ²_I
        rho2    = rho_I ** 2                           # [n_atoms]
        E_total = self.A_d * rho2.sum()

        return {
            "E_dcore_pauli": E_total,
            "rho_I":         rho_I.detach(),
            "rho2_sum":      rho2.sum().detach(),
            "overlap_sum":   overlap_masked.sum().detach(),
            "n_inj_e":       n_inj_e,
            "A_d":           float(self.A_d.detach()),
            "sigma_d":       float(self.sigma_d.detach()),
        }
