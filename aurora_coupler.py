"""
aurora_coupler.py — AURORA Component 3: Electrostatic + Pauli Coupler
══════════════════════════════════════════════════════════════════════
Computes all coupling energies between the host lattice nuclear cores
and the explicit electron wavepackets of the active space.

Energy terms
────────────
E_Coulomb  (shielded, prevents polarisation catastrophe)
  ├── E_ce : Core–Electron   Σ_{I,α} Q_I · q_e / r_shield(R_I, x_α)
  └── E_ee : Electron–Electron  Σ_{α<β} q_e² / r_shield(x_α, x_β)

E_Core  (Pauli core-penetration penalty)
  └── A · exp(-B · r²_{Iα} / (s²_α + C))  for each (nucleus I, electron α) pair
      Prevents wavepackets from collapsing onto nuclear sites.

External potential helper
─────────────────────────
external_potential(R_core, x_elec, s_elec)
  → V_ext [N_core] kcal/mol/e
  The potential felt at each nuclear site due to the electron wavepackets.
  Passed to AuroraHostLattice._eem_charges_ext() to polarise the ACKS2 charges.

All pairwise distances via torch.cdist — zero Python loops over atoms.

Shielding convention (matches v27 Coulomb)
──────────────────────────────────────────
  r_shield(r; γ) = (r³ + γ⁻³)^{1/3}
  γ_ce = sqrt(γ_core · γ_elec)
  γ_ee = γ_elec   (electron self-shielding)
"""

import math
import torch
import torch.nn as nn


_COULOMB_K = 332.063   # kcal/mol · Å / e²  (Coulomb's constant in MD units)
_Q_ELEC    = -1.0      # each explicit electron carries charge -1 e


class AuroraCoupler(nn.Module):
    """Electrostatic and Pauli core-penetration coupling.

    Learnable parameters
    ────────────────────
    log_gamma_core  : shielding radius γ for nuclear cores (Å)
    log_gamma_elec  : shielding radius γ for electron wavepackets (Å)
    log_A_core      : Pauli penalty amplitude  (kcal/mol)
    log_B_core      : Pauli exponent prefactor (Å⁻²)
    log_C_core      : Pauli width offset (Å²) — prevents singularity at s→0
    """

    def __init__(self, device: str = 'cpu'):
        super().__init__()
        # ── Shielding parameters (log → always positive) ──────────────────────
        # γ ~ 0.5 Å is a reasonable atomic-scale shielding length
        self.log_gamma_core = nn.Parameter(
            torch.tensor(math.log(0.5), device=device))
        self.log_gamma_elec = nn.Parameter(
            torch.tensor(math.log(0.5), device=device))

        # ── Pauli core-penetration: A · exp(-B · r² / (s² + C)) ──────────────
        # A init 100 kcal/mol: strong enough to prevent collapse at start
        # B init 2 Å⁻²: moderate spatial decay
        # C init 0.1 Å²: small but nonzero to avoid division by zero when s→0
        self.log_A_core = nn.Parameter(
            torch.tensor(math.log(100.0), device=device))
        self.log_B_core = nn.Parameter(
            torch.tensor(math.log(2.0),   device=device))
        self.log_C_core = nn.Parameter(
            torch.tensor(math.log(0.1),   device=device))

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helper: shielded 1/r kernel
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _inv_r_shield(d: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Compute 1/r_shield for a distance matrix d, shape [...].

        r_shield = (d³ + γ⁻³)^{1/3}

        The shielding parameter γ prevents the 1/r singularity when two
        charge centres coincide (eReaxFF convention, matches v27 Coulomb).
        """
        # γ⁻³ can be large; clamp to avoid fp overflow
        gam_inv3 = gamma.clamp(min=1e-6).pow(-3).clamp(max=1e12)
        r_shld   = (d.pow(3) + gam_inv3).pow(1.0 / 3.0).clamp(min=1e-8)
        return 1.0 / r_shld

    # ─────────────────────────────────────────────────────────────────────────
    # Public API: external potential (passed to ACKS2)
    # ─────────────────────────────────────────────────────────────────────────

    def external_potential(self,
                           R_core: torch.Tensor,   # [N_core, 3]
                           x_elec: torch.Tensor,   # [Ne, 3]
                          ) -> torch.Tensor:
        """Electrostatic potential at each nuclear site from q_e = -1 electrons.

        Returns V_ext [N_core] in kcal/mol/e.

        This is the quantity that shifts the local electronegativities in the
        ACKS2 solve:  χ_eff_i = χ_i + V_ext_i.
        A more negative V_ext (electron cloud nearby) makes a nucleus more
        electronegative → draws electrons from neighbours → asymmetric polarisation.
        """
        gamma_c = torch.exp(self.log_gamma_core)
        gamma_e = torch.exp(self.log_gamma_elec)
        gamma_ce = (gamma_c * gamma_e).sqrt()   # geometric mean shielding

        d_ce      = torch.cdist(R_core, x_elec)          # [N_core, Ne]
        inv_r_ce  = self._inv_r_shield(d_ce, gamma_ce)   # [N_core, Ne]

        # Each electron has charge q_e = -1
        V_ext = _Q_ELEC * _COULOMB_K * inv_r_ce.sum(dim=1)  # [N_core]
        return V_ext

    # ─────────────────────────────────────────────────────────────────────────
    # Public API: coupling energy
    # ─────────────────────────────────────────────────────────────────────────

    def forward(self,
                R_core: torch.Tensor,    # [N_core, 3]  nuclear coordinates
                Q_core: torch.Tensor,    # [N_core]     ACKS2 charges on lattice
                x_elec: torch.Tensor,    # [Ne, 3]      wavepacket centres
                s_elec: torch.Tensor,    # [Ne]         wavepacket widths (s_i > 0)
                debug: bool = False,
               ) -> torch.Tensor:
        """Total coupling energy (kcal/mol).

        Parameters
        ----------
        R_core : [N_core, 3]  host lattice nuclear coordinates
        Q_core : [N_core]     ACKS2 charges (from AuroraHostLattice)
        x_elec : [Ne, 3]      wavepacket centres (from AuroraActiveSpace)
        s_elec : [Ne]         wavepacket widths, s_i = exp(log_s_i) > 0
        debug  : bool         print per-term breakdown each call

        Returns
        -------
        E_couple : scalar tensor (kcal/mol)
        """
        # ── Retrieve parameters ───────────────────────────────────────────────
        gamma_c  = torch.exp(self.log_gamma_core)
        gamma_e  = torch.exp(self.log_gamma_elec)
        gamma_ce = (gamma_c * gamma_e).sqrt()
        A = torch.exp(self.log_A_core)
        B = torch.exp(self.log_B_core)
        C = torch.exp(self.log_C_core)

        # ── E_ce : Core–Electron shielded Coulomb ─────────────────────────────
        # d_ce[I, α] = |R_I - x_α|
        d_ce     = torch.cdist(R_core, x_elec)          # [N_core, Ne]
        inv_r_ce = self._inv_r_shield(d_ce, gamma_ce)   # [N_core, Ne]
        # q_e = -1 for each electron; Q_core[I] · q_e[α] = -Q_core[I]
        E_ce = _Q_ELEC * _COULOMB_K * (Q_core.unsqueeze(1) * inv_r_ce).sum()

        # ── E_ee : Electron–Electron shielded Coulomb ─────────────────────────
        # (q_e)² = +1, so electron pairs repel each other)
        Ne   = x_elec.shape[0]
        d_ee = torch.cdist(x_elec, x_elec)              # [Ne, Ne]
        inv_r_ee = self._inv_r_shield(d_ee, gamma_e)    # [Ne, Ne]

        # Sum over upper triangle only (avoid double-counting and self-interaction)
        upper_tri = torch.triu(
            torch.ones(Ne, Ne, device=x_elec.device, dtype=torch.bool), diagonal=1)
        # q_e² = (-1)² = +1 → repulsion
        E_ee = (_Q_ELEC ** 2) * _COULOMB_K * inv_r_ee[upper_tri].sum()

        # ── E_Core : Pauli core-penetration penalty ───────────────────────────
        # E_{Iα} = A · exp(-B · |R_I - x_α|² / (s_α² + C))
        r2_ce = d_ce.pow(2)                              # [N_core, Ne]
        # Width denominator: [1, Ne] broadcast to [N_core, Ne]
        denom = s_elec.pow(2).unsqueeze(0) + C          # [1, Ne]
        # Clamp denom to prevent division by zero if s→0 or C is tiny
        exponent = -B * r2_ce / denom.clamp(min=1e-10)
        # Clamp exponent to prevent overflow (exp of large negative is fine; large
        # positive would mean A is too big and the repulsion explodes)
        E_core = A * torch.exp(exponent.clamp(max=0.0)).sum()

        E_couple = E_ce + E_ee + E_core

        if debug:
            print(f"[Coupler] E_ce={E_ce.item():.4f}  E_ee={E_ee.item():.4f}"
                  f"  E_core={E_core.item():.4f}  E_couple={E_couple.item():.4f}"
                  f"  kcal/mol")
            if torch.isnan(E_couple):
                raise RuntimeError(
                    "[AuroraCoupler] NaN in coupling energy — check gamma/A/B/C "
                    "and wavepacket widths.")

        return E_couple

    # ─────────────────────────────────────────────────────────────────────────
    # Diagnostic
    # ─────────────────────────────────────────────────────────────────────────

    def energy_breakdown(self,
                         R_core: torch.Tensor,
                         Q_core: torch.Tensor,
                         x_elec: torch.Tensor,
                         s_elec: torch.Tensor) -> dict:
        """Return a dict with each coupling term as a Python float.

        Useful for logging or convergence monitoring.
        """
        gamma_c  = torch.exp(self.log_gamma_core)
        gamma_e  = torch.exp(self.log_gamma_elec)
        gamma_ce = (gamma_c * gamma_e).sqrt()
        A = torch.exp(self.log_A_core)
        B = torch.exp(self.log_B_core)
        C = torch.exp(self.log_C_core)

        Ne   = x_elec.shape[0]
        d_ce = torch.cdist(R_core, x_elec)
        d_ee = torch.cdist(x_elec, x_elec)

        inv_r_ce = self._inv_r_shield(d_ce, gamma_ce)
        inv_r_ee = self._inv_r_shield(d_ee, gamma_e)
        upper    = torch.triu(torch.ones(Ne, Ne, device=x_elec.device, dtype=torch.bool), diagonal=1)

        r2_ce  = d_ce.pow(2)
        denom  = s_elec.pow(2).unsqueeze(0) + C
        E_ce   = (_Q_ELEC * _COULOMB_K * (Q_core.unsqueeze(1) * inv_r_ce).sum()).item()
        E_ee   = ((_Q_ELEC**2) * _COULOMB_K * inv_r_ee[upper].sum()).item()
        E_core = (A * torch.exp((-B * r2_ce / denom.clamp(min=1e-10)).clamp(max=0.0)).sum()).item()

        return {
            'E_ce_kcal':    E_ce,
            'E_ee_kcal':    E_ee,
            'E_core_kcal':  E_core,
            'E_couple_kcal': E_ce + E_ee + E_core,
            'gamma_core_A':  gamma_c.item(),
            'gamma_elec_A':  gamma_e.item(),
            'A_kcal':        A.item(),
            'B_inv_A2':      B.item(),
            'C_A2':          C.item(),
        }
