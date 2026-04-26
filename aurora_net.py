"""
aurora_net.py — AURORA Orchestration Layer
══════════════════════════════════════════════════════════════════════════════
AURORA: Anisotropic Ultrafast Reactive Orbital-resolved ReaxFF Architecture
A hybrid engine that extends the ReaxFF bond-order framework with explicit
anisotropic electrons and E(3)-equivariant ML for non-adiabatic dynamics
and plasmonics in 2D polar metals.
══════════════════════════════════════════════════════════════════════════════
Ties the five AURORA components into a single differentiable energy
function and provides a clean interface for training and dynamics.

Data flow per time step (matches whitepaper §3.2)
──────────────────────────────────────────────────
  A. active.x, active.log_s  →  coupler.external_potential()  →  V_ext [N_core]
  B. V_ext                   →  host.forward_ext()             →  E_ReaxFF, Q_core
  C. x, s, Q_core, R        →  coupler()                      →  E_couple
  D. x, log_s, c_lm, spin   →  ml_pauli()                     →  E_Pauli
  E. sum → autograd.grad → forces on R, x, log_s, c_lm

The circular dependency (electrons polarise lattice; lattice provides
potential that constrains electrons) is resolved differentiably:
  coupler.external_potential() is differentiable w.r.t. x
  host._eem_charges_ext() solves torch.linalg.solve — grad flows through
  So dE/dx captures lattice-polarisation back-reaction automatically.
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple

from aurora_active_space  import AuroraActiveSpace
from aurora_host_lattice  import AuroraHostLattice
from aurora_coupler       import AuroraCoupler
from aurora_ml_pauli      import AuroraMLPauliPredictor
from aurora_dynamics      import AuroraDynamics


class AURORA(nn.Module):
    """
    Unified AURORA force field.

    Submodules
    ----------
    active    : AuroraActiveSpace      — wavepacket DoF (x, log_s, c_lm)
    host      : AuroraHostLattice      — ReaxFF + ACKS2 backbone
    coupler   : AuroraCoupler          — Coulomb + core-penetration coupling
    ml_pauli  : AuroraMLPauliPredictor — equivariant ML Pauli repulsion

    Parameters
    ----------
    active    : pre-constructed AuroraActiveSpace
    host      : pre-constructed AuroraHostLattice
    coupler   : pre-constructed AuroraCoupler (default: new with default params)
    ml_pauli  : pre-constructed AuroraMLPauliPredictor (default: new)
    q_total   : float  total charge on the host lattice subsystem
    device    : str
    """

    def __init__(self,
                 active:   AuroraActiveSpace,
                 host:     AuroraHostLattice,
                 coupler:  Optional[AuroraCoupler]          = None,
                 ml_pauli: Optional[AuroraMLPauliPredictor] = None,
                 q_total:  float = 0.0,
                 device:   str   = 'cpu'):
        super().__init__()

        self.active    = active
        self.host      = host
        self.coupler   = coupler   if coupler   is not None else AuroraCoupler(device=device)
        self.ml_pauli  = ml_pauli  if ml_pauli  is not None else AuroraMLPauliPredictor(device=device)
        self.q_total   = q_total
        self._device   = device

    # ─────────────────────────────────────────────────────────────────────────
    # Core energy function — passed to AuroraDynamics as energy_fn
    # ─────────────────────────────────────────────────────────────────────────

    def energy_fn(self,
                  R:     torch.Tensor,     # [N_core, 3]  nuclear positions (Å)
                  x:     torch.Tensor,     # [Ne, 3]      wavepacket centres (Å)
                  log_s: torch.Tensor,     # [Ne]         log-widths
                  c_lm:  torch.Tensor,     # [Ne, 9]      shape coefficients
                 ) -> torch.Tensor:
        """Total AURORA potential energy (kcal/mol) — fully differentiable.

        Follows the data-flow sequence from the whitepaper:

        Step A: electrons → external potential on nuclei
        Step B: host lattice polarises under V_ext → Q_core
        Step C: core–electron + electron–electron coupling energy
        Step D: equivariant ML Pauli repulsion
        """
        s = torch.exp(log_s)          # [Ne]  always positive width

        # ── A: External potential at each nuclear site ────────────────────
        V_ext = self.coupler.external_potential(R, x)          # [N_core]

        # ── B: ReaxFF energy + ACKS2-polarised charges ────────────────────
        E_reax, Q_core = self.host.forward_ext(
            R, V_ext=V_ext, q_total=self.q_total)              # scalar, [N_core]

        # ── C: Core–electron + electron–electron coupling ─────────────────
        E_couple = self.coupler(R, Q_core, x, s)               # scalar

        # ── D: ML Pauli repulsion ─────────────────────────────────────────
        E_pauli = self.ml_pauli(x, log_s, c_lm, self.active.spin)  # scalar

        return E_reax + E_couple + E_pauli

    # ─────────────────────────────────────────────────────────────────────────
    # forward: evaluate all energies at current DoF + return breakdown dict
    # ─────────────────────────────────────────────────────────────────────────

    def forward(self,
                R:     torch.Tensor,
                debug: bool = False,
               ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluate total energy and return per-component breakdown.

        Uses current electron positions/shapes from self.active.

        Parameters
        ----------
        R     : [N_core, 3]  nuclear positions (Å)
        debug : bool

        Returns
        -------
        E_total   : scalar tensor (kcal/mol), differentiable
        breakdown : dict of Python floats per component
        """
        x     = self.active.x
        log_s = self.active.log_s
        c_lm  = self.active.c_lm
        s     = torch.exp(log_s)

        V_ext  = self.coupler.external_potential(R, x)
        E_reax, Q_core = self.host.forward_ext(R, V_ext=V_ext,
                                                q_total=self.q_total,
                                                debug=debug)
        E_couple = self.coupler(R, Q_core, x, s, debug=debug)
        E_pauli  = self.ml_pauli(x, log_s, c_lm, self.active.spin)
        E_total  = E_reax + E_couple + E_pauli

        breakdown = {
            'E_reaxff_kcal': E_reax.item(),
            'E_couple_kcal': E_couple.item(),
            'E_pauli_kcal':  E_pauli.item(),
            'E_total_kcal':  E_total.item(),
        }

        if debug:
            print(f"[AURORA] E_ReaxFF={E_reax.item():+.3f}  "
                  f"E_couple={E_couple.item():+.3f}  "
                  f"E_Pauli={E_pauli.item():+.3f}  "
                  f"total={E_total.item():+.3f}  kcal/mol")

        return E_total, breakdown

    # ─────────────────────────────────────────────────────────────────────────
    # Dynamics interface
    # ─────────────────────────────────────────────────────────────────────────

    def make_dynamics(self,
                      R:         torch.Tensor,
                      masses:    torch.Tensor,
                      mu_x:      float = 1.0,
                      mu_s:      float = 0.1,
                      mu_c:      float = 0.1,
                      dt:        float = 0.5,
                     ) -> 'AuroraDynamics':
        """Construct an AuroraDynamics integrator wired to this AURORA.

        Parameters
        ----------
        R       : [N_core, 3]  initial nuclear positions (Å)
        masses  : [N_core]     nuclear masses (amu)
        mu_x    : float        fictitious mass for wavepacket centres (amu)
        mu_s    : float        fictitious mass for log-widths (amu·Å²)
        mu_c    : float        fictitious mass for c_lm coefficients
        dt      : float        timestep (fs)

        Returns
        -------
        dyn : AuroraDynamics  ready to call dyn.run(n_steps, ...)
        """
        bound_fn = self._make_bound_energy_fn(R)
        dyn = AuroraDynamics(
            host=self.host,
            active=self.active,
            energy_fn=bound_fn,
            R_init=R,
            masses=masses,
            mu_x=mu_x,
            mu_s=mu_s,
            mu_c=mu_c,
            dt=dt,
        )
        return dyn

    def _make_bound_energy_fn(self, R_ref: torch.Tensor):
        """Return a closure energy_fn(R, x, log_s, c_lm) → scalar."""
        def fn(R, x, log_s, c_lm):
            return self.energy_fn(R, x, log_s, c_lm)
        return fn

    # ─────────────────────────────────────────────────────────────────────────
    # Checkpointing
    # ─────────────────────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str):
        """Save all learnable parameters to a .pt file."""
        torch.save({
            'model_state': self.state_dict(),
            'active_Ne':   self.active.Ne,
            'q_total':     self.q_total,
        }, path)
        print(f"[AURORA] Checkpoint saved → {path}")

    def load_checkpoint(self, path: str, strict: bool = True):
        """Load parameters from a .pt file."""
        ckpt = torch.load(path, map_location=self._device, weights_only=True)
        self.load_state_dict(ckpt['model_state'], strict=strict)
        self.q_total = ckpt.get('q_total', 0.0)
        print(f"[AURORA] Checkpoint loaded ← {path}")

    # ─────────────────────────────────────────────────────────────────────────
    # Diagnostics
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def full_energy_breakdown(self, R: torch.Tensor) -> dict:
        """Extended breakdown: ReaxFF per-term + coupling + Pauli."""
        x     = self.active.x
        log_s = self.active.log_s
        c_lm  = self.active.c_lm
        s     = torch.exp(log_s)

        V_ext  = self.coupler.external_potential(R, x)
        D      = torch.cdist(R, R)
        q      = self.host._eem_charges_ext(D, V_ext, self.q_total)

        reax_bd  = self.host.energy_breakdown(R, V_ext, self.q_total)
        coup_bd  = self.coupler.energy_breakdown(R, q, x, s)
        pauli_bd = self.ml_pauli.pairwise_table(x, log_s, c_lm, self.active.spin)

        return {
            **{f'reaxff_{k}': v for k, v in reax_bd.items()},
            **{f'coupler_{k}': v for k, v in coup_bd.items()},
            'E_pauli_total': pauli_bd.get('E_Pauli_pair', torch.tensor(0.0)).sum().item()
                             if pauli_bd else 0.0,
        }

    def extra_repr(self):
        return (f"Ne={self.active.Ne}, "
                f"N_core={self.host.atom_types.shape[0]}, "
                f"q_total={self.q_total}")
