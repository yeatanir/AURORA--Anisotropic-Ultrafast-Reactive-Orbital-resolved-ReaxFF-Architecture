"""
aurora_net.py — AURORA Master Energy Class
══════════════════════════════════════════════════════════════════════════════
AURORA: Anisotropic Ultrafast Reactive Orbital-resolved ReaxFF Architecture

Assembles the five energy components into a single variational functional:

  E = E_bond  +  E_coul  +  E_p0  +  λ · E_pml  +  E_con

  E_bond  — covalent bond topology (ReaxFF: bond + angle + torsion)
  E_coul  — unified Coulomb: N-N + N-e + e-e, shielded, fixed nuclear Z
  E_p0    — analytic isotropic Pauli baseline (eFF Gaussian overlap)
  E_pml   — residual anisotropic ML Pauli correction (tanh-bounded)
  E_con   — element-dependent soft constraints on electron positions/widths

λ_ml is a learnable scalar (initialised to 0.1) that controls the magnitude
of the ML correction relative to the analytic baseline.

Differentiability
─────────────────
All five terms are differentiable w.r.t.:
  R      — nuclear positions → nuclear forces
  x      — electron centres  → electron forces
  log_s  — log-widths        → width dynamics
  c_lm   — shape coefficients → shape dynamics

A single torch.autograd.grad call through forward(R) yields all gradients
needed by AuroraDynamics.
"""

import torch
import torch.nn as nn

from aurora_active_space  import AuroraActiveSpace
from aurora_host_lattice  import AuroraHostLattice
from aurora_coulomb       import AuroraCoulomb
from aurora_pauli_base    import AuroraPauliBase
from aurora_ml_pauli      import AuroraMLPauliPredictor
from aurora_constraints   import AuroraConstraints


class AURORA(nn.Module):
    """Master AURORA energy module.

    Parameters
    ----------
    active        : AuroraActiveSpace     — global electron pool
    host          : AuroraHostLattice     — bond/angle/torsion engine
    Z             : FloatTensor [N_core]  — fixed nuclear core charges (e)
    atom_types    : LongTensor  [N_core]  — element index per atom
    element_params: dict                  — per-element constraint params
    device        : str
    """

    def __init__(self,
                 active:         AuroraActiveSpace,
                 host:           AuroraHostLattice,
                 Z:              torch.Tensor,
                 atom_types:     torch.Tensor,
                 element_params: dict,
                 device:         str = 'cpu'):
        super().__init__()

        self.active      = active
        self.host        = host
        self.coulomb     = AuroraCoulomb(Z, device=device)
        self.pauli_base  = AuroraPauliBase(device=device)
        self.pauli_ml    = AuroraMLPauliPredictor(device=device)
        self.constraints = AuroraConstraints(atom_types, element_params, device=device)

        # λ_ml: scales the ML residual relative to the analytic baseline
        # Initialised small so training starts from a physically meaningful E_p0
        self.lambda_ml = nn.Parameter(torch.tensor(0.1, device=device))

    def forward(self, R: torch.Tensor):
        """Evaluate total energy and return per-component breakdown.

        Parameters
        ----------
        R : FloatTensor [N_core, 3]  nuclear positions (Å), requires_grad=True
            for force computation

        Returns
        -------
        E_total : scalar tensor (kcal/mol) — differentiable w.r.t. R, x, log_s, c_lm
        info    : dict of Python floats per component
        """
        x, s, c, spin = self.active()     # x: [Ne,3]  s: [Ne]  c: [Ne,9]  spin: [Ne]

        E_bond = self.host(R)
        E_coul = self.coulomb(R, x)
        E_p0   = self.pauli_base(x, s, spin)
        E_pml  = self.pauli_ml(x, s, c)
        E_con  = self.constraints(R, x, s, c)

        E_total = E_bond + E_coul + E_p0 + self.lambda_ml * E_pml + E_con

        info = {
            'E_bond':       E_bond.item(),
            'E_coul':       E_coul.item(),
            'E_pauli_base': E_p0.item(),
            'E_pauli_ml':   (self.lambda_ml * E_pml).item(),
            'E_constraints':E_con.item(),
            'E_total':      E_total.item(),
            'lambda_ml':    self.lambda_ml.item(),
        }
        return E_total, info

    def forces(self, R: torch.Tensor):
        """Compute forces on all DoF via autograd.

        Returns
        -------
        F_R    : [N_core, 3]  nuclear forces (kcal/mol/Å)
        F_x    : [Ne, 3]      electron centre forces
        F_logs : [Ne]         log-width forces
        F_clm  : [Ne, 9]      shape coefficient forces
        """
        self.active.x.requires_grad_(True)
        self.active.log_s.requires_grad_(True)
        self.active.c_lm.requires_grad_(True)

        E, _ = self.forward(R)

        grads = torch.autograd.grad(
            E,
            [R, self.active.x, self.active.log_s, self.active.c_lm],
            create_graph=False,
        )
        F_R, F_x, F_logs, F_clm = [-g for g in grads]
        return F_R, F_x, F_logs, F_clm

    def save_checkpoint(self, path: str):
        torch.save({'model_state': self.state_dict(),
                    'Ne': self.active.Ne}, path)

    def load_checkpoint(self, path: str, strict: bool = True):
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        self.load_state_dict(ckpt['model_state'], strict=strict)

    def extra_repr(self):
        return (f"Ne={self.active.Ne}, "
                f"N_core={self.host.atom_types.shape[0]}, "
                f"lambda_ml={self.lambda_ml.item():.4f}")
