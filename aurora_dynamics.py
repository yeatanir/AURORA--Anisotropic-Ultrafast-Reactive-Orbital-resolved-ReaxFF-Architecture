"""
aurora_dynamics.py — AURORA Component 5: Extended Lagrangian Velocity Verlet
═════════════════════════════════════════════════════════════════════════════
Propagates nuclear coordinates R and the fictitious electron degrees of freedom
(wavepacket centres x, log-widths log_s, shape coefficients c_lm) simultaneously
via standard Velocity Verlet integration.  No SCF loops.

Extended Lagrangian (Niklasson 2011 / Herbert 2004)
───────────────────────────────────────────────────
  L = ½ Σ_I M_I Ṙ_I²                   (nuclear kinetic energy)
    + ½ μ_x Σ_α ẋ_α²                   (electron centre KE, fictitious)
    + ½ μ_s Σ_α ṡ_α²                   (width KE, fictitious)
    + ½ μ_c Σ_{α,lm} ċ²_{lm,α}        (shape KE, fictitious)
    - E_total(R, x, log_s, c_lm)

The fictitious masses (μ_x, μ_s, μ_c) are chosen small so the electron
"oscillation period" ≪ nuclear period → electrons adiabatically follow
nuclei without an iterative solver.

Velocity Verlet (one step)
──────────────────────────
  v(t + ½dt) = v(t)    + ½dt · F(t)    / M
  q(t + dt)  = q(t)    + dt  · v(t+½dt)
  F(t + dt)  = -∂E/∂q evaluated at q(t+dt)   [via torch.autograd]
  v(t + dt)  = v(t+½dt) + ½dt · F(t+dt) / M

Applied identically to R, x, log_s, c_lm with their respective masses.

Unit conventions
────────────────
  Positions  : Å
  Velocities : Å / fs
  Forces     : kcal / (mol · Å)
  Masses     : amu (atomic mass units)
  Time step  : fs

Force-to-acceleration:  a [Å/fs²] = F [kcal/(mol·Å)] × 0.04184 / M [amu]
  (0.04184 = 1 kcal/mol / (1 amu · Å/fs²) conversion factor)

Thermostat
──────────
  Optional velocity rescaling thermostat (not Nosé-Hoover; appropriate for
  short production runs and Phase A training where T control is secondary).
"""

import math
import warnings
from typing import Callable, Dict, Optional, Tuple

import torch


# Unit conversion: force in kcal/(mol·Å), mass in amu, gives accel in Å/fs²
# 1 kcal/mol = 4.184e-3 kJ/mol; 1 amu·Å²/fs² = 1.6605e-23 · 1e-20 / 1e-30 J/mol
# Net factor: 1 kcal/(mol·amu·Å) = 0.04184 Å/fs²
_FORCE_TO_ACCEL = 0.04184   # (Å/fs²) per (kcal/mol/Å/amu)

_KB_KCAL = 0.001987204      # Boltzmann constant [kcal/(mol·K)]


class AuroraDynamics:
    """Velocity Verlet integrator for the AURORA extended Lagrangian.

    Parameters
    ----------
    host          : AuroraHostLattice  — nuclear degrees of freedom (self.R)
    active        : AuroraActiveSpace  — electron degrees of freedom (x, log_s, c_lm)
    energy_fn     : Callable         — signature: energy_fn(R, x, log_s, c_lm) → scalar
                                       Must be differentiable w.r.t. all four inputs.
    mass_core     : float  [amu]     — nuclear mass (use average for mixed systems)
    mass_elec     : float  [amu]     — fictitious electron-centre mass
    mu_s          : float  [amu·Å²] — fictitious log-width mass
    mu_c          : float  [amu]     — fictitious shape-coefficient mass
    dt            : float  [fs]      — integration time step
    device        : str              — torch device string
    """

    def __init__(self,
                 host,
                 active,
                 energy_fn:  Callable,
                 mass_core:  float = 200.0,
                 mass_elec:  float = 1.0,
                 mu_s:       float = 0.1,
                 mu_c:       float = 0.1,
                 dt:         float = 0.5,
                 device:     str   = 'cpu'):

        self.host      = host
        self.active    = active
        self.energy_fn = energy_fn
        self.device    = device
        self.dt        = dt

        # Masses
        self.mass_core = mass_core
        self.mass_elec = mass_elec
        self.mu_s      = mu_s
        self.mu_c      = mu_c

        N  = host.num_atoms
        Ne = active.Ne
        nc = active.n_coeffs   # 9

        # ── Velocity arrays — all zero at init ────────────────────────────────
        # Caller can use init_velocities_maxwell() to apply thermal init.
        self.v_R = torch.zeros(N,  3,  device=device)   # nuclear   [Å/fs]
        self.v_x = torch.zeros(Ne, 3,  device=device)   # e-centre  [Å/fs]
        self.v_s = torch.zeros(Ne,     device=device)   # log-width [1/fs]
        self.v_c = torch.zeros(Ne, nc, device=device)   # c_lm      [1/fs]

        # ── Force arrays — populated on first call to compute_forces() ────────
        self.f_R = torch.zeros_like(self.v_R)
        self.f_x = torch.zeros_like(self.v_x)
        self.f_s = torch.zeros_like(self.v_s)
        self.f_c = torch.zeros_like(self.v_c)

        # Internal bookkeeping
        self._forces_stale = True   # True until first compute_forces() call
        self._step_count   = 0
        self._E_history    = []     # list of float energies for monitoring

    # ─────────────────────────────────────────────────────────────────────────
    # Force computation via Autograd
    # ─────────────────────────────────────────────────────────────────────────

    def compute_forces(self, debug: bool = False) -> torch.Tensor:
        """Evaluate E_total and compute forces on all DoF via torch.autograd.grad.

        This is the only place where a gradient graph is built.  All other
        operations run inside torch.no_grad() to avoid memory leaks.

        Returns
        -------
        E : scalar tensor (detached) — total energy in kcal/mol
        """
        # Detach current parameter data and re-attach as leaf tensors.
        # This gives us a clean computational graph without accumulating
        # gradients into the nn.Parameter .grad buffers (which would
        # interfere with Phase A ML training).
        R     = self.host.R.data.detach().requires_grad_(True)
        x     = self.active.x.data.detach().requires_grad_(True)
        log_s = self.active.log_s.data.detach().requires_grad_(True)
        c_lm  = self.active.c_lm.data.detach().requires_grad_(True)

        # Evaluate energy through the full AURORA graph
        E = self.energy_fn(R, x, log_s, c_lm)

        if debug:
            if torch.isnan(E) or torch.isinf(E):
                raise RuntimeError(
                    f"[AuroraDynamics.compute_forces] NaN/Inf energy at step "
                    f"{self._step_count}: E={E.item()}")

        # Compute -∂E/∂q for each coordinate block simultaneously
        grads = torch.autograd.grad(
            E,
            [R, x, log_s, c_lm],
            create_graph=False,    # no second-order — dynamics doesn't need it
            allow_unused=True,     # some coords may be disconnected early in training
        )

        # F = -∂E/∂q;  if grad is None (disconnected), force is zero
        self.f_R = _neg_or_zero(grads[0], R)       # [N, 3]
        self.f_x = _neg_or_zero(grads[1], x)       # [Ne, 3]
        self.f_s = _neg_or_zero(grads[2], log_s)   # [Ne]
        self.f_c = _neg_or_zero(grads[3], c_lm)    # [Ne, 9]

        if debug:
            _check_finite(self.f_R, 'f_R')
            _check_finite(self.f_x, 'f_x')
            _check_finite(self.f_s, 'f_s')
            _check_finite(self.f_c, 'f_c')

        self._forces_stale = False
        return E.detach()

    # ─────────────────────────────────────────────────────────────────────────
    # Velocity Verlet step
    # ─────────────────────────────────────────────────────────────────────────

    def step(self, debug: bool = False) -> torch.Tensor:
        """Execute one complete Velocity Verlet integration step.

        Returns
        -------
        E_new : scalar — total energy (kcal/mol) evaluated at t+dt
        """
        dt = self.dt

        # Ensure forces are available before the first step
        if self._forces_stale:
            self.compute_forces(debug=debug)

        # ── Half-step velocity update: v(t + ½dt) = v(t) + ½dt · F(t)/M ─────
        with torch.no_grad():
            k = 0.5 * dt * _FORCE_TO_ACCEL
            self.v_R += k / self.mass_core * self.f_R
            self.v_x += k / self.mass_elec * self.f_x
            self.v_s += k / self.mu_s      * self.f_s
            self.v_c += k / self.mu_c      * self.f_c

        # ── Full-step position update: q(t+dt) = q(t) + dt · v(t+½dt) ────────
        with torch.no_grad():
            self.host.R.data       += self.v_R * dt
            self.active.x.data     += self.v_x * dt
            self.active.log_s.data += self.v_s * dt
            self.active.c_lm.data  += self.v_c * dt

        # ── Recompute forces at new positions ─────────────────────────────────
        E_new = self.compute_forces(debug=debug)

        # ── Second half-step velocity update: v(t+dt) = v(t+½dt) + ½dt·F_new/M
        with torch.no_grad():
            k = 0.5 * dt * _FORCE_TO_ACCEL
            self.v_R += k / self.mass_core * self.f_R
            self.v_x += k / self.mass_elec * self.f_x
            self.v_s += k / self.mu_s      * self.f_s
            self.v_c += k / self.mu_c      * self.f_c

        self._step_count += 1
        self._E_history.append(E_new.item())
        return E_new

    # ─────────────────────────────────────────────────────────────────────────
    # Kinetic energies
    # ─────────────────────────────────────────────────────────────────────────

    def kinetic_energy(self) -> Tuple[torch.Tensor, torch.Tensor,
                                      torch.Tensor, torch.Tensor]:
        """Return kinetic energies for each DoF block (kcal/mol).

        Returns (KE_nuclear, KE_elec_centre, KE_elec_width, KE_elec_shape).

        The conversion:  KE = ½ M v²  in amu·(Å/fs)²
        1 amu·Å²/fs² = 1 / _FORCE_TO_ACCEL kcal/mol · 0.04184 → 1 kcal/mol when
        divided by 2 and times _FORCE_TO_ACCEL⁻¹.
        Factor: 1 amu·(Å/fs)² = (1/0.04184) kcal/mol = 23.90 kcal/mol.
        """
        _M2E = 1.0 / _FORCE_TO_ACCEL  # amu·(Å/fs)² → kcal/mol

        with torch.no_grad():
            KE_R  = 0.5 * self.mass_core * _M2E * self.v_R.pow(2).sum()
            KE_x  = 0.5 * self.mass_elec * _M2E * self.v_x.pow(2).sum()
            KE_s  = 0.5 * self.mu_s      * _M2E * self.v_s.pow(2).sum()
            KE_c  = 0.5 * self.mu_c      * _M2E * self.v_c.pow(2).sum()
        return KE_R, KE_x, KE_s, KE_c

    def temperature(self) -> float:
        """Instantaneous nuclear temperature (K) from the virial theorem.

        T = 2 KE_nuclear / (3 N_atoms · k_B)
        Note: electron DoF are fictitious and do NOT contribute to T.
        """
        KE_R = self.kinetic_energy()[0]
        N    = self.host.num_atoms
        T    = 2.0 * KE_R.item() / (3.0 * N * _KB_KCAL)
        return T

    # ─────────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ─────────────────────────────────────────────────────────────────────────

    def init_velocities_maxwell(self,
                                T_target: float = 300.0,
                                seed: Optional[int] = None):
        """Assign Maxwell-Boltzmann velocities to the nuclear DoF at temperature T.

        Electron fictitious velocities are left at zero (they quickly equilibrate
        within a few steps due to their small fictitious masses).

        Parameters
        ----------
        T_target : float  target temperature in Kelvin
        seed     : int    optional random seed for reproducibility
        """
        if seed is not None:
            torch.manual_seed(seed)

        # σ² = k_B T / M  in (Å/fs)²;  factor _FORCE_TO_ACCEL converts units
        sigma_R = math.sqrt(_KB_KCAL * T_target / self.mass_core * _FORCE_TO_ACCEL)
        self.v_R = torch.randn_like(self.v_R) * sigma_R

        # Remove centre-of-mass drift
        self.v_R -= self.v_R.mean(dim=0, keepdim=True)

        # Rescale to hit T_target exactly
        T_actual = self.temperature()
        if T_actual > 1e-6:
            scale = math.sqrt(T_target / T_actual)
            self.v_R *= scale

    # ─────────────────────────────────────────────────────────────────────────
    # Optional velocity-rescaling thermostat
    # ─────────────────────────────────────────────────────────────────────────

    def rescale_velocities(self, T_target: float):
        """Instantaneous velocity rescaling to maintain nuclear temperature.

        Use sparingly — only for equilibration.  Do not call during production
        runs or Phase A training (it breaks the microcanonical conservation).
        """
        T_now = self.temperature()
        if T_now < 1e-8:
            warnings.warn("[AuroraDynamics] Temperature is ~0 K; skipping rescale.")
            return
        scale = math.sqrt(T_target / T_now)
        with torch.no_grad():
            self.v_R *= scale

    # ─────────────────────────────────────────────────────────────────────────
    # Run loop
    # ─────────────────────────────────────────────────────────────────────────

    def run(self,
            n_steps: int,
            log_every: int = 10,
            thermostat_T: Optional[float] = None,
            thermostat_every: int = 100,
            debug: bool = False) -> Dict:
        """Run n_steps of Velocity Verlet and return a trajectory summary.

        Parameters
        ----------
        n_steps          : total number of integration steps
        log_every        : print status every this many steps (0 = silent)
        thermostat_T     : if not None, rescale velocities every thermostat_every steps
        thermostat_every : steps between thermostat rescaling events
        debug            : pass debug=True to each step (catches NaN immediately)

        Returns
        -------
        traj : dict with keys 'E_total', 'T_nuclear', 'step'
        """
        traj = {'E_total': [], 'T_nuclear': [], 'step': []}

        for step_i in range(n_steps):
            E = self.step(debug=debug)
            T = self.temperature()

            traj['E_total'].append(E.item())
            traj['T_nuclear'].append(T)
            traj['step'].append(self._step_count)

            if thermostat_T is not None and (step_i + 1) % thermostat_every == 0:
                self.rescale_velocities(thermostat_T)

            if log_every > 0 and (step_i + 1) % log_every == 0:
                KE_R, KE_x, KE_s, KE_c = self.kinetic_energy()
                print(f"  step {self._step_count:6d} | "
                      f"E={E.item():+12.4f} kcal/mol | "
                      f"T={T:7.1f} K | "
                      f"KE_nuc={KE_R.item():.3f}  KE_elec={KE_x.item():.3f}  "
                      f"KE_shape={KE_c.item():.3f}")

        return traj

    # ─────────────────────────────────────────────────────────────────────────
    # State save / load
    # ─────────────────────────────────────────────────────────────────────────

    def save_state(self, path: str):
        """Checkpoint velocities and step count (coordinates are in the model)."""
        torch.save({
            'v_R':         self.v_R,
            'v_x':         self.v_x,
            'v_s':         self.v_s,
            'v_c':         self.v_c,
            'step_count':  self._step_count,
            'E_history':   self._E_history,
            'dt':          self.dt,
            'mass_core':   self.mass_core,
            'mass_elec':   self.mass_elec,
            'mu_s':        self.mu_s,
            'mu_c':        self.mu_c,
        }, path)
        print(f"[AuroraDynamics] Saved state → {path}  (step {self._step_count})")

    def load_state(self, path: str):
        """Restore velocities and step count from a checkpoint."""
        ck = torch.load(path, map_location=self.device, weights_only=True)
        self.v_R          = ck['v_R'].to(self.device)
        self.v_x          = ck['v_x'].to(self.device)
        self.v_s          = ck['v_s'].to(self.device)
        self.v_c          = ck['v_c'].to(self.device)
        self._step_count  = ck['step_count']
        self._E_history   = ck.get('E_history', [])
        self.dt           = ck.get('dt',         self.dt)
        self.mass_core    = ck.get('mass_core',  self.mass_core)
        self.mass_elec    = ck.get('mass_elec',  self.mass_elec)
        self.mu_s         = ck.get('mu_s',       self.mu_s)
        self.mu_c         = ck.get('mu_c',       self.mu_c)
        self._forces_stale = True   # recompute forces at next step
        print(f"[AuroraDynamics] Loaded state ← {path}  (step {self._step_count})")


# ─────────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _neg_or_zero(grad: Optional[torch.Tensor],
                 ref: torch.Tensor) -> torch.Tensor:
    """Return -grad if grad is not None, else zeros_like(ref)."""
    if grad is not None:
        return -grad
    return torch.zeros_like(ref)


def _check_finite(t: torch.Tensor, name: str):
    """Raise RuntimeError if tensor contains NaN or Inf."""
    if torch.isnan(t).any() or torch.isinf(t).any():
        bad = t[~torch.isfinite(t)]
        raise RuntimeError(
            f"[AuroraDynamics] Non-finite values in {name}: "
            f"{bad[:5].tolist()} ... (showing first 5)")
