# AURORA

**Anisotropic Ultrafast Reactive Orbital-resolved ReaxFF Architecture**

A hybrid engine that extends the ReaxFF bond-order framework with explicit anisotropic electrons and an element-dependent constraint engine for non-adiabatic dynamics and plasmonics in 2D polar metals.

---

## Theoretical lineage

AURORA sits at the intersection of three prior frameworks. Understanding its design requires understanding all three.

### eFF — electron Force Field (Su & Goddard, 2007–2009)

eFF introduced the core idea that makes AURORA possible: treat electrons not quantum-mechanically but as **semiclassical Gaussian wavepackets** whose centres and widths are dynamical variables propagated alongside nuclei by Newton's equations of motion.

Each electron $\alpha$ is described by:

$$\psi_\alpha(\mathbf{r}) \propto \exp\!\left(-\frac{|\mathbf{r} - \mathbf{x}_\alpha|^2}{s_\alpha^2}\right)$$

where $\mathbf{x}_\alpha$ (centre) and $s_\alpha$ (width) are classical degrees of freedom. The total energy contains kinetic pressure from the uncertainty principle, nucleus–electron and electron–electron Coulomb, and an analytic spin-dependent Pauli repulsion term. eFF was demonstrated on warm dense matter, H plasma, and high-energy electron dynamics where Born–Oppenheimer breaks down completely.

> Su, J.T.; Goddard, W.A. III *Phys. Rev. Lett.* **99**, 185003 (2007)  
> Su, J.T.; Goddard, W.A. III *J. Chem. Phys.* **131**, 244501 (2009)

**AURORA inherits from eFF:** the wavepacket DoF $(x, s)$, the Gaussian-overlap Pauli baseline, and the shielded Coulomb electron–nuclear coupling.  
**AURORA extends eFF:** isotropic Gaussians → anisotropic $l \leq 2$ shape coefficients $c_{lm}$ (s, p, d orbital character); analytic Pauli → analytic baseline + bounded ML residual; Newtonian dynamics → Extended Lagrangian propagation.

---

### eReaxFF — electron ReaxFF (Islam, van Duin et al., 2016)

eReaxFF fused the eFF wavepacket electrons directly into the ReaxFF reactive bond-order framework, creating the first engine where **explicit electrons and reactive bonds coexist in the same simulation**. It demonstrated electron transfer at metal/oxide interfaces, charge localisation during fracture, and plasmon-assisted chemistry — precisely the physics AURORA targets.

> Islam, M.M.; Kolesov, G.; Verstraelen, T.; Kaxiras, E.; van Duin, A.C.T.  
> *J. Chem. Theory Comput.* **12**, 3463–3472 (2016)

**AURORA inherits from eReaxFF:** the fundamental architecture — a reactive ReaxFF host lattice coupled to explicit wavepacket electrons — and the BGF file format.  
**AURORA departs from eReaxFF:** (1) The host lattice handles only covalent topology (bond + angle + torsion); all electrostatics live in a single unified Coulomb module with fixed nuclear core charges, eliminating the double-counting risk between the EEM charge solve and the explicit electron Coulomb. (2) All parameters are differentiable PyTorch `nn.Parameter` objects — the full energy surface is trainable end-to-end.

---

### Position of AURORA

```
eFF (2007)                  eReaxFF (2016)               AURORA
──────────────              ──────────────               ──────
Isotropic Gaussian          Isotropic Gaussian           Anisotropic l≤2
wavepackets                 wavepackets                  (s, p, d) wavepackets

Analytic Pauli              ReaxFF bond-order            ReaxFF bond+angle+torsion
(closed form)               + analytic Pauli             + analytic Pauli baseline
                                                         + ML residual (tanh-bounded)

Simple Coulomb              EEM charge equil.            Unified shielded Coulomb
                                                         fixed nuclear Z  (no EEM)

Newtonian dynamics          Newtonian dynamics           Extended Lagrangian (Niklasson)

Fixed parameters            Fixed parameters             End-to-end trainable
                                                         (all params nn.Parameter)
```

---

## Architecture

```
aurora_active_space.py    Component 1 — AuroraActiveSpace      global electron pool
aurora_host_lattice.py    Component 2 — AuroraHostLattice      bond + angle + torsion
aurora_coulomb.py         Component 3 — AuroraCoulomb          unified N-N + N-e + e-e
aurora_pauli_base.py      Component 4 — AuroraPauliBase        analytic eFF Pauli baseline
aurora_ml_pauli.py        Component 5 — AuroraMLPauliPredictor tanh-bounded ML residual
aurora_constraints.py     Component 6 — AuroraConstraints      element-dependent soft constraints
aurora_net.py             Orchestration — AURORA               5-term variational energy
aurora_dynamics.py        Component 7 — AuroraDynamics         Extended Lagrangian Velocity Verlet
aurora_io.py              I/O — AuroraIO                       BGF parser, XYZ writer, CSV logger
```

### Energy decomposition

$$E = \underbrace{E_\text{bond}(R)}_{\text{HostLattice}} + \underbrace{E_\text{coul}(R,x)}_{\text{Coulomb}} + \underbrace{E_{p0}(x,s,\sigma)}_{\text{PauliBase}} + \underbrace{\lambda \, E_\text{pml}(x,s,c)}_{\text{MLPauli}} + \underbrace{E_\text{con}(R,x,s,c)}_{\text{Constraints}}$$

| Term | Module | Physics |
|---|---|---|
| $E_\text{bond}$ | `AuroraHostLattice` | ReaxFF bond (σ Morse + π) + valency angle + torsion |
| $E_\text{coul}$ | `AuroraCoulomb` | Shielded Coulomb: nucleus–nucleus, nucleus–electron, electron–electron |
| $E_{p0}$ | `AuroraPauliBase` | Analytic Gaussian-overlap Pauli repulsion, same-spin only (eFF) |
| $\lambda E_\text{pml}$ | `AuroraMLPauliPredictor` | Tanh-bounded MLP anisotropic correction; $\lambda$ learnable, init 0.1 |
| $E_\text{con}$ | `AuroraConstraints` | Localisation + width + angular penalties, element-type dependent |

### Data flow

```
x, s, c, spin  ←  active.forward()

E_bond  =  host(R)
E_coul  =  coulomb(R, x)              # fixed Z; grad flows to R and x
E_p0    =  pauli_base(x, s, spin)
E_pml   =  pauli_ml(x, s, c)
E_con   =  constraints(R, x, s, c)

E  =  E_bond + E_coul + E_p0 + λ·E_pml + E_con
F  =  -∂E/∂(R, x, log_s, c_lm)       # single autograd.grad call
```

---

## Component details

### 1. Active space — `AuroraActiveSpace`

Single global pool of $N_e$ electrons. Each electron is an anisotropic wavepacket:

$$\psi_\alpha(\mathbf{r}) \propto e^{-|\mathbf{r}-\mathbf{x}_\alpha|^2/s_\alpha^2} \sum_{l=0}^{2}\sum_{m=-l}^{l} c_{lm}^{(\alpha)} Y_{lm}(\hat{\mathbf{r}}-\hat{\mathbf{x}}_\alpha)$$

`forward()` applies constraints in-place before returning:

| DoF | Raw param | Returned | Constraint |
|---|---|---|---|
| centres | `x` [Ne,3] | `x` | none (constrained by $E_\text{con}$) |
| widths | `log_s` [Ne] | `s = exp(log_s)` | `.clamp(0.2, 5.0)` Å |
| shapes | `c_lm` [Ne,9] | `c = c_lm/‖c_lm‖` | L2-normalised per electron |
| spin | buffer [Ne] | `spin` | ±1, fixed at construction |

### 2. Host lattice — `AuroraHostLattice`

Topology-only ReaxFF. Retains only covalent bonding; all non-bonded physics moved to `AuroraCoulomb`.

| Subroutine | Source | Energy |
|---|---|---|
| `srtbon1` | reac.f L4902 | Raw bond orders from distances |
| `covbon` | poten.f L488 | $E_\text{bond}$ — σ Morse + π/π₂ |
| `valang` | poten.f L1288 | $E_\text{angle}$ + $E_\text{pen}$ + $E_\text{coa}$ |
| `torsion` | poten.f L1680 | $E_\text{torsion}$ — 3-term cosine + BO damping |

**Removed vs. full ReaxFF:** boncor (ovc/v13cor = False for metals anyway), lone-pair energy, over/under-coordination penalty, vdW, EEM/ACKS2 charges.

### 3. Coulomb — `AuroraCoulomb`

Unified pairwise electrostatics using the ncha=3 shielding function:

$$\tilde{r}(r;\,\gamma) = (r^3 + \gamma^{-3})^{1/3}, \qquad K = 332.063\ \text{kcal·Å/(mol·e}^2\text{)}$$

| Term | Formula |
|---|---|
| N–N | $\frac{K}{2}\sum_{I \neq J} Z_I Z_J / r_{IJ}$ (unshielded; nuclei don't overlap) |
| N–e | $-K\sum_{I,\alpha} Z_I / \tilde{r}(R_I, x_\alpha)$ |
| e–e | $\frac{K}{2}\sum_{\alpha \neq \beta} 1 / \tilde{r}(x_\alpha, x_\beta)$ |

Nuclear charges $Z$ are **fixed effective core charges** — no EEM, no ACKS2, no charge self-consistency. $\gamma$ is a learnable parameter.

### 4. Pauli baseline — `AuroraPauliBase`

Direct eFF analytic Pauli repulsion:

$$E_{p0} = A \sum_{i \neq j,\, \sigma_i = \sigma_j} \exp\!\left(-r_{ij}^2 / (s_i^2 + s_j^2)\right)$$

Same-spin only (Fermi hole). $A$ is a single learnable prefactor. This is always positive — purely repulsive.

### 5. ML Pauli residual — `AuroraMLPauliPredictor`

A plain 20-feature MLP providing small anisotropic corrections to $E_{p0}$:

- Input per pair: $c_i$ (9) $+ c_j$ (9) $+ s_i$ (1) $+ s_j$ (1) = 20 features
- Output: $\tanh(\text{MLP})$ bounded in $(-1, +1)$, scaled by learnable $\lambda \approx 0.1$

The tanh bound keeps the correction controlled while $\lambda$ is trained from small.

### 6. Constraints — `AuroraConstraints`

Element-dependent soft constraints that replace the rigid per-atom electron assignment with a differentiable energy penalty. Each electron is dynamically assigned to its nearest nuclear site; the element type of that site determines constraint strengths.

| Term | Formula | Purpose |
|---|---|---|
| Localisation | $w_\text{loc} \cdot d_\text{near}^2$ | Keep electron near its host atom |
| Width | $w_s \cdot (s - s_0)^2$ | Push width toward element equilibrium |
| Angular | $w_\text{ang} \cdot \|c_{l>0}\|^2$ | Penalise d-orbital character for light atoms |

Parameters per element type (example):

```python
element_params = {
    0: dict(w_loc=0.1, s0=2.0, w_s=0.01, w_ang=0.01),  # Au — diffuse d-band
    1: dict(w_loc=5.0, s0=0.8, w_s=0.10, w_ang=1.00),  # C  — compact
    2: dict(w_loc=5.0, s0=1.0, w_s=0.10, w_ang=1.00),  # Si — compact
}
```

### 7. Dynamics — `AuroraDynamics`

Extended Lagrangian Velocity Verlet (Niklasson 2008). All DoF — nuclear $R$ and fictitious $x, \log s, c_{lm}$ — propagated simultaneously with their respective masses. A single `torch.autograd.grad` call through `AURORA.forward()` yields forces on all four DoF.

---

## Known limitations

These are honest, known gaps between the current implementation and a fully rigorous semiclassical MD engine. They are listed to guide future development and to be transparent in any publication.

### 1. SO(3) non-invariance of the ML Pauli residual

`AuroraMLPauliPredictor` feeds raw $c_{lm}$ coefficients directly into a plain MLP. Under a global rotation $\mathcal{R} \in SO(3)$, each $c_{lm}$ transforms as a rank-$l$ tensor (Wigner D-matrix), but the MLP has no knowledge of this structure — so $E_\text{pml}$ is **not rotationally invariant**. The tanh bound and small $\lambda \approx 0.1$ keep the violation controlled, but this is not exact. Fix: replace the raw $c_{lm}$ features with rotation-invariant contractions (e.g., $\sum_m |c_{lm}|^2$ per $l$, or inter-electron CG contractions), or restore the e3nn `FullyConnectedTensorProduct` from the original `aurora_ml_pauli.py`.

### 2. Torsion scales as O(Nb × N²) in memory

The torsion implementation expands to `[Nb, N, N, 3]` intermediate tensors, where $N_b \approx 4N$ for typical solids. This is practical for $N \lesssim 150$ (≈270 MB at $N=150$) but becomes infeasible for large supercells. Fix: replace with a sparse dihedral list precomputed from a reference topology; this reduces memory to O(Nd) where $N_d$ is the number of active dihedrals.

### 3. No over/under-coordination penalty

The ovcor subroutine (poten.f L731) — which penalises atoms bonded more or fewer times than their valence — has been removed. For Au/Ag metals this is less critical than for C or N, but removing it means the bond orders can drift in configurations far from the training set without a restoring force. Fix: re-add `_ovcor_energy` and `_lone_pair_energy` from the full host lattice.

### 4. No van der Waals

The nonbonnoinS vdW term (shielded Morse, poten.f L2276) is absent. For non-bonded nuclear pairs at intermediate distances (4–8 Å), the only interaction is the unshielded N–N Coulomb, which is too hard. For physisorption on graphene/SiC this will be quantitatively wrong. Fix: re-add `_vdw_energy` or use a simple Lennard-Jones/Grimme D3 correction.

### 5. Fixed nuclear charges (no charge transfer)

Nuclear charges $Z$ are fixed effective core charges — there is no EEM, ACKS2, or equivalent charge equilibration. This means charge transfer between dissimilar atoms (e.g., Au→C at the metal/graphene interface) is absent at the nuclear level. Charge redistribution is partially captured by the electron wavepacket positions, but it is not quantitatively correct. Fix: reinstate ACKS2 with $V_\text{ext}$ coupling from the electron pool, or use a separate charge-equilibration step outside the energy graph.

### 6. Soft localisation is not a hard electron–atom assignment

`AuroraConstraints` assigns electrons to atoms dynamically (nearest-neighbour distance). This means an electron's "element type" can change during dynamics if it crosses an atom boundary, causing discontinuous jumps in constraint strength. For well-localised electrons this is not an issue, but for delocalised plasmon modes it may cause instabilities. Fix: implement a differentiable soft assignment (e.g., softmax over distances weighted by element-specific widths) instead of argmin.

### 7. Torsion parameters indexed by central bond type only

The torsion parameters $V_1, V_2, V_3, p_\text{tor2}, p_\text{tor3}$ are indexed by the central bond element pair $(j, k)$, not the full quartet $(i, j, k, l)$. This is an approximation — the full ReaxFF torsion uses per-quartet parameters. For homo-elemental systems (pure Au) this makes no difference, but for heterogeneous systems (Au/C) it will miss quartet-specific torsion barriers. Fix: extend parameter tensors to `[n_elem, n_elem, n_elem, n_elem]`.

### 8. No periodic boundary conditions

All distance calculations use `torch.cdist` on bare Cartesian coordinates. There is no minimum-image convention or Ewald summation. This is correct for finite clusters but incorrect for periodic slabs. Fix: wrap `torch.cdist` with a minimum-image layer or use a k-space Coulomb solver.

### 9. Dense N×N bond order matrix limits system size

The bond order and angle energy are O(N²) and O(N³) in memory respectively. For $N > 400$ atoms the angle energy requires >25 GB. Fix: use a neighbour list to restrict angle enumeration to bonded triplets, reducing memory to O(N × max\_degree²).

---

## Installation

```bash
pip install torch e3nn
```

Tested with: `torch 2.10.0`, `e3nn 0.6.0`, Python 3.10.

---

## Quick start

```python
import torch
from aurora_active_space  import AuroraActiveSpace
from aurora_host_lattice  import AuroraHostLattice
from aurora_net           import AURORA

N, Ne, n_elem = 4, 4, 1
atom_types = torch.zeros(N, dtype=torch.long)
has_pi     = torch.zeros(n_elem, n_elem, dtype=torch.bool)
Z          = torch.full((N,), 11.0)   # Au effective core charge

element_params = {0: dict(w_loc=0.1, s0=2.0, w_s=0.01, w_ang=0.01)}

active = AuroraActiveSpace(num_electrons=Ne)
host   = AuroraHostLattice(n_elem=n_elem, atom_types=atom_types,
                            has_pi_map=has_pi, has_pi2_map=has_pi.clone())
model  = AURORA(active=active, host=host, Z=Z,
                atom_types=atom_types, element_params=element_params)

R = torch.tensor([[0.,0.,0.],[2.88,0.,0.],
                  [0.,2.88,0.],[2.88,2.88,0.]], requires_grad=True)

E, info = model.forward(R)
print(f"E = {E.item():.3f} kcal/mol")
print(info)

# Forces on all degrees of freedom
F_R, F_x, F_logs, F_clm = model.forces(R)
```

### MD

```python
# AuroraDynamics works with the new AURORA.forward() via a thin wrapper
masses = torch.full((N,), 196.97)   # Au (amu)
# See aurora_dynamics.py for the Extended Lagrangian Velocity Verlet integrator
```

### I/O

```python
from aurora_io import AuroraIO

rec = AuroraIO.read_bgf('structure.bgf')
R   = torch.tensor(rec.R)
AuroraIO.write_bgf('out.bgf', R, rec.elements)
AuroraIO.write_traj('traj.xyz', R, rec.elements, step=0, E_total=E.item())
AuroraIO.log_results('energies.csv', step=0, **info)
```

---

## File map

```
AURORA/
├── aurora_active_space.py    AuroraActiveSpace       — global wavepacket pool
├── aurora_host_lattice.py    AuroraHostLattice       — bond + angle + torsion only
├── aurora_coulomb.py         AuroraCoulomb           — unified shielded Coulomb, fixed Z
├── aurora_pauli_base.py      AuroraPauliBase         — analytic eFF Pauli (eFF lineage)
├── aurora_ml_pauli.py        AuroraMLPauliPredictor  — tanh-bounded MLP residual
├── aurora_constraints.py     AuroraConstraints       — element-dependent soft constraints
├── aurora_net.py             AURORA                  — 5-term master energy + forces()
├── aurora_dynamics.py        AuroraDynamics          — Extended Lagrangian Velocity Verlet
└── aurora_io.py              AuroraIO                — BGF / XYZ / CSV I/O
```

---

## References

**eFF (foundational — active space, Pauli baseline, dynamics):**
- Su, J.T.; Goddard, W.A. III "Excited Electron Dynamics Modeling of Warm Dense Matter" *Phys. Rev. Lett.* **99**, 185003 (2007)
- Su, J.T.; Goddard, W.A. III "The dynamics of highly excited electronic systems: Applications of the electron force field" *J. Chem. Phys.* **131**, 244501 (2009)

**eReaxFF (foundational — ReaxFF + electron coupling architecture):**
- Islam, M.M.; Kolesov, G.; Verstraelen, T.; Kaxiras, E.; van Duin, A.C.T. "eReaxFF: A Pseudoclassical Treatment of Explicit Electrons within Reactive Force Field Simulations" *J. Chem. Theory Comput.* **12**, 3463–3472 (2016)

**ReaxFF:**
- van Duin, A.C.T. et al. "ReaxFF: A Reactive Force Field for Hydrocarbons" *J. Phys. Chem. A* **105**, 9396–9409 (2001)

**ACKS2 (charge equilibration — basis for future charge-transfer extension):**
- Verstraelen, T. et al. "ACKS2: Atom-condensed Kohn-Sham DFT approximated to second order" *Phys. Rev. B* **85**, 144104 (2012)

**Equivariant ML (basis for future SO(3)-invariant Pauli fix):**
- Musaelian, A. et al. "Learning local equivariant representations for large-scale atomistic dynamics" *Nat. Commun.* **14**, 579 (2023)
- Batzner, S. et al. "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials" *Nat. Commun.* **13**, 2453 (2022)

**Extended Lagrangian dynamics:**
- Niklasson, A.M.N. "Extended Born-Oppenheimer Molecular Dynamics" *Phys. Rev. Lett.* **100**, 123004 (2008)

---

## Citation

If you use AURORA in your research, please cite this repository alongside the eFF, eReaxFF, and ReaxFF references above.
