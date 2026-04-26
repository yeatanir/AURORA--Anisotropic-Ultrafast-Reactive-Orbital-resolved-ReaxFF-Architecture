# AURORA

**Anisotropic Ultrafast Reactive Orbital-resolved ReaxFF Architecture**

A hybrid engine that extends the ReaxFF bond-order framework with explicit anisotropic electrons and E(3)-equivariant ML for non-adiabatic dynamics and plasmonics in 2D metals (example use case).

---

## Theoretical lineage

AURORA sits at the intersection of three prior frameworks. Understanding its design requires understanding all three.

### eFF — electron Force Field (Su & Goddard, 2007–2009)

eFF introduced the core idea that makes AURORA possible: treat electrons not quantum-mechanically but as **semiclassical Gaussian wavepackets** whose centres and widths are dynamical variables propagated alongside nuclei by Newton's equations of motion.

Each electron $\alpha$ is described by:

$$\psi_\alpha(\mathbf{r}) \propto \exp\!\left(-\frac{|\mathbf{r} - \mathbf{x}_\alpha|^2}{s_\alpha^2}\right)$$

where $\mathbf{x}_\alpha$ (centre) and $s_\alpha$ (width) are the classical degrees of freedom. The total energy contains:

- **Kinetic pressure** — from the uncertainty principle: $E_\text{kin} \propto 1/s^2$
- **Electrostatics** — nucleus–electron + electron–electron Coulomb
- **Pauli repulsion** — an analytic, spin-dependent term derived from the overlap of same-spin wavepackets

eFF was demonstrated on warm dense matter, H plasma, and high-energy electron dynamics where Born–Oppenheimer breaks down completely. Its key strength is that non-adiabatic electron dynamics are *free* — electrons simply follow their classical equations with no SCF overhead.

> Su, J.T.; Goddard, W.A. III *Phys. Rev. Lett.* **99**, 185003 (2007)  
> Su, J.T.; Goddard, W.A. III *J. Chem. Phys.* **131**, 244501 (2009)

**AURORA inherits from eFF:** the wavepacket DoF $(x, s)$, the electron kinetic pressure, the shielded Coulomb coupling, and the Extended Lagrangian propagation strategy.  
**AURORA departs from eFF:** eFF uses only isotropic Gaussians. For d-band metals (Au, Ag), plasmon modes and bonding are inherently anisotropic. AURORA replaces the isotropic $s_\alpha$ with a full set of $l \leq 2$ shape coefficients $c_{lm}^{(\alpha)}$ (9 DoF per electron: s, p, d symmetry), and replaces the analytic Pauli term with an E(3)-equivariant ML network that can learn the angular dependence of exchange repulsion that eFF's closed-form expression cannot capture.

---

### eReaxFF — electron ReaxFF (Islam, van Duin et al., 2016)

eReaxFF fused the eFF wavepacket electrons directly into the ReaxFF reactive bond-order framework, creating the first engine where **explicit electrons and reactive bonds coexist in the same simulation**. It couples the two through:

- An electron–nuclear Coulomb term evaluated on the ReaxFF EEM charge equilibration grid
- A modified Pauli repulsion calibrated to eFF conventions
- The standard ReaxFF bond-order terms for the nuclear subsystem

eReaxFF demonstrated electron transfer in metal/oxide interfaces, charge localization during fracture, and plasmon-assisted chemistry — precisely the physics AURORA targets.

> Islam, M.M.; Kolesov, G.; Verstraelen, T.; Kaxiras, E.; van Duin, A.C.T.  
> *J. Chem. Theory Comput.* **12**, 3463–3472 (2016)

**AURORA inherits from eReaxFF:** the fundamental architecture — a reactive ReaxFF host lattice coupled bidirectionally to explicit wavepacket electrons; V_ext from electrons shifting the charge equilibration; and the BGF file format for input/output.  
**AURORA departs from eReaxFF:** (1) The nuclear subsystem uses the full analytic poten.f ReaxFF with ACKS2 charge equilibration (Verstraelen 2012) instead of EEM. (2) The Pauli repulsion between anisotropic wavepackets is replaced by an E(3)-equivariant ML predictor, which is rotationally invariant by construction and can learn the d-orbital angular structure relevant to noble metals. (3) All parameters are differentiable PyTorch `nn.Parameter` objects — the entire energy surface is trainable end-to-end against DFT.

---

### Position of AURORA

```
eFF (2007)                     eReaxFF (2016)                  AURORA
──────────────                 ──────────────                  ──────
Isotropic Gaussian             Isotropic Gaussian              Anisotropic l≤2
wavepackets                    wavepackets                     (s, p, d) wavepackets
                               +
Analytic Pauli                 ReaxFF bond-order               Full poten.f ReaxFF
(closed form)                  (nuclear subsystem)             + ACKS2 charges
                               +
Simple Coulomb                 EEM charge equil.               E(3)-equivariant
                                                               ML Pauli (e3nn FCTP)
                                                               +
Newtonian dynamics             Newtonian dynamics              Extended Lagrangian
                                                               (Niklasson 2008)
                                                               +
Fixed parameters               Fixed parameters                End-to-end trainable
                                                               (all params nn.Parameter)
```

---

## Overview

AURORA couples three layers into a single differentiable energy function:

| Layer | What it does |
|---|---|
| **ReaxFF host lattice** | Reactive bond-order force field (poten.f, van Duin) with ACKS2 charge equilibration |
| **Active electron space** | Explicit semiclassical wavepackets (eFF lineage) — centres, widths, and l≤2 anisotropic shape coefficients |
| **E(3)-equivariant ML** | Pairwise Pauli repulsion between anisotropic wavepackets via e3nn FullyConnectedTensorProduct |

The intended target is noble-metal adlayers (Au, Ag) on polar substrates (SiC, epitaxial graphene) where plasmon-phonon coupling and non-adiabatic charge transfer make ground-state Born–Oppenheimer dynamics insufficient.

---

## Architecture

```
aurora_active_space.py    Component 1 — AuroraActiveSpace
aurora_host_lattice.py    Component 2 — AuroraHostLattice
aurora_coupler.py         Component 3 — AuroraCoupler
aurora_ml_pauli.py        Component 4 — AuroraMLPauliPredictor
aurora_dynamics.py        Component 5 — AuroraDynamics
aurora_net.py             Orchestration — AURORA (master nn.Module)
aurora_io.py              I/O — BGF parser, extended-XYZ writer, CSV logger
```

### Energy decomposition

$$E_\text{total} = \underbrace{E_\text{ReaxFF}(R, Q)}_{\text{AuroraHostLattice}} + \underbrace{E_\text{couple}(R, Q, x, s)}_{\text{AuroraCoupler}} + \underbrace{E_\text{Pauli}(x, s, c_{lm})}_{\text{AuroraMLPauliPredictor}}$$

| Term | Module | Physics |
|---|---|---|
| $E_\text{ReaxFF}$ | `AuroraHostLattice` | Bond-order + vdW + ACKS2 Coulomb on nuclei |
| $E_\text{couple}$ | `AuroraCoupler` | Core–electron + electron–electron shielded Coulomb + core-penetration penalty (eFF/eReaxFF convention) |
| $E_\text{Pauli}$ | `AuroraMLPauliPredictor` | E(3)-equivariant pairwise ML repulsion between anisotropic wavepackets |

### Data flow (one energy evaluation)

```
A.  x, log_s          →  coupler.external_potential(R, x)     →  V_ext  [N_core]
B.  R, V_ext          →  host.forward_ext(R, V_ext)           →  E_ReaxFF,  Q_core
C.  R, Q_core, x, s   →  coupler(R, Q_core, x, s)            →  E_couple
D.  x, log_s, c_lm   →  ml_pauli(x, log_s, c_lm, spin)      →  E_Pauli
E.  E_total = sum  →  torch.autograd.grad  →  forces on R, x, log_s, c_lm
```

The circular dependency (electrons polarise lattice; lattice constrains electrons) is resolved differentiably: `torch.linalg.solve` inside the ACKS2 charge solve means `∂E/∂x` captures lattice back-reaction without an outer SCF loop.

---

## Component details

### 1. Active space — `AuroraActiveSpace`

Each electron is an anisotropic semiclassical wavepacket (extending the isotropic eFF ansatz to l≤2):

$$\psi_\alpha(\mathbf{r}) \propto e^{-|\mathbf{r} - \mathbf{x}_\alpha|^2 / s_\alpha^2} \sum_{l=0}^{2} \sum_{m=-l}^{l} c_{lm}^{(\alpha)} Y_{lm}(\hat{\mathbf{r}} - \hat{\mathbf{x}}_\alpha)$$

For $l=0$ only ($c_{lm} = \delta_{l0}$) this reduces to the original isotropic eFF Gaussian. The $l=1,2$ terms capture p and d orbital anisotropy relevant to Au/Ag d-band electrons and surface plasmons.

Degrees of freedom propagated by the Extended Lagrangian:

| DoF | Shape | Meaning |
|---|---|---|
| `x` | `[Ne, 3]` | Wavepacket centres (Å) — eFF $\mathbf{x}_\alpha$ |
| `log_s` | `[Ne]` | Log-width; `s = exp(log_s) > 0` always — eFF $s_\alpha$ |
| `c_lm` | `[Ne, 9]` | Shape coefficients for l=0,1,2 (s, p, d) — AURORA extension |
| `spin` | `[Ne]` | ±1 fixed at construction, not trained |

### 2. Host lattice — `AuroraHostLattice`

Pure PyTorch reimplementation of van Duin's `poten.f`, subroutine by subroutine:

| Subroutine | Source | Energy |
|---|---|---|
| `srtbon1` | reac.f L4902 | Raw bond orders from distances |
| `boncor` | poten.f L145 | BO correction (over-coord + 1–3 bonds) |
| `covbon` | poten.f L488 | $E_\text{bond}$ — σ Morse + π/π₂ linear |
| `lonpar` | poten.f L392 | $E_\text{lp}$ — lone pair penalty |
| `ovcor` | poten.f L731 | $E_\text{over}$ + $E_\text{under}$ |
| `valang` | poten.f L1288 | $E_\text{ang}$ + $E_\text{pen}$ + $E_\text{coa}$ |
| `nonbonnoinS` | poten.f L2276 | $E_\text{vdW}$ (shielded Morse) + Coulomb |
| `charges` | reac.f L2844 | EEM charge equilibration (ncha=3) |

**Extensions over vanilla poten.f:**

- **ACKS2** (Verstraelen 2012, PRB 85 144104): kinetic screening added to the EEM matrix
  ```
  A_ij -= λ · bsoft(r_ij),    bsoft(r) = relu(1 − r/r_c)³
  A_ii += λ · Σ_j bsoft(r_ij)
  ```
- **V_ext coupling** (eReaxFF convention): `χ_eff[i] = χ[i] + V_ext[i]` — electron wavepackets polarise the ACKS2 charges through an external potential computed by `AuroraCoupler`

All parameters are `nn.Parameter`; dense N×N bond-order matrix (suitable for N ≤ ~400 atoms).

### 3. Coupler — `AuroraCoupler`

Electrostatic coupling between nuclear cores and electron wavepackets. Follows the eReaxFF coupling convention with shielded Coulomb distances to prevent polarisation catastrophe:

$$r_\text{shield}(r;\, \gamma) = (r^3 + \gamma^{-3})^{1/3}$$

| Term | Physics |
|---|---|
| `E_ce` | Core–electron attraction $\sum_{I,\alpha} Q_I q_e / r_\text{shield}(R_I, x_\alpha)$ |
| `E_ee` | Electron–electron repulsion $\sum_{\alpha < \beta} q_e^2 / r_\text{shield}(x_\alpha, x_\beta)$ |
| `E_core` | Pauli core-penetration penalty — prevents wavepackets collapsing onto nuclei (replaces the eFF kinetic-energy divergence term for metals) |

`external_potential(R, x)` computes $V_\text{ext}[I] = \partial E_{ce}/\partial Q_I$ — the potential at each nuclear site due to the electron wavepackets — passed directly into the ACKS2 charge solve.

### 4. ML Pauli predictor — `AuroraMLPauliPredictor`

eFF and eReaxFF use a closed-form analytic expression for Pauli repulsion between isotropic Gaussians. This works because the exchange integral of two s-type Gaussians has an exact form. For anisotropic $l \leq 2$ wavepackets, no such closed form exists — the exchange integral couples all $c_{lm}$ components through Clebsch–Gordan coefficients in a way that is expensive to evaluate exactly.

AURORA replaces the analytic Pauli term with an **Allegro-style strictly pairwise E(3)-equivariant network** (no message passing):

1. **Overlap factor** $f_{ij} = (1 + r^2/(s_i^2+s_j^2))^{-3}$ — Gaussian wavepacket overlap (direct eFF analog)
2. **Spherical harmonics** $Y_{ij} = Y_{lm}(\hat{\mathbf{r}}_{ij})$ — geometry of the inter-electron vector via e3nn
3. **FCTP** — `FullyConnectedTensorProduct` couples wavepacket shape $c_j$ with geometry $Y_{ij}$ under Clebsch–Gordan coefficients → 9 rotation-invariant scalars
4. **Spin segregation** — separate channels for same-spin (Fermi hole, strong Pauli) and opposite-spin pairs
5. **MLP** — 20-feature input (9 + 9 + $s_i$ + $s_j$) → scalar energy per pair
6. **Physical envelope** $E_\text{Pauli} = f_{ij} \cdot \text{Softplus}(E_\text{ML}) \cdot e^{-\alpha r}$: positive-definite, short-ranged, asymptotically zero

Equivariance: under any rotation $\mathcal{R} \in SO(3)$, both $c_{lm}$ and $Y_{lm}(\hat{r})$ transform as rank-$l$ tensors; the FCTP contracts them to l=0 → the output is a rotation invariant by construction, no data augmentation required.

### 5. Dynamics — `AuroraDynamics`

Extended Lagrangian Velocity Verlet (Niklasson 2008). All DoF — nuclear $R$ and fictitious electron $\mathbf{x}, \log s, c_{lm}$ — are propagated simultaneously:

$$\mathcal{L} = \tfrac{1}{2}\sum_I M_I \dot{R}_I^2 + \tfrac{1}{2}\mu_x \sum_\alpha \dot{x}_\alpha^2 + \tfrac{1}{2}\mu_s \sum_\alpha \dot{s}_\alpha^2 + \tfrac{1}{2}\mu_c \sum_{\alpha,lm} \dot{c}_{lm,\alpha}^2 - E_\text{total}$$

The fictitious masses $(\mu_x, \mu_s, \mu_c) \ll M_I$ ensure the electron oscillation period is much shorter than the nuclear period, so electrons adiabatically follow the nuclei with no SCF iterations. Forces on all DoF are computed by a single `torch.autograd.grad` call through the full differentiable graph.

---

## Installation

```bash
# Python ≥ 3.10, PyTorch ≥ 2.0
pip install torch e3nn
```

Tested with: `torch 2.10.0`, `e3nn 0.6.0`.

---

## Quick start

```python
import torch
from aurora_active_space import AuroraActiveSpace
from aurora_host_lattice import AuroraHostLattice
from aurora_net          import AURORA

N, Ne, n_elem = 4, 4, 1   # 4 Au atoms, 4 explicit electrons, 1 element type

atom_types     = torch.zeros(N,      dtype=torch.long)
ovc_map        = torch.zeros(n_elem, n_elem, dtype=torch.bool)  # metals: bypass boncor
v13cor_map     = torch.zeros(n_elem, n_elem, dtype=torch.bool)
has_pi_map     = torch.zeros(n_elem, n_elem, dtype=torch.bool)
has_pi2_map    = torch.zeros(n_elem, n_elem, dtype=torch.bool)
heavy_mask     = torch.ones(N,       dtype=torch.bool)           # Au: heavy atom

active = AuroraActiveSpace(num_electrons=Ne)
host   = AuroraHostLattice(
    n_elem=n_elem, atom_types=atom_types,
    ovc_map=ovc_map, v13cor_map=v13cor_map,
    has_pi_map=has_pi_map, has_pi2_map=has_pi2_map,
    heavy_mask=heavy_mask,
    valp1_neg_mask=torch.zeros(N, dtype=torch.bool),
)
model = AURORA(active=active, host=host)

R = torch.tensor([[0.0,0.0,0.0],[2.88,0.0,0.0],
                  [0.0,2.88,0.0],[2.88,2.88,0.0]], requires_grad=True)

E, breakdown = model.forward(R)
forces = torch.autograd.grad(E, R)[0]
print(f"E = {E.item():.3f} kcal/mol")
print(breakdown)
```

### Run MD

```python
masses = torch.full((N,), 196.97)   # Au atomic mass (amu)
dyn = model.make_dynamics(R, masses, mu_x=1.0, mu_s=0.1, mu_c=0.1, dt=0.5)
dyn.run(n_steps=1000, output_every=10, traj_file='traj.xyz')
```

### I/O

```python
from aurora_io import AuroraIO

rec = AuroraIO.read_bgf('structure.bgf')       # BGF format (reac.f convention)
R   = torch.tensor(rec.R)

AuroraIO.write_bgf('out.bgf', R, rec.elements)
AuroraIO.write_traj('traj.xyz', R, rec.elements, step=0, E_total=-123.4)
AuroraIO.log_results('energies.csv', step=0,
                     E_reaxff=-17.5, E_couple=570.5, E_pauli=0.02, E_total=553.0)
```

---

## File map

```
AURORA/
├── aurora_active_space.py   AuroraActiveSpace       — anisotropic wavepacket DoF (eFF lineage)
├── aurora_host_lattice.py   AuroraHostLattice       — ReaxFF poten.f + ACKS2 + V_ext
├── aurora_coupler.py        AuroraCoupler           — core–electron electrostatics (eReaxFF convention)
├── aurora_ml_pauli.py       AuroraMLPauliPredictor  — equivariant ML Pauli (replaces eFF analytic term)
├── aurora_dynamics.py       AuroraDynamics          — Extended Lagrangian Velocity Verlet
├── aurora_net.py            AURORA                  — master module + checkpointing
└── aurora_io.py             AuroraIO                — BGF / XYZ / CSV I/O
```

---

## References

**Foundational — eFF (direct ancestor of the active space and dynamics):**
- Su, J.T.; Goddard, W.A. III "Excited Electron Dynamics Modeling of Warm Dense Matter" *Phys. Rev. Lett.* **99**, 185003 (2007)
- Su, J.T.; Goddard, W.A. III "The dynamics of highly excited electronic systems: Applications of the electron force field" *J. Chem. Phys.* **131**, 244501 (2009)

**Foundational — eReaxFF (direct ancestor of the ReaxFF–electron coupling):**
- Islam, M.M.; Kolesov, G.; Verstraelen, T.; Kaxiras, E.; van Duin, A.C.T. "eReaxFF: A Pseudoclassical Treatment of Explicit Electrons within Reactive Force Field Simulations" *J. Chem. Theory Comput.* **12**, 3463–3472 (2016)

**ReaxFF:**
- van Duin, A.C.T. et al. "ReaxFF: A Reactive Force Field for Hydrocarbons" *J. Phys. Chem. A* **105**, 9396–9409 (2001)

**ACKS2 charge equilibration:**
- Verstraelen, T. et al. "ACKS2: Atom-condensed Kohn-Sham DFT approximated to second order" *Phys. Rev. B* **85**, 144104 (2012)

**E(3)-equivariant ML:**
- Musaelian, A. et al. "Learning local equivariant representations for large-scale atomistic dynamics" *Nat. Commun.* **14**, 579 (2023) — Allegro pairwise descriptors
- Batzner, S. et al. "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials" *Nat. Commun.* **13**, 2453 (2022) — NequIP
- Glick, Z.L. et al. "AP-Net: An atomic-pairwise neural network for smooth and transferable interaction potentials" *J. Chem. Theory Comput.* (2024) — component-wise ML exchange repulsion

**Extended Lagrangian dynamics:**
- Niklasson, A.M.N. "Extended Born-Oppenheimer Molecular Dynamics" *Phys. Rev. Lett.* **100**, 123004 (2008)

---

## Citation

If you use AURORA in your research, please cite this repository alongside the eFF, eReaxFF, ReaxFF, ACKS2, and Allegro references listed above.
