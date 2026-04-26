# AURORA

**Anisotropic Ultrafast Reactive Orbital-resolved ReaxFF Architecture**

A hybrid engine that extends the ReaxFF bond-order framework with explicit anisotropic electrons and E(3)-equivariant ML for non-adiabatic dynamics and plasmonics in 2D metals (example use case).

---

## Overview

AURORA couples three layers into a single differentiable energy function:

| Layer | What it does |
|---|---|
| **ReaxFF host lattice** | Reactive bond-order force field (poten.f, van Duin) with ACKS2 charge equilibration |
| **Active electron space** | Explicit semiclassical wavepackets — centres, widths, and l≤2 anisotropic shape coefficients |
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

$$E_\text{total} = E_\text{ReaxFF}(R, Q) + E_\text{couple}(R, Q, x, s) + E_\text{Pauli}(x, s, c_{lm})$$

| Term | Module | Physics |
|---|---|---|
| $E_\text{ReaxFF}$ | `AuroraHostLattice` | Bond-order + vdW + ACKS2 Coulomb on nuclei |
| $E_\text{couple}$ | `AuroraCoupler` | Core–electron + electron–electron shielded Coulomb + core-penetration penalty |
| $E_\text{Pauli}$ | `AuroraMLPauliPredictor` | E(3)-equivariant pairwise ML repulsion between wavepackets |

### Data flow (one energy evaluation)

```
A.  x, log_s          →  coupler.external_potential(R, x)     →  V_ext  [N_core]
B.  R, V_ext          →  host.forward_ext(R, V_ext)           →  E_ReaxFF,  Q_core
C.  R, Q_core, x, s   →  coupler(R, Q_core, x, s)            →  E_couple
D.  x, log_s, c_lm   →  ml_pauli(x, log_s, c_lm, spin)      →  E_Pauli
E.  E_total = sum  →  torch.autograd.grad  →  forces on R, x, log_s, c_lm
```

The circular dependency (electrons polarise lattice; lattice constrains electrons) is resolved differentiably: `torch.linalg.solve` inside the ACKS2 charge solve means `∂E/∂x` captures lattice back-reaction without an outer loop.

---

## Component details

### 1. Active space — `AuroraActiveSpace`

Each electron is a semiclassical wavepacket:

$$\psi_\alpha(\mathbf{r}) \propto e^{-|\mathbf{r} - \mathbf{x}_\alpha|^2 / s_\alpha^2} \sum_{l=0}^{2} \sum_{m=-l}^{l} c_{lm}^{(\alpha)} Y_{lm}(\hat{\mathbf{r}} - \hat{\mathbf{x}}_\alpha)$$

Degrees of freedom propagated by the Extended Lagrangian:

| DoF | Shape | Meaning |
|---|---|---|
| `x` | `[Ne, 3]` | Wavepacket centres (Å) |
| `log_s` | `[Ne]` | Log-width; `s = exp(log_s) > 0` always |
| `c_lm` | `[Ne, 9]` | Shape coefficients for l=0,1,2 (s, p, d) |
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
- **V_ext coupling**: `χ_eff[i] = χ[i] + V_ext[i]` — electron wavepackets polarise the ACKS2 charges

All parameters are `nn.Parameter`; dense N×N bond-order matrix (suitable for N ≤ ~400 atoms).

### 3. Coupler — `AuroraCoupler`

Electrostatic coupling between nuclear cores and electron wavepackets using shielded Coulomb:

$$r_\text{shield}(r;\, \gamma) = (r^3 + \gamma^{-3})^{1/3}$$

- `E_ce` — core–electron attraction
- `E_ee` — electron–electron repulsion  
- `E_core` — Pauli core-penetration penalty preventing wavepacket collapse onto nuclei

### 4. ML Pauli predictor — `AuroraMLPauliPredictor`

Allegro-style strictly pairwise equivariant network (no message passing):

1. **Overlap factor** $f_{ij} = (1 + r^2/(s_i^2+s_j^2))^{-3}$
2. **Spherical harmonics** $Y_{ij} = Y_{lm}(\hat{\mathbf{r}}_{ij})$ via e3nn
3. **FCTP** — FullyConnectedTensorProduct couples wavepacket shape $c_j$ with geometry $Y_{ij}$ under Clebsch–Gordan coefficients → 9 rotation-invariant scalars
4. **Spin segregation** — separate channels for same-spin (Fermi hole) and opposite-spin pairs
5. **MLP** — 20-feature input (9 + 9 + s_i + s_j) → scalar energy per pair
6. **Physical envelope** $E_\text{Pauli} = f_{ij} \cdot \text{softplus}(E_\text{ML}) \cdot e^{-\alpha r}$: positive-definite, short-ranged, asymptotically zero

### 5. Dynamics — `AuroraDynamics`

Extended Lagrangian Velocity Verlet (Niklasson 2011 / Herbert 2004). All DoF — nuclear $R$ and fictitious electron $x, \log s, c_{lm}$ — are propagated simultaneously with their respective masses. No SCF iterations; fictitious masses are chosen small so electrons adiabatically follow nuclei.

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

# Read a BGF structure file
rec = AuroraIO.read_bgf('structure.bgf')
R   = torch.tensor(rec.R)

# Write a BGF
AuroraIO.write_bgf('out.bgf', R, rec.elements)

# Append a trajectory frame
AuroraIO.write_traj('traj.xyz', R, rec.elements, step=0, E_total=-123.4)

# Log energies to CSV
AuroraIO.log_results('energies.csv', step=0,
                     E_reaxff=-17.5, E_couple=570.5, E_pauli=0.02, E_total=553.0)
```

---

## File map

```
AURORA/
├── aurora_active_space.py   AuroraActiveSpace    — wavepacket DoF
├── aurora_host_lattice.py   AuroraHostLattice    — ReaxFF + ACKS2 + V_ext
├── aurora_coupler.py        AuroraCoupler        — core–electron electrostatics
├── aurora_ml_pauli.py       AuroraMLPauliPredictor — equivariant ML Pauli
├── aurora_dynamics.py       AuroraDynamics       — Extended Lagrangian VV
├── aurora_net.py            AURORA               — master module + checkpointing
└── aurora_io.py             AuroraIO             — BGF / XYZ / CSV I/O
```

---

## References

- van Duin et al., *J. Phys. Chem. A* **105** 9396 (2001) — ReaxFF
- Verstraelen et al., *Phys. Rev. B* **85** 144104 (2012) — ACKS2
- Musaelian et al., *Nat. Commun.* **14** 579 (2023) — Allegro pairwise equivariant descriptors
- Batzner et al., *Nat. Commun.* **13** 2453 (2022) — NequIP equivariant GNN
- Glick et al., *J. Chem. Theory Comput.* **20** 1 (2024) — AP-Net ML exchange repulsion
- Niklasson, *Phys. Rev. Lett.* **100** 123004 (2008) — Extended Lagrangian Born–Oppenheimer MD

---

## Citation

If you use AURORA in your research, please cite this repository and the ReaxFF / ACKS2 / Allegro references above.
