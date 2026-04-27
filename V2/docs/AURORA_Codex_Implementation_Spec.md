# AURORA Codex Implementation Spec

## Purpose

Implement a new PyTorch codebase for **AURORA**: a ReaxFF/e-ReaxFF/eFF-rooted explicit-electron reactive force field with anisotropic signed-overlap corrections.

AURORA is **not DFT** and should not be implemented as a density-functional method. It is a force-field-level method that keeps the speed and chemical topology of ReaxFF while replacing atom-centered charge equilibration with explicit semiclassical electron degrees of freedom.

---

## Core design statement

AURORA combines:

1. **ReaxFF host lattice** for bonded nuclear topology:
   - bond order
   - lone-pair stabilization
   - over/undercoordination
   - angle and valence-angle terms
   - van der Waals

2. **eFF/e-ReaxFF-style explicit electrons**:
   - electron centers
   - Gaussian widths
   - spins
   - shielded Coulomb interactions

3. **New AURORA anisotropic signed-overlap functional**:
   - exchange / Pauli repulsion
   - damped electron correlation
   - signed constructive/destructive overlap bonding
   - anisotropic electron-nucleus penetration/bonding

Default AURORA should **not use EEM or ACKS2** as the primary charge model. Explicit electrons carry charge redistribution.

---

## Target file structure

```text
AURORA/
├── aurora_active_space.py
├── aurora_reaxff_lite.py
├── aurora_coulomb.py
├── aurora_overlap.py
├── aurora_valence.py
├── aurora_constraints.py
├── aurora_net.py
├── aurora_dynamics.py
├── aurora_io.py
└── run_aurora_md.py
```

---

## Total energy

Implement:

```math
E_{AURORA}
=
E_{ReaxFF-host}
+
E_{Coul}^{NN,Ne,ee}
+
E_{exchange}
+
E_{corr}
+
E_{signed-bonding}
+
E_{aniso}^{Ne}
+
E_{valence-correction}
+
E_{con}
```

In code:

```python
E_total = (
    E_host
    + E_coul
    + E_exchange
    + E_corr
    + E_signed_bonding
    + E_aniso_ne
    + E_valence_corr
    + E_constraints
)
```

Return a full energy breakdown:

```python
{
    "E_host": float,
    "E_coul": float,
    "E_NN": float,
    "E_Ne": float,
    "E_ee": float,
    "E_exchange": float,
    "E_corr": float,
    "E_signed_bonding": float,
    "E_aniso_ne": float,
    "E_valence_corr": float,
    "E_constraints": float,
    "E_total": float,
}
```

Units:

- distance: Å
- energy: kcal/mol
- charge: elementary charge units `e`
- mass: amu
- time: fs

---

## Charge and carrier model

### Critical design rule

AURORA carriers are **not automatically real valence electrons**.

Do **not** assign explicit carriers for electronic degrees of freedom already represented implicitly by ReaxFF bonded terms. ReaxFF bond order, angle, lone-pair, over/undercoordination, and vdW terms already contain empirical valence chemistry. If AURORA also adds full explicit sigma/pi/lone-pair electrons for ordinary C, Si, O, N, etc., the same chemistry is double counted.

The correct rule is:

```math
N_{carrier}=N_{mobile/polarizable/redox/plasmonic}+N_{excess}-N_{holes}
```

not:

```math
N_{carrier}=N_{valence\ electrons}
```

AURORA carriers are **adaptive charge-density carriers** assigned only to electronic manifolds missing from the ReaxFF host:

- mobile conduction electrons
- injected excess electrons
- holes
- redox electrons
- polarons
- plasmonic collective carriers
- special radical states
- optional explicit metal d/conduction manifolds in a dedicated mode

Ordinary covalent framework bonding remains implicit in ReaxFF by default.

---

### Carrier classes

Implement carriers using explicit metadata. Each carrier has:

```python
carrier = dict(
    owner_atom=int,          # initial host atom index, or -1 for injected/global
    name=str,                # e.g. "conduction", "excess", "redox", "d_band_1"
    charge=float,            # q_alpha, may be -1, +1, or coarse-grained value
    s0=float,                # target width Å
    lmax=int,                # 0, 1, or 2
    loc=float,               # localization strength
    mobile=True,             # whether weak localization / delocalization is allowed
)
```

A carrier may represent one real electron or a coarse-grained electronic manifold. Therefore `q_alpha` is not always `-1`.

```math
q_\alpha=-1 \quad \text{one excess electron}
```

```math
q_\alpha=+1 \quad \text{one hole carrier}
```

```math
q_\alpha=-5 \quad \text{coarse-grained compact metal d-manifold carrier}
```

---

### Default carrier policy

Do not use a universal one-electron-per-atom rule.

| Site / physics | Default AURORA carriers | Reason |
|---|---:|---|
| H, C, Si, O, N, F in ordinary covalent framework | 0 | ReaxFF already models ordinary bonded valence chemistry |
| graphene / pi material without injection | 0 or small global pi carrier pool | avoid double counting pi bonding unless pi dynamics are target |
| radical site | 1 localized radical carrier | missing explicit unpaired electron |
| redox-active site | 1 redox carrier when needed | explicit oxidation/reduction |
| Au/Ag Model A | 1 diffuse conduction carrier per atom | d-band and cohesion implicit; conduction explicit |
| Au/Ag Model B | 2 compact d carriers + 1 diffuse conduction carrier per atom | explicit-manifold mode only |
| Li metal | 1 donor/conduction carrier per Li | metallic/electrode electron mobility |
| Li+ ion | 0 | already ionized; no donor electron |
| injected electron | add one diffuse carrier, q=-1 | charging, battery, plasmonics |
| injected hole | add q=+1 hole carrier or remove electron charge from existing carrier | hole dynamics |

---

### Two supported metal charge modes

#### Model A: neutral pseudoatom + explicit mobile carrier

This is the recommended default for Au/Ag plasmonics and many electrode simulations.

ReaxFF handles neutral metallic cohesion and compact d-electron chemistry implicitly. AURORA explicitly models only mobile conduction charge.

For Au/Ag:

```math
Z_I^{mobile}=+1
```

one carrier per atom:

```math
q_\alpha=-1
```

The remaining ion core plus compact d-electron manifold is a neutral ReaxFF pseudoatom. This avoids double counting metallic bonding.

Use this when studying plasmon-like conduction-carrier motion, injected electron response, metal/electrolyte or metal/semiconductor interfaces, or stable first-generation AURORA simulations.

#### Model B: explicit-manifold mode

This is more ambitious and should be selected explicitly by CLI/config.

For Au:

```math
Z_{Au}^{eff}=+11
```

Use three carriers per Au:

```math
q_1=-5,\quad q_2=-5,\quad q_3=-1
```

Interpretation:

- two compact localized d-manifold carriers
- one diffuse mobile conduction/plasmon carrier

In this mode, the ReaxFF host should be treated more carefully because metallic cohesion and d-electron effects may be partly explicit. Add a config option:

```python
metal_mode = "mobile"      # Model A, default
metal_mode = "explicit"    # Model B
```

Guardrail: if `metal_mode="explicit"`, print a warning that ReaxFF metallic bonding may need reparameterization or reduced weights.

---

### Effective core charge

Do **not** automatically use the full atomic number.

Each atomic core has an effective positive charge used only for the explicit Coulomb problem:

```math
Z_I^{coul}
```

This must match the carrier model.

Examples:

```python
# Model A: mobile-carrier mode
Z_coul = {"Au": 1.0, "Ag": 1.0, "Li_metal": 1.0, "Li+": 1.0}

# Ordinary ReaxFF covalent atoms with no explicit carriers normally have no explicit Coulomb core
# unless a redox / excess carrier coupling is intentionally enabled.
Z_coul.update({"C": 0.0, "Si": 0.0, "O": 0.0, "N": 0.0, "H": 0.0})

# Model B: explicit-manifold mode
Z_coul_explicit = {"Au": 11.0, "Ag": 11.0}
```

Important: `Z_coul` is **not** the same as the ReaxFF element type and not necessarily the formal oxidation state. It is the positive background seen by the explicit AURORA carriers.

---

### Charge neutrality

For the explicit-carrier Coulomb subsystem:

```math
Q_{explicit}=\sum_I Z_I^{coul}+\sum_\alpha q_\alpha
```

For neutral explicit-carrier simulations, require:

```math
Q_{explicit}=0
```

unless the user intentionally simulates charging, applied bias, or injected carriers.

Do not silently violate neutrality.

If `--strict-neutrality` is enabled, fail when:

```python
abs(Z_coul.sum() + q_elec.sum()) > 1e-6
```

If the system is intentionally charged, require:

```bash
--allow-net-charge
```

and print the net explicit charge.

---

### What charge transfer means in AURORA

AURORA does **not** model charge transfer by solving atom-centered EEM/ACKS2 partial charges.

Charge transfer means the explicit carrier density moves, delocalizes, or changes ownership.

Define continuous ownership:

```math
w_{I\alpha}=\frac{\exp(-\kappa r_{I\alpha}^2)\Omega_{I\alpha}}{\sum_J \exp(-\kappa r_{J\alpha}^2)\Omega_{J\alpha}+\epsilon}
```

where:

```math
\Omega_{I\alpha}=softplus\left(1+b_s c_\alpha^{(0)}+b_pP_{I\alpha}+b_dD_{I\alpha}\right)
```

```math
P_{I\alpha}=c_\alpha^{(1)}\cdot \hat r_{I\alpha}
```

```math
D_{I\alpha}=\hat r_{I\alpha}^{T}C_\alpha^{(2)}\hat r_{I\alpha}
```

Then the carrier-derived effective atomic charge for analysis is:

```math
Q_I^{eff}=Z_I^{coul}+\sum_\alpha q_\alpha w_{I\alpha}
```

This `Q_I_eff` is an **analysis observable** and optional input to valence correction. It is not an EEM variable and should not create another electrostatic model.

Partial charge transfer occurs naturally. If a carrier with `q=-1` has:

```math
w_{A\alpha}=0.7,\quad w_{B\alpha}=0.3
```

then it contributes:

```math
-0.7e \text{ to A},\quad -0.3e \text{ to B}
```

If a coarse-grained carrier has `q=-5` and is shared 60/40:

```math
-3e \text{ to A},\quad -2e \text{ to B}
```

Full charge transfer is just the smooth limit:

```math
w_{A\alpha}:1\rightarrow0,\quad w_{B\alpha}:0\rightarrow1
```

No discontinuous charge jump is needed.

---

### Carrier initialization rules

Implement `initialize_carriers(elements, R, carrier_config, mode)`.

Required modes:

```text
auto-mobile      # default: ReaxFF implicit covalent electrons; explicit mobile/redox/injected only
metal-explicit   # explicit d + conduction carriers for Au/Ag
custom-json      # read carrier definitions from a JSON/YAML config
full-valence-debug # only for debugging, never default
```

Default `auto-mobile` behavior:

- C/Si/O/N/H/F ordinary framework atoms: no carriers
- Au/Ag: one diffuse conduction carrier per atom, q=-1, Z_coul=+1
- Li metal: one donor carrier per Li, q=-1, Z_coul=+1
- Li+: no carrier, Z_coul=+1 if it should interact electrostatically with carriers
- injected electron: add global diffuse carrier q=-1
- hole: add q=+1 carrier or remove charge from selected carrier, depending on config

Initialization positions:

- localized carrier: near its owner atom with small random displacement
- diffuse conduction carrier: near owner atom but larger width and weak localization
- injected carrier: user-specified region, random surface placement, or center of mass

Guardrail: never infer full valence carriers for all atoms unless `--carrier-mode full-valence-debug` is explicitly requested.

## Shielded Coulomb

Use shielded Coulomb, not bare Coulomb.

```math
r_{sh}(r;\gamma) = (r^3 + \gamma^{-3})^{1/3}
```

or:

```math
r_{sh}(r;\gamma) = (r^3 + \gamma)^{1/3}
```

Pick one convention, document it, and use it consistently.

Coulomb energy:

```math
E_{Coul}=E_{NN}+E_{Ne}+E_{ee}
```

```math
E_{NN}
=
\frac{K}{2}\sum_{I\neq J}
\frac{Z_I Z_J}{r_{sh}^{NN}(R_I,R_J)}
```

```math
E_{Ne}
=
K\sum_{I,\alpha}
\frac{Z_I q_\alpha}{r_{sh}^{Ne}(R_I,x_\alpha)}
```

```math
E_{ee}
=
\frac{K}{2}\sum_{\alpha\neq\beta}
\frac{q_\alpha q_\beta}{r_{sh}^{ee}(x_\alpha,x_\beta)}
```

with:

```python
K = 332.063
```

Because `q_alpha = -1`, electron-nucleus Coulomb is attractive:

```math
Z_I q_\alpha < 0
```

Electron-electron Coulomb is repulsive:

```math
q_\alpha q_\beta > 0
```

Nucleus-nucleus Coulomb is repulsive:

```math
Z_I Z_J > 0
```

### Inner wall

Add a core-penetration wall to prevent electron collapse:

```math
E_{wall}^{Ne}
=
\sum_{I,\alpha}
A_{wall,Z_I}
\exp\left[
-\frac{B_{wall,Z_I} r_{I\alpha}^2}
{s_\alpha^2+s_{core,I}^2}
\right]
```

This wall is separate from Coulomb and should be reported in the Coulomb breakdown.

---

## What charge transfer means in AURORA

AURORA does **not** model charge transfer by changing atom-centered partial charges with EEM.

Instead, charge transfer is represented by the **motion and redistribution of explicit electron wavepackets**.

For atom `I`, define continuous electron ownership:

```math
w_{I\alpha}
=
\frac{
\exp(-\kappa r_{I\alpha}^2)\Omega_{I\alpha}
}{
\sum_J \exp(-\kappa r_{J\alpha}^2)\Omega_{J\alpha}+\epsilon
}
```

where `Omega` is an anisotropic alignment factor:

```math
\Omega_{I\alpha}
=
softplus\left(
1+b_s c_\alpha^{(0)} + b_p P_{I\alpha}+b_d D_{I\alpha}
\right)
```

with:

```math
P_{I\alpha}=c_\alpha^{(1)}\cdot \hat r_{I\alpha}
```

```math
D_{I\alpha}=\hat r_{I\alpha}^T C_\alpha^{(2)}\hat r_{I\alpha}
```

The electron population on atom `I` is:

```math
n_I^e = \sum_\alpha (-q_\alpha) w_{I\alpha}
```

For normal electrons where `q_alpha=-1`:

```math
n_I^e = \sum_\alpha w_{I\alpha}
```

The net effective atomic charge for analysis is:

```math
Q_I^{eff}=Z_I^{eff}+\sum_\alpha q_\alpha w_{I\alpha}
```

For electrons:

```math
Q_I^{eff}=Z_I^{eff}-n_I^e
```

This `Q_I_eff` is an **analysis observable**, not a new EEM charge variable.

### Partial charge transfer

Partial charge transfer occurs naturally when an electron wavepacket is shared across atoms.

Example:

```math
w_{A\alpha}=0.7,
\quad
w_{B\alpha}=0.3
```

For one electron:

```math
q_\alpha=-1
```

Then the electron contributes:

```math
-0.7e
```

to atom A and:

```math
-0.3e
```

to atom B.

So AURORA can represent fractional charge transfer without EEM because the electron is delocalized through the ownership weights.

### Full charge transfer

If an electron moves from atom A to atom B during dynamics, then:

```math
w_{A\alpha}: 1 \rightarrow 0
```

```math
w_{B\alpha}: 0 \rightarrow 1
```

The effective charges change smoothly:

```math
Q_A^{eff}: Z_A-1 \rightarrow Z_A
```

```math
Q_B^{eff}: Z_B \rightarrow Z_B-1
```

No discrete charge jump is needed.

---

## ReaxFF-lite host

Carve `ReaxFFLiteHost` from the full `AuroraHostLattice`.

Keep:

```math
E_{host}=E_{bond}+E_{lp}+E_{ov/under}+E_{angle}+E_{vdW}
```

Disable by default:

```math
E_{EEM},\quad E_{ACKS2},\quad E_{ReaxFF-Coulomb}
```

Expose:

```python
E_host, host_info = host.forward_lite(R, valence_shift=None, debug=False)
```

The host must return bond-order diagnostics:

```python
host_info = {
    "bo_s": bo_s,
    "bo_p": bo_p,
    "bo_p2": bo_p2,
    "bo_full": bo_full,
    "bo_mask": bo_mask,
    "abo": abo,
    "vlp": vlp,
    "E_bond": E_bond,
    "E_lp": E_lp,
    "E_ovcor": E_ovcor,
    "E_angle": E_angle,
    "E_vdW": E_vdW,
}
```

---

## Valence correction

Use ReaxFF valence logic. Do not invent a separate unrelated valence potential.

Electron population shifts effective valence in the over/undercoordination channel:

```math
\Delta Val_I
=
\lambda_{Z_I}\sum_\alpha q_\alpha w_{I\alpha}
```

Then:

```math
Val_I^{eff}=Val_I^0+\Delta Val_I
```

In code, inside the over/undercoordination term, replace:

```python
aval = self.aval[at]
```

with:

```python
aval_eff = self.aval[at] + valence_shift
```

Use this only in over/undercoordination and related valence-deficiency logic.

Do not alter raw bond order directly.

Add optional penalty:

```math
E_{valence-correction}=k_{val}\sum_I (\Delta Val_I)^2
```

---

## Anisotropic signed overlap

For electron-electron pairs:

```math
S_{\alpha\beta}
=
\exp\left[-\frac{r_{\alpha\beta}^2}{s_\alpha^2+s_\beta^2}\right]
f_{cut}(r_{\alpha\beta})
```

```math
O_{\alpha\beta}
=
S_{\alpha\beta}
\left[
 w_s c_\alpha^{(0)}c_\beta^{(0)}
+w_p P_\alpha P_\beta
+w_d D_\alpha D_\beta
+w_{pd}(P_\alpha D_\beta+P_\beta D_\alpha)
\right]
```

Exchange:

```math
E_{exchange}
=
\sum_{\alpha<\beta}A_{\sigma_\alpha\sigma_\beta}O_{\alpha\beta}^2
```

Correlation:

```math
E_{corr}
=
-
\sum_{\alpha<\beta}
C_{\sigma_\alpha\sigma_\beta}O_{\alpha\beta}^2
\left[
1-\exp\left(-\frac{r_{\alpha\beta}^2}{\ell_c^2}\right)
\right]
```

Signed bonding/interference:

```math
E_{signed-bonding}
=
-
\sum_{\alpha<\beta}
B_{\sigma_\alpha\sigma_\beta}O_{\alpha\beta}
```

Initialize `B` small or zero.

---

## Electron-nucleus anisotropic overlap

```math
S_{I\alpha}
=
\exp\left[-\frac{r_{I\alpha}^2}{s_\alpha^2+s_{core,I}^2}\right]
f_{cut}(r_{I\alpha})
```

```math
O_{I\alpha}^{Ne}
=
S_{I\alpha}
\left[
 u_s c_\alpha^{(0)}+u_pP_{I\alpha}+u_dD_{I\alpha}
\right]
```

```math
E_{aniso}^{Ne}
=
-
\sum_{I,\alpha}
B_{Z_I}^{Ne}O_{I\alpha}^{Ne}
```

This is a short-range directional bonding/penetration correction, not long-range Coulomb.

---

## Constraints

Implement:

```math
E_s=\sum_\alpha k_s(s_\alpha-s_{0,\alpha})^2
```

```math
E_c=
 k_0\sum_\alpha(c_\alpha^{(0)}-1)^2
+k_1\sum_\alpha\|c_\alpha^{(1)}\|^2
+k_2\sum_\alpha\|C_\alpha^{(2)}\|_F^2
```

```math
E_{loc}=\sum_{I,\alpha}w_{I\alpha}k_{loc,Z_I}r_{I\alpha}^2
```

Avoid hard nearest-neighbor assignments.

---

## Dynamics

Implement two propagators.

### Extended-Lagrangian MD

Propagate:

```python
R
active.x
active.log_s
active.c0
active.c1
active.C2_raw
```

with Velocity Verlet.

Use:

```python
FORCE_TO_ACCEL = 0.04184
```

Recommended defaults:

```python
dt = 0.1  # fs
mu_x = 1.0
mu_s = 0.1
mu_c0 = 0.1
mu_c1 = 0.1
mu_C2 = 0.1
```

### Relaxed-electron MM / BO-like propagation

At each nuclear step:

1. freeze nuclei
2. minimize electron variables for `n_inner` steps
3. propagate nuclei using relaxed electron state

Implement:

```python
step_extended()
step_relaxed()
run(mode="extended" or "relaxed")
```

---

## I/O

Use BGF input:

```python
reader = AuroraIO.read_bgf_full(path)
R = reader.R
elements = reader.elements
charges = reader.charges
cell = reader.cell
ff_types = reader.ff_types
```

Build atom types for the ReaxFF host:

```python
unique_elements = sorted(set(elements))
element_to_type = {el: i for i, el in enumerate(unique_elements)}
atom_types = torch.tensor([element_to_type[e] for e in elements])
```

Build carriers and Coulomb core charges from a carrier policy, not from raw valence electron counts:

```python
carrier_state = initialize_carriers(
    elements=elements,
    R=R,
    mode=args.carrier_mode,        # auto-mobile | metal-explicit | custom-json | full-valence-debug
    config=args.carrier_config,
    injected_electrons=args.inject_electrons,
    injected_holes=args.inject_holes,
)

Z_coul = carrier_state.Z_coul      # [N]
q_elec = carrier_state.q           # [Ne]
x0 = carrier_state.x0              # [Ne,3]
s0 = carrier_state.s0              # [Ne]
carrier_names = carrier_state.names
```

Do not build Coulomb charges as:

```python
# wrong default
Z_core = torch.tensor([Z_eff[e] for e in elements])
```

unless the selected carrier mode explicitly defines those `Z_eff` values.

Write trajectory:

```python
AuroraIO.write_traj(
    "traj.xyz",
    step,
    R,
    elements,
    x_elec=model.active.x,
    charges=Q_eff_for_analysis,
    energies=breakdown,
)
```

Write final BGF:

```python
AuroraIO.write_bgf("final.bgf", R, elements, charges=Q_eff_for_analysis, cell=reader.cell)
```

## Guardrails

1. Do not use EEM/ACKS2 in default AURORA energy.
2. Do not use bare Coulomb at short range.
3. Do not use full atomic number as `Z_coul` unless the selected explicit-manifold mode defines all corresponding carriers.
4. Do not create full valence carriers for ordinary C/Si/O/N/H/F covalent atoms by default; ReaxFF already contains their bonded valence physics.
5. Do not run a charged explicit-carrier subsystem unless `--allow-net-charge` is set.
6. Do not silently violate charge neutrality.
7. Do not hard-normalize shape coefficients.
8. Do not use nearest-neighbor argmin for electron ownership.
9. Do not use `.item()` inside differentiable energy calculations.
10. Do not modify raw ReaxFF bond orders using electron populations.
11. Do not allow anisotropic attraction to overpower Pauli/core wall.
12. Do not claim DFT-level accuracy.

---

## Debug and smoke tests

Implement these command-line options in `run_aurora_md.py`:

```text
--smoke-test
--debug-energy
--debug-forces
--debug-charge
--debug-invariance
--debug-nve
--strict-neutrality
--allow-net-charge
--fail-on-nan
--carrier-mode auto-mobile|metal-explicit|custom-json|full-valence-debug
--carrier-config path.json
--inject-electrons N
--inject-holes N
```

### Smoke test 1: finite energy

Create two atoms and two electrons.

Check:

```python
torch.isfinite(E_total)
```

### Smoke test 2: finite forces

Check all gradients are finite:

```python
R, x, log_s, c0, c1, C2_raw
```

### Smoke test 3: translation invariance

Shift both nuclei and electrons by the same vector.

Energy difference must be below tolerance:

```python
abs(E1 - E2) < 1e-5
```

### Smoke test 4: rotation invariance

Rotate:

```python
R -> R @ Q.T
x -> x @ Q.T
c1 -> c1 @ Q.T
C2 -> Q @ C2 @ Q.T
```

Energy difference must be below tolerance.

### Smoke test 5: charge neutrality

Check:

```python
Q_total = Z_coul.sum() + q_elec.sum()
```

If `--strict-neutrality`, fail when:

```python
abs(Q_total) > 1e-6
```

### Smoke test 6: ownership normalization

For every electron:

```python
w[:, alpha].sum() == 1
```

within tolerance.

### Smoke test 7: no electron collapse

Check minimum electron-nucleus distance:

```python
min_r_Ne > r_min_allowed
```

or at least confirm the wall energy is finite and increasing at short range.

### Smoke test 8: BGF round trip

Read BGF, write BGF, read again, compare atom count and element labels.

### Smoke test 9: short NVE stability

Run 10-100 steps with small timestep.

Check:

- no NaN
- no Inf
- no catastrophic energy blow-up

---

## CLI requirements

Implement:

```bash
python run_aurora_md.py \
  --bgf input.bgf \
  --steps 1000 \
  --dt 0.1 \
  --mode extended \
  --carrier-mode auto-mobile \
  --carrier-config none \
  --inject-electrons 0 \
  --inject-holes 0 \
  --traj traj.xyz \
  --log energies.csv \
  --out-bgf final.bgf \
  --strict-neutrality \
  --fail-on-nan
```

Modes:

```text
extended
relaxed
smoke
```

---

## Final implementation goal

AURORA should behave as:

```math
E_{AURORA}
=
E_{ReaxFF}^{bond+lp+ov/under+angle+vdW}
+
E_{shielded\ Coul}^{NN+Ne+ee}
+
E_{signed-overlap}^{exchange+corr+bonding+Ne}
+
E_{valence-coupling}
+
E_{constraints}
```

It should be fast, differentiable, stable under small MD tests, and structurally compatible with BGF input/output.
