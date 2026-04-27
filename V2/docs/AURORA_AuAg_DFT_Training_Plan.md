# AURORA Au/Ag Explicit-Manifold Training Plan

## Scope

This document defines the first serious training campaign for **AURORA metal-explicit mode** using small silver and gold clusters:

\[
\mathrm{Ag}_n^0,\ \mathrm{Ag}_n^-,\ \mathrm{Au}_n^0,\ \mathrm{Au}_n^-,\quad n=2\ldots 8.
\]

The purpose is **not** to train every ReaxFF/AURORA parameter at once. The purpose is to train and validate the explicit anisotropic carrier subsystem while keeping the ReaxFF host under control.

For this campaign use:

\[
Z_{\mathrm{Ag/Au}}^{\mathrm{eff}} = 11
\]

with three explicit carriers per metal atom:

\[
q_{d1}=-5,\quad q_{d2}=-5,\quad q_c=-1.
\]

Neutral atom charge balance:

\[
+11-5-5-1=0.
\]

Anionic clusters receive one additional injected carrier:

\[
q_{\mathrm{inj}}=-1.
\]

This is the **explicit-manifold mode**, not the later large-slab mobile-only mode.

---

# 1. Conceptual separation

AURORA has three categories of variables:

## 1.1 Force-field parameters

These are persistent model parameters shared across geometries. Examples:

- ReaxFF-lite bond-order and angle parameters.
- Shielded Coulomb parameters.
- Electron-nucleus wall parameters.
- Overlap exchange/correlation parameters.
- Constraint strengths.
- Valence-coupling strengths.

These are the parameters we train.

## 1.2 Per-configuration latent carrier variables

These are optimized or propagated for each molecular geometry:

\[
\mathbf{x}_\alpha,\quad s_\alpha,\quad c_{0\alpha},\quad \mathbf{c}_{1\alpha},\quad C_{2\alpha}.
\]

In code these are `nn.Parameter`s inside `AuroraActiveSpace`, but they are **not global force-field parameters**. During supervised training they should usually be relaxed for each geometry before comparing to DFT.

Current code defines these in `AuroraActiveSpace` as `x`, `log_s`, `c0`, `c1`, and `C2_raw`; it stores charge, width priors, owner atom, `lmax`, localization, and mobility as buffers. This matches the carrier initialization design. 

## 1.3 Fixed carrier-policy quantities

These should not be freely trained in early phases:

- Carrier charges: `q = -5, -5, -1` for metal-explicit d/d/conduction channels.
- Effective Coulomb core charge: `Z_coul = +11` for Au/Ag metal-explicit mode.
- Carrier count per atom.
- Injected carrier count for anions.

Changing these destroys the physical interpretation. Treat them as part of the model definition, not free regression knobs.

---

# 2. Current code parameter inventory

This section lists the actual parameters in the current implementation and how to treat them.

## 2.1 Active carrier variables: `aurora_active_space.py`

Current carrier initialization supports:

- `auto-mobile`
- `metal-explicit`
- `custom-json`
- `full-valence-debug`

For `metal-explicit`, Au/Ag atoms are assigned:

```python
Z[i] = 11.0
carrier d_band_1: charge=-5.0, s0=0.55, lmax=2, loc=2.0, mobile=False
carrier d_band_2: charge=-5.0, s0=0.55, lmax=2, loc=2.0, mobile=False
carrier conduction: charge=-1.0, s0=2.2, lmax=1, loc=0.02, mobile=True
```

For injected anions, the initializer adds:

```python
injected_electron: charge=-1.0, s0=2.5, lmax=1, loc=0.0, mobile=True
```

Current active trainable/relaxed tensors:

| Code name | Shape | Meaning | Training treatment |
|---|---:|---|---|
| `active.x` | `[Ne,3]` | carrier centers | latent variable; relax per geometry |
| `active.log_s` | `[Ne]` | log width | latent variable; relax per geometry with restraint |
| `active.c0` | `[Ne]` | signed scalar amplitude | latent variable; relax per geometry with restraint |
| `active.c1` | `[Ne,3]` | p-like vector amplitude | latent variable; relax per geometry with lmax mask |
| `active.C2_raw` | `[Ne,3,3]` | raw d-like tensor | latent variable; relax per geometry with lmax mask |

Current buffers:

| Buffer | Meaning | Early treatment |
|---|---|---|
| `q` | carrier charge | fixed |
| `s0` | width prior | fixed in Phase 1; later channel hyperparameter |
| `Z_coul` | effective Coulomb core charge | fixed |
| `owner_atom` | initialization owner | fixed metadata |
| `lmax` | allowed angular rank | must enforce with masks |
| `loc` | localization strength by carrier | fixed in Phase 1; later channel hyperparameter |
| `mobile` | whether carrier is mobile | must enforce with masks |

Required code fix before training:

```text
Enforce lmax:
  if lmax == 0: c1 = 0, C2 = 0
  if lmax == 1: C2 = 0

Enforce mobile:
  if mobile == False: optionally freeze x, or allow only tiny local relaxation around owner atom.
```

Without these masks, d/conduction roles are not well defined.

## 2.2 Coulomb parameters: `aurora_coulomb.py`

Current energy:

\[
E_\mathrm{coul}=E_{NN}+E_{Ne}+E_{ee}+E_\mathrm{wall}^{Ne}
\]

with shielded radius:

\[
r_{sh}(r;\gamma)=(r^3+\gamma)^{1/3}.
\]

Current values:

| Code name | Current type | Meaning | Train? |
|---|---|---|---|
| `gamma_nn` | float | NN shielding volume | freeze initially |
| `gamma_ne` | float | nucleus-carrier shielding | train Phase 2 |
| `gamma_ee` | float | carrier-carrier shielding | train Phase 2 |
| `wall_A` | buffer `[n_elem]` | short-range Ne wall amplitude | train Phase 1/2 |
| `wall_B` | buffer `[n_elem]` | wall exponent | train Phase 1/2 |
| `s_core` | buffer `[n_elem]` | core width in wall/overlap | train later only |

Required code fix:

The current `gamma_*`, `wall_A`, `wall_B`, and `s_core` are not all trainable `nn.Parameter`s. For training, create a parameter registry:

```python
log_gamma_ne
log_gamma_ee
log_wall_A_Z
log_wall_B_Z
log_s_core_Z
```

Use positive transforms:

```python
gamma_ne = softplus(raw_gamma_ne) + 1e-6
wall_A = softplus(raw_wall_A)
wall_B = softplus(raw_wall_B)
s_core = softplus(raw_s_core) + 1e-4
```

Do **not** train `gamma_nn` early when using metal-explicit `Z=11`; otherwise NN repulsion can compensate incorrectly for missing host terms.

## 2.3 Overlap parameters: `aurora_overlap.py`

Current ownership:

\[
w_{I\alpha}=\frac{\exp(-\kappa r_{I\alpha}^2)\Omega_{I\alpha}}{\sum_J \exp(-\kappa r_{J\alpha}^2)\Omega_{J\alpha}}
\]

with:

\[
\Omega_{I\alpha}=\mathrm{softplus}(1+b_s c_{0\alpha}+b_p P_{I\alpha}+b_d D_{I\alpha}).
\]

Current signed electron-electron overlap:

\[
O_{\alpha\beta}=S_{\alpha\beta}\left[w_s c_{0\alpha}c_{0\beta}+w_pP_\alpha P_\beta+w_dD_\alpha D_\beta+w_{pd}(P_\alpha D_\beta+P_\beta D_\alpha)\right].
\]

Current terms:

\[
E_\mathrm{exchange}=\sum_{\alpha<\beta}A_{\sigma\sigma'}O_{\alpha\beta}^2
\]

\[
E_\mathrm{corr}=-\sum_{\alpha<\beta}C_{\sigma\sigma'}O_{\alpha\beta}^2\left[1-\exp(-r_{\alpha\beta}^2/l_\mathrm{corr}^2)\right]
\]

\[
E_\mathrm{signed}=-\sum_{\alpha<\beta}B_{\sigma\sigma'}O_{\alpha\beta}
\]

\[
E_\mathrm{aniso}^{Ne}=-\sum_{I\alpha}B_{I}^{Ne}O_{I\alpha}^{Ne}.
\]

Current parameters:

| Code name | Meaning | Train? | Phase |
|---|---|---:|---|
| `b_s` | scalar ownership dependence | yes, weak | Phase 2 |
| `b_p` | p ownership anisotropy | yes | Phase 2 |
| `b_d` | d ownership anisotropy | yes | Phase 2 |
| `w_s` | scalar EE overlap weight | yes | Phase 2 |
| `w_p` | p-p EE overlap weight | yes | Phase 2 |
| `w_d` | d-d EE overlap weight | yes | Phase 2 |
| `w_pd` | p-d cross coupling | later | Phase 3 |
| `u_s` | scalar Ne overlap weight | yes | Phase 2 |
| `u_p` | p Ne overlap weight | yes | Phase 2 |
| `u_d` | d Ne overlap weight | yes | Phase 2 |
| `A_same` | same-spin exchange prefactor | yes, positive | Phase 2 |
| `A_opp` | opposite-spin exchange prefactor | yes, positive but smaller | Phase 2 |
| `C_same` | same-spin correlation prefactor | maybe | Phase 3 |
| `C_opp` | opposite-spin correlation prefactor | yes | Phase 2/3 |
| `B_same` | signed EE bonding same spin | freeze 0 initially | Phase 4 |
| `B_opp` | signed EE bonding opposite spin | freeze 0 initially | Phase 4 |
| `l_corr` | correlation damping length | yes, positive | Phase 3 |
| `B_ne` | element-wise Ne anisotropic attraction | yes | Phase 2 |
| `s_core` | element core width for overlap | later | Phase 3 |
| `kappa_owner` | ownership distance decay | yes, positive | Phase 2 |

Required code fix:

`B_ne`, `s_core`, `kappa_owner`, and cutoff radii are currently buffers/floats. Decide which ones are trainable and convert only those. Keep cutoffs fixed at first.

Recommended constraints:

```text
A_same > A_opp >= 0
C_opp >= C_same >= 0
l_corr > 0
|w_pd| small initially
B_same = B_opp = 0 until the model is stable
```

## 2.4 Constraint parameters: `aurora_constraints.py`

Current constraint energy:

\[
E_s=k_s\sum_\alpha(s_\alpha-s_{0\alpha})^2
\]

\[
E_c=k_0\sum_\alpha(c_{0\alpha}-1)^2+k_1\sum_\alpha\|c_{1\alpha}\|^2+k_2\sum_\alpha\|C_{2\alpha}\|^2
\]

\[
E_\mathrm{loc}=\sum_{I\alpha}w_{I\alpha}(k_{\mathrm{loc},I}+loc_\alpha)r_{I\alpha}^2.
\]

Current parameters:

| Code name | Meaning | Train? |
|---|---|---:|
| `k_s` | width restraint | yes, but bounded |
| `k0` | scalar amplitude restraint | yes |
| `k1` | p-shape restraint | yes |
| `k2` | d-shape restraint | yes |
| `k_loc_Z` | element localization baseline | later |
| `active.loc` | carrier localization prior | fixed initially; later channel hyperparameter |

Do not let constraint parameters go to zero early. They prevent collapse and overfitting.

## 2.5 Valence parameters: `aurora_valence.py`

Current valence correction:

\[
\Delta Val_I=\lambda_Z\sum_\alpha q_\alpha w_{I\alpha}
\]

\[
E_\mathrm{val}=k_\mathrm{val}\sum_I(\Delta Val_I)^2.
\]

Current parameters:

| Code name | Meaning | Train? |
|---|---|---:|
| `lambda_Z` | element-wise ownership-to-valence coupling | not active yet; train only after ovcor exists |
| `k_val` | penalty on valence shift | later |

Important: current ReaxFF-lite host only uses `valence_shift` diagnostically in `abo_eff`; it does **not** feed an actual over/undercoordination energy. Therefore `lambda_Z` should stay zero until `_ovcor_energy` is restored.

## 2.6 Host parameters: `aurora_host_lattice.py`

Current host terms:

\[
E_\mathrm{host}=E_\mathrm{bond}+E_\mathrm{angle}+E_\mathrm{torsion}
\]

Current host explicitly excludes boncor, lone-pair, over/undercoordination, vdW, EEM/ACKS2, and ReaxFF Coulomb. This is useful for avoiding double counting, but it is fragile for production chemistry.

Trainable host parameters include:

### Per-element `[n_elem]`

| Code name | Meaning | Suggested early treatment |
|---|---|---|
| `stlp` | lone-pair reference used in angle bookkeeping | freeze |
| `aval` | valence reference | train host-only then freeze |
| `valf` | angle valence reference | train host-only then freeze |
| `vval1` | angle BO activation exponent | freeze initially |
| `vval3` | coa undercoord reference | freeze initially |
| `vval4` | angle undercoord prefactor | freeze initially |
| `vkac_e` | angle undercoord exponent | freeze initially |

### Pair `[n_elem,n_elem]`: bond-order

| Code name | Meaning | Suggested early treatment |
|---|---|---|
| `rob1` | sigma BO distance | train host-only |
| `bop1` | sigma BO exponent prefactor | train host-only carefully |
| `bop2` | sigma BO power | freeze or very small LR |
| `rob2` | pi BO distance | freeze for Au/Ag if no pi |
| `pdp` | pi exponent prefactor | freeze |
| `ptp` | pi exponent power | freeze |
| `rob3` | pi2 BO distance | freeze |
| `pdo` | pi2 exponent prefactor | freeze |
| `popi` | pi2 exponent power | freeze |

### Pair `[n_elem,n_elem]`: bond energy

| Code name | Meaning | Suggested early treatment |
|---|---|---|
| `de1` | sigma bond energy | train host-only |
| `de2` | pi bond energy | freeze for Au/Ag |
| `de3` | pi2 bond energy | freeze for Au/Ag |
| `psi_be` | Morse-like exponent | train host-only carefully |
| `psp_be` | Morse-like power | freeze initially |

### Pair `[n_elem,n_elem]`: torsion

| Code name | Meaning | Treatment for metal clusters |
|---|---|---|
| `V1`, `V2`, `V3` | torsion cosine amplitudes | freeze 0 for clusters |
| `p_tor2`, `p_tor3` | torsion damping | freeze |

### Angle triple `[n_elem,n_elem,n_elem]`

| Code name | Meaning | Treatment for Au/Ag clusters |
|---|---|---|
| `th0` | equilibrium angle | train only if using 2D/3D cluster angular data |
| `vka` | angle force constant | train lightly after bonds |
| `vka3` | angle Gaussian exponent | freeze |
| `vkap` | penalty prefactor | freeze initially |
| `vka8` | coa prefactor | freeze initially |
| `vval2` | angle BO activation power | freeze |

### Global

| Code name | Meaning | Treatment |
|---|---|---|
| `p_val8`, `p_val9`, `p_val10`, `p_val15` | angle/coordination global terms | freeze |
| `p_pen1`, `p_pen2`, `p_pen3` | E_pen global terms | freeze |
| `p_coa2`, `p_coa3`, `p_coa4` | E_coa global terms | freeze |

Host training should be restricted. Do not let host parameters absorb anion/electron-affinity physics.

---

# 3. Training phases

## Phase -1: code preparation

Before fitting, implement these fixes:

1. Canonical file names: remove `(1)` suffixes so imports use the intended files.
2. Enforce `mobile` masks.
3. Enforce `lmax` masks.
4. Apply `FORCE_TO_ACCEL` consistently to carrier center dynamics if doing extended-Lagrangian MD.
5. Convert selected currently-buffered hyperparameters into `nn.Parameter`s.
6. Add an option to freeze all active carrier latent variables except during inner relaxation.
7. Add a training mode where active carrier variables are reinitialized and relaxed per structure, not carried over accidentally from the previous batch.
8. Add parameter groups with different learning rates.

## Phase 0: data generation and parsing

Generate ORCA data for neutral and anionic Au/Ag clusters.

DFT targets needed:

| Target | Required? | Use |
|---|---:|---|
| Total energy | yes | relative energies, electron affinities |
| Cartesian gradients/forces | yes | force loss |
| Optimized geometries | yes | equilibrium structure validation |
| Dipole moment | useful | polarization validation |
| Hirshfeld or Mulliken charge/spin | useful | qualitative ownership validation |
| External field response | later | polarizability/plasmon precursor |

## Phase 1: host-only neutral fit

Dataset:

\[
\mathrm{Ag}_n^0,\ \mathrm{Au}_n^0,\quad n=2\ldots 8.
\]

Use neutral optimized structures and neutral distorted single points.

Model mode options:

- Use `metal-explicit` carriers but freeze carrier terms and strongly constrain them, or
- Use host-only mode with Coulomb/overlap disabled for initial host prefit.

Train only a small host subset:

```text
rob1, bop1, de1, psi_be, maybe aval/valf, maybe vka for non-linear clusters
```

Freeze:

```text
all overlap parameters
all Coulomb shielding except maybe gamma_nn if absolutely needed
all carrier charges/Z
all valence correction
all torsion for small clusters initially
```

Loss:

\[
\mathcal{L}_1=w_F\mathcal{L}_F+w_E\mathcal{L}_{\Delta E}+w_R\mathcal{L}_{R_{eq}}+\mathcal{L}_{reg}.
\]

Do not use anion data in this phase.

## Phase 2: electronic carrier fit with frozen host

Dataset:

\[
\mathrm{Ag}_n^-,\ \mathrm{Au}_n^-\quad n=2\ldots 8
\]

plus paired neutral geometries for electron affinity.

Freeze host. Train:

```text
gamma_ne, gamma_ee
wall_A, wall_B
A_same, A_opp
w_s, w_p, w_d
u_s, u_p, u_d
B_ne
b_s, b_p, b_d, kappa_owner
k_s, k0, k1, k2
```

Keep frozen:

```text
B_same, B_opp = 0
w_pd = 0 or tiny
C_same/C_opp initially small, or train only C_opp
l_corr initially fixed near 2 Å
lambda_Z = 0
```

Loss:

\[
\mathcal{L}_2=w_F\mathcal{L}_F+w_{EA}\mathcal{L}_{EA}+w_Q\mathcal{L}_{Q/spin}+w_\mu\mathcal{L}_\mu+\mathcal{L}_{stability}+\mathcal{L}_{reg}.
\]

The most important targets are forces and electron affinity:

\[
EA_n=E(\mathrm{M}_n^0)-E(\mathrm{M}_n^-).
\]

## Phase 3: correlation/polarization refinement

Unfreeze:

```text
C_opp, C_same, l_corr
w_pd
s_core
possibly B_opp for signed opposite-spin stabilization
```

Use:

- anion data
- external field single points
- distorted geometries
- dipole/polarizability trends

Keep host mostly frozen.

## Phase 4: limited joint refinement

Unfreeze only safe host parameters:

```text
de1, rob1, psi_be, maybe vka
```

Use low learning rate and strong regularization to Phase-1 host values.

Never allow the host to absorb electron affinity by itself.

## Phase 5: transfer validation

No parameter updates. Validate on:

- Ag/Au mixed dimers and trimers.
- Larger clusters n=9-13.
- Ag/Au on coronene.
- External field response.

---

# 4. ORCA data generation

## 4.1 Recommended ORCA levels

Cheap training level:

```text
! UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF Grid5 FinalGrid6
```

Gradient single points:

```text
! UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF EnGrad Grid5 FinalGrid6
```

Higher-quality validation single points:

```text
! UKS PBE0 D3BJ def2-TZVP def2/J RIJCOSX TightSCF Grid5 FinalGrid6
```

If PBE0 is too expensive, use PBE-D3BJ for geometry exploration and PBE0-D3BJ for final single points.

## 4.2 Multiplicity policy

For an approximate low-spin first pass:

Neutral cluster:

\[
N_e^{val}=11n.
\]

Anion:

\[
N_e^{val}=11n+1.
\]

Initial multiplicity guesses:

| Cluster | Electron parity | Multiplicity guess |
|---|---|---:|
| neutral n even | even | 1 |
| neutral n odd | odd | 2 |
| anion n even | odd | 2 |
| anion n odd | even | 1 |

But Au/Ag clusters can have competing spin states. For each structure, generate at least one alternate multiplicity:

```text
neutral n even: mult 1 and 3
neutral n odd: mult 2 and 4
anion n even: mult 2 and 4
anion n odd: mult 1 and 3
```

Keep the lowest converged state for training.

## 4.3 Geometry families

For each element M in `{Ag, Au}` and n = 2..8, generate:

1. Linear seed.
2. Planar polygon/triangle-based seed.
3. Compact 3D seed for n >= 4.
4. DFT optimized neutral.
5. DFT optimized anion.
6. 20-50 distorted single points around each optimized geometry.
7. Bond-stretched scans for n = 2, 3, 4.
8. Optional external field single points.

## 4.4 ORCA input writer script

Create `generate_orca_auag_clusters.py`:

```python
from pathlib import Path
import numpy as np

ELEMENTS = ["Ag", "Au"]
NS = range(2, 9)

METHOD_OPT = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF Opt Grid5 FinalGrid6"
METHOD_GRAD = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF EnGrad Grid5 FinalGrid6"
METHOD_PROP = "UKS PBE0 D3BJ def2-SVP def2/J RIJCOSX TightSCF Grid5 FinalGrid6"


def multiplicities(n, charge):
    ne = 11 * n - charge  # charge=-1 adds one electron
    if ne % 2 == 0:
        return [1, 3]
    return [2, 4]


def write_orca(path, method, atoms, coords, charge, mult, nprocs=8, maxcore=4000, field=None):
    path = Path(path)
    with open(path, "w") as f:
        f.write(f"! {method}\n\n")
        f.write(f"%pal nprocs {nprocs} end\n")
        f.write(f"%maxcore {maxcore}\n")
        if field is not None:
            fx, fy, fz = field
            f.write("%elprop\n")
            f.write(f"  EField {fx:.8f}, {fy:.8f}, {fz:.8f}\n")
            f.write("end\n")
        f.write("\n")
        f.write(f"* xyz {charge} {mult}\n")
        for a, r in zip(atoms, coords):
            f.write(f"{a:2s} {r[0]: .10f} {r[1]: .10f} {r[2]: .10f}\n")
        f.write("*\n")


def linear_cluster(element, n, d):
    atoms = [element] * n
    coords = np.zeros((n, 3))
    coords[:, 0] = d * (np.arange(n) - (n - 1) / 2.0)
    return atoms, coords


def planar_seed(element, n, d):
    atoms = [element] * n
    coords = np.zeros((n, 3))
    if n == 2:
        coords[:, 0] = [-d/2, d/2]
    else:
        angles = np.linspace(0, 2*np.pi, n, endpoint=False)
        radius = d / (2*np.sin(np.pi/n))
        coords[:, 0] = radius * np.cos(angles)
        coords[:, 1] = radius * np.sin(angles)
    return atoms, coords


def compact_seed(element, n, d, seed=0):
    atoms = [element] * n
    rng = np.random.default_rng(seed)
    coords = rng.normal(0, 1, size=(n, 3))
    coords -= coords.mean(axis=0)
    # crude scale to nearest-neighbour distance
    coords *= d / max(1e-8, np.mean(np.linalg.norm(coords - coords[0], axis=1)[1:]))
    return atoms, coords


def distort(coords, scale, seed):
    rng = np.random.default_rng(seed)
    disp = rng.normal(0.0, scale, coords.shape)
    disp -= disp.mean(axis=0)
    return coords + disp


root = Path("orca_auag_dataset")
root.mkdir(exist_ok=True)

for element in ELEMENTS:
    d0 = 2.55 if element == "Ag" else 2.65
    for n in NS:
        seeds = [
            ("linear",) + linear_cluster(element, n, d0),
            ("planar",) + planar_seed(element, n, d0),
        ]
        if n >= 4:
            seeds.append(("compact",) + compact_seed(element, n, d0, seed=100+n))

        for seed_name, atoms, coords in seeds:
            for charge, label in [(0, "neutral"), (-1, "anion")]:
                for mult in multiplicities(n, charge):
                    d = root / f"{element}{n}_{label}_{seed_name}_m{mult}_opt"
                    d.mkdir(parents=True, exist_ok=True)
                    write_orca(d / "job.inp", METHOD_OPT, atoms, coords, charge, mult)

                # Distorted gradient jobs from seed geometry. Later replace coords with optimized geometry.
                for k in range(20):
                    mult = multiplicities(n, charge)[0]
                    d = root / f"{element}{n}_{label}_{seed_name}_dist{k:03d}"
                    d.mkdir(parents=True, exist_ok=True)
                    c2 = distort(coords, scale=0.02 + 0.003*k, seed=10000+n*100+k)
                    write_orca(d / "job.inp", METHOD_GRAD, atoms, c2, charge, mult)

                # External field single points, optional.
                for axis, field in [("x", (0.001,0,0)), ("y", (0,0.001,0)), ("z", (0,0,0.001))]:
                    mult = multiplicities(n, charge)[0]
                    d = root / f"{element}{n}_{label}_{seed_name}_field_{axis}"
                    d.mkdir(parents=True, exist_ok=True)
                    write_orca(d / "job.inp", METHOD_PROP, atoms, coords, charge, mult, field=field)
```

## 4.5 ORCA submission helper

Create `submit_orca_jobs.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

ORCA=${ORCA:-orca}
ROOT=${1:-orca_auag_dataset}

find "$ROOT" -name job.inp | while read -r inp; do
  dir=$(dirname "$inp")
  if [ -f "$dir/job.out" ]; then
    echo "skip $dir"
    continue
  fi
  echo "run $dir"
  (cd "$dir" && "$ORCA" job.inp > job.out)
done
```

On a cluster, replace the inner command with your scheduler template.

---

# 5. ORCA parsing

## 5.1 Parse `.engrad`

Create `parse_orca_engrad.py`:

```python
from pathlib import Path
import numpy as np

HARTREE_TO_KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903


def parse_engrad(path):
    text = Path(path).read_text().splitlines()

    # ORCA .engrad is structured. This parser is intentionally section-aware.
    natoms = None
    energy = None
    gradients = []
    coords = []

    i = 0
    while i < len(text):
        line = text[i].strip().lower()
        if "number of atoms" in line:
            j = i + 1
            while j < len(text):
                try:
                    natoms = int(text[j].strip())
                    break
                except ValueError:
                    j += 1
        if "current total energy" in line:
            j = i + 1
            while j < len(text):
                try:
                    energy = float(text[j].strip())
                    break
                except ValueError:
                    j += 1
        if "current gradient" in line:
            vals = []
            j = i + 1
            while j < len(text) and len(vals) < 3 * int(natoms):
                try:
                    vals.append(float(text[j].strip()))
                except ValueError:
                    pass
                j += 1
            gradients = vals
        i += 1

    if natoms is None or energy is None or len(gradients) != 3 * natoms:
        raise ValueError(f"could not parse {path}")

    grad_h_bohr = np.array(gradients).reshape(natoms, 3)
    force_kcal_A = -grad_h_bohr * HARTREE_TO_KCAL / BOHR_TO_ANG
    energy_kcal = energy * HARTREE_TO_KCAL
    return energy_kcal, force_kcal_A
```

## 5.2 Parse final optimized XYZ

ORCA often writes `.xyz` files for optimized geometries. Also parse the last `CARTESIAN COORDINATES` block from `job.out` as backup.

Create `parse_orca_xyz.py`:

```python
from pathlib import Path
import numpy as np


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].strip())
    atoms = []
    coords = []
    for line in lines[2:2+n]:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    return atoms, np.array(coords, dtype=float)
```

## 5.3 Build dataset file

Save the parsed dataset as either `.pt` or `.npz`.

Recommended item format:

```python
{
    "id": "Ag4_anion_planar_dist012",
    "element": "Ag",
    "n": 4,
    "charge": -1,
    "multiplicity": 2,
    "atoms": ["Ag", "Ag", "Ag", "Ag"],
    "R": tensor [N,3],
    "E_kcal": scalar,
    "F_kcal_A": tensor [N,3],
    "dipole": optional tensor [3],
    "charges_ref": optional tensor [N],
    "spin_ref": optional tensor [N],
    "family": "anion" or "neutral",
    "source": path,
}
```

For energy training, store relative energies by family:

\[
\Delta E_i=E_i-\min_j E_j \quad \text{within same element, n, charge}.
\]

For electron affinity:

\[
EA_n=E_{min}(M_n^0)-E_{min}(M_n^-).
\]

---

# 6. Training implementation

## 6.1 Parameter groups

Create `aurora_parameter_groups.py`:

```python
def make_parameter_groups(model, phase):
    groups = []

    def add(name, params, lr, wd=0.0):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append({"name": name, "params": params, "lr": lr, "weight_decay": wd})

    host_bond = [model.host.rob1, model.host.bop1, model.host.de1, model.host.psi_be]
    host_angle = [model.host.th0, model.host.vka]
    host_other = []

    overlap_core = [
        model.overlap.w_s, model.overlap.w_p, model.overlap.w_d,
        model.overlap.u_s, model.overlap.u_p, model.overlap.u_d,
        model.overlap.A_same, model.overlap.A_opp,
    ]
    overlap_owner = [model.overlap.b_s, model.overlap.b_p, model.overlap.b_d]
    overlap_corr = [model.overlap.C_same, model.overlap.C_opp, model.overlap.l_corr]
    overlap_late = [model.overlap.w_pd, model.overlap.B_same, model.overlap.B_opp]
    constraints = [model.constraints.k_s, model.constraints.k0, model.constraints.k1, model.constraints.k2]
    valence = [model.valence.k_val]

    if phase == 1:
        add("host_bond", host_bond, 1e-3)
        add("host_angle", host_angle, 2e-4)
    elif phase == 2:
        add("overlap_core", overlap_core, 5e-4)
        add("overlap_owner", overlap_owner, 2e-4)
        add("constraints", constraints, 1e-4)
        # Coulomb buffers must be converted to parameters before adding here.
    elif phase == 3:
        add("overlap_corr", overlap_corr, 2e-4)
        add("overlap_late", [model.overlap.w_pd], 5e-5)
        add("constraints", constraints, 5e-5)
    elif phase == 4:
        add("host_bond", host_bond, 1e-5)
        add("overlap_core", overlap_core, 1e-4)
        add("overlap_corr", overlap_corr, 5e-5)
    else:
        raise ValueError(phase)

    return groups
```

## 6.2 Inner carrier relaxation

For each DFT geometry, do not compare DFT to arbitrary initial carriers. Relax carriers first:

```python
def relax_carriers_for_geometry(model, R, n_steps=50, lr=1e-2):
    params = [model.active.x, model.active.log_s, model.active.c0, model.active.c1, model.active.C2_raw]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        E, info = model(R)
        stability_loss = carrier_guard_loss(model, R, info)
        loss = E + stability_loss
        loss.backward()
        apply_active_masks(model)
        opt.step()
        apply_active_masks(model)
    return model(R)
```

Required masks:

```python
def apply_active_masks(model):
    with torch.no_grad():
        lmax = model.active.lmax
        mobile = model.active.mobile

        # lmax masks
        model.active.c1[lmax < 1] = 0.0
        model.active.C2_raw[lmax < 2] = 0.0

        # optional: immobile carrier centers remain near owner atom or fixed
        # better implementation: store initial x_ref and project back.
```

## 6.3 Force calculation

```python
def predict_energy_forces(model, R):
    R = R.detach().clone().requires_grad_(True)
    E, info = model(R)
    F = -torch.autograd.grad(E, R, create_graph=True)[0]
    return E, F, info
```

## 6.4 Loss functions

### Force loss

\[
\mathcal{L}_F=\frac{1}{3N}\sum_{I,a}\left(F^{pred}_{Ia}-F^{DFT}_{Ia}\right)^2.
\]

### Relative energy loss

Use relative energies within the same family:

\[
\mathcal{L}_{\Delta E}=\left[(E_i-E_{ref})-(E_i^{DFT}-E_{ref}^{DFT})\right]^2.
\]

### Electron affinity loss

\[
EA_n^{pred}=E_{min}^{pred}(M_n^0)-E_{min}^{pred}(M_n^-)
\]

\[
\mathcal{L}_{EA}=\left(EA_n^{pred}-EA_n^{DFT}\right)^2.
\]

### Charge/ownership qualitative loss

If Hirshfeld/Bader-like charges are available:

\[
\mathcal{L}_Q=\frac{1}{N}\sum_I(Q_I^{eff}-Q_I^{ref})^2.
\]

This should have small weight because DFT charge partitioning is method-dependent.

### Dipole loss

\[
\mu^{pred}=\sum_I Z_I R_I+\sum_\alpha q_\alpha x_\alpha.
\]

\[
\mathcal{L}_\mu=\|\mu^{pred}-\mu^{DFT}\|^2.
\]

### Stability guard loss

Penalize collapse and unphysical carrier explosion:

```python
def carrier_guard_loss(model, R, info):
    x = model.active.x
    s = model.active.s
    c1 = model.active.c1
    C2 = model.active.C2
    r_ne = torch.cdist(R, x) if x.numel() else None
    loss = 0.0
    if x.numel():
        loss = loss + 100.0 * torch.relu(0.45 - r_ne.min()).pow(2)
        loss = loss + 1.0 * torch.relu(s.max() - 6.0).pow(2)
        loss = loss + 1.0 * torch.relu(0.15 - s.min()).pow(2)
        loss = loss + 0.1 * torch.relu(c1.norm(dim=1).max() - 3.0).pow(2)
        loss = loss + 0.1 * torch.relu(C2.flatten(1).norm(dim=1).max() - 3.0).pow(2)
    return loss
```

## 6.5 Overall phase-2 loss example

```python
loss = (
    1.0 * loss_F
    + 1e-4 * loss_relE
    + 1e-3 * loss_EA
    + 1e-3 * loss_dipole
    + 1e-2 * loss_Q
    + loss_guard
    + loss_regularization
)
```

Weights must be normalized after checking typical magnitudes.

---

# 7. Training script skeleton

Create `train_aurora_auag.py`:

```python
import argparse
import torch

from aurora_active_space import initialize_carriers
from aurora_net import AuroraNet
from aurora_host_lattice import AuroraHostLattice
from aurora_parameter_groups import make_parameter_groups


def build_host(elements, R):
    unique = sorted(set(elements))
    element_to_type = {e: i for i, e in enumerate(unique)}
    atom_types = torch.tensor([element_to_type[e] for e in elements], dtype=torch.long, device=R.device)
    n_elem = len(unique)
    has_pi = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    has_pi2 = torch.zeros((n_elem, n_elem), dtype=torch.bool, device=R.device)
    return AuroraHostLattice(n_elem, atom_types, has_pi, has_pi2, device=str(R.device))


def build_model_for_item(item, phase, device):
    R = item["R"].to(device)
    elements = item["atoms"]
    injected = 1 if item["charge"] == -1 else 0
    init = initialize_carriers(elements, R, mode="metal-explicit", injected_electrons=injected)
    model = AuroraNet(elements, init, host=build_host(elements, R), allow_net_charge=(item["charge"] != 0))
    return model.to(device)


def train_epoch(dataset, global_params, phase, optimizer, device):
    # Preferred implementation: one shared global model per element family.
    # This skeleton shows the structure but needs a shared parameter registry
    # to avoid recreating new parameters for every item.
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
```

Important implementation note:

Do **not** instantiate a completely new independent model for every geometry during real training, or the global parameters will not be shared. Instead build a shared parameter object and reinitialize only the active carrier latent variables per item.

Recommended architecture:

```text
AuroraGlobalParameters
  host parameters
  coulomb parameters
  overlap parameters
  constraint parameters
  valence parameters

AuroraConfigurationState
  R
  active carriers for this geometry
```

This separation should be implemented before production training.

---

# 8. Monitoring and failure criteria

Log every epoch:

```text
loss_total
loss_force
loss_relE
loss_EA
loss_Q
loss_dipole
E_host
E_coul
E_Ne
E_ee
E_wall_Ne
E_exchange
E_corr
E_aniso_ne
E_constraints
min_r_Ne
mean_s
max_s
max_norm_c1
max_norm_C2
ownership_entropy
explicit_total_charge
```

Stop or reject if:

```text
min_r_Ne < 0.35 Å
s < 0.1 Å or s > 8 Å
|E_Ne| overwhelms all other terms by > 10x persistently
E_corr becomes more negative than E_exchange for same-spin pairs
ownership collapses to one atom for all carriers unless expected
host parameters drift > 20% during electronic phases
```

---

# 9. Minimal first training set

Do not begin with n=2..8 all at once.

Start with:

```text
Ag2 neutral/anion: opt + 20 distortions
Ag3 neutral/anion: opt + 20 distortions
Au2 neutral/anion: opt + 20 distortions
Au3 neutral/anion: opt + 20 distortions
```

Then expand:

```text
Ag4-Ag8, Au4-Au8
```

Then transfer:

```text
Ag-Au mixed clusters
Ag/Au on coronene
Ag/Au on small SiC-H fragments
```

---

# 10. What not to train yet

Do not train in early phases:

```text
carrier charges q
Z_coul
number of carriers
full ReaxFF global parameters
signed EE bonding B_same/B_opp
valence lambda_Z before ovcor exists
large unrestricted torsion terms
EEM/ACKS2 charges
```

Do not include ordinary C/O/N/Si valence carriers when moving to coronene/SiC fragments. ReaxFF handles their implicit bonding electrons.

---

# 11. Phase summary table

| Phase | Data | Train | Freeze | Main objective |
|---:|---|---|---|---|
| -1 | smoke/debug | none | none | code correctness |
| 0 | ORCA output | none | none | parse reliable dataset |
| 1 | neutral Au/Ag | small host subset | carriers/electronic terms | neutral structure/forces |
| 2 | anions + neutrals | Coulomb/overlap/constraints | host | EA + anion forces |
| 3 | fields + anions | correlation/polarization | host mostly | polarizability/charge spread |
| 4 | all | limited joint | most host globals | final consistency |
| 5 | transfer | none | all | validation |

---

# 12. Bottom line

For the first Au/Ag training campaign, use:

\[
Z_{Au/Ag}^{eff}=11,
\quad
(q_{d1},q_{d2},q_c)=(-5,-5,-1),
\quad
q_{inj}=-1\ \text{for anions}.
\]

Train the host only enough to stabilize neutral cluster geometry. Then freeze it and train the explicit carrier subsystem against anion forces, electron affinities, and polarization observables. The goal is not an overfit cluster force field; the goal is a transferable explicit-manifold carrier model that can later be moved toward Ag/Au monolayers on graphene/SiC.
