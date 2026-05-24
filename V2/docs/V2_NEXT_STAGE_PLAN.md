# V2 Next Stage Plan

Status: active planning and implementation.

## Core Diagnosis

AURORA's Ag cluster errors are not a single fitting problem. They separate into:

1. **Smooth force-field residuals**  
   B-spline Ne residuals improve smooth EA/IP errors, but they do not solve
   shell filling.

2. **Discrete electron filling**  
   The one-orbital Ag TB shell layer strongly fixes Ag2-6 parity/shell errors.
   This validates the need for a cheap MO/TB "quantum conscience."

3. **Metallic charging / extended-system response**  
   The first TB charging scaffold helps EA on Ag2-22 but does not fix IP.
   Larger clusters and future 2D metals need geometry/TB-derived charging
   softness, not explicit size hacks.

## Architectural Rule

Do not replace explicit carriers with EEM. Do not add blunt size corrections.

Preferred architecture:

```text
E_total =
  E_AURORA_explicit_carrier_backbone
  + E_spline_smooth_residuals
  + E_TB_shell_filling
  + E_TB_metallic_charging
  + E_host_aware_TB_coupling
```

Each layer must remain independently ablatable.

## Immediate Stage: TB Stability and Scaling

Before adding more physics, harden the TB layer.

### Tasks

1. Replace the current TB cosine cutoff with a high-order taper whose value and
   first several derivatives vanish at the cutoff.

2. Add tests that verify:
   - hopping goes to zero at `r_cut`;
   - gradients near/at the cutoff are finite and vanish at the boundary;
   - translation, rotation, and permutation invariance remain intact.

3. Add dense eigensolver scaling guardrails:
   - warn when dense diagonalization is used above a configurable atom-count
     threshold;
   - keep current dense path for diagnostic clusters.

4. Add diagnostics for future 0D-to-2D gating:
   - frontier-orbital IPR;
   - TB DOS / Fermi softness proxy;
   - HOMO-LUMO gap already exists.

## Next Physics Stage

After TB stability hardening:

1. Implement host-aware TB API:

```python
tb_shell(
    R,
    charge,
    bo_full=None,
    Q_eff=None,
    bo_mode="off|detached|full",
    qeff_mode="off|detached",
)
```

2. Use `bo_mode="detached"` for single-point/training diagnostics only.

3. Use `bo_mode="full"` only after force and NVE tests pass.

4. Keep `Q_eff` detached or historical/EMA. Do not create instantaneous TB/carrier
   SCF feedback without an actual SCF loop.

## Host-Aware TB Coupling Status

Implemented the first guarded host-aware API:

```python
tb_shell(
    R,
    charge,
    bo_full=None,
    Q_eff=None,
    bo_mode="off|detached|full",
    qeff_mode="off|detached",
)
```

Default remains `off`, so previous behavior is unchanged.

Behavior:

- `bo_mode="off"`: original distance-only TB Hamiltonian.
- `bo_mode="detached"`: BO changes the TB Hamiltonian but gradients do not flow
  back through BO.
- `bo_mode="full"`: BO changes the Hamiltonian and BO receives gradients.
- `qeff_mode="detached"`: Q_eff shifts onsite energies as an external field, but
  no gradients flow back through Q_eff.

`AuroraNet.forward` now accepts:

```python
tb_bo_mode="off"
tb_qeff_mode="off"
```

and passes `host_info["bo_full"]` plus `Q_eff` into `model.tb_shell`.

Tests verify the gradient gates:

- detached BO blocks BO gradients;
- full BO permits BO gradients;
- detached Q_eff blocks Q_eff gradients;
- `AuroraNet` accepts the coupling modes.

## Validation Gates

Promote no layer until it passes:

- energy MAE improvement on Ag2-6 and validation sets;
- smooth bond/geometry perturbation curves;
- finite force tests;
- short NVE drift tests for force-consistent modes;
- no explicit size feature required for transfer.
