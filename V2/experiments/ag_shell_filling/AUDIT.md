# AURORA V2 Shell-Filling Experiment — Audit

Generated: 2026-05-07

---

## Q1. Where is the energy returned by AuroraNet.forward()?

`src/aurora_net.py`, class `AuroraNet`, method `forward()`.
The scalar energy is `E_total` (kcal/mol). It is assembled at line ~210:

```python
E_total = (
    E_host + E_coul + E_exchange + E_corr
    + E_signed_bonding + E_aniso_ne + E_valence_corr
    + E_con + E_carrier_offset + E_redox_deloc
    + E_dcore_pauli + E_deloc_band + E_core_barrier
)
```

The return tuple is `(E_total, info_dict)`. The `info_dict["breakdown"]` contains
all component energies keyed by string.

## Q2. Shell correction insert point in aurora_net.py forward()

Insert an additive term **after** the `E_total = (...)` block and **before**
the `breakdown = {...}` dict construction. The pattern is:

```python
# E_total = (E_host + E_coul + ...) — existing line
# INSERT HERE:
if shell_correction is not None:
    E_shell = shell_correction(R_nuclear, n_atoms, net_charge)["energy"]
    E_total = E_total + E_shell
```

This is a post-hoc additive correction; it does not alter carrier relaxation.

## Q3. What units are energies in?

All energies in AURORA are **kcal/mol**. The DFT reference data in
`data/ag_clusters_dft.py` uses Hartree; conversion constant is
`_HA2KCAL = 627.509472` kcal/mol per Hartree.
TB shell modules use eV internally; conversion: `EV_TO_KCAL = 23.0605`.

## Q4. Where is the DFT reference data?

`data/ag_clusters_dft.py` — `ENERGIES` dict (Hartree), `COORDS` dict (Å),
`ea_kcal(n)`, `ip_kcal(n)`. Convention:
- `EA = E(neutral) − E(anion)` in kcal/mol (positive → stable anion)
- `IP = E(cation) − E(neutral)` in kcal/mol (positive)
Source: McKee & Samokhvalov, J. Phys. Chem. A 2017, M06/SDD.

## Q5. What does build_cluster_records() return?

`training/datasets/ag_dataset_loader.py`, function `build_cluster_records(n_min, n_max)`.
Returns a list of dicts with keys:
`n`, `charge`, `E_hartree`, `E_kcal`, `coords` (list of [x,y,z] or None),
`group_key`, `EA_kcal`, `IP_kcal`.

## Q6. How are charge states encoded?

`charge = 0` (neutral), `charge = -1` (anion), `charge = +1` (cation).
Valence electron count: `N_e = n_atoms * 1 − charge` (1 valence e⁻ per Ag atom).

## Q7. What PyTorch dtype is used?

`torch.float32` throughout AURORA. Default device comes from
`default_device()` in `src/aurora_active_space.py`.
Shell modules use float32; TB Hamiltonian eigensolver uses float64 for
numerical stability, then casts back.

## Q8. How many existing tests pass?

87 tests pass (as of 2026-05-07). Tests live in `tests/`. Do not break them.

## Q9. What is the sys.path pattern used by training scripts?

```python
ROOT = Path(__file__).resolve().parents[N]  # N chosen so ROOT = V2/
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
```

For experiment scripts in `experiments/ag_shell_filling/`:
```python
ROOT = Path(__file__).resolve().parents[2]   # → V2/
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "data"))
```

## Q10. What are the Phase A-MC baseline metrics?

| n  | EA_pred | EA_ref | IP_pred | IP_ref |
|----|---------|--------|---------|--------|
| 2  | 52.01   | 24.46  | 141.25  | 179.65 |
| 3  | 26.45   | 55.34  | 152.96  | 163.38 |
| 4  | 42.20   | 39.65  | 168.66  | 151.35 |
| 5  | 42.24   | 50.51  | 160.30  | 138.01 |
| 6  | 31.83   | 31.79  | 155.67  | 158.04 |

Transfer (EA only):
| n  | EA_pred | EA_ref |
|----|---------|--------|
| 7  | 16.86   | 50.92  |
| 8  | 18.27   | 35.64  |
| 9  | 19.75   | 56.22  |
| 10 | 18.08   | 54.04  |

EA_MAE (Ag2-6) ≈ 13.46 kcal/mol; IP_MAE (Ag2-6) ≈ 18.16 kcal/mol.
