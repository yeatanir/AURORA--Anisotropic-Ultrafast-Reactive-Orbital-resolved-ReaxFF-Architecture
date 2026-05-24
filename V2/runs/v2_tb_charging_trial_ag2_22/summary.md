# V2 TB Combined Trial Summary

- mode: `charging`
- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 1500
- lr: 0.01
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 31.201 | 18.373 |
| IP MAE | 26.578 | 26.490 |

## Shell Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +0.000000 |
| `gap_eV` | +0.000000 |
| `P_even` | +0.000000 |
| `q` | +0.000000 |
| `q*P_even` | +0.000000 |
| `NAg*P_even` | +0.000000 |
| `Rg*P_even` | +0.000000 |
| `1_cation` | +0.000000 |
| `q+*P_even` | +0.000000 |
| `q+*gap_eV` | +0.000000 |
| `q+*NAg*P_even` | +0.000000 |

## Charging Weights

| Feature | Weight |
|---|---:|
| `q` | +6.479082 |
| `q^2` | -6.180326 |
| `q*E_band/100` | -0.025642 |
| `q*gap_eV` | +8.755061 |
| `q^2*gap_eV` | -6.540351 |
| `q^2/DOS_proxy` | -7.971942 |
| `q^2/extent` | -3.104735 |
