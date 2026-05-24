# V2 TB Combined Trial Summary

- mode: `combined`
- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 1500
- lr: 0.01
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 31.201 | 16.872 |
| IP MAE | 26.578 | 24.314 |

## Shell Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +2.217184 |
| `gap_eV` | -7.876235 |
| `P_even` | -5.072860 |
| `q` | +4.380198 |
| `q*P_even` | +6.658462 |
| `NAg*P_even` | +0.621009 |
| `Rg*P_even` | -1.533362 |
| `1_cation` | -6.612101 |
| `q+*P_even` | -2.955883 |
| `q+*gap_eV` | +3.889382 |
| `q+*NAg*P_even` | -0.860279 |

## Charging Weights

| Feature | Weight |
|---|---:|
| `q` | +4.374958 |
| `q^2` | -5.766278 |
| `q*E_band/100` | -0.042651 |
| `q*gap_eV` | +4.500418 |
| `q^2*gap_eV` | -1.644281 |
| `q^2/DOS_proxy` | -5.825785 |
| `q^2/extent` | -3.045483 |
