# V2_TB_Shell Trial Summary

Frozen-backbone charge-aware tight-binding shell fit.

- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag6
- epochs: 1000
- lr: 0.05
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 13.462 | 3.492 |
| IP MAE | 18.139 | 3.755 |

## Learned Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +4.991817 |
| `gap_eV` | -7.652578 |
| `P_even` | -14.456014 |
| `q` | -7.363402 |
| `q*P_even` | +22.812513 |
| `NAg*P_even` | +7.446798 |
| `Rg*P_even` | -5.367415 |
| `1_cation` | -25.649914 |
| `q+*P_even` | +8.007975 |
| `q+*gap_eV` | +24.913719 |
| `q+*NAg*P_even` | -16.751659 |
| `bias` | +0.000000 |
