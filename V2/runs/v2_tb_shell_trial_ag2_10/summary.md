# V2_TB_Shell Trial Summary

Frozen-backbone charge-aware tight-binding shell fit.

- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag10
- epochs: 1500
- lr: 0.03
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 23.350 | 14.087 |
| IP MAE | 23.653 | 13.144 |

## Learned Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +8.528625 |
| `gap_eV` | -5.326187 |
| `P_even` | -11.002366 |
| `q` | +3.768606 |
| `q*P_even` | +15.882838 |
| `NAg*P_even` | +0.786149 |
| `Rg*P_even` | +3.815781 |
| `1_cation` | -23.859821 |
| `q+*P_even` | -14.072903 |
| `q+*gap_eV` | +16.612841 |
| `q+*NAg*P_even` | -7.493961 |
| `bias` | +0.000000 |
