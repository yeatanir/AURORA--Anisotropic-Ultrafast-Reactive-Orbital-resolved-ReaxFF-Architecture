# V2_TB_Shell Trial Summary

Frozen-backbone charge-aware tight-binding shell fit.

- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 2000
- lr: 0.02
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 31.201 | 15.959 |
| IP MAE | 26.578 | 24.799 |

## Learned Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +8.863725 |
| `gap_eV` | -9.790648 |
| `P_even` | -7.543516 |
| `q` | +12.156934 |
| `q*P_even` | +13.446763 |
| `NAg*P_even` | +0.023875 |
| `Rg*P_even` | +2.924808 |
| `1_cation` | -27.233908 |
| `q+*P_even` | -19.036180 |
| `q+*gap_eV` | +8.332059 |
| `q+*NAg*P_even` | -0.451784 |
| `bias` | +0.000000 |
