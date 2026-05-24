# V2_TB_Shell Trial Summary

Frozen-backbone charge-aware tight-binding shell fit.

- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 2000
- lr: 0.02
- l2: 0.0001
- tb_bo_mode: `detached`
- tb_qeff_mode: `off`

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 31.201 | 15.963 |
| IP MAE | 26.578 | 24.770 |

## Learned Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +8.941207 |
| `gap_eV` | -9.788773 |
| `P_even` | -7.523614 |
| `q` | +12.109870 |
| `q*P_even` | +13.428012 |
| `NAg*P_even` | +0.017197 |
| `Rg*P_even` | +2.923901 |
| `1_cation` | -27.195225 |
| `q+*P_even` | -18.850510 |
| `q+*gap_eV` | +8.240233 |
| `q+*NAg*P_even` | -0.459782 |
| `bias` | +0.000000 |
