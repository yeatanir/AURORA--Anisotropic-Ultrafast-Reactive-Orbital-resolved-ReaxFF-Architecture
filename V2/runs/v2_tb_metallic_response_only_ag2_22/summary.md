# V2 TB Metallic Response Trial Summary

- mode: `metallic`
- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 2000
- lr: 0.02
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-22 | 31.201 | 17.784 |
| IP MAE Ag2-22 | 26.578 | 24.088 |
| EA MAE Ag2-6 | 13.462 | 19.988 |
| IP MAE Ag2-6 | 18.139 | 15.765 |
| EA MAE Ag7-22 | 36.745 | 17.096 |
| IP MAE Ag7-22 | 29.215 | 26.689 |

## Metallic Weights

| Feature | Weight |
|---|---:|
| `q` | +23.833138 |
| `q^2` | -8.060607 |
| `q*E_band/100` | +0.207816 |
| `q*gap_eV` | +13.761814 |
| `q^2*gap_eV` | -7.976127 |
| `q/(1+DOS)` | -25.495909 |
| `q^2/(1+DOS)` | -17.722366 |
| `q*frontier_ipr` | -13.449674 |
| `q^2*frontier_ipr` | +1.036615 |
| `q^2/(1+Rg)` | +4.366391 |
| `q^2/(1+linear_extent)` | -1.059659 |
| `q^2/(1+planar_extent)` | +2.991031 |
| `q^2*anisotropy` | +19.231503 |
| `q^2*flatness` | -10.747901 |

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
