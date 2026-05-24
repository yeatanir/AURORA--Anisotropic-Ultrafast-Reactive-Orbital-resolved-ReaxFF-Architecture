# V2 TB Metallic Response Trial Summary

- mode: `combined`
- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag22
- epochs: 2000
- lr: 0.02
- l2: 0.0001

| Metric | Before | After |
|---|---:|---:|
| EA MAE Ag2-22 | 31.201 | 13.700 |
| IP MAE Ag2-22 | 26.578 | 23.146 |
| EA MAE Ag2-6 | 13.462 | 12.947 |
| IP MAE Ag2-6 | 18.139 | 17.678 |
| EA MAE Ag7-22 | 36.745 | 13.935 |
| IP MAE Ag7-22 | 29.215 | 24.855 |

## Metallic Weights

| Feature | Weight |
|---|---:|
| `q` | +15.422520 |
| `q^2` | -10.456030 |
| `q*E_band/100` | +0.440787 |
| `q*gap_eV` | +2.577457 |
| `q^2*gap_eV` | +2.548305 |
| `q/(1+DOS)` | -22.831945 |
| `q^2/(1+DOS)` | -15.241217 |
| `q*frontier_ipr` | -32.540730 |
| `q^2*frontier_ipr` | -3.465641 |
| `q^2/(1+Rg)` | +0.013193 |
| `q^2/(1+linear_extent)` | -4.204862 |
| `q^2/(1+planar_extent)` | -1.177339 |
| `q^2*anisotropy` | +12.850207 |
| `q^2*flatness` | -11.653284 |

## Shell Weights

| Feature | Weight |
|---|---:|
| `E_band/100` | +3.672639 |
| `gap_eV` | -8.555639 |
| `P_even` | -7.767724 |
| `q` | +15.398129 |
| `q*P_even` | +9.907193 |
| `NAg*P_even` | -0.008495 |
| `Rg*P_even` | +1.536641 |
| `1_cation` | -3.633585 |
| `q+*P_even` | -7.822881 |
| `q+*gap_eV` | +7.873740 |
| `q+*NAg*P_even` | +0.208672 |
