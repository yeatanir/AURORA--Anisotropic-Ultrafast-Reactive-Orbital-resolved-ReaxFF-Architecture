# V2_Spline Trial Summary

Experimental Ne spline correction on a frozen AURORA checkpoint.

- checkpoint: `/Users/yeatanir/PhD/AURORA/V2/results/ag_phaseA_multicluster.pt`
- train sizes: Ag2-Ag6
- epochs: 50
- n_basis: 16
- lr: 0.02

| Metric | Before | After |
|---|---:|---:|
| EA MAE | 13.462 | 10.923 |
| IP MAE | 18.139 | 13.305 |

This is not a promoted phase. It only tests whether smooth Ne residual
capacity helps the frozen backbone.
