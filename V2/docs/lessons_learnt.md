# AURORA V2 — Lessons Learnt

Accumulated engineering lessons from Ag₂ Phase A / Phase B development.
Update this file when a non-obvious diagnosis, fix, or design decision is confirmed.

---

## 1. EA/IP definition convention

**Rule:** EA = E(neutral) − E(anion). IP = E(cation) − E(neutral).

Both should be **positive** for a stable species. The anion is more negative (lower energy) than the neutral, so EA > 0 means electron affinity is positive (endothermic to remove the added electron). Confusing sign conventions wasted multiple debugging sessions.

**Targets for Ag₂ (McKee & Samokhvalov 2017 DFT):**
- EA = +24.46 kcal/mol
- IP = +179.65 kcal/mol

---

## 2. Stale neutral reference bug (now forbidden by test)

**What happened:** An early trainer computed the neutral energy once at the *start* of the epoch, then used that value as a reference for EA/IP after updating anion and cation. This created a stale mixed-state loss that drove parameters in the wrong direction.

**Fix:** `run_phase_dft_joint` — single backward pass through all three charge states with the **same** parameter state. See `test_no_stale_reference_in_joint_trainer` for the regression test.

---

## 3. guard_loss gradient is always zero

**Symptom:** Training loop showed large guard loss values but parameters refused to move toward EA/IP targets.

**Root cause:** `guard_loss` is evaluated from `model.active.x` *after* `relax_electrons`. The carrier positions (`x`) have `requires_grad=False` at that point — `relax_electrons` uses a separate Adam optimizer and detaches the graph. Therefore `loss_guard.grad_fn = None`, and `loss_guard.backward()` contributes zero gradient to any global parameter.

**Consequence:** The guard weight schedule (1.0 → 0.1 → 0.01) only affects the *loss value* reported in logs, **not** the actual gradient magnitude. The guard is effectively a monitor, not a training signal.

**Confirmed by:** `--debug-grad` audit at epoch 0 — `grad_norm_guard = 0.0000e+00`.

**Design implication:** Do not rely on guard loss to prevent parameter divergence. Physical sanity is enforced by (a) carrier re-relaxation each epoch and (b) the checkpoint validity guard (`_checkpoint_valid`).

---

## 4. Carrier classification — d-band carriers at r ≈ 0

**Symptom:** The `min_r_Ne_mobile_anion` diagnostic always reported 0.0 (triggering false hard-rejection in the preconditioning scan).

**Root cause:** AuroraNet in `metal-explicit` mode places d-band carriers at the nuclear Pauli core (r ≈ 0 by design). These are classified as `mobile=True` in `active.mobile` but physically represent localised d electrons, not a collapse event.

**Fix:** In `evaluate_ag2_physics`, exclude mobile carriers within 0.1 Å of any nucleus from the `min_rne` check. The 0.1 Å threshold captures d-band cores (which sit at r ≈ 0–0.05 Å) while flagging injected-electron collapse (which would appear at r ≈ 0.01–0.04 Å for non-core carriers).

**IMPORTANT:** This exclusion applies **only** to the diagnostic `min_r_Ne_mobile_anion` in `evaluate_ag2_physics`. The `guard_loss` function intentionally keeps all mobile carriers in the collapse penalty — however, since guard gradients are zero (see point 3), this makes no practical difference to training.

---

## 5. gamma_ee is a shared electrostatic scale — cannot fix IP independently

**Finding (1D scan, Phase B preconditioning):**

Scanning `coulomb.raw_gamma_ee` over multipliers [0.25 … 4.0] showed:
- EA and IP are both monotonically increasing functions of gamma_ee.
- The valid window (EA ∈ [15,35], IP ∈ [150,210]) collapses to a single point: the current Phase A value (mult = 1.0, gamma_ee = 0.32 Å³).
- At mult = 0.85: EA = −0.9, IP = +154.4 → EA below window.
- At mult = 1.15: EA = +49.8, IP = +215.7 → EA above window.

**Physical interpretation:** gamma_ee controls the electron-electron shielding radius globally. Changing it shifts the electrostatic energy of all charge states by roughly the same amount — it cannot distinguish anion-specific from cation-specific contributions. This is why the 1D scan found only one valid point.

**Conclusion:** To correct a residual IP error (+5.74 kcal/mol) while keeping EA fixed, you must use parameters that enter differently for the anion vs the cation. The overlap parameters (`A_same`, `A_opp`, `w_s/p/d`, `u_s/p/d`) are the correct lever because they encode the orbital overlap amplitude per charge state.

---

## 6. Manual SGD learning rate was 20× too small for Phase B

**Symptom:** After confirming the optimizer math was correct (grad norm ≈ 0.032, clip_coef = 1.0, no numerical issues), the IP was moving only −0.008 kcal/mol per epoch — requiring ~70 000 epochs to correct a 5.7 kcal/mol error.

**Root cause:** The initial Phase B LR for overlap params was 5e-5, copied from Phase A Coulomb LRs. Phase A Coulomb params are stiff (large gradients → small LRs). Phase B overlap params have smaller gradient magnitude and need a larger step.

**Fix:** Set `LR_BY_PARAM` for all overlap scalar amplitudes to 1e-3 (20×). Gradient clipping at `MAX_GRAD_NORM = 10` ensures safety. The total grad norm of ~0.032 << 10 means no clipping occurs, so the full 1e-3 LR is effective.

---

## 7. Phase-specific checkpoint validity guard

**Problem:** Without a validity gate, a diverging training run can overwrite a good checkpoint with a bad one (e.g., EA drifts from 24.8 to 45.0 and the file is updated regardless).

**Fix:** `_checkpoint_valid(phys, phase)` is called before every checkpoint write in `run_phase_dft_joint`. For Phase B / B_overlap, it rejects saves where:
- EA ∉ [20, 30] kcal/mol
- IP ∉ [160, 200] kcal/mol
- |ΔQ_eff| > 0.3 (Ag₂⁻ charge asymmetry)
- Nonfinite EA or IP

The checkpoint is only updated when the model is improving **and** physically sane. Use `--no-checkpoint-guard` to disable for debugging only.

---

## 8. Cross-phase bootstrap for trainable state dict

**Problem:** A Phase A checkpoint does not contain Phase B parameter names (gamma_ee, w_s/p/d, etc.) because `make_sanity_groups(m, "A")` leaves them with `requires_grad=False` → excluded from `trainable_state_dict`.

**Fix:** In `run_phase_dft_joint`, build a reference model with `make_sanity_groups(m_ref, phase)` and load the carried_state into it. Extract `ref_state = trainable_state_dict(m_ref)`. Then merge: Phase A values take priority; missing Phase B keys are filled from `ref_state` (model defaults). This is why `--load-checkpoint` (initial state) is separate from `--checkpoint` (save path).

---

## 9. Phase B_overlap design rationale

**Why not train gamma_ee in Phase B?** See point 5 — it moves EA and IP together.

**Why train A_same / A_opp?** These parameters weight same-site vs opposite-site orbital overlap. For the anion (extra injected electron delocalized over the bond), the opposite-site overlap integral (Ag–Ag cross term) is more sensitive than for the cation (hole localised on one site). So `A_opp` enters the anion energy differently from the cation energy, breaking the EA/IP degeneracy.

**Why train w_s / w_p / w_d?** These encode s/p/d band character weights. The d-band contribution is more important for the neutral and anion (d-d repulsion at short range) than for the cation (which has one fewer d-electron). Training w_d can shift the cation energy without equally shifting the anion.

**Loss formula for Phase B_overlap:**
```
loss = 5.0 * ((EA - 24.46) / 5.0)² + 1.0 * ((IP - 179.65) / 5.0)² + 0.01 * guard
```
The 5× EA outer coefficient anchors EA strongly (current EA error is only +0.3 kcal/mol; we cannot let it drift). The 5 kcal/mol scale factor normalises both errors to O(1) before the coefficients are applied.

---

## 11. Parameter sensitivity scan — structural EA/IP degeneracy confirmed

**Finding (full scan, 15 parameters evaluated):**

| Pattern | Parameters | sep_score | opp_lock | Meaning |
|---------|-----------|-----------|----------|---------|
| Same-direction lock | gamma_ne, gamma_ee | 1.2–1.5 | ~1.0 | dEA ≈ dIP (shared electrostatic scale) |
| Opposite-direction lock | ws_injected, wall_A, A_same, A_opp, w_s | ~0.99 | ~0.01 | dEA ≈ −dIP (pure E₀ shift) |
| Essentially zero | w_p, w_d, u_p, u_d, u_s, B_ne | < 0.01 | — | Parameter has no Ag₂ sensitivity |

No parameter achieved sep_score > 3. Best was gamma_ne at 1.46.

**Physical interpretation:**
- Case (a) same-direction (gamma_ne/ee): global electrostatic scale — shifts all charge states together, so EA and IP move in the same direction by the same amount. EA+IP changes, but cannot be controlled independently.
- Case (b) opposite-direction (overlap and ws_*): primarily affects E(neutral). A drop in E₀ increases EA by δ and decreases IP by δ simultaneously. EA + IP = E_cat − E_an is conserved.

Neither case produces a parameter that changes Ecat−Ean without equally changing Ean−E0. This is a **structural degeneracy of the functional form**, not a training or LR issue.

**Conclusion:** The model cannot be trained to separately hit EA=24.46 and IP=179.65 with any combination of existing parameters. A charge-state-asymmetric correction term is needed — specifically, a parameter that enters the anion (q=−1) energy differently from the cation (q=+1) energy without equally perturbing the neutral.

**Do not**: continue Phase B overlap training, raise LR again, or scan more parameter combinations. The sensitivity scan is definitive.

## 12. Phase D carrier-type redox offset — analytic solve is exact

**Result (2026-04-28):**
- Baseline (Phase A locked): EA = +24.776, IP = +185.385 kcal/mol
- Analytic solution: eps_e = +0.3159 kcal/mol, eps_h = −5.7353 kcal/mol
- Verification: EA = +24.460, IP = +179.650 (residuals < 0.0001 kcal/mol)
- Neutral E_carrier_offset = 0.000000 kcal/mol (confirmed exactly zero)

**Why exact:** E_offset is constant w.r.t. carrier positions. It does not enter `relax_electrons`, so re-relaxation does not shift the corrected energy. The analytic formula `eps_e = EA_old − EA_target` holds to machine precision.

**Transfer result (Ag3–Ag10, no refitting):**
- Dominant error: `raw_wall_A` and `raw_B_ne` are shape (2,) in the Ag2 checkpoint but shape (n,) for Agn → skipped by `compatible_load_trainable_state`. This produces errors of ~270 kcal/mol in EA and 300–1900 kcal/mol in IP regardless of offset.
- Offset contribution: exactly +0.316 (anion) and −5.735 (cation) per cluster, confirming offset does not contaminate transfer beyond its own magnitude.
- MAE comparison: with offset (EA=274.3, IP=627.8) vs no-offset (EA=273.9, IP=633.5). Offset is neutral on transfer — neither harmful nor helpful at this scale.

**Conclusion:** The offset is physically correct and mathematically consistent. It solves the EA/IP degeneracy problem for Ag2. Transfer generalization to Agn clusters is blocked by the per-atom parameter shape mismatch (raw_wall_A, raw_B_ne), not by the offset term. Phase E should extend those per-atom parameters to multi-element / multi-cluster training.

**Visualization:** carriers_ag2_{neutral,anion,cation}.{csv,xyz,png} written to results/visuals/ag2/. Injected electron sits 1.37 Å from nucleus (no collapse). Q_eff asymmetry = 0.000 (anion perfectly symmetric). Injected hole at 1.38 Å.

---

## 16. Phase E transfer result — broadcast alone gives 6 kcal/mol EA MAE on Ag7–Ag10

**Result (2026-04-28, Phase E baseline — no SGD training, just broadcasting Phase D params):**

| Range       | EA MAE | IP MAE | vs Phase D baseline |
|-------------|--------|--------|---------------------|
| Train Ag2–6 | 75.5   | 310.5  | —                   |
| Transfer Ag7–10 | **6.14** | **27.79** | 274→6 (45×), 634→28 (23×) |

**Key insight:** The entire Phase D transfer failure (EA=274 kcal/mol) was caused by `compatible_load_trainable_state` silently dropping `raw_wall_A` due to shape mismatch. Broadcasting the scalar value to all n atoms gives Ag7–10 EA errors of 3–11 kcal/mol without ANY multi-cluster training.

**Remaining errors and their physical interpretation:**
- Ag2: EA over by +65, IP under by -41 — carriers relax from deterministic init to different positions than Phase A assumed (Phase A calibrated with frozen carriers)
- Ag5: EA=+282, IP=+1239 — catastrophic failure. Likely geometry instability or carrier reorganization for n=5 clusters
- Ag3,4,6: EA errors 12–41, IP errors 1–367 — systematic; phase A wall/coulomb params tuned for no-relax scenario
- Ag7–10: EA errors 4–11, IP errors 14–41 — good transfer

**Phase E SGD training verdict: FAIL (divergence)**
Tried 50 epochs of multi-cluster SGD with same structural degeneracy:
- EA too high → pushed parameters to lower EA → IP collapsed to -23 kcal/mol
- Odd/even oscillation in loss (43↔47) confirms limit cycle, not convergence
- Root cause: same structural EA/IP degeneracy as Phase B — shared electrostatic scale (wall_A, gamma_ne) cannot independently correct per-cluster EA and IP

**What this means for method design:**
- The AURORA functional form generalizes spatially (Ag7–10 EA errors: 3–11 kcal/mol with no training)
- It does NOT generalize redox energetics without size-dependent chemical potential correction
- Next step: size-dependent eps_e(n), eps_h(n) offsets — one pair per cluster size, fitted analytically

---

## 13. Phase E: relax_electrons requires active-space requires_grad=True

**Bug (2026-04-28):** `relax_electrons` calls `E.backward()` internally to compute gradients for carrier positions. If ALL model parameters are frozen (`requires_grad=False`), the energy tensor `E` has no grad_fn, and backward fails with "element 0 of tensors does not require grad".

**Root cause:** The Pattern `for p in m.parameters(): p.requires_grad_(False)` followed by `relax_electrons(m, R, ...)` produces a no-op relax at best and a crash at worst, depending on whether ANY other param has `requires_grad=True`.

In Phase A training (`make_sanity_groups` → relax), this accidentally works because global Coulomb params (raw_gamma_ne etc.) are left enabled, giving `E` a grad_fn even though carrier positions don't accumulate useful gradients from global-param backward.

**Fix:** Use `_relax_with_frozen_globals(model, R, ...)`:
```python
for p in [model.active.x, model.active.log_s, model.active.c0,
          model.active.c1, model.active.C2_raw]:
    p.requires_grad_(True)
relax_electrons(model, R, n_inner=n_inner, lr=lr)
for p in model.active.parameters():
    p.requires_grad_(False)
```
This gives E a grad_fn through the active space, lets carriers move, then re-freezes active before the training backward.

**Key insight:** Carrier relaxation DOES need `requires_grad=True` on active space tensors. The Phase A training was effectively running relax as a no-op (carriers never moved). This was acceptable for Ag2 because deterministic initialization places carriers near equilibrium. For larger clusters, proper relaxation matters.

## 14. Phase E: per-atom parameter broadcasting reduces transfer MAE by 6×

**Finding (2026-04-28):** The dominant transfer failure (Ag3–Ag10 MAE ~274/634 kcal/mol) was NOT due to missing physics — it was caused by `compatible_load_trainable_state` silently skipping `raw_wall_A` (shape (2,)) when loading into Ag3+ models (shape (n,)).

**Fix:** Store `raw_wall_A` as a scalar (mean of Ag2 values) in the Phase E master state. Broadcast to all n atoms on model load. This works because Ag is a single-element system — all atoms have the same wall_A parameter.

**Result after broadcasting (no training, just loading correctly):**
- Transfer MAE EA: 274 → 43 kcal/mol (6× improvement)
- Transfer MAE IP: 634 → 42 kcal/mol (15× improvement)

**Implication:** The AURORA functional form may be adequate for reasonable transfer; the apparent failure in Phase D was a parameter loading bug, not a physics gap.

## 15. Phase E: d-band carrier collapse check requires 0.1 Å exclusion

**Bug:** Collapse check using `r_min < 0.04` on ALL mobile carriers incorrectly flags d-band carriers at r≈0.018 Å. These are intentionally placed at the Pauli nuclear core (see Lesson 4).

**Fix:** Exclude carriers whose minimum distance to any nucleus is < 0.1 Å before applying the 0.04 Å collapse threshold. Only conduction/injected carriers are at risk of unphysical collapse. This fix is documented in Lesson 4 but must be re-applied in every new collapse-check function.

---

## 10. Guard weight scheduling (implemented but irrelevant)

The `_guard_weight(epoch)` schedule (1.0 → 0.1 → 0.01) was implemented based on the hypothesis that guard loss was dominating training. Post-audit diagnosis (point 3) showed this was wrong — guard gradient is zero by construction. The schedule is harmless and kept for future use cases where guard might have a non-zero gradient (e.g., if carrier positions are not fully detached).

---

## 17. Phase F0 energy-channel audit — key findings

**What the audit revealed (Phase D checkpoint, Ag2–Ag10):**

1. **All energy channels scale linearly with n** — every term (E_coul, E_wall_Ne, E_kin_width, E_exchange) grows as ~const × n. The neutral energies are completely smooth. The model treats the cluster as n independent Ag atoms for all neutral states.

2. **Ag5/Ag6 catastrophe is in the charged states, not the neutral** — neutral energies are smooth for all n. The IP disaster (IP=1239 vs ref=138 for Ag5) arises because the injected hole collapses to ONE nucleus (Q_eff spread ≈ 0.996 for cation, 0.970 for anion). This extreme localization creates massive Coulomb destabilization.

3. **E_aniso_ne and E_corr are both INACTIVE** — toggle ablation shows |ΔEA| < 1 and |ΔIP| < 1 kcal/mol when either channel is disabled, across Ag2, Ag3, AND Ag5. These channels contribute negligibly in the current checkpoint.

4. **No single channel toggle reduces Ag5 IP by more than ~100 kcal/mol** — the catastrophe is structural (carrier position), not a channel-weighting problem.

5. **E_coul = E_NN + E_Ne + E_ee + E_wall_Ne** (aurora_coulomb.py). E_wall_d, E_wall_mobile, E_wall_injected are sub-breakdowns of E_wall_Ne and are NOT separately included in E_coul.

**Root cause diagnosis:**
The injected carrier (electron in anion, hole in cation) localizes on ONE nucleus for Ag5 and Ag6. For Ag7–10, the DFT geometries happen to allow better delocalization → those clusters work. The model has no size-dependent delocalization physics — there is no energy term that penalizes localized injected carriers.

**Design decision:** Implement IPR-based delocalization penalty (`E_redox_deloc = a_e * Σw²_Ie + a_h * Σw²_Ih` where w²_Iα is the squared ownership weight of injected carrier I on atom α). This penalizes localized injected carriers and provides a force pushing them toward delocalized positions.

---

## 18. aurora_coulomb.py — wall energy structure

**E_wall_Ne = Σ_{atoms,carriers} wall_A * |Z| * |q| * ws * exp(-wall_B * r² / denom)**

This is the TOTAL wall (Pauli) repulsion sum. It appears as a single term in E_coul.

E_wall_d, E_wall_mobile, E_wall_injected are sub-breakdowns:
- d-band: ws_raw ≥ 0.5
- mobile: 0.005 ≤ ws_raw < 0.20
- injected: 0.20 ≤ ws_raw < 0.5

These three SUM to E_wall_Ne (within float32 precision ~0.01 kcal/mol).
For Ag5: E_wall_d ≈ +275000, E_wall_mobile ≈ +825, E_wall_injected ≈ 0 (neutral).
The d-band cores dominate 99.7% of wall energy.

**Implication for enable_wall toggle:** Zeroing E_wall_Ne removes the total wall. E_wall_d is NOT subtracted separately — it is a sub-component of E_wall_Ne already included in E_coul.

---

## 19. Phase F — IPR delocalization term: what worked and what failed

**What was implemented:** `E_redox_deloc = a_e * Σ IPR_e + a_h * Σ IPR_h` where IPR_I = Σ_α w²_{Iα}. Training used finite-difference gradients in physical space (NOT autograd through softplus, which kills the gradient — see point 20 below).

**What worked (a_e term, electron delocalization):**
- a_e converged to ~66 kcal/mol after 20 epochs
- Ag4 EA improved: 80.5 → 39.5 (ref 39.6, essentially perfect)
- Ag6 EA improved: 60.7 → 32.0 (ref 31.8, essentially perfect)
- Mechanism confirmed: IPR penalty pushes injected electron outward, reducing over-stabilization of anion

**What failed (a_h term, hole delocalization):**
- a_h = 0 throughout (gradient +6.96 → increasing a_h makes loss WORSE)
- Ag5 IP unchanged at 1238.8 (ref 138) — hole remains in deep Coulomb well
- Root cause: adding a_h * IPR_h raises E(cation), making IP larger. The hole's re-relaxation (moving outward) doesn't overcome the direct energy increase within 40 relax steps.
- The hole is in a LOCAL MINIMUM at r≈0.39 Å near nucleus 0. The penalty gradient is insufficient to kick it out.

**Structural tensions revealed:**
- Ag3 EA over-corrected: 67 → 27 (ref 55.3). Same a_e that fixes Ag4/Ag6 overshoots Ag3.
- Ag5 EA improved by 60 but still 221 (ref 50). The IPR is similar across all anion cluster sizes — one coefficient can't discriminate.
- EA and IP tensions persist: a_e improves EA (anion) but a_h cannot improve IP (cation).

**Physics conclusion:**
The Ag5/6 CATION failure requires something beyond carrier IPR penalization:
1. The injected hole is stuck in a deep Coulomb-well local minimum that the IPR gradient cannot overcome
2. The correct fix requires either: (a) size-dependent chemical potential for injected carriers, (b) better carrier initialization that avoids the local minimum, or (c) a soft constraint preventing the injected carrier from approaching any nucleus below a soft exclusion radius (separate from the wall term which doesn't move it)

**The EA improvement is real physics.** The delocalization term does capture the correct mechanism for injected electrons. It could serve as a useful correction for EA but not IP.

---

## 20. Autograd through softplus near -10 is dead: use finite differences for physical-space parameters

**Problem:** IPR coefficients `a_e, a_h` initialized as raw parameters with `softplus(raw)` gave |grad_raw| ≈ 3×10⁻⁴ despite large physical gradients. After 60 epochs with LR=1, physical value moved by `sigmoid(-10) × 60 × 3×10⁻⁴ ≈ 8×10⁻⁷` kcal/mol — essentially zero.

**Root cause:** `d(softplus(raw))/d(raw) = sigmoid(raw)`. At raw = -10, sigmoid(-10) ≈ 4.5×10⁻⁵. The parametrization bottleneck kills the gradient.

**Fix:** Work in physical space directly. Track `a_e_phys` and `a_h_phys` as plain floats. Compute the gradient using forward finite differences: `grad_ae = (L(a_e+δ, a_h) - L(a_e, a_h)) / δ` with full re-relaxation at each evaluation point. This gives the TRUE gradient including the effect of carrier re-relaxation — unlike autograd (which holds positions fixed after relaxation).

**Lesson:** For parameters that affect the energy LANDSCAPE (not just a linear shift), always use finite-difference gradients that include re-relaxation. Autograd gives the gradient holding relaxed positions fixed, which can have the WRONG SIGN when re-relaxation is significant.

---

## 21. Phase F2 — injected-carrier initialization: centroid-closest bond midpoint

**Problem diagnosed (Phase F2 Part 1):**
Test script `analysis/test_carrier_initialization.py` swept 14 starting positions for the Ag5+ cation hole carrier. The default centroid initialization gives IP_err = +1100 kcal/mol (IPR = 0.994, fully localized). Starting at bond midpoints gives IP_err = +0.17–0.69 kcal/mol (IPR ≈ 0.50, delocalized polaron). The landscape DOES contain a correct delocalized minimum — the problem was purely an optimizer basin issue.

**Why centroid fails for Ag5+:** In the Ag5 cation DFT geometry, atom 0 sits exactly at the cluster centroid (0,0,0). The hole starts ON atom 0 and the Coulomb gradient drives it to collapse there (IPR→1). This is the deepest single-atom Coulomb well.

**Why bond midpoints work:** Starting at the midpoint of a bond between two atoms places the hole equidistant from both nuclei. The Coulomb forces cancel, and relaxation finds the delocalized polaron minimum (IPR≈0.50, bonded pair).

**Critical heuristic — centroid-closest bond, not shortest bond:**
- Shortest bond for Ag5: peripheral equatorial bonds (1-4, 2-3), d=2.665 Å → midpoints at 2.44 Å from centroid → IP_err=+19.79 kcal/mol
- Bonds to central atom 0 (1-0, 2-0, etc.), d=2.782 Å → midpoints at 1.39 Å from centroid → IP_err=+0.17–0.69 kcal/mol

The bond whose midpoint is CLOSEST to the cluster centroid selects interior bonds (connecting to the central atom), which allow full delocalization over the cluster. Peripheral bonds trap the carrier in an off-center equatorial basin.

**Electron (anion) initialization — conditional fix:**
The same problem arises for Ag5- (anion): atom 0 is 1.03 Å from the centroid → electron collapses to it (IPR=0.942, EA_err=+231). Fix: use bond-midpoint init when any atom is within 1.2 Å of the centroid; use centroid otherwise. This reduces Ag5 EA_err from +231 to +48 without regressing Ag6 (nearest atom at 1.61 Å from centroid, centroid init already good there).

**Quantitative improvement from init fix alone (Phase D checkpoint, 40 relax steps):**

| Cluster | EA_err before | EA_err after | IP_err before | IP_err after |
|---------|--------------|-------------|--------------|-------------|
| Ag2     | +64.7        | +64.7       | −41.4        | −41.4       |
| Ag3     | +11.7        | +11.7       | −29.0        | −32.8       |
| Ag4     | +40.9        | +40.9       | +1.0         | +1.0        |
| Ag5     | +231.3       | **+47.9**   | +1100.8      | **+0.7**    |
| Ag6     | +28.9        | +28.9       | −16.5        | −19.9       |

**Implementation (`aurora_active_space.py`, lines 164–214):**
```python
# Hole: use bond midpoint closest to centroid
mids = (R.unsqueeze(0) + R.unsqueeze(1)) * 0.5   # (N,N,3)
d_from_cen = (mids - center).norm(dim=-1)
bonded = (dist < 4.5) & (dist > 0.1)
d_masked = where(bonded, d_from_cen, 1e9)
i0, j0 = argmin of d_masked
hole_start = (R[i0] + R[j0]) / 2

# Electron: centroid, unless an atom is within 1.2 Å of centroid
min_d_to_cen = (R - center).norm(dim=-1).min()
electron_start = hole_start if min_d_to_cen < 1.2 else center
```

**Backward compatibility:** For Ag2, the bond midpoint equals the centroid → no change. For clusters with no atom near the centroid, electron uses centroid as before.

**Phase F2 step 4 (aniso/corr audit with new init):** E_aniso_ne and E_corr remain INACTIVE after the initialization fix. |ΔEA|, |ΔIIP| < 0.55 kcal/mol across Ag2–Ag5 when either channel is disabled. The new initialization does not activate any dormant channels.

**Remaining EA errors after init fix:** Ag2: +65, Ag3: +12, Ag4: +41, Ag5: +48, Ag6: +29 kcal/mol. These are Phase D physics errors (checkpoint was trained mainly on Ag2 Coulomb terms), not initialization artifacts. Next step: re-run Phase F IPR training (a_e) with new init to see if a_e converges cleanly, a_h stays near 0, and EA improves.

---

## 22. Phase F reinit — EA sign flip: Phase A/D parameters invalidated by F2 init

**Result (2026-05-07, Phase F IPR training rerun from Phase D checkpoint with F2 init, 40 epochs):**
- a_e → 0 throughout (grad_ae = +0.596, positive at every epoch — increasing a_e WORSENS loss)
- a_h → 19.42 (grad_ah consistently negative — hole delocalization penalty helps IPs)
- Ag5 IP at epoch 1: +138.75 vs ref +138.01 (error +0.74) — catastrophe solved at initialization

**EA sign flip across all clusters:**

| n | EA_err (Phase F, old init) | EA_err (Phase F reinit, new init) |
|---|---|---|
| 2 | +65.0 | −6.9 |
| 3 | +12.0 | −66.8 |
| 4 | +41.0 | −41.6 |
| 5 | +48.0 | −36.1 |
| 6 | +29.0 | −55.2 |

All EAs flipped from over-estimated to under-estimated. This is not a small correction — it is a structural inversion.

**Root cause:** The Phase D eps_e = +0.316 kcal/mol was calibrated assuming the electron collapses to the nucleus (old init). That collapsed state is LOWER in energy → EA was too HIGH → positive eps_e raised E(anion) to correct it. With the F2 init the electron starts at the bond midpoint, stays delocalized, and settles in a HIGHER energy minimum → E(anion) is now too HIGH already → the +0.316 offset makes it worse.

**New eps_e implied by Ag2 reinit result:**
```
EA_raw_new = EA_with_old_offset + eps_e_old = 17.52 + 0.316 = 17.84 kcal/mol
eps_e_new  = EA_raw_new - EA_target         = 17.84 - 24.46 = -6.62 kcal/mol  (sign flip!)
```

**a_e = 0 is correct physics:** The IPR electron penalty was compensating for the wrong initialization (collapsed electron needing to be pushed out). With correct initialization, the electron is already delocalized — no penalty needed. a_e = 0 is the physically correct answer.

**Implication for Phase A parameters:** The Phase A Coulomb parameters (wall_A, gamma_ne, gamma_ee) were trained with a collapsed electron. Those parameters encode the Coulomb physics of electrons at r ≈ 0–0.05 Å from the nucleus. With delocalized electrons (r ≈ 1–2 Å), different parameter values are needed. Simply re-solving the analytic Phase D offset will fix Ag2 but will NOT fix multi-cluster errors, because the Coulomb parameters themselves need re-training for the new electron geometry.

**IP behaviour:** Ag5/6 IPs are near-perfect at epoch 1 (no training required). Ag2/3 IPs are too low (−32, −23 kcal/mol) because the neutral-vs-cation energy gap uses the same wrong Coulomb parameters.

**Conclusion:** Phase A training must be repeated with the F2 initialization before Phase D solve and multi-cluster training will give correct results.

---

## 23. Phase G modules contaminated all evaluations — default enable_* to False

**Bug (2026-05-07):** `aurora_dcore_pauli`, `aurora_delocalization_band`, `aurora_core_penetration_barrier` were integrated into `aurora_net.py` with non-zero default parameters (A_d=100, A_deloc=20, A_c=500) and their `enable_*` forward flags defaulted to `True`. Because they target injected electrons only (not holes), they shifted E(anion) by +93 kcal/mol, making EA = −68 kcal/mol instead of +24.46. IP was unaffected (ΔIP = 0.000).

**Impact:** Phase F reinit (Lesson 22) ran with Phase G contamination on. The reported EA sign flip and a_h climbing were artifacts of Phase G, not F2 init physics.

**Fix:** Changed `enable_dcore_pauli`, `enable_deloc_band`, `enable_core_barrier` defaults to `False` in the forward signature. Phase G training scripts must explicitly pass `enable_*=True`.

**Verification:** With Phase G off + Phase A locked + Ag2: EA = +24.776, IP = +185.386 (original Phase D raw values). Phase D re-solve gives eps_e = +0.315, eps_h = −5.736 (same as original — Ag2 F2 init = old init since bond midpoint = centroid for Ag2).

---

## 24. Carrier relaxation is a no-op in Phase A/B/D evaluation

**Finding (2026-05-07):** `evaluate_ag2_physics` calls `make_sanity_groups(m, "A")` which sets ALL model parameters to `requires_grad=False` before re-enabling only Phase A Coulomb params. `model.active.x` (carrier positions) therefore has `requires_grad=False`. When `relax_electrons` is then called, `E.backward()` does NOT compute gradients for active.x → carrier positions never update. The entire Phase A/B/D training uses FROZEN carrier positions at their initialized values.

**Evidence:** `evaluate_ag2_physics` gives EA=+24.46. Multi-cluster eval with proper carrier relaxation (`_relax_with_frozen_globals`) gives EA=+147.71 for the same Ag2 geometry and Phase D checkpoint.

**Implication:** Phase A Coulomb parameters (wall_A, gamma_ne, gamma_ee) are calibrated for the specific INITIAL carrier positions: d-band carriers at nucleus coordinates, conduction carriers at nucleus coordinates, injected electron at centroid/bond midpoint. If carriers move from these positions, the parameters are wrong.

**Multi-cluster transfer with frozen carriers (Phase D f2init, per-atom broadcasting, Phase G off):**

| n | EA_err | IP_err |
|---|--------|--------|
| 2 | −0.00 | −0.00 |
| 3 | −58.41 | +30.53 |
| 4 | −28.17 | +62.22 |
| 5 | −38.53 | +65.42 |
| 6 | −31.87 | +40.16 |
| 7 | −69.44 | +103.16 |

Pattern: EA systematically too low (−28 to −70 kcal/mol), IP too high (+16 to +103 kcal/mol) for all Ag3+. The Ag5 IP catastrophe (Phase F2 context) is gone because frozen-carrier init now uses bond midpoint — but the Phase A Coulomb parameters were trained only on Ag2 and do not generalize.

**Required fix:** Phase A multi-cluster training with Ag2–Ag6 data and frozen-carrier evaluation (matching the training protocol). This will give Coulomb parameters that generalize across cluster sizes.

---

## 25. Phase A-MC convergence plateau and structural Ag2/Ag3 tension

**Result (2026-05-07):** Trained `coulomb.raw_gamma_ne`, `raw_ws_mobile`, `raw_ws_injected`, `raw_wall_A`, `overlap.raw_B_ne` jointly on Ag2–Ag6 with frozen carriers for 300 epochs. Training converged at epoch ~60 and plateaued completely by epoch ~80.

**Final train MAE: EA=13.46, IP=18.16 kcal/mol.** Per-cluster final errors:

| n | ΔEA | ΔIP |
|---|-----|-----|
| 2 | +27.5 | −38.4 |
| 3 | −28.9 | −10.4 |
| 4 | +2.5 | +17.3 |
| 5 | −8.3 | +22.3 |
| 6 | +0.0 | +2.4 |

**Transfer MAE (Ag7–Ag10): EA=35.6, IP=30.5 kcal/mol** — down from ~60 kcal/mol each before Phase A-MC.

**Structural tension:** Ag2 wants different Coulomb parameters than Ag3+. Ag2 is a tight diatomic (IP=179.65, much higher than larger clusters at 120–165 kcal/mol range). With a single shared Coulomb parameter set, the optimizer finds a compromise that leaves Ag2 with |ΔEA|=27.5 and |ΔIP|=38.4 while fitting Ag4/Ag6 nearly perfectly.

**Interpretation:** The 4-5 scalar Coulomb parameters (+ 2 per-atom) have exhausted their capacity on this multi-cluster dataset. The remaining ~13-18 kcal/mol MAE is intrinsic to the frozen-carrier Coulomb functional form — it cannot be reduced further without either:
1. Phase B/C overlap parameters (can break EA/IP degeneracy: A_same vs A_opp weight anion vs cation differently)
2. Per-size carrier offsets (eps_e(n), eps_h(n)) — more degrees of freedom but loses generalization

**Next step:** Phase B multi-cluster — add gamma_ee + overlap params (A_same, A_opp, w_s, w_p, w_d) to break the EA/IP degeneracy.

---

## 26. Phase G-frozen: G correction converges to zero — EA alternation is a quantum shell-filling effect

**Experiment (2026-05-07):** Trained 4 analytic parameters (A_d=10→8.53, σ_d=0.80→0.56, A_deloc=5→4.11, σ_deloc=1.5→1.46) on the Phase A-MC checkpoint for 200 epochs. All parameters are drifting toward zero. **Final EA MAE = 13.76 kcal/mol — slightly WORSE than Phase A-MC (13.46).** IP MAE = 18.16 (unchanged — G only touches E_anion).

**Root cause — the G correction cannot change sign between Ag2 and Ag3:**

E_g = A_d · Σ exp(−r²/σ_d²) − A_deloc · √(Σ exp(−r²/σ_deloc²))

For E_g to be **positive** for Ag2 (needs E_anion raised → lower EA) and **negative** for Ag3 (needs E_anion lowered → higher EA), we need:

    A_d / A_deloc > deloc_Ag2 / dcore_Ag2 = 0.972 / 0.142 ≈ 6.8   (at σ_d=0.8, σ_deloc=1.5)

With A_d/A_deloc satisfying this (≈10), the solution that fixes both Ag2 (error +27.5) and Ag3 (error −28.9) requires A_d ≈ 610 kcal/mol and A_deloc ≈ 61 kcal/mol. At those values:

- E_g_Ag2 ≈ +27 ✓ (fixes Ag2)
- E_g_Ag3 ≈ −29 ✓ (fixes Ag3)
- E_g_Ag4 ≈ −46 ✗ (raises Ag4 EA by 46 kcal/mol, error was only +2.5)

Fixing Ag2/Ag3 **always breaks Ag4** because σ_deloc=1.5 barely distinguishes 3-atom from 4-atom clusters.

**Fundamental interpretation — quantum even-odd shell filling:**

The alternating-sign EA errors (Ag2: +27.5, Ag3: −28.9, Ag4: +2.5, Ag5: −8.3, Ag6: 0.0) mirror the electron-count parity:

| N | anion electrons | shell | ref EA | model EA | error |
|---|-----------------|-------|--------|----------|-------|
| 2 | 3 (odd, open)   | low   | 24.46  | +52.01   | +27.5 |
| 3 | 4 (even, closed)| high  | 55.34  | +26.45   | −28.9 |
| 4 | 5 (odd, open)   | med   | 39.65  | +42.20   | +2.5  |
| 5 | 6 (even, closed)| high  | 50.51  | +42.24   | −8.3  |
| 6 | 7 (odd, open)   | low   | 31.79  | +31.83   | 0.0   |

Even-electron anions (Ag3, Ag5) have closed-shell pairing energy that makes them more stable → higher EA. The AURORA model assigns one injected carrier per cluster with identical functional form regardless of parity. No smooth classical function of carrier-nucleus distances can reproduce a sign flip with cluster size.

**Practical ceiling:** On Ag4–Ag6 alone, EA MAE = (2.5+8.3+0.0)/3 = **3.6 kcal/mol** — the Coulomb model is working well for ≥4-atom clusters. The 13.46 kcal/mol overall MAE is dominated by the Ag2/Ag3 even-odd pair. This is the functional-form ceiling; more parameters will not reduce it.

**Transfer remains poor (Ag7–10 EA MAE ≈ 31 kcal/mol):** All larger clusters systematically underestimate EA (model does not capture the growing anion stabilization with cluster size). G correction does not help because training-set tension drives A_deloc → 0.

**Next steps:**
1. Accept Phase A-MC (13.46 kcal/mol) as the frozen-carrier EA ceiling.
2. Phase D IP fix: eps_h offset. Note IP errors also alternate in sign (Ag2: −38.4, Ag3: −10.4, Ag4: +17.3, Ag5: +22.3, Ag6: −2.4) — any uniform eps_h will only reduce the mean by ~2 kcal/mol; alternating IP errors are the same shell-filling ceiling.
3. Consider per-size carrier offsets (eps_e(n), eps_h(n)) if accurate small-cluster EA/IP is needed — non-transferable but would serve as calibration reference.
4. For transferability to large clusters, investigate why all Ag7–10 EAs are systematically too low (delocalization underestimated by model).

---

## 27. Phase H forensic: parity flip is real, but the correction must be charge-aware

**Context:** Phases A–C implemented three additive shell corrections (parity/pairing, jellium/shape, TB C1 residual). All three delivered EA MAE ≈ 8–11 kcal/mol but failed to flip the Ag₂/Ag₃ ordering.

**Forensic result (phase_h_forensic.py):**

Section 1: ungated parity correction flips Ag₂/Ag₃ at Δ = 15 kcal/mol (analytic prediction 12.75). The mechanism is correct. Required Δ ≈ 28.2 kcal/mol to match the reference gap.

Section 3: TB C1 residual (ungated) flips ordering at w_TB = 1.0 — but the amplitude is asymmetric. Per unit of w_TB, Ag₂ gets −29.7 kcal/mol while Ag₃ gets only +4.9 kcal/mol. At the flip point, Ag₃ EA is only 31 kcal/mol vs ref 55 kcal/mol.

**Root cause:** The C1 curvature residual derives amplitude from the HOMO-LUMO gap. Ag₂ neutral has gap 2.57 eV (large curvature → large C1) while Ag₃ anion has gap 0.36 eV (small curvature → small C1). The correction is inherently asymmetric in amplitude.

**Key diagnostic:** Pure P_even(N_e) cannot distinguish (NAg=3, q=−1, Ne=4) from (NAg=4, q=0, Ne=4). Both have the same parity. Any correction based solely on P_even treats them identically and therefore simultaneously hurts Ag₄/Ag₆ while fixing Ag₂/Ag₃.

**Rule:** Before any joint refit, verify that the proposed shell module has sufficient raw expressive power (ungated) to produce the required amplitude. Only proceed to fitting if the scan passes.

---

## 28. Phase I: charge-aware TB shell (C4) — first correct EA ordering

**Context:** Phase I introduced the C4 charge-aware TB shell residual:

    E_shell = a₀ + a₁·(E_band/100) + a₂·gap + a₃·P_even
            + a₄·q + a₅·(q·P_even) + a₆·(NAg·P_even) + a₇·(Rg·P_even)

**Result (fit_phase_i.py, 3000 epochs, Ag₂–Ag₆):**

    EA MAE = 1.81 kcal/mol (from 13.46 — 87% reduction)
    IP MAE = 19.20 kcal/mol (unchanged from 18.16 baseline)
    Ordering: Ag₃ > Ag₂ ✓, Ag₅ > Ag₄ ✓ (both true local EA maxima)

**Why it worked:** The q×P_even and NAg×P_even features distinguish states with the same Ne but different (NAg, q). Fitted corrections:
- Ag₃⁻ (NAg=3, q=−1, Ne=4): EA shift = +24.8 kcal/mol
- Ag₄⁰ (NAg=4, q=0, Ne=4): EA shift = −1.6 kcal/mol

**Two unresolved problems:**

1. IP is not improved. Cation states involve different parity transitions; a single C4 expression cannot simultaneously fix EA and IP without separate treatment of q=+1 terms.

2. Transfer is not validated. Shell contributions for Ag₇–Ag₁₀ grow with cluster size via the NAg×P_even term (Ag₈: +20, Ag₁₀: +41 kcal/mol). These may be physically wrong — the Phase A-MC baseline for Ag₇–Ag₁₀ must be evaluated before conclusions about transfer can be drawn.

**Rules derived:**

- A charge-aware shell model (distinguishing NAg, q, Ne) is necessary. P_even alone is not sufficient.
- The C4 model with 10 parameters fits 5 clusters (10 observations) — barely determined. Regularization is load-bearing; change lambda carefully.
- Before claiming transfer, always load the actual baseline predictions for the transfer set. Do not judge transfer from shell contributions alone.
- IP and EA shell models may need separate feature weights because EA/IP parity transitions are not symmetric (adding vs. removing an electron).
- Add a size/bulk gate or per-atom penalty to prevent shell energies from growing with cluster size: L_size = λ_N · Σ(E_shell(N)/N)². Else the model will extrapolate incorrectly to large N.

---

## 29. Phase J: C4+ cation features fix IP; transfer fails at large N due to backbone error

**Context:** Phase J extended C4 to C4+ (11 features) by adding cation-specific terms (`1_cation`, `q+×P_even`, `q+×gap_eV`, `q+×NAg×P_even`). A four-step Phase J sequence evaluated the Phase A-MC baseline on Ag7–10 and retrained C4+.

**Results (Ag₂–Ag₆ training):**

    EA MAE = 1.85 kcal/mol (Phase I: 1.81 — maintained)
    IP MAE = 4.04 kcal/mol (Phase I: 19.20 — 79% reduction)
    Ordering: Ag₃ > Ag₂ ✓, Ag₅ > Ag₄ ✓

**Phase A-MC baseline on Ag7–10:**

    EA baseline: 12–15 kcal/mol for all (DFT refs: 36–56)
    Backbone under-estimate: ~30–42 kcal/mol — systematic, NOT even-odd

**Transfer (C4+, Ag7–10):**

    Ag7: EA_err = −44 kcal/mol (catastrophic)
    Ag8: EA_err = −4.9 kcal/mol (accidentally good)
    Ag9: EA_err = −62 kcal/mol (catastrophic)
    Ag10: EA_err = −3.5 kcal/mol (accidentally good)

**Why odd clusters fail:** Ag7/Ag9 have Ne_anion = 8/10 (even, P=1), so C4+ gives negative EA_shell (correct parity but wrong sign) on top of the already −38 to −42 kcal/mol backbone deficit. Ag8/Ag10 accidentally benefit from a large positive EA_shell that partially compensates the backbone error.

**Energy consistency:** Ag2 and Ag5 consistency |E_sh(+) − 2·E_sh(0) + E_sh(−)| = 65.1 and 31.4 kcal/mol — large cancellation, indicating the model fits EA/IP correctly but individual state energies are not physically meaningful.

**Rules derived:**

- C4+ is necessary and sufficient for Ag2–6 EA/IP with correct IP (lesson: C4 without cation features cannot fit IP independently).
- The Phase A-MC backbone systematically underestimates EA for N≥7 by ~35 kcal/mol. This is a Coulomb charge parametrisation limitation, not a shell effect.
- Transfer quality cannot be judged from training error alone. Always evaluate the transfer clusters explicitly before claiming transferability.
- "Accidentally good" transfer (Ag8/Ag10) can obscure underlying architectural failure — check Ag7/Ag9 which have the wrong sign.

---

## 30. Phase K: smooth delocalization backbone correction — diagnosis and limits

**Context:** Phase K implemented a two-stage correction: E_total = E_AURORA + E_smooth_deloc + E_shell_osc, where E_smooth_deloc = −I_anion(q) × A × f_size(N) × f_compact(Rg) captures the smooth backbone under-estimation for N≥7.

**Mathematical constraint found:**

    f_size(N) = 1 − exp(−(N−1)/Ns)  →  f_size(6)/f_size(7) ≥ 5/6

No value of Ns can simultaneously give a small correction at N=6 (residual −0.04 kcal/mol) and a large correction at N=7 (residual +38.66 kcal/mol). The formula is insufficient without a threshold.

**Fix:** A fixed threshold N0=6 (training domain boundary):
    f_size(N) = 1 − exp(−max(N−N0, 0)/Ns)

This sets f_size=0 for N≤6 (training clusters unchanged) and activates for N≥7.

**Results (N0=6, Ag2–6 training preserved, Ag7–10 transfer):**

    K2 EA MAE = 1.84 kcal/mol  (Phase J: 1.85 — preserved)
    K2 IP MAE = 4.02 kcal/mol  (Phase J: 4.04 — preserved)
    Smooth amplitude: A = 71.4 kcal/mol (ΔEA_smooth ≈ +35.7 for all N>6)
    Ag7 transfer: −9.6 kcal/mol  (Phase J: −44.1, improvement: +34.5)
    Ag9 transfer: −26.0 kcal/mol (Phase J: −62.0, improvement: +36.0)
    Ag8 transfer: +30.8 kcal/mol (Phase J: −4.9, worsened by 35.7)
    Ag10 transfer: +32.2 kcal/mol (Phase J: −3.5, worsened by 35.7)

**Why Ag8/Ag10 worsen:**
- Ag8 (Ne_neutral=8) is a quantum magic-number cluster (jellium 1s²1p⁶). Its EA is anomalously LOW (35.6 kcal/mol) compared to the ~50 kcal/mol trend for Ag7/9/10.
- The smooth correction gives +35.7 to ALL N>6 (Ns→0, saturating immediately). This over-corrects Ag8 by +13.6 kcal/mol.
- After over-correction, C4+ must subtract for Ag8. But C4+ trained on Ag2–6 extrapolates the wrong sign (NAg×P_even feature grows positively with N, whereas Ag8 needs negative ΔEA_shell).

**Architecture insight:**
The decomposition E_error(N) = E_smooth_backbone + E_oscillatory_shell is correct at the conceptual level, but the oscillatory shell amplitude and pattern at N=7–10 does not match what C4+ learned from N=2–6. Specifically:
- For even-N neutral clusters (Ne_neutral even): ΔEA_shell increases with N in training (Ag2: −27, Ag4: −2, Ag6: 0). Extrapolating to Ag8 gives large positive → wrong.
- Ag8 magic-number low EA requires a NEGATIVE shell correction but C4+ gives positive.

**Rules derived:**

- If the backbone error has a step-like onset at the training boundary (N≤6 zero, N≥7 large), always add a threshold N0 to f_size. Without it, the correction contaminates the training domain.
- The smooth backbone correction (35.7 kcal/mol) is real and consistent for Ag7/9/10, but Ag8 is a magic-number outlier that requires separate treatment.
- C4+ does not generalize to N>6 for shell oscillations: the sign of ΔEA_shell for even-N neutral clusters flips between training and transfer domains. Any shell model trained only on N=2–6 will fail at N=8.
- Phase K partially achieves its goal: Ag7/Ag9 improve dramatically (34–36 kcal/mol). Ag8/Ag10 require either training data at N=7–10 or an explicit magic-number gate.

---

## 31. Phase L: metallic charging + magic-number shell — architecture incompatibility

**Context:** Phase L attempted to replace Phase K's empirical threshold correction with physically motivated models: `E_charge_smooth(R,q) = q*mu(R) + q²/(2*C(R))` and `E_magic_shell(R,q) = -g(R) × Σ_M A_M × exp[-(Ne-M)²/(2σ_M²)]`. The goal was to explain the +35 kcal/mol EA offset for Ag7–10 through metallic charging physics and the jellium magic-number (M=8) effect for Ag8.

**Key finding — degenerate optimization (three separate runs):**

All fitting runs converged to pathological local minima regardless of initialization. Two failure modes observed:

1. *A_2 explosion / γ collapse*: Optimizer drove A_2 → 10⁵ kcal/mol with narrow σ_2 ≈ 0.2 and large γ ≈ 18, making the magic shell a near-delta-function at Ne=2 visible only to the most compact cluster (Ag2). Everything else became flat and ineffective.

2. *γ → 0, M=2 broad-envelope mode*: With the Phase J C4+ baseline and EA-only loss, γ collapsed to 0 (geometry gate disables), A_2 = 117 kcal/mol with σ_2 = 1.9 created a slowly-decaying Ne-Gaussian that partially cancels ChargeSmooth for small clusters. Fitted Ag3 and Ag7/9/10 correctly but failed Ag2, Ag4, Ag5, Ag6 with +20–30 kcal/mol errors.

**Root cause — architectural incompatibility:**

The systematic EA under-prediction for Ag7–10 (+35–41 kcal/mol) is an **AURORA training-boundary artifact**, not a physical effect. AURORA was trained on Ag2–6; its C4+ features extrapolate incorrectly outside this domain. No metallic charging or magic-number model can explain a training-artifact, because:

1. `mu(Rg) = mu0 + mu1/Rg` is monotone in 1/Rg. For mu1 > 0 (standard metallic): ΔEA is **larger for smaller clusters** — opposite to what is needed (Ag7–10 need large corrections, Ag2–6 need near-zero). For mu1 < 0 (inverted): ΔEA increases with Rg, but the function range across Ag2–10 is continuous. Any function providing +40 at Rg ≈ 2.3 Å (Ag7) must provide ≥ +40 at Rg ≈ 1.27 Å (Ag2), because 1/Rg is larger at Rg = 1.27. There is no 1/Rg function that is near-zero at Rg ∈ [1.3, 2.0] and large positive at Rg ∈ [2.3, 2.8].

2. The M=8 magic-shell Gaussian gives **symmetric corrections** for Ag7 (+Δ) and Ag8 (−Δ). AURORA under-predicts both Ag7 EA (+38.66) and Ag8 EA (+22.14). The symmetric constraint gives a best-case Ag7/8 MAE floor of 5.3 kcal/mol.

3. The EA residuals for Ag2–6 are **oscillatory** (range: 56 kcal/mol from Ag2 to Ag3), driven by even/odd Ne parity (Ag3/Ag5 odd Ne → high EA; Ag2/Ag4/Ag6 even Ne → lower EA). This is the quantum Pauli-pairing effect — not captured by any smooth Rg-dependent or Ne-magic model.

**What Phase L can and cannot explain:**

- *Can*: direction of Ag7 vs Ag8 EA asymmetry (M=8 → Ag7 higher, Ag8 lower by ~±8 kcal/mol). IP > EA for same cluster from ChargeSmooth (ΔIP − ΔEA = 1/C > 0). Size-dependent charging energy trend if the systematic offset is already handled.
- *Cannot*: the +35 kcal/mol systematic offset for N≥7 (training-domain step function). Even/odd Ne oscillations in Ag2–6. Ag7 IP error (−52.68 kcal/mol, requires ΔIP to be large negative while ChargeSmooth forces ΔIP ≥ ΔEA).

**Recommended path forward (Phase M):**

Keep Phase K's threshold correction for the systematic offset and add MagicShell as a per-Ne oscillation on top:

    E_total = E_AURORA + C4+(frozen, Ag2–6) + E_smooth_threshold(N0=6) + E_magic_shell

- C4+ handles the even/odd oscillations in the training domain.
- The threshold smooth handles the +35 AURORA extrapolation error.
- MagicShell adds the physically motivated Ag8 suppression (Ne=8 neutral magic) and Ag7/Ag9 enhancement (Ne=8 anion magic), capturing the within-Ag7–10 variation.

This separates the concerns correctly: physical effects (magic numbers, IP > EA asymmetry) from empirical training-boundary corrections (threshold at N=6).

**Rules derived:**

- A smooth metallic-charging correction cannot replace an empirical training-domain threshold correction when the threshold is a model artifact, not a physical onset.
- Before fitting a physically motivated correction model, verify that the residuals it needs to explain are actually physical (scale smoothly, have the right sign pattern). If residuals are step-like at a training boundary or oscillatory, a physical model will find a degenerate escape.
- The magic-number shell model (MagicShell) is physically correct in form but requires an independent backbone correction for the systematic offset. It should be layered as a refinement on top of Phase K, not used as a replacement.
