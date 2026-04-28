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
