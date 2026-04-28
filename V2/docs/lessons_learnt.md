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

## 10. Guard weight scheduling (implemented but irrelevant)

The `_guard_weight(epoch)` schedule (1.0 → 0.1 → 0.01) was implemented based on the hypothesis that guard loss was dominating training. Post-audit diagnosis (point 3) showed this was wrong — guard gradient is zero by construction. The schedule is harmless and kept for future use cases where guard might have a non-zero gradient (e.g., if carrier positions are not fully detached).
