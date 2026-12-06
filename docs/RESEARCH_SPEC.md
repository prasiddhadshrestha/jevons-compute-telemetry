# JCT Research Redesign: Reliability-Constrained Inference Efficiency, Energy Break-Even, and the Jevons Rebound

## 0. Strategic Direction
Do not treat manually forced extra inference passes as proof of Jevons Paradox. The research separates two connected but distinct investigations:
- **Layer A (Micro-level Engineering, GPU-measurable):** Does `4-bit` quantization remain energy-efficient when accounting for independent verification and bounded retries needed to achieve equivalent task reliability? Primary metric: **Joules per independently verified correct task** ($E_{\text{success}} = E_{\text{inc}} / N_{\text{verified\_correct}}$).
- **Layer B (Macro-level Economics, Analytical Sensitivity):** Given an empirical engineering energy ratio $r_e = E_{\text{success}}(\text{4-bit}) / E_{\text{success}}(\text{BF16})$, what demand multiplier $m^* = 1/r_e$ and critical price elasticity $\varepsilon^*$ eliminate aggregate energy savings (without assuming a rebound occurs)?

---

## 1. Hypotheses
- **H1 (Quantization efficiency):** `NF4 4-bit` reduces incremental GPU board energy per block relative to native `BF16` on `L4`.
- **H2 (Reliability penalty):** `NF4 4-bit` degrades first-pass accuracy relative to `BF16` on a stratified benchmark (tested separately on `GSM8K` vs. `MATH Level 3-4`).
- **H3 (Reliability-constrained break-even, Phase 2):** There is a measurable boundary $k^*$ beyond which quantized inference + independent verification + bounded retries exceeds baseline energy for equivalent reliable work.
- **H4 (Economic rebound threshold, Phase 3):** Given $r_e$, there is a calculable demand multiplier $m^*$ and elasticity $\varepsilon^*$ where aggregate energy $E_1 / E_0 \ge 1$.

---

## 2. Phase 0-1 Methodology (Locked Decisions)

### 2.1 Benchmark & Model Configuration
- **Model & Hardware:** `Qwen/Qwen3-4B` (pinned commit SHA, `enable_thinking=False`, greedy `do_sample=False`, initial `max_new_tokens=512`) on a single **NVIDIA `L4` (`24 GB`, native `BF16`)**.
- **Stratified Evaluation Set (`60` Prompts Pilot / Calibration):**
  - `40` prompts from `openai/gsm8k` (`test` split, fixed seed).
  - `20` prompts from `hendrycks/MATH` (`test` split, Level 3-4 numeric/scalar answers, fixed seed).
  - Disjoint `3`-prompt warm-up set kept separate from the `60` scored prompts.
- **Stratified Reporting Rule:** `GSM8K-40` and `MATH-20` MUST be reported as **separate strata** in all primary tables alongside pooled totals. Pooled accuracy must never conceal difficulty-specific degradation.
- **Frozen Protocol & Truncation:** Freeze prompt IDs, dataset versions/SHA-256 hashes, prompt template, schema normalization, and evaluation rules before execution. Log `truncated=True/False` explicitly for every generation hitting `max_new_tokens=512`.
- **Quality/Coverage Constraint:** Always report `first_pass_accuracy`, `final_correctness`, `coverage` (valid schema fraction), and `failure_rate`. Energy savings cannot compensate for silently reduced task completion.

### 2.2 Device-Level Energy Accounting & Thermal Stability
- **NVML Board Energy vs. Total System Energy:** NVML reports coarse **device-level GPU board power only** (excludes CPU, host RAM, storage, and datacenter cooling/PUE). Energy is integrated over synchronized `60`-prompt workload blocks (`torch.cuda.synchronize()` at start/end), never claimed as isolated single-prompt energy.
- **NVML Sensor Validation (Phase 0):** Validate empirical NVML `powerUsage` unique-value refresh interval (`dt_sensor_ms`) under step load before trusting a `50 ms` polling rate.
- **Thermal & Idle Stability Gate (Pre-Block):**
  - Do **not** require cooling back to cold-start ambient temperature.
  - After unloading prior weights, require **`|dT/dt| <= 0.1 C/s` over `20s`** AND **idle power variation within `5%`** over the `20s` window (`max_wait = 120s`).
  - If `120s` expires without stability, log the timeout and proceed only with an explicit `unstable_condition=True` flag on that block.
  - Use the final stable `15-20s` idle mean $\bar{P}_{\text{idle}}(c, b)$ to compute $E_{\text{inc}}(c, b) = E_{\text{gross}}(c, b) - \bar{P}_{\text{idle}}(c, b) \cdot T(c, b)$.
- **Telemetry & Confounders:** Continuously record GPU temperature, SM/memory clocks, power, utilization, and performance state (`P-state`) throughout every block. Do not force identical clocks/P-states; log and analyze them as potential confounders.

---

## 3. Statistical Analysis & Pilot Sizing (Phase 0-1)
- **Counterbalanced Pilot Design:** Run **`3` paired blocks (`6` blocks total)** in counterbalanced **`AB / BA / AB`** order (`BF16` vs. `NF4 4-bit`) within one session. Treat these `3` paired blocks strictly as a **calibration pilot**, not final statistical proof.
- **Power & Minimum Detectable Effect (MDE):**
  - Target **10% relative difference** in $E_{\text{success}}$ (`Joules per independently verified correct task`) as the minimum practically meaningful engineering effect.
  - Target **`80%` power** at **`alpha = 0.05`** (two-sided paired test) for full experiment sample sizing.
  - Compute required paired blocks $B_{\text{req}}$ conservatively from observed pilot paired differences $\Delta_b$. Because $n=3$ pairs yields a wide variance CI, flag $B_{\text{req}}$ as **provisional** and trigger additional calibration pairs if pilot variance is high.

---

## 4. Phase 2-4 Scope (Deferred Until Phase 0-1 Validates)
- **Phase 2 (Adaptive Verification, Conditions C/D/E/F):** Independent Python verifier + bounded retries, retry distribution, and physical $k^*$ break-even. *(Phase 1 schema reserves `attempt_index`, `retry_count`, and `failure_reason` fields, with retry engine disabled.)*
- **Phase 3 (Layer B Economic Rebound):** Model $E_1 / E_0 = r_e \cdot (p_1 / p_0)^{-\varepsilon}$, keeping $r_e$ strictly distinct from inference price ratio $p_1 / p_0$, plus $m^* = 1 / r_e$ and $\varepsilon^* = \ln(1/r_e) / \ln(p_0/p_1)$ sensitivity surfaces showing both savings-surviving and rebound regimes.
- **Phase 4 (Future Real-World Validation):** External pricing histories, API usage, and adoption evidence.
