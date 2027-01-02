# README template: jevons v0.4.0 results section

Fill every {…} from `reports/v040_thinking/` after the audit (REVIEW-PACK Part 3) matches. Delete any sentence whose result didn't come out the way it's worded. Rules are at the bottom.

---

## v0.4.0: what does thinking cost?

**Setup.** Qwen3-4B (BF16) and Qwen's AWQ checkpoint (AWQ-Marlin), served by vLLM 0.35.0 on one NVIDIA A100 40 GB ({gpu_name}, enforced power limit {power_limit_w} W). Thinking was capped per request with vLLM's forced-end thinking budget at off, 256, 512, 1024, 2048, 4096, and uncapped up to 16,384 tokens. Datasets: GSM8K test ({n_gsm} questions) and MATH-500 ({n_math}). Runs used {c_main} concurrent requests ({c_math} for MATH-500), 3 sampling seeds, and temperature 0.6.

**Measurement.** Energy is GPU-board energy from NVML's energy counter, over steady-state generation only; model load is excluded. Gross energy is the headline; above-idle energy is shown beside it.

### Headline (pre-registered: BF16, MATH-500, c={c_math})

> On MATH-500, moving from a {b_a}-token to a {b_b}-token thinking budget cost {M} J of GPU-board energy per extra correct answer (95% interval {M_lo}–{M_hi}). Beyond {b_star} tokens, no further accuracy gain was detected, while energy per question kept rising by {dE} J per step.

- **Knee:** the smallest budget whose accuracy is within 2 points of uncapped was {b_star} tokens. It used {saved}% less GPU-board energy than uncapped ({saved_lo}–{saved_hi}%), with accuracy {acc_bstar} vs {acc_unc} (mean of 3 seeds).
- **GSM8K:** gains stopped being detectable after {b_star_gsm} tokens; {one sentence on its curve}.

### Accuracy and energy by budget
{table: budget | accuracy per seed (x/n) | mean thinking tokens | budget bound (%) | gross J per correct [min, max over seeds] | above-idle J per correct [min, max]}

{Figure 1: accuracy vs gross J per question, with 95% intervals}
{Figure 2: marginal J per extra correct answer by step; steps with no detectable gain are marked}

### Where the cost comes from
- **Position (P2):** in the fixed-length probe at c=16, each extra token cost {j_512_1k} J in the 512–1k band and {j_4k_8k} J in the 4k–8k band (BF16, range over 3 repeats). This is consistent with each new token reading the whole KV cache.
- **Precision (P3):** AWQ-Marlin's energy per token relative to BF16 rose from {r_1k} at 1k tokens to {r_8k} at 8k. A memory-traffic model predicted {p_1k} and 0.80; measured values were {within / not within} 0.10 of the prediction. So the AWQ advantage {shrank / did not shrink} as sequences grew.
- **AWQ thinking length (P4):** with no cap, AWQ thought {diff} tokens {more/fewer} than BF16 on the same questions (median {med}; 95% interval of the mean {lo}–{hi}). Lotfi et al. (2026) saw longer reasoning under 3- and 4-bit quantization on other models; this result is {consistent / not consistent} with that, for one 4-bit checkpoint.

### Prior work
This builds on, and is consistent with:
- **Jin, Wei & Brooks (2025):** test-time compute energy on A100 GPUs, with output-length sweeps on MATH500.
- **The Joules_per_thought project:** Qwen3-8B at batch 1, with forced thinking caps and per-token cost by context length.
- **Cavagna et al. (2026), SIMPLE law:** energy per token grows along the sequence; intelligence per joule peaks at an intermediate reasoning budget.
- **Oviedo et al. (Microsoft, 2025):** modeled per-query energy under test-time scaling.

To our knowledge, what this run adds is the marginal GPU-board energy per extra correct answer between adjacent enforced thinking budgets, with paired bootstrap intervals, under batched vLLM, plus the BF16 vs AWQ-Marlin comparison across budgets.

### Disclosures
- GPU-board energy only (NVML energy counter), not whole-system energy. Steady-state generation only.
- The thinking budget is vLLM's forced-end mechanism: when the budget runs out, vLLM inserts "I have to give the solution based on the thinking directly now." and `</think>`. It is not a Qwen feature.
- Per-question energy is attributed by each question's share of generated tokens; that is a model.
- Sampling at temperature 0.6, so accuracy varies by seed; seeds are never pooled into a larger n.
- Energy ranges over 3 repeats are [min, max], not confidence intervals.
- One model, one engine version, offline batches; not a live serving setup.
- Above-idle numbers are not comparable with v0.2 or v0.3 (different GPU and idle method). The A100 here was {at / below} its power limit ({mean_w} W mean), unlike the L4's 72 W cap in v0.3, so cross-GPU comparisons are not part of the result.
- The 16k probe point was dropped because it doesn't fit a 40 GB A100.
- {Deviations from the pre-registration, each with its reason, or "None."}
- {If drain-tail share of an uncapped block was over 10%: "The last step (4096 → uncapped) includes {x}% of time with fewer than {c} requests running."}
- {If the budget never bound above 2048 on GSM8K: say so.}
- Single-request runs (c=1) are reported separately: {one line or "not run"}.

---

## Wording rules (check before publishing)

**Banned:**
- "falsified", "proves", "disproves", "overturns", "first", "novel"
- "wall-plug", "total energy", "system energy"
- "significant" or "significantly" about any budget step
- "95% CI" on 3 repeats
- "quantization saves energy" (in general)
- "Qwen's thinking budget"
- "production" or "under load"
- any comparison of above-idle energy with v0.2 or v0.3
- an L4 vs A100 comparison presented as a result

**Use instead:**
- "consistent with"
- "GPU-board energy"
- "no detectable accuracy gain"
- "to our knowledge" before any claim of something not done before
- "x/n per seed"
- "range over 3 repeats"
- "AWQ-Marlin in vLLM" (not "4-bit")

**Pass:** `grep -niE "falsif|prove|wall-plug|total energy|system energy|significan|first|novel|95% CI|production|under load" README.md` should return nothing in the v0.4 section, apart from "first" used for ordering (as in "the first band").
