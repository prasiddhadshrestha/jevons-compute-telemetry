# jevons v0.4.0 spec: what does thinking cost?

> **Locked Amendments (2026-12-20, before any v0.4.0 data):**
> 1. **GPU:** Lock A100 40 GB. Abort any session if `nvmlDeviceGetName` OR `nvmlDeviceGetEnforcedPowerLimit` differs from the pilot.
> 2. **Block P:** Cap at `L` in `{512, 1024, 2048, 4096, 8192}`, all at `c = 16` (16k x 16 requires ~38.6 GB BF16 KV + 8 GB weights = 46.6 GB, which does not fit on A100 40 GB). Do not add 16k at `c = 8`.
> 3. **Block C1:** Included behind `RUN_BLOCK_C1 = True` (GSM8K first 100 from seed-42 shuffle, `max_num_seqs=1`, all 7 conditions, both precisions, seed 0; reported separately from `c = 16`).
> 4. **Uncapped concurrency:** Keep `c = 16` across all budgets; record actual mean uncapped MATH-500 length in pilot summary. If Pilot Check 5 shows any preemption on MATH-500, move **all** MATH-500 budgets to `c = 8` (GSM8K stays `c = 16`).

For GIT. This is the experiment: question, design, pilot, locked analysis, outputs, budget, acceptance checks. How to build it is GIT's call.

Grounded in `prasiddhadshrestha/jevons-compute-telemetry` main `df73a69` (v0.3.0 code unchanged since `200516d`). Sources checked 2026-12-20; list at the end.

---

## 1. Question

As Qwen3-4B is allowed to think longer, how much GPU-board energy does each extra correct answer cost, and at what thinking budget does extra thinking stop buying detectable accuracy?

Two secondary questions:
- **Position cost:** does each generated token cost more energy the later it sits in the sequence (because every new token must read the whole KV cache)?
- **Precision:** does AWQ-Marlin's energy advantage over BF16 (59–63% per correct answer at ~270 tokens in v0.3.0) shrink as thinking gets longer?

## 2. Predictions (written before any data)

- **P1, plateau:** accuracy rises with budget and flattens; on GSM8K it flattens by ~1k thinking tokens, on MATH-500 later. Energy keeps rising, so marginal J per extra correct answer rises steeply between the last budgets.
- **P2, position cost:** marginal J per token rises with sequence length at c=16.
- **P3, AWQ shrinks with length.** Memory-traffic model, per decode step per sequence at concurrency c: bytes ≈ W/c + L·k, with W = 8.0 GB (BF16), 2.67 GB (AWQ checkpoint), k = 147,456 B/token of BF16 KV cache (2 × 36 layers × 8 KV heads × 128 dims × 2 B). KV cache stays BF16 in both. Predicted AWQ/BF16 energy-per-token ratio at c=16: ~0.42 at L=512, ~0.70 at L=4k, ~0.80 at L=8k (BF16 ≈ 0.50 + 1.21 GB per step per sequence, AWQ ≈ 0.17 + 1.21 GB). Claim only the direction, and whether measured is within ±0.10 of predicted.
- **P4:** AWQ may think longer than BF16 on the same question (Lotfi et al. 2026 saw this for 3- and 4-bit AWQ on R1-distilled models). Report it; it changes energy per correct answer independently of kernel speed.

## 3. How the thinking budget is enforced (checked)

- vLLM 0.35.0 (the version v0.3.0 pinned) has `SamplingParams.thinking_token_budget` (per request) and `vllm.config.ReasoningConfig(reasoning_start_str, reasoning_end_str)` passed to `LLM(...)`. Confirmed in the v0.35.0 source (`vllm/sampling_params.py`, `vllm/v1/worker/gpu/sample/thinking_budget.py`) and the v0.35.0 docs (`docs/features/reasoning_outputs.md`).
- Mechanism: counting starts at `<think>`. When the count reaches the budget, vLLM forces `reasoning_end_str` token by token, then the model writes its answer. The docs suggest a transition phrase inside the end string. **Lock:** `reasoning_end_str = "I have to give the solution based on the thinking directly now.</think>"` (the docs' offline example, verbatim). Forced tokens are generated tokens and count toward energy.
- It works on raw token streams, so v0.3.0's pre-rendered prompt path (`llm.generate` on `apply_chat_template` output) still works: the budget logic scans the prompt plus output for the start and end markers.
- **Off** = `enable_thinking=False` in `apply_chat_template` (Qwen's hard switch; the template inserts an empty think block, so the budget never triggers). Off is not budget 0.
- Qwen's own docs say open-source frameworks don't have a built-in thinking budget and describe a two-pass early stop instead. So results describe **vLLM's forced-end budget**, not a Qwen feature. Say so in the README.
- vLLM 0.18.0 silently ignored a budget passed via `extra_args`. The pilot must verify enforcement on every request (Section 6).

## 4. Design (locked)

| Factor | Levels |
|---|---|
| Model | `Qwen/Qwen3-4B` (BF16) and `Qwen/Qwen3-4B-AWQ` (AWQ-Marlin), revisions pinned by SHA as in v0.3.0 |
| Engine | vLLM 0.35.0, `enable_prefix_caching=False`, `kv_cache_dtype` auto (BF16) |
| Thinking | off, 256, 512, 1024, 2048, 4096, uncapped |
| Datasets | GSM8K test, all **1,319** questions (the coordinator's pitch said 500; the test split is 1,319, and the full set is affordable). MATH-500 (`HuggingFaceH4/MATH-500`), all 500 |
| Concurrency | `max_num_seqs=16`, all prompts submitted at once (same meaning as v0.3.0) |
| Seeds | 3 (0, 1, 2). Per-request seed derived from (seed, task_id) |
| GPU | One Colab A100 variant for every cell (Decision 2). Abort a session if `nvmlDeviceGetName` differs from the pilot's |

**Sampling (all cells, including off):** temperature 0.6, top_p 0.95, top_k 20, min_p 0. This is Qwen's thinking-mode setting; Qwen warns against greedy decoding in thinking mode. One setting everywhere so that budget is the only knob. Off-mode accuracy will differ from v0.3.0's greedy 35–36/40; don't compare them.

**Prompt (both datasets):** user message `{question}\n\nPlease reason step by step, and put your final answer within \boxed{}.`, no system prompt. This changes v0.3.0's GSM8K prompt, so v0.3.0 and v0.4 accuracy are not comparable.

**Token limits:**
- off: `max_tokens=2048`
- budget b: `max_tokens = b + 1,100` (forced phrase plus answer allowance)
- uncapped: no budget, `max_tokens=16384`; call it "uncapped up to 16,384 tokens" everywhere
- `max_model_len = 17408`

**Run unit.** One engine instance per (dataset, precision, seed). Inside it, the 7 thinking conditions run as separate measured blocks in a seed-randomized order (log `order_position`). Loading the model once per instance instead of once per cell saves ~40 model loads; v0.3.0 used one subprocess per cell. Between blocks: 30 s idle window with the model loaded (`idle_loaded_w`). Before load: v0.3.0's VRAM-clear stability wait (`idle_clear_w`, same thresholds as `evaluate_stability`: |dT/dt| ≤ 0.1 °C/s, idle spread ≤ 5%). Above-idle energy uses `idle_clear_w` (v0.3.0 convention). Report both idles.

**Energy reading on the A100 (change from v0.3.0).** NVML's docs say `nvmlDeviceGetPowerUsage` returns instantaneous power on GA100 (A100), while on other Ampere-or-newer GPUs (the L4) it returns a 1-second average. Yang et al. found A100 power readings cover only ~25% of runtime (25 ms window every ~100 ms). So:
- Primary energy per block: `nvmlDeviceGetTotalEnergyConsumption` (mJ since driver load; Volta or newer) read at block start and end.
- Keep the 10 Hz power trace (`GpuPowerMonitor` / `BlockMonitor`) for the power profile and as a cross-check.
- Also log `nvmlDeviceGetEnforcedPowerLimit` once per instance. A100 limits: 400 W SXM, 250 W (40 GB PCIe), 300 W (80 GB PCIe). Unlike the L4 at its 72 W cap, a 4B model probably won't hit the A100's cap, so power can vary with length. That's measured, not assumed.

**Block P, position probe.** For L in {512, 1k, 2k, 4k, 8k}: 16 fixed prompts, `ignore_eos=True`, `max_tokens=L`, thinking off, c=16, both precisions, 3 repeats. Marginal J per token in band (L_prev, L] = ΔE / (16·ΔL). This is the clean test of P2 and P3; batched-run attribution by position is not.

**Block C1, concurrency 1 (optional, Decision 3).** GSM8K first 100 questions (by seed-42 shuffle as v0.3.0), all 7 conditions, both precisions, seed 0 only.

**Logged per request:** task_id, thinking tokens (between `<think>` and `</think>`), answer tokens, total tokens, whether the budget forced the end, finish_reason, parsed answer, correct, prompt tokens.

**Logged per block:** energy-counter J, integrated-power J, duration, idle_clear_w, idle_loaded_w, mean/peak W, mean SM clock, temp, pstates, peak memory, vLLM preemption count, **drain tail** (seconds from when fewer than 16 requests remain to block end), GPU name, enforced power limit, driver, versions.

**Grading:**
- Grade only text after the last `</think>`. No `</think>` (truncated mid-thinking) = incorrect, reason `truncated_in_thinking`.
- GSM8K: v0.3.0's `verify_output` (in the notebook worker) unchanged.
- MATH-500 needs more. Answers are LaTeX expressions (fractions, radicals, intervals, sets, text), so numeric `Fraction` matching fails. Use Hugging Face Math-Verify (`parse(gold)`, `parse(pred)`, `verify(gold, pred)`, gold first since `verify` is asymmetric; wrap gold in `$...$`), with a per-item timeout. Pin its version in the manifest.

## 5. Primary metric and uncertainty (locked before data)

For dataset d, precision p, budget b, seed s: gross energy `E` (energy counter, generation block only), correct count `C`. Budgets in order b0 = off < 256 < 512 < 1024 < 2048 < 4096 < uncapped.

**Marginal cost of step k:**
`M_k = [Ē(b_{k+1}) − Ē(b_k)] / [C̄(b_{k+1}) − C̄(b_k)]`, means over 3 seeds, in joules of GPU-board energy per extra correct answer. Gross is primary; above-idle is reported alongside.

**Uncertainty:** paired question bootstrap, 10,000 resamples, percentile 95% interval.
- Unit = question. Each question carries its correctness and energy share for every budget and seed. Resample question indices once per draw and use the same indices for every budget (paired).
- Per-question energy share = block E × (generated tokens of that request / block's generated tokens). Token share is a model of attribution; say so. The pilot reports the prefill share of tokens; if prompt tokens are over 3% of block tokens, add them with weight 1.
- In each draw compute ΔE, ΔC and M_k.

**Decision rule per step:**
- If ΔC's 95% interval has lower bound > 0: report M_k with its interval. If over 2.5% of draws have ΔC ≤ 0, the upper bound is "unbounded".
- Otherwise: report "no detectable accuracy gain" plus ΔE per question with its interval. That's the cost with no measured return, which is the plateau result.

**Knee (secondary, locked):** b* = smallest budget whose accuracy deficit vs uncapped has a 95% upper bound below 2 percentage points (paired bootstrap). Report energy saved at b* vs uncapped, gross, with interval.

**Pre-registered headline cell:** BF16, MATH-500, c=16. Everything else is reported descriptively. 24 marginal steps exist (6 × 2 datasets × 2 precisions); no "significant" language on any of them.

**Other locked rules (from v0.3.0's audit):**
- Never pool seeds into a bigger n. Accuracy is x/1,319 or x/500 per seed, plus the seed mean with its question-bootstrap interval.
- n=3 energy repeats: report [min, max], not a 95% CI.
- Report truncation (`length` finish and `truncated_in_thinking`) per cell.
- Thinking length AWQ vs BF16 (P4): paired per question, uncapped condition, median and mean difference with bootstrap interval.

## 6. Pilot first, with go/no-go

**Pilot (~1 A100 hour):** GSM8K first 100 + MATH-500 first 50 (seed-42 shuffle), seed 0, both precisions, conditions {off, 512, 2048, uncapped}, c=16. One repeat of the first block at the end of each instance. Block P with 1 repeat.

**Go only if all pass:**
1. **Budget enforced:** every budgeted request has thinking tokens ≤ b + (forced-phrase token count). 100%, no exceptions.
2. **Answers survive forcing:** ≥95% of budgeted completions that ended normally contain a parseable `\boxed{}` after `</think>`.
3. **Energy counter agrees:** per block of ≥60 s, energy counter and integrated 10 Hz power agree within 5%. If they disagree, the counter is primary; report the gap and keep going only if the gap is stable across blocks (spread ≤2 points).
4. **Repeat stability:** the repeated block's gross J within 3% of the first.
5. **No preemptions** at c=16 in any block. If there are any, fix memory settings and re-pilot.
6. **Idle stable** before each instance, with the same GPU name and power limit in every session.
7. **Grader check:** Pras (or a second checker) hand-checks 30 MATH-500 answers marked wrong and 20 marked right. At most 2 of 50 disagreements.
8. **Budget re-projection:** recompute the full run from measured tokens and tok/s. Go only if the projected total is ≤300 units including the margin.

**If no-go:** fix and re-pilot. If check 1 fails and can't be fixed in vLLM 0.35.0, stop and report back; the experiment depends on it.

## 7. Colab budget

Colab doesn't publish per-GPU rates in its docs. A third-party check (McCormick, March 2026) found **A100 40 GB 5.40 units/h, A100 80 GB 7.52, L4 1.71**, at $0.10 per unit. The pitch's guess of ~12/h was too high. Confirm the live rate in Colab's resources panel in the first session.

Token estimates use reported Qwen3-4B thinking lengths: GSM8K ~1,350 tokens, MATH-500 ~4,460 (arXiv 2510.02249, Table I), and v0.3.0's measured ~270 tokens/answer with thinking off. Throughput assumptions on A100 40 GB, c=16 (from bandwidth scaling of v0.3.0's L4 267 tok/s BF16): BF16 ~1,300 tok/s on GSM8K, ~1,000 on MATH-500; AWQ ~2,200 and ~1,500. The pilot replaces these.

| Stage | A100 hours | Units (40 GB) |
|---|---|---|
| Pilot | ~1.1 | ~6 |
| GSM8K 1,319 × 7 conditions × 2 precisions × 3 seeds (~8.5M tokens per seed-precision) | ~9.2 | ~50 |
| MATH-500 × 7 × 2 × 3 (~6.7M tokens per seed-precision) | ~10.4 | ~56 |
| Block P position probe | ~1.0 | ~5 |
| Subtotal, × 1.3 for restarts and idle-connected time | ~28 | **~150** (80 GB: ~210) |
| Optional Block C1 (c=1) | ~2.6 (×1.3) | ~18 |

**Hard stop:** pause and report if spent units pass 350, whatever stage it's in. Every block appends to the manifest on Drive as it finishes, so a dropped Colab session resumes at the next unfinished block.

## 8. Outputs

- `reports/v040_thinking/` manifest (one record per block, per-request traces) and summary JSON, rebuilt by a reproduce script the way `scripts/reproduce_v030.py` rebuilds v0.3.0.
- Figure 1, the curve: accuracy vs gross J per question for each budget, per dataset and precision, with bootstrap intervals.
- Figure 2: marginal J per extra correct answer by step, with "no detectable gain" steps marked.
- Figure 3: marginal J per token vs position (Block P), BF16 and AWQ, with the P3 prediction line.
- Figure 4: AWQ/BF16 gross energy ratio by budget.
- Table: per cell accuracy (per seed), mean thinking tokens, % of requests where the budget forced the end, truncation, gross and above-idle J per correct answer [min, max], drain tail share, preemptions.
- Knee b* and energy saved, per dataset and precision.

## 9. What it extends in the repo

- `src/jct/telemetry.py`: `GpuPowerMonitor`, `integrate_joules`, `compute_incremental_joules`, `evaluate_stability` are reused. Energy-counter reads are new.
- `src/jct/v03_ablation.py`: `AblationCellRecord`, `AggregatedCell`, `generate_v03_schedule`, `decompose_v03_ablation` are the pattern. v0.4 records add dataset, seed, thinking_budget, thinking/answer tokens, forced-end count, counter J, idle_loaded_w, preemptions, drain tail, power limit.
- `notebooks/jct_v030_vllm_awq_l4.ipynb` worker: `verify_output` (GSM8K) and `BlockMonitor` are reused. The L4-only guard becomes the A100 pin. MATH-500 grading via Math-Verify is new.
- `scripts/reproduce_v030.py` is the pattern for the v0.4 reproduce script. `tests/test_v03_ablation.py` is the pattern for tests of the new aggregator, including the bootstrap and decision rule on synthetic data with known answers.

## 10. Acceptance checks before results go public

- Tests cover: budget-enforcement check, the "grade after `</think>`" rule, Math-Verify cases (fraction vs decimal, `\frac12`, intervals, sets, text answers), the M_k decision rule (positive, zero and negative ΔC), the knee rule, and the token-share attribution.
- The reproduce script regenerates every table and figure number from the manifest alone.
- The manifest records GPU name, power limit, driver, vLLM/torch/transformers/Math-Verify versions, model SHAs, dataset SHA-256s, sampling settings, reasoning_end_str and seeds.
- Every pilot go/no-go result is archived, including failures.

## 11. Caveats carried over and new

Carried from v0.3.0 (still true):
- GPU-board energy from NVML only, never "wall-plug" or "total".
- Steady-state generation only; model load and compile are excluded.
- One model family, one engine version, offline batches, not production serving.
- Above-idle numbers are not comparable across versions or GPUs.

New:
- The A100 is not power-capped the way the L4 was, so L4 vs A100 comparisons are a bonus, never the headline.
- Per-question energy is attributed by token share.
- Results describe vLLM's forced-end budget mechanism.
- Sampling, not greedy, so accuracy has seed noise.
- Colab hosts and A100 variants can differ between sessions, which is why every block logs the GPU and the run aborts on a mismatch.

## 12. What's new vs prior work (claim with "to our knowledge")

- **Jin, Wei & Brooks 2025** (arXiv 2505.14733), closest: A100, NVML, R1-distilled Qwen2.5 1.5–32B, MATH500, SGLang. They sweep max output length by truncation, report energy per query and accuracy per Wh. No per-correct-answer or forced-answer budget.
- **Joules_per_thought** (GitHub, ViratGarg2; not peer-reviewed), also very close: Qwen3-8B, batch 1 in Hugging Face, forced `</think>` at fractions and fixed caps on AIME, 200 MATH-500 problems, per-token cost by context length. Batch 1 only; no marginal per-correct metric.
- **Cavagna et al. 2026, SIMPLE law** (arXiv 2611.03330): H100 TensorRT-LLM traces. Energy per token grows along the sequence through the KV cache, and intelligence per joule peaks at an intermediate reasoning budget. Uses accuracy ÷ energy, not marginal per extra correct.
- **Oviedo et al. (Microsoft) 2025** (arXiv 2509.20241): modeled, not measured, 8×H100 FP8. Test-time-scaling queries ~13× the energy of ordinary ones (median 3.91 Wh); energy roughly linear in output tokens. No accuracy.
- **Lotfi et al. (Meta) 2026** (arXiv 2606.00206): 3- and 4-bit AWQ/GPTQ lengthen reasoning (3-bit AWQ: 4.5× on MATH-500 for R1-Distill-1.5B). No energy.
- **Wilhelm et al., EuroMLSys 2025** (arXiv 2603.20224): energy per token; chain of thought 120–150× baseline energy on an L40S at batch 1.

**What v0.4 adds, narrowly:** (1) marginal gross GPU-board energy per extra correct answer between adjacent enforced thinking budgets, with paired bootstrap intervals and a locked no-detectable-gain rule, under batched vLLM on one GPU; (2) BF16 vs AWQ-Marlin across budgets, testing a stated memory-traffic prediction (P3); (3) gross vs above-idle split on a GPU running below its power cap. Nothing here is "first".

## 13. Sources

- vLLM 0.35.0 source: `vllm/sampling_params.py` (`thinking_token_budget`), `vllm/v1/worker/gpu/sample/thinking_budget.py`, `vllm/config/reasoning.py`, `docs/features/reasoning_outputs.md` (tag v0.35.0, github.com/vllm-project/vllm)
- vLLM docs, reasoning outputs: https://docs.vllm.ai/en/latest/features/reasoning_outputs.html
- vLLM forum, budget ignored via extra_args in 0.18.0: https://discuss.vllm.ai/t/thinking-token-budget-silently-ignored-when-passed-via-extra-args-in-vllm-0-18-0/2533
- Qwen quickstart (enable_thinking, sampling, no greedy, budget only via Model Studio or two-pass): https://qwen.readthedocs.io/en/latest/getting_started/quickstart.html
- Qwen3-4B config (36 layers, 8 KV heads, head_dim 128): https://huggingface.co/Qwen/Qwen3-4B ; AWQ checkpoint 2.67 GB: https://huggingface.co/Qwen/Qwen3-4B-AWQ
- Colab unit rates (third party, March 2026): https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- A100 datasheet (TDP, bandwidth): https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- NVML device queries (GetPowerUsage on GA100, GetTotalEnergyConsumption, GetEnforcedPowerLimit): https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html
- Yang, Adámek & Armour, Part-time power measurements: https://arxiv.org/abs/2312.02741
- Math-Verify: https://github.com/huggingface/Math-Verify
- Qwen3-4B thinking lengths (GSM8K 1,348.6, MATH500 4,458.6 tokens): https://arxiv.org/pdf/2510.02249
- Prior work as listed in Section 12.
