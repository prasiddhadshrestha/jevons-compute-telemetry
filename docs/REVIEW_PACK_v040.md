# jevons v0.4 review pack

For whoever reviews GIT's v0.4 work next week: OWNGIT or a fresh Claude chat. You need three things: this file, `SPEC.md` (same folder) and the repo. `audit_recompute.py` (same folder) is the independent recompute for Part 3. It was tested on synthetic data with a known answer on 2026-12-20.

Ground rules:
- Reviewers never change code. Findings go to GIT as: what's wrong, the evidence (file:line or command output), and what passing looks like.
- SPEC.md wins over anything in the branch. Any difference from it is a **deviation** and has to be listed in the README, or fixed.
- Pras hasn't settled SPEC.md's four defaults (full GSM8K, A100 40 GB, no single-request arm, no L4 rerun). Review against whatever the branch's manifest says was chosen, and check that the README says the same.
- The single-request arm (Block C1, concurrency 1) is **optional**. If it's absent, skip every check marked C1.

Setup:

```
git clone https://github.com/prasiddhadshrestha/jevons-compute-telemetry.git
cd jevons-compute-telemetry
git fetch origin && git checkout <GIT's v0.4 branch>
uv sync && uv run pytest -q
```

---

## Part 1. Code review checklist (before any Colab units are spent)

Each check has a pass condition. One failure blocks the pilot.

### 1.1 Pins
- **Verify:** `git grep -n "vllm==\|VLLM_PIN"`. Then open the manifest-writing code and confirm it records: GPU name, enforced power limit, driver, vLLM, torch, transformers and Math-Verify versions, both model revision SHAs, dataset SHA-256 for GSM8K and MATH-500, sampling settings, `reasoning_end_str` and seeds.
- **Pass:** vLLM is pinned to 0.35.0, and every field above is written to the manifest, not only printed.

### 1.2 The thinking cap reaches vLLM
- **Verify:**
  - `git grep -n "thinking_token_budget"` shows it passed as a top-level `SamplingParams(thinking_token_budget=...)` argument.
  - `git grep -n "extra_args"` must not carry the budget: vLLM 0.18.0 silently ignored it there.
  - `git grep -n "ReasoningConfig\|reasoning_config"` shows `LLM(..., reasoning_config=ReasoningConfig(reasoning_start_str="<think>", reasoning_end_str=...))`, with the end string exactly SPEC.md's.
  - The off condition renders the prompt with `enable_thinking=False`. It is not budget 0.
  - Uncapped sets no budget, with `max_tokens=16384`.
  - Budget b sets `max_tokens = b + 1100`.
- **Pass:** all six hold. If the budget is set anywhere other than `SamplingParams`, fail.

### 1.3 Thinking tokens are counted correctly
- **Verify:** find where thinking tokens are counted. They must be the tokens between `<think>` and `</think>`, found by token id via `tokenizer.convert_tokens_to_ids`, not by string search on decoded text, and they must include the forced phrase. Find the per-request "forced end" flag.
- **Pass:** a unit test builds a fake token list with a known thinking length and a forced phrase, and gets the right count and flag.

### 1.4 Grading
- **Verify:**
  - Grading uses only text after the last `</think>`. A missing `</think>` gives incorrect with reason `truncated_in_thinking`.
  - GSM8K uses v0.3.0's `verify_output` unchanged; diff it against the v0.3.0 notebook worker.
  - MATH-500 uses Math-Verify as `verify(parse(gold), parse(pred))`, gold first, with gold wrapped in `$...$` and a per-item timeout.
- **Pass:** tests cover fraction vs decimal, `\frac12`, an interval, a set, a text answer, a `\boxed{}` that appears only inside thinking (must be ignored), and truncation.

### 1.5 Accounting identical to v0.3.0
- **Verify:**
  - Above-idle energy is computed by `jct.telemetry.compute_incremental_joules(gross, idle_watts, duration)`, unchanged, using `idle_clear_w`: the VRAM-clear, pre-load idle measured with v0.3.0's thresholds (|dT/dt| ≤ 0.1 °C/s, spread ≤ 5%).
  - Gross is primary everywhere.
  - Energy per correct answer is J ÷ correct count, same as `AblationCellRecord.e_success_gross` and `e_success_inc`.
  - `idle_loaded_w` is logged, not used.
  - Run `uv run python scripts/reproduce_v030.py && git diff --exit-code reports/v030_ablation/`.
- **Pass:** v0.3.0 numbers reproduce byte for byte; v0.4 didn't break v0.3.0. Feeding the v0.4 aggregator one v0.3.0-shaped fake block gives the same above-idle J as `compute_incremental_joules`.

### 1.6 A100 energy reading
- **Verify:** block energy comes from `nvmlDeviceGetTotalEnergyConsumption`, read at block start and end and **divided by 1,000** (it returns millijoules). The 10 Hz power trace is kept alongside. `nvmlDeviceGetEnforcedPowerLimit` is logged.
- **Pass:** a test with a fake counter (for example 1,000,000 → 1,450,000 mJ) gives 450 J, not 450,000.

### 1.7 Analysis runs end to end on synthetic data
- **Verify:** there's a dry run that needs no GPU. It writes a fake manifest in the real schema, then runs the aggregator, bootstrap, decision rule, knee, reproduce script and every figure. Run it.
- Then convert the same fake manifest to `audit_recompute.py`'s two CSVs (Part 3) and run both.
- **Pass:**
  - The dry run finishes with no errors.
  - Point estimates (ΔC, ΔE, M per step, knee budget) match `audit_recompute.py` exactly.
  - Interval ends match within 5%; the bootstraps are separate random draws.
  - Fake data with a flat top (last two budgets equal accuracy) must produce "no detectable accuracy gain" on those steps.

### 1.8 Analysis plan locked before data
- **Verify:**
  - `git log --format='%h %ad %s' --date=iso -- <analysis files>` versus `git log --format='%h %ad %s' --date=iso -- reports/` and the `run_id` timestamp inside the first pilot manifest.
  - The locked values must be in code or config: 10,000 draws, paired question bootstrap, token-share attribution, the decision rule, the 2-point knee margin, and the headline cell (BF16, MATH-500, c=16).
- **Pass:** the commit that locks these comes before the first manifest's timestamp. Any later change to them shows up in the README as a deviation, with the reason.

### 1.9 Checkpoint and resume after a Colab disconnect
- **Verify:** in the dry run (or a tiny GPU run), kill the process mid-block, restart, and let it finish. Then inspect the manifest.
- **Pass:**
  - Each block is appended to Drive as it finishes.
  - On restart, completed blocks are skipped (matched by dataset, precision, seed, budget and a config hash).
  - The half-finished block is thrown away and rerun, never merged.
  - No duplicate or missing (dataset, precision, seed, budget) rows.
  - The seed-randomized block order is unchanged.
  - Every row records which Colab session ran it.

### 1.10 Raw data archived and not gitignored
(The rlhf v0.4.x reproduction broke this way: Phase 2 kept only means, so per-prompt claims couldn't be tested. jevons v0.3.0's manifest also has only per-cell totals and no per-question rows.)
- **Verify:**
  - `git check-ignore -v reports/v040*/*` prints nothing.
  - `.gitignore` has no pattern matching `*.jsonl`, `*.json`, `*.gz` or `reports/`.
  - After the pilot, `git ls-files reports/` lists the pilot manifest, per-request traces and power traces.
- **Pass:**
  - Per-request rows are in git: task_id, dataset, precision, seed, budget, thinking tokens, answer tokens, forced-end flag, finish reason, parsed answer, correct, prompt tokens.
  - Block rows are in git: counter J, integrated-power J, duration, both idles, power limit, preemptions, drain tail, GPU name.
  - Raw completion text is archived somewhere reachable: in git, or as a release or Hugging Face dataset if it's too large, with its SHA-256 in the manifest.

### 1.11 Run guards
- **Pass:**
  - The run aborts if the GPU name differs from the pilot's.
  - vLLM preemptions are counted per block.
  - The drain tail (seconds after fewer than 16 requests remain) is logged per block.
  - Per-request seeds come deterministically from (seed, task_id).
  - Block order is randomized per seed and logged as `order_position`.

### 1.12 C1 (only if the single-request arm is in)
- **Pass:** it uses the first 100 GSM8K questions of the seed-42 shuffle (v0.3.0's `random.Random(42)` order), `max_num_seqs=1`, all 7 conditions, both precisions, seed 0. It's reported separately and never pooled with c=16.

---

## Part 2. Pilot go/no-go

The pilot is SPEC.md Section 6: GSM8K first 100 plus MATH-500 first 50, seed 0, both precisions, conditions {off, 512, 2048, uncapped}, c=16. Each instance's first block runs again at the end. Block P runs once. Call it from the pilot files alone; every check must pass.

| # | Check | How to compute from pilot files | Go if |
|---|---|---|---|
| 1 | Budget holds | For every budgeted request: thinking_tokens ≤ b + n_phrase, where n_phrase = token count of `reasoning_end_str` by the pinned tokenizer | 100% of requests. One violation is no-go |
| 2 | Answers survive the forced end | Among budgeted requests with finish_reason `stop`: share with a parseable `\boxed{}` after `</think>` | ≥ 95% |
| 3 | Energy counter vs power trace | Per block ≥ 60 s: (counter J − integrated J) ÷ counter J | Within ±5%. If outside, the gap is stable across blocks (spread ≤ 2 points) and reported; the counter stays primary |
| 4 | Repeat stability | Repeated first block vs original: gross J difference ÷ original | ≤ 3% |
| 5 | No preemptions | Sum of preemptions over c=16 blocks | 0 |
| 6 | Stable, same hardware | Every instance: idle stable flag true; same GPU name and power limit in every session | All true |
| 7 | Grader agrees with a human | Hand-check 30 MATH-500 answers marked wrong and 20 marked right against gold | ≤ 2 of 50 disagreements |
| 8 | Units fit | Re-project the full run from measured numbers (formula below) | ≤ 300 units, margin included |

Also look at these, as findings rather than gates:
- **Forced-end rate:** share of requests where the budget bound, per budget. If it's 0% at 2048 on GSM8K, the 4096 condition there is spending units for nothing; tell Pras.
- **Prompt-token share:** if prompt tokens are over 3% of block tokens, attribution adds them with weight 1, per SPEC.md.
- **Drain tail share:** tail seconds ÷ block seconds. Over 10% on uncapped means the energy of a few long thinkers running alone is inflating the measurement; report it.

**Unit re-projection (check 8):**

```
for each (dataset, precision):
    tokens_full = (pilot mean tokens per question, per condition, summed over all 7 conditions;
                   use 2048 for 1024 and 4096 if those weren't piloted: the cost is overstated, which is safe)
                  × n_questions × 3 seeds
    hours = tokens_full / (pilot tokens per second for that dataset and precision) / 3600
total_hours = Σ hours + 0.13 h × (number of engine instances) + Block P hours
units = total_hours × 1.3 × (rate shown in Colab's resources panel for this GPU)
```

**If no-go:** GIT fixes it and the pilot runs again. If check 1 can't pass on vLLM 0.35.0, stop the project and tell Pras; the experiment rests on it.

**During the full run:** if spent units pass **350**, pause and tell Pras, whatever stage it's in. Colab units are read by hand from the resources panel.

---

## Part 3. Raw-data audit (after the full run, before anything goes public)

### 3.1 Recompute the primary metric independently

1. From the manifest and traces, write two CSVs. Don't use the repo's analysis code; read the raw files.
   - `requests.csv`: `dataset,precision,seed,budget,task_id,correct,gen_tokens`, one row per answer. Use `budget` values off, 256, 512, 1024, 2048, 4096, uncapped. `gen_tokens` is all generated tokens: thinking, forced phrase and answer.
   - `blocks.csv`: `dataset,precision,seed,budget,gross_j,idle_clear_w,duration_s`, one row per block, with `gross_j` from the energy counter.
2. Run `python3 audit_recompute.py requests.csv blocks.csv --draws 10000`. It needs numpy.
3. It refuses to run if the question set differs between conditions (pairing broken) or a block is missing or duplicated. That alone is a finding.
4. Compare with GIT's summary JSON for every dataset and precision:
   - Correct counts per seed: exact.
   - ΔC, ΔE, M per step and the knee budget: exact (rounding only).
   - Interval ends: within 5%.
   - Steps labelled "no detectable accuracy gain": identical.
5. Re-grade 20 random MATH-500 answers by hand, plus 10 random GSM8K answers. Two or more disagreements in 30 is a finding.
6. Energy sanity: for 5 random blocks, integrate the 10 Hz power trace yourself (trapezoid rule) and compare with the counter J. Recompute above-idle as gross − idle_clear_w × duration.
7. Check the arithmetic: for every block, the sum of the request rows' gen_tokens equals the block's total tokens. A mismatch means requests were dropped or duplicated.

### 3.2 Which claim needs which file

| Claim (as it would appear in README or on the site) | Files that must back it | Check |
|---|---|---|
| Accuracy x/1,319 or x/500 per seed, per condition | per-request traces (correct, task_id) | Recount from rows; never pool seeds into a bigger n |
| Marginal J per extra correct answer, with interval | per-request traces + block counter J | 3.1 steps 1–4 |
| "No detectable accuracy gain beyond budget b" | same | Interval of ΔC includes 0 in the audit output |
| Knee b* and % energy saved vs uncapped | same | Audit knee line matches |
| Above-idle numbers | block rows (gross_j, idle_clear_w, duration_s) | Recompute; never compare above-idle across versions or GPUs |
| Joules per token rises with position (P2) | Block P rows: J per length L, repeats | ΔE ÷ (16 × ΔL) per band from raw rows; [min, max] over 3 repeats |
| AWQ advantage shrinks with length (P3) | Block P rows, both precisions | Measured AWQ/BF16 ratio per L next to the SPEC.md prediction (0.42 at 512, 0.70 at 4k, 0.88 at 16k); claim direction and "within ±0.10", nothing more |
| AWQ thinks longer or shorter than BF16 (P4) | per-request thinking tokens, uncapped, both precisions | Paired per-question difference, median and mean |
| Budget enforced | per-request thinking tokens + forced-end flag | Rerun pilot check 1 on the full run |
| Power wasn't at the cap / was at the cap | power traces + enforced power limit | Mean W vs limit per block |
| Any c=1 claim (C1, optional) | C1 block and request rows | Reported separately from c=16 |
| Raw completions reviewable | text archive + SHA-256 in manifest | Download, hash, compare |

**Wording to keep out** (carried from SPEC.md Section 11 and v0.3.0's audit):
- "wall-plug" or "total energy"
- "first"
- "significant" on any of the 24 steps
- a 95% CI on n=3 energy repeats (use [min, max])
- above-idle compared across versions or GPUs
- L4 vs A100 as a headline
- "Qwen's thinking budget" (it's vLLM's forced-end budget)

### 3.3 Verdict format

One file, `REVIEW-v040.md`, in this order:
1. Verdict: go / go with fixes / no-go.
2. Failed checks, each with evidence and what passing looks like.
3. Deviations from SPEC.md and whether the README discloses them.
4. Audit numbers next to GIT's numbers.
5. README sentences that go further than the files allow, each with replacement text.
