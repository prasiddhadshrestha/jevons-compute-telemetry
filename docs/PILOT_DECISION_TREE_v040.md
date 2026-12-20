# jevons v0.4 pilot decision tree

For feat/v0.4.0-thinking-cost @ e90b6ac. Run `scripts/collect_v040_pilot_summary.py` first, then go top to bottom.

Every check must pass to go. The gates match REVIEW-PACK.md Part 2. Where `pilot_summary.json` reports a check, use its value; where it doesn't, compute it from `blocks.jsonl` and `requests.jsonl` as shown.

## The 8 gates

**1. Budget holds** (`check_1_budget_enforced`)
- If PASS: go on.
- If FAIL: stop. Send GIT `budget_violations_sample`. The notebook's `check_no_double_think_end` also raises on a second `</think>` or a misplaced forced phrase; if it fired, the pilot didn't finish. If this can't be fixed on vLLM 0.35.0, the project stops, because the experiment rests on it.
- If MISSING_N_PHRASE: rerun the summary with `--n-phrase` set to the token count of `reasoning_end_str` under the pinned tokenizer.

**2. Answers survive the forced end** (not in the summary)
- Compute: among requests with a numeric budget and `finish_reason == "stop"`, the share with `grade_reason` not in {`no_parseable_answer`, `malformed_schema`, `truncated_in_thinking`}.
- If ≥ 95%: go on.
- If below: open 10 failing completions from `completions/*.jsonl.gz`.
  - Answers cut off: raise the 1,100-token answer allowance.
  - Answer present but not parsed: a grader fix.
  - Either way, GIT fixes it and the pilot reruns.

**3. Energy counter vs power trace** (not in the summary)
- Compute per block with `duration_sec` ≥ 60: `(counter_joules − integrated_joules) / counter_joules`.
- If every block is within ±5%: go on.
- If outside, but the gap is stable (max − min across blocks ≤ 2 points): go on. The counter stays primary; report the gap in the README.
- If outside and unstable: stop. Something is wrong with one of the two readings; send GIT the per-block gaps.

**4. Repeat stability** (not in the summary)
- Compute: the block with `is_repeat: true` against the original with the same dataset, precision, seed and budget: |gross J difference| ÷ original.
- If ≤ 3%: go on.
- If above: check `max_temp_c` and `mean_sm_clock_mhz` on both. If the GPU was warmer or throttling, add a longer warm-up and rerun the pilot. Otherwise stop and report; the energy noise is bigger than SPEC.md assumed.

**5. No preemptions** (`total_preemptions`)
- If 0: go on.
- If above 0 and every preemption is in MATH-500 blocks: set `MATH500_CONCURRENCY = 8` (all MATH-500 budgets, not just uncapped) and rerun the MATH-500 part of the pilot. GSM8K stays at 16.
- If any are in GSM8K or Block P: stop and report to GIT. Those runs should fit; look at `max_model_len` and `gpu_memory_utilization`.

**6. Idle stable, same hardware** (`check_6_idle_stable`, plus `gpu_lock.json`)
- If PASS and every session ran on the locked GPU name and power limit (the notebook aborts on a mismatch): go on.
- If FAIL: look at `unstable_idle_blocks`. One or two: rerun those instances. Many: Colab's host is noisy; try another session and check whether the GPU is shared.

**7. Grader agrees with a human** (by hand)
- Compute: pick 30 MATH-500 answers marked wrong and 20 marked right; read them in `completions/*.jsonl.gz` against gold.
- If ≤ 2 of 50 disagree: go on.
- If more: list them for GIT. Usually it's a Math-Verify extraction setting or a gold format. Fix, regrade from the saved text (no GPU needed), and check again.

**8. Units fit** (by hand, using the formula in REVIEW-PACK Part 2)
- Compute from the pilot's tokens per second and tokens per question, at the rate Colab's resources panel shows.
- If ≤ 300 units with the 1.3 margin: go.
- If between 300 and 450: cut the single-request runs (`RUN_BLOCK_C1 = False`) and re-project. If still above 300, ask whether to cut GSM8K to a 500-question subset, fixed before any main-run data.
- If above 450: stop and rethink the grid.
- During the main run, the persisted 350-unit hard stop pauses the run, whatever the stage.

## Findings (not gates, but they change the run or the write-up)

**Forced-end rate** (`forced_end_rate_by_budget`)
- If GSM8K's rate at 2048 is about 0%, the budget never binds there, so the 4096 and uncapped GSM8K conditions measure the same thing. Keep them (the grid is locked), and say in the README that the budget didn't bind above 2048 on GSM8K.
- If MATH-500's rate at 4096 is over 50%: expected, since MATH-500 thinks long. No action.

**Drain-tail share** (`drain_tail_share_by_block`)
- If any uncapped block is over 10%: a few long thinkers running alone are inflating that block's energy. Keep the run. Report the share next to the uncapped results, and don't read the last step (4096 → uncapped) as a pure thinking cost.
- If it's over 25%: also tell Pras before the main run. MATH-500 at c=8 may make it worse.

**Prompt share** (`prompt_token_share`)
- If over 3%: SPEC.md's attribution rule switches on, adding prompt tokens with weight 1 to each question's energy share. GIT sets it before the main run; record the choice in the README.
- If 3% or under: no change.

**Mean uncapped thinking length** (`mean_uncapped_thinking_tokens`)
- Use it in gate 8's re-projection instead of SPEC.md's estimates (GSM8K ~1,350, MATH-500 ~4,460).
- If AWQ's mean is much higher than BF16's, that's P4 showing up early. No action; `audit_probe_p4.py` reports it properly after the main run.

## After the pilot
- **All gates pass:** commit the pilot outputs to `reports/v040_thinking/pilot/` and start the main run.
- **Any stop:** don't start the main run. Send GIT the gate number, the numbers, and the file they came from.
