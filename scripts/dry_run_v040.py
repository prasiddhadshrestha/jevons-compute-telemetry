"""Zero-GPU dry run verifying v0.4.0 schema, resume logic, reproduce script, and audit match."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from jct.v04_thinking import (
    BUDGET_LABELS,
    check_resume_completed_keys,
    compute_marginals_and_knee,
    counter_delta_joules,
    export_audit_csvs,
    make_config_hash,
    prune_orphan_requests,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        blocks_path = run_dir / "blocks.jsonl"
        reqs_path = run_dir / "requests.jsonl"
        cfg_hash = make_config_hash({"dry_run": True, "vllm": "0.35.0"})
        rng = random.Random(42)

        all_blocks: list[dict] = []
        all_reqs: list[dict] = []
        n_q = 60
        for seed in (0, 1, 2):
            for order_pos, budget in enumerate(BUDGET_LABELS):
                counter_start = 1_000_000 + seed * 100_000 + order_pos * 10_000
                # Monotonic energy growth across budgets
                delta_j = 400.0 + order_pos * 180.0 + seed * 15.0
                counter_end = counter_start + int(delta_j * 1000)
                gross_j = counter_delta_joules(counter_start, counter_end)

                # Deliberately create a flat top on last two budgets (4096 -> uncapped)
                if budget == "off":
                    p_correct = 0.35
                elif budget == "256":
                    p_correct = 0.55
                elif budget == "512":
                    p_correct = 0.70
                elif budget == "1024":
                    p_correct = 0.78
                elif budget == "2048":
                    p_correct = 0.80
                else:
                    p_correct = 0.80

                n_corr = round(p_correct * n_q)
                req_rows = []
                for i in range(n_q):
                    # Deterministic accuracy per question index with tiny seed noise
                    corr = i < n_corr
                    if seed == 1 and i in (n_corr - 1, n_corr) and budget in ("1024", "2048"):
                        corr = i == n_corr
                    gen_tok = 150 + order_pos * 90 + rng.randint(0, 30)
                    req_rows.append(
                        {
                            "dataset": "math500",
                            "precision": "bf16",
                            "seed": seed,
                            "budget": budget,
                            "task_id": f"m_{i:03d}",
                            "prompt_tokens": 35,
                            "thinking_tokens": max(0, gen_tok - 40),
                            "answer_tokens": 40,
                            "gen_tokens": gen_tok,
                            "forced_end": budget not in ("off", "uncapped"),
                            "finish_reason": "stop",
                            "parsed_answer": "1",
                            "correct": corr,
                            "grade_reason": None if corr else "wrong_value",
                            "session_id": f"sess_{seed}",
                            "concurrency": 16,
                        }
                    )

                blk_row = {
                    "dataset": "math500",
                    "precision": "bf16",
                    "seed": seed,
                    "budget": budget,
                    "order_position": order_pos,
                    "concurrency": 16,
                    "config_hash": cfg_hash,
                    "session_id": f"sess_{seed}",
                    "gpu_name": "NVIDIA A100-PCIE-40GB",
                    "enforced_power_limit_w": 250.0,
                    "counter_start_mj": counter_start,
                    "counter_end_mj": counter_end,
                    "counter_joules": gross_j,
                    "integrated_joules": gross_j * 0.99,
                    "duration_sec": 12.0,
                    "idle_clear_w": 45.0,
                    "idle_loaded_w": 52.0,
                    "idle_stable": True,
                    "mean_watts": gross_j / 12.0,
                    "peak_watts": (gross_j / 12.0) * 1.2,
                    "mean_sm_clock_mhz": 1410.0,
                    "mean_temp_c": 58.0,
                    "max_temp_c": 62.0,
                    "pstates_observed": [0],
                    "peak_mem_mb": 21500.0,
                    "preemptions": 0,
                    "drain_tail_sec": 0.4,
                    "total_gen_tokens": sum(r["gen_tokens"] for r in req_rows),
                    "total_prompt_tokens": sum(r["prompt_tokens"] for r in req_rows),
                    "correct_count": sum(int(r["correct"]) for r in req_rows),
                    "n_requests": n_q,
                    "forced_end_count": sum(int(r["forced_end"]) for r in req_rows),
                    "truncated_in_thinking_count": 0,
                    "length_finish_count": 0,
                    "is_repeat": False,
                }

                # Simulate resume skip: check existing completed keys before writing
                done = check_resume_completed_keys(blocks_path)
                key = ("math500", "bf16", seed, budget, 16, cfg_hash)
                assert key not in done
                with reqs_path.open("a", encoding="utf-8") as f:
                    for rr in req_rows:
                        f.write(json.dumps(rr) + "\n")
                with blocks_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(blk_row) + "\n")
                all_blocks.append(blk_row)
                all_reqs.extend(req_rows)

        # MF5: inject an orphan request row (simulating crash before block row commit) & prune
        orphan = dict(all_reqs[0], budget="uncapped", seed=99)
        with reqs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(orphan) + "\n")
        assert prune_orphan_requests(blocks_path, reqs_path) == 1

        # Verify resume recognizes all 21 blocks as done
        assert len(check_resume_completed_keys(blocks_path)) == 21

        # Compute summary via v04_thinking (MF6 concurrency-filtered)
        summary = compute_marginals_and_knee(
            all_reqs,
            all_blocks,
            dataset="math500",
            precision="bf16",
            concurrency=16,
            draws=2000,
            rng_seed=0,
        )
        last_step = summary["marginals_gross"][-1]
        assert last_step["status"] == "no_detectable_accuracy_gain", last_step
        print(f"[DRY RUN] Last step verdict: {last_step['step']} -> {last_step['status']}")
        print(f"[DRY RUN] Knee: {summary['knee']}")

        # Export flat CSVs (MF6 concurrency-filtered) and run independent audit_recompute_v040.py
        req_csv, blk_csv = export_audit_csvs(all_reqs, all_blocks, run_dir, concurrency=16)
        audit_script = Path(__file__).resolve().parent / "audit_recompute_v040.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(audit_script),
                str(req_csv),
                str(blk_csv),
                "--draws",
                "2000",
                "--seed",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        print("[DRY RUN] Independent audit_recompute_v040.py output:")
        print(proc.stdout.strip())
        assert "no detectable accuracy gain" in proc.stdout
        print(
            "[DRY RUN] PASS: synthetic manifest, resume skip, flat-top rule, "
            "and independent audit all matched."
        )


if __name__ == "__main__":
    main()
