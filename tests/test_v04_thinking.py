"""Unit tests for v0.4.0 thinking-budget accounting, grading, and bootstrap rules."""

from __future__ import annotations

import pytest

from jct.telemetry import compute_incremental_joules
from jct.v04_thinking import (
    BLOCK_P_LENGTHS,
    BOOTSTRAP_DRAWS,
    HEADLINE_CELL,
    KNEE_MARGIN_PP,
    REASONING_END_STR,
    VLLM_PIN,
    ThinkingRequestRecord,
    check_no_double_think_end,
    check_pilot_budget_enforced,
    compute_drain_tail_sec,
    compute_incremental_energy_j,
    compute_marginals_and_knee,
    compute_p3_prediction,
    count_thinking_tokens,
    counter_delta_joules,
    derive_request_seed,
    export_audit_csvs,
    generate_block_order,
    grade_after_think,
    prune_orphan_requests,
    reproject_colab_units,
    sampling_max_tokens,
    verify_output_v030,
)


def test_locked_constants_match_spec() -> None:
    assert VLLM_PIN == "0.35.0"
    assert (
        REASONING_END_STR
        == "I have to give the solution based on the thinking directly now.</think>"
    )
    assert BLOCK_P_LENGTHS == (512, 1024, 2048, 4096, 8192)
    assert BOOTSTRAP_DRAWS == 10000
    assert KNEE_MARGIN_PP == 2.0
    assert HEADLINE_CELL == ("math500", "bf16", 16)


def test_sampling_max_tokens_policy() -> None:
    assert sampling_max_tokens("off") == 2048
    assert sampling_max_tokens(256) == 1356
    assert sampling_max_tokens(512) == 1612
    assert sampling_max_tokens(2048) == 3148
    assert sampling_max_tokens("uncapped") == 16384
    with pytest.raises(ValueError):
        sampling_max_tokens(0)


def test_counter_delta_joules_divides_millijoules_by_1000() -> None:
    assert counter_delta_joules(1_000_000, 1_450_000) == 450.0
    with pytest.raises(ValueError):
        counter_delta_joules(1_450_000, 1_000_000)


def test_incremental_energy_delegates_to_v030() -> None:
    assert compute_incremental_energy_j(1250.5, 45.0, 10.0) == compute_incremental_joules(
        1250.5, 45.0, 10.0
    )


def test_count_thinking_tokens_by_id_and_forced_flag() -> None:
    think_id, end_id = 100, 101
    forced = [201, 202, 203, end_id]
    # <think> + 4 reasoning tokens + 3 forced phrase tokens + </think> + 2 answer tokens
    seq = [think_id, 10, 11, 12, 13, 201, 202, 203, end_id, 50, 51]
    t_tok, a_tok, is_forced = count_thinking_tokens(seq, think_id, end_id, forced)
    assert t_tok == 7
    assert a_tok == 2
    assert is_forced is True

    # Normal stop without forced phrase
    seq_normal = [think_id, 10, 11, 12, end_id, 50, 51, 52]
    t_tok2, a_tok2, is_forced2 = count_thinking_tokens(seq_normal, think_id, end_id, forced)
    assert t_tok2 == 3
    assert a_tok2 == 3
    assert is_forced2 is False

    # Missing </think> -> truncated in thinking
    seq_trunc = [think_id, 10, 11, 12]
    assert count_thinking_tokens(seq_trunc, think_id, end_id, forced) == (3, 0, False)

    # Thinking off (no <think>)
    seq_off = [50, 51, 52]
    assert count_thinking_tokens(seq_off, think_id, end_id, forced) == (0, 3, False)

    # Prompt-embedded <think> (chat template opens <think> at end of prompt)
    prompt_with_think = [1, 2, 3, think_id]
    comp_after_prompt_think = [10, 11, 12, 201, 202, 203, end_id, 50, 51]
    assert count_thinking_tokens(
        comp_after_prompt_think, think_id, end_id, forced, prompt_token_ids=prompt_with_think
    ) == (6, 2, True)

    # Prompt has an already-closed empty <think></think> block (thinking off)
    prompt_empty_think = [1, 2, think_id, end_id]
    assert count_thinking_tokens(
        [50, 51, 52], think_id, end_id, forced, prompt_token_ids=prompt_empty_think
    ) == (0, 3, False)


def test_grade_after_think_ignores_boxed_inside_thinking_and_handles_truncation() -> None:
    # Wrong answer after </think> even though gold is boxed inside <think>
    raw = "<think>First guess \\boxed{42}, wait no.</think>Final: \\boxed{7}"
    parsed, ok, reason = grade_after_think(raw, "gsm8k", "42", thinking_enabled=True)
    assert ok is False
    assert parsed == "7"
    assert reason == "wrong_value"

    # Missing </think> when thinking is enabled -> truncated_in_thinking
    parsed2, ok2, reason2 = grade_after_think(
        "<think>still thinking \\boxed{42}", "gsm8k", "42", thinking_enabled=True
    )
    assert parsed2 is None
    assert ok2 is False
    assert reason2 == "truncated_in_thinking"

    # v0.3.0 GSM8K helper direct check
    assert verify_output_v030("So #### 42", "42", False) == ("42", True, True, None)


def test_grade_math500_with_math_verify_cases() -> None:
    pytest.importorskip("math_verify")
    cases = [
        ("</think>\\boxed{0.5}", "1/2", True),
        ("</think>\\boxed{\\frac12}", "\\frac{1}{2}", True),
        ("</think>\\boxed{(0, 5)}", "(0,5)", True),
        ("</think>\\boxed{\\{1, 2\\}}", "\\{2, 1\\}", True),
        ("</think>\\boxed{\\text{yes}}", "\\text{yes}", True),
        ("</think>\\boxed{3}", "4", False),
    ]
    for raw, gold, expected in cases:
        _, ok, _ = grade_after_think(raw, "math500", gold, thinking_enabled=True, timeout_sec=5.0)
        assert ok is expected, f"Failed for {raw} vs {gold}"


def test_pilot_budget_enforcement_check() -> None:
    ok_rec = ThinkingRequestRecord(
        "gsm8k", "bf16", 0, "256", "t0", 40, 268, 20, 288, True, "stop", "1", True, None, "s1"
    )
    bad_rec = ThinkingRequestRecord(
        "gsm8k", "bf16", 0, "256", "t1", 40, 271, 20, 291, True, "stop", "1", True, None, "s1"
    )
    assert check_pilot_budget_enforced([ok_rec], n_phrase=14) == []
    assert len(check_pilot_budget_enforced([ok_rec, bad_rec], n_phrase=14)) == 1


def test_p3_memory_traffic_predictions() -> None:
    assert abs(compute_p3_prediction(512, 16) - 0.42) < 0.03
    assert abs(compute_p3_prediction(4096, 16) - 0.70) < 0.03
    assert abs(compute_p3_prediction(8192, 16) - 0.80) < 0.03


def test_seed_and_order_determinism() -> None:
    assert derive_request_seed(0, "gsm8k_1") == derive_request_seed(0, "gsm8k_1")
    assert derive_request_seed(0, "gsm8k_1") != derive_request_seed(1, "gsm8k_1")
    assert generate_block_order(0) == generate_block_order(0)
    assert set(generate_block_order(0)) == {"off", "256", "512", "1024", "2048", "4096", "uncapped"}


def test_marginals_flat_top_reports_no_detectable_gain() -> None:
    budgets = ["off", "256", "512", "uncapped"]
    blocks = []
    reqs = []
    for s in (0, 1):
        for b_idx, b in enumerate(budgets):
            gross = 100.0 * (b_idx + 1)
            blocks.append(
                {
                    "dataset": "gsm8k",
                    "precision": "bf16",
                    "seed": s,
                    "budget": b,
                    "counter_joules": gross,
                    "idle_clear_w": 50.0,
                    "duration_sec": 1.0,
                    "is_repeat": False,
                }
            )
            for i in range(40):
                # Sharp rise off -> 256 -> 512, then completely flat 512 -> uncapped
                if b == "off":
                    corr = i < 10
                elif b == "256":
                    corr = i < 25
                else:
                    corr = i < 35
                reqs.append(
                    {
                        "dataset": "gsm8k",
                        "precision": "bf16",
                        "seed": s,
                        "budget": b,
                        "task_id": f"q{i}",
                        "correct": corr,
                        "gen_tokens": 100,
                    }
                )
    res = compute_marginals_and_knee(reqs, blocks, dataset="gsm8k", precision="bf16", draws=2000)
    assert res["marginals_gross"][0]["status"] == "positive_gain"
    assert res["marginals_gross"][-1]["status"] == "no_detectable_accuracy_gain"
    assert res["knee"]["knee_budget"] == "512"


def test_reproject_colab_units_formula() -> None:
    mean_toks = {("gsm8k", "bf16", b): 200.0 for b in ("off", "512", "2048", "uncapped")}
    tps = {("gsm8k", "bf16"): 1300.0}
    out = reproject_colab_units(
        mean_toks, tps, dataset_counts={"gsm8k": 1319}, n_engine_instances=6
    )
    assert out["projected_units"] > 0
    assert out["go"] is True


def test_mf1_no_double_think_end_and_forced_phrase() -> None:
    phrase = "I have to give the solution based on the thinking directly now.</think>"
    clean = [("t0", f"<think>abc {phrase}\\boxed{{1}}")]
    assert check_no_double_think_end(clean, phrase) == []
    double_end = [("t1", f"<think>abc</think>xyz {phrase}\\boxed{{1}}")]
    assert len(check_no_double_think_end(double_end, phrase)) == 1
    phrase_after = [
        ("t2", "<think>abc</think>I have to give the solution based on the thinking directly now.")
    ]
    assert len(check_no_double_think_end(phrase_after, phrase)) == 1


def test_mf2_drain_tail_sec() -> None:
    assert compute_drain_tail_sec([10.0], 16) is None
    ts = [float(i) for i in range(20)]  # 0..19
    assert compute_drain_tail_sec(ts, 4) == 3.0  # 19 - 16


def test_mf5_prune_orphan_requests(tmp_path) -> None:
    import json

    blocks_p = tmp_path / "blocks.jsonl"
    reqs_p = tmp_path / "requests.jsonl"
    blocks_p.write_text(
        json.dumps(
            {
                "dataset": "gsm8k",
                "precision": "bf16",
                "seed": 0,
                "budget": "off",
                "concurrency": 16,
                "is_repeat": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    kept = {
        "dataset": "gsm8k",
        "precision": "bf16",
        "seed": 0,
        "budget": "off",
        "concurrency": 16,
        "task_id": "q0",
    }
    orphan = {
        "dataset": "gsm8k",
        "precision": "bf16",
        "seed": 0,
        "budget": "256",
        "concurrency": 16,
        "task_id": "q0",
    }
    reqs_p.write_text(json.dumps(kept) + "\n" + json.dumps(orphan) + "\n", encoding="utf-8")
    assert prune_orphan_requests(blocks_p, reqs_p) == 1
    remaining = [json.loads(line) for line in reqs_p.read_text(encoding="utf-8").splitlines()]
    assert len(remaining) == 1
    assert remaining[0]["budget"] == "off"


def test_mf6_concurrency_isolation_in_export_and_analysis(tmp_path) -> None:
    blocks = [
        {
            "dataset": "gsm8k",
            "precision": "bf16",
            "seed": 0,
            "budget": "off",
            "concurrency": 16,
            "counter_joules": 100.0,
            "idle_clear_w": 50.0,
            "duration_sec": 1.0,
            "is_repeat": False,
        },
        {
            "dataset": "gsm8k",
            "precision": "bf16",
            "seed": 0,
            "budget": "off",
            "concurrency": 1,
            "counter_joules": 300.0,
            "idle_clear_w": 50.0,
            "duration_sec": 3.0,
            "is_repeat": False,
        },
    ]
    reqs = [
        {
            "dataset": "gsm8k",
            "precision": "bf16",
            "seed": 0,
            "budget": "off",
            "concurrency": 16,
            "task_id": "q0",
            "correct": True,
            "gen_tokens": 50,
        },
        {
            "dataset": "gsm8k",
            "precision": "bf16",
            "seed": 0,
            "budget": "off",
            "concurrency": 1,
            "task_id": "q0",
            "correct": True,
            "gen_tokens": 50,
        },
    ]
    req_csv, blk_csv = export_audit_csvs(reqs, blocks, tmp_path, concurrency=16)
    assert len(req_csv.read_text(encoding="utf-8").splitlines()) == 2  # header + 1 row
    assert len(blk_csv.read_text(encoding="utf-8").splitlines()) == 2
    res = compute_marginals_and_knee(
        reqs, blocks, dataset="gsm8k", precision="bf16", concurrency=16, draws=100
    )
    assert res["n_questions"] == 1
