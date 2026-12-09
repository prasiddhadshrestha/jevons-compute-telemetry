"""Deterministic CPU tests for Phase 0-1 telemetry, stability, verifier, and sizing."""

from __future__ import annotations

import time

import pytest

from jct import (
    BlockResult,
    GpuPowerMonitor,
    PowerSample,
    classify_task_outcome,
    compare_27b_tiers,
    compute_breakeven_multiplier,
    compute_critical_elasticity,
    compute_incremental_joules,
    estimate_decode_roofline_tps,
    evaluate_rebound_point,
    evaluate_stability,
    generate_rebound_surface,
    integrate_joules,
    summarize_phase1_economics,
    summarize_pilot_blocks,
    verify_numeric_answer,
)


def test_integrate_joules_and_incremental() -> None:
    samples = [
        PowerSample(t_sec=0.0, watts=100.0, gpu_util_pct=50.0, mem_used_mb=4000.0, temp_c=50.0),
        PowerSample(t_sec=2.0, watts=200.0, gpu_util_pct=90.0, mem_used_mb=4200.0, temp_c=54.0),
    ]
    summary = integrate_joules(samples)
    assert summary.duration_sec == 2.0
    assert summary.gross_joules == 300.0
    assert summary.mean_watts == 150.0
    assert summary.max_temp_c == 54.0
    assert compute_incremental_joules(summary.gross_joules, 30.0, summary.duration_sec) == 240.0


def test_evaluate_stability_gate() -> None:
    stable = [
        PowerSample(t_sec=0.0, watts=25.0, temp_c=48.0),
        PowerSample(t_sec=20.0, watts=25.8, temp_c=48.5),
    ]
    assert evaluate_stability(stable).is_stable is True

    drifting_temp = [
        PowerSample(t_sec=0.0, watts=25.0, temp_c=60.0),
        PowerSample(t_sec=20.0, watts=25.2, temp_c=55.0),
    ]
    assert evaluate_stability(drifting_temp).is_stable is False

    noisy_watts = [
        PowerSample(t_sec=0.0, watts=25.0, temp_c=48.0),
        PowerSample(t_sec=20.0, watts=32.0, temp_c=48.1),
    ]
    assert evaluate_stability(noisy_watts).is_stable is False


def test_gpu_power_monitor_synthetic_reader() -> None:
    def fake_reader() -> tuple[float, float, float, float, float, float, int]:
        return (120.0, 80.0, 6144.0, 58.0, 1800.0, 6001.0, 0)

    with GpuPowerMonitor(interval_sec=0.02, reader=fake_reader) as mon:
        time.sleep(0.07)

    assert mon.summary is not None
    assert mon.summary.sample_count >= 3
    assert mon.summary.mean_watts == 120.0
    assert mon.summary.gross_joules > 0.0


def test_strict_verifier_and_failure_reasons() -> None:
    assert verify_numeric_answer("3/4", "0.75") is True
    assert classify_task_outcome("Answer #### \\boxed{\\frac{3}{4}}", "0.75", truncated=False) == (
        "3/4",
        True,
        True,
        None,
    )
    assert classify_task_outcome("Answer #### \\boxed{22}", "22", truncated=False) == (
        "22",
        True,
        True,
        None,
    )
    assert classify_task_outcome("No tag here", "22", truncated=True) == (
        None,
        False,
        False,
        "truncated",
    )
    assert classify_task_outcome("#### 99", "22", truncated=False) == (
        "99",
        True,
        False,
        "wrong_value",
    )


def test_pilot_summary_preserves_strata_and_sizes_pairs() -> None:
    blocks = [
        BlockResult(
            "b1",
            1,
            1,
            "bf16",
            False,
            25.0,
            100.0,
            7500.0,
            5000.0,
            2000,
            40,
            36,
            40,
            0,
            20,
            14,
            20,
            1,
        ),
        BlockResult(
            "o1",
            1,
            2,
            "nf4_4bit",
            False,
            25.0,
            80.0,
            5000.0,
            3000.0,
            2000,
            40,
            34,
            40,
            0,
            20,
            11,
            19,
            2,
        ),
        BlockResult(
            "o2",
            2,
            1,
            "nf4_4bit",
            False,
            25.0,
            80.0,
            5100.0,
            3100.0,
            2000,
            40,
            35,
            40,
            0,
            20,
            10,
            19,
            2,
        ),
        BlockResult(
            "b2",
            2,
            2,
            "bf16",
            False,
            25.0,
            100.0,
            7600.0,
            5100.0,
            2000,
            40,
            36,
            40,
            0,
            20,
            14,
            20,
            1,
        ),
    ]
    res = summarize_pilot_blocks(blocks)
    assert res["bf16"]["gsm8k_accuracy"] == 0.9
    assert res["bf16"]["math_accuracy"] == 0.7
    assert res["nf4_4bit"]["math_coverage"] == 0.95
    assert isinstance(res["engineering_energy_ratio_r_e"], float)
    assert isinstance(res["provisional_required_pairs_80pct_power_10pct_mde"], int)


def test_27b_roofline_monotonic_across_tiers() -> None:
    rows = compare_27b_tiers(bits_per_weight=4.0)
    tps = [float(r["est_tokens_per_sec"]) for r in rows]
    assert tps == sorted(tps)
    assert tps[0] < 10.0
    assert tps[-1] > 150.0


def test_roofline_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        estimate_decode_roofline_tps(0.0, 4.0, 300.0)


def test_econ_breakeven_and_critical_elasticity() -> None:
    assert compute_breakeven_multiplier(0.5363) == pytest.approx(1.8646, rel=1e-4)
    assert compute_critical_elasticity(0.5363, 1.0) is None
    assert compute_critical_elasticity(0.5363, 0.5) == pytest.approx(0.8989, rel=1e-3)


def test_econ_rebound_regimes_and_surface() -> None:
    low_eps = evaluate_rebound_point(r_e=0.5363, price_ratio=0.5, elasticity=0.4)
    assert low_eps.regime == "savings_survive"
    assert low_eps.aggregate_energy_ratio < 1.0

    high_eps = evaluate_rebound_point(r_e=0.5363, price_ratio=0.5, elasticity=1.3)
    assert high_eps.regime == "jevons_rebound"
    assert high_eps.aggregate_energy_ratio > 1.0

    surface = generate_rebound_surface(0.5363, [0.5, 0.25], [0.5, 1.0, 1.5])
    assert len(surface) == 6


def test_summarize_phase1_economics_from_pilot() -> None:
    econ = summarize_phase1_economics({"engineering_energy_ratio_r_e": 0.5363})
    assert econ["r_e_incremental"] == 0.5363
    assert econ["break_even_multiplier_m_star"] == pytest.approx(1.8646, rel=1e-4)
    assert len(econ["thresholds"]) == 4
