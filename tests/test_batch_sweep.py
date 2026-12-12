"""Deterministic CPU tests for v0.2.0 batched roofline and batch-sweep aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jct import (
    HARDWARE_TIERS,
    BatchBlockRecord,
    compute_padding_waste_ratio,
    estimate_batched_decode_roofline,
    estimate_decode_roofline_tps,
    generate_counterbalanced_schedule,
    load_batch_sweep_manifest,
    summarize_batch_sweep,
    sweep_decode_roofline,
)


def test_batched_roofline_matches_batch1_and_crosses_ridge() -> None:
    # NVIDIA L4: 300 GB/s, 121 TFLOPS dense BF16
    l4 = next(t for t in HARDWARE_TIERS if "L4" in t.name)
    assert l4.bandwidth_gb_s == 300.0
    assert l4.peak_tflops_bf16 == 121.0

    b1_legacy = estimate_decode_roofline_tps(4.0, 4.0, l4.bandwidth_gb_s, efficiency=0.70)
    b1 = estimate_batched_decode_roofline(
        4.0,
        4.0,
        l4.bandwidth_gb_s,
        l4.peak_tflops_bf16,
        batch_size=1,
        bw_efficiency=0.70,
        compute_efficiency=0.50,
    )
    assert b1.regime == "memory_bound"
    assert b1.aggregate_tokens_per_sec == pytest.approx(b1_legacy, rel=1e-3)
    assert b1.per_sequence_tokens_per_sec == b1.aggregate_tokens_per_sec
    assert b1.theoretical_ridge_batch == pytest.approx(72.02, rel=1e-2)

    # Past B_ridge (~72 for 4-bit on L4), decode flips to compute_bound
    b128 = estimate_batched_decode_roofline(
        4.0,
        4.0,
        l4.bandwidth_gb_s,
        l4.peak_tflops_bf16,
        batch_size=128,
        bw_efficiency=0.70,
        compute_efficiency=0.50,
    )
    assert b128.regime == "compute_bound"
    assert b128.operational_intensity_flops_per_byte > b128.ridge_point_flops_per_byte
    assert b128.per_sequence_tokens_per_sec < b1.per_sequence_tokens_per_sec


def test_batched_roofline_kv_cache_lowers_oi_and_tps() -> None:
    no_kv = estimate_batched_decode_roofline(
        4.0, 16.0, 300.0, 121.0, batch_size=8, context_tokens=0, kv_bytes_per_token=0
    )
    with_kv = estimate_batched_decode_roofline(
        4.0, 16.0, 300.0, 121.0, batch_size=8, context_tokens=1024, kv_bytes_per_token=147_456
    )
    assert with_kv.kv_bytes_gb > 1.0
    assert with_kv.operational_intensity_flops_per_byte < no_kv.operational_intensity_flops_per_byte
    assert with_kv.aggregate_tokens_per_sec < no_kv.aggregate_tokens_per_sec


def test_sweep_decode_roofline_and_validation() -> None:
    pts = sweep_decode_roofline(4.0, 4.0, 300.0, 121.0, [1, 2, 4, 8, 16])
    agg = [p.aggregate_tokens_per_sec for p in pts]
    assert agg == sorted(agg)
    assert all(p.regime == "memory_bound" for p in pts)

    with pytest.raises(ValueError):
        sweep_decode_roofline(4.0, 4.0, 300.0, 121.0, [])
    with pytest.raises(ValueError):
        estimate_batched_decode_roofline(4.0, 4.0, 300.0, 121.0, batch_size=0)


def test_compute_padding_waste_ratio() -> None:
    assert compute_padding_waste_ratio([[120], [340], [210]]) == (670, 670, 0.0)
    assert compute_padding_waste_ratio([[200, 200]]) == (400, 400, 0.0)
    assert compute_padding_waste_ratio([[100, 400]]) == (500, 800, 0.375)
    with pytest.raises(ValueError):
        compute_padding_waste_ratio([[-1, 100]])


def test_generate_counterbalanced_schedule_alternates_ab_ba() -> None:
    sched = generate_counterbalanced_schedule([1, 2, 4], pairs_per_batch=1)
    assert sched == [
        (1, 1, 1, "bf16"),
        (1, 1, 2, "nf4_4bit"),
        (2, 1, 1, "nf4_4bit"),
        (2, 1, 2, "bf16"),
        (4, 1, 1, "bf16"),
        (4, 1, 2, "nf4_4bit"),
    ]


def test_summarize_batch_sweep_detects_crossover_and_wall_plug_gap() -> None:
    blocks = [
        # B=1: NF4 is slower (25 vs 35 tok/s) but greener (inc r_e=0.57, gross r_e=0.94 -> wide gap)
        BatchBlockRecord(
            block_id="b1_p1_bf16",
            batch_size=1,
            pair_index=1,
            order_position=1,
            precision_config="bf16",
            unstable_condition=False,
            idle_watts=30.0,
            duration_sec=100.0,
            gross_joules=7000.0,
            incremental_joules=4000.0,
            total_tasks=40,
            total_correct=36,
            total_valid=40,
            total_truncated=0,
            total_generated_tokens=3500,
            total_padded_slot_tokens=3500,
            peak_mem_mb=9200.0,
        ),
        BatchBlockRecord(
            block_id="b1_p1_nf4",
            batch_size=1,
            pair_index=1,
            order_position=2,
            precision_config="nf4_4bit",
            unstable_condition=False,
            idle_watts=30.0,
            duration_sec=140.0,
            gross_joules=6500.0,
            incremental_joules=2300.0,
            total_tasks=40,
            total_correct=36,
            total_valid=40,
            total_truncated=0,
            total_generated_tokens=3500,
            total_padded_slot_tokens=3500,
            peak_mem_mb=3800.0,
        ),
        # B=4: NF4 flips faster (116.7 vs 100 tok/s) AND greener with narrower wall-plug gap
        BatchBlockRecord(
            block_id="b4_p1_nf4",
            batch_size=4,
            pair_index=1,
            order_position=1,
            precision_config="nf4_4bit",
            unstable_condition=False,
            idle_watts=30.0,
            duration_sec=30.0,
            gross_joules=2100.0,
            incremental_joules=1200.0,
            total_tasks=40,
            total_correct=36,
            total_valid=40,
            total_truncated=0,
            total_generated_tokens=3500,
            total_padded_slot_tokens=4500,
            peak_mem_mb=4600.0,
        ),
        BatchBlockRecord(
            block_id="b4_p1_bf16",
            batch_size=4,
            pair_index=1,
            order_position=2,
            precision_config="bf16",
            unstable_condition=False,
            idle_watts=30.0,
            duration_sec=35.0,
            gross_joules=3050.0,
            incremental_joules=2000.0,
            total_tasks=40,
            total_correct=36,
            total_valid=40,
            total_truncated=0,
            total_generated_tokens=3500,
            total_padded_slot_tokens=4500,
            peak_mem_mb=11500.0,
        ),
    ]

    summary = summarize_batch_sweep(blocks)
    assert summary["crossover_batch_size"] == 4
    trend = summary["wall_plug_gap_trend"]
    assert isinstance(trend, list)
    assert trend[0]["regime_label"] == "slower_but_greener"
    assert trend[1]["regime_label"] == "faster_and_greener"
    assert float(trend[1]["wall_plug_gap_pp"]) < float(trend[0]["wall_plug_gap_pp"])

    comps = summary["comparisons"]
    assert isinstance(comps, list)
    assert comps[1]["m_star_gross"] > comps[0]["m_star_gross"]
    assert "0.50" in comps[1]["eps_star_gross_by_price"]
    assert comps[1]["optimized"]["padding_waste_ratio"] == pytest.approx(0.2222, rel=1e-3)


def test_load_batch_sweep_manifest_roundtrip(tmp_path: Path) -> None:
    manifest = {
        "run_id": "test_run",
        "blocks": [
            {
                "block_id": "b2_p1_bf16",
                "batch_size": 2,
                "pair_index": 1,
                "order_position": 1,
                "precision_config": "bf16",
                "unstable_condition": False,
                "idle_watts": 31.0,
                "duration_sec": 50.0,
                "gross_joules": 3600.0,
                "incremental_joules": 2050.0,
                "total_tasks": 40,
                "total_correct": 35,
                "total_valid": 40,
                "total_truncated": 0,
                "total_generated_tokens": 4000,
                "total_padded_slot_tokens": 4800,
                "peak_mem_mb": 10200.0,
            }
        ],
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_batch_sweep_manifest(p)
    assert len(loaded) == 1
    assert loaded[0].batch_size == 2
    assert loaded[0].padding_waste_ratio == pytest.approx(0.1667, rel=1e-3)
