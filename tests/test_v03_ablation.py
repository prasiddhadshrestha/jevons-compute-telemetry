"""Deterministic CPU tests for v0.3.0 kernel, engine, and scheduling ablation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jct import (
    AblationCellRecord,
    decompose_v03_ablation,
    generate_v03_schedule,
    load_v03_ablation_manifest,
)


def _cell(
    cell_id: str,
    block_name: str,
    engine: str,
    precision_config: str,
    concurrency: int,
    repeat_index: int,
    *,
    duration_sec: float,
    gross_joules: float,
    incremental_joules: float,
    total_correct: int = 36,
    total_generated_tokens: int = 10000,
    total_padded_slot_tokens: int = 10000,
    pre_cell_mem_mb: float = 120.0,
) -> AblationCellRecord:
    return AblationCellRecord(
        cell_id=cell_id,
        block_name=block_name,
        engine=engine,
        precision_config=precision_config,
        model_id="Qwen/Qwen3-4B-AWQ" if precision_config == "awq_marlin" else "Qwen/Qwen3-4B",
        model_revision_sha="abc123",
        active_quant_kernel=precision_config,
        concurrency=concurrency,
        repeat_index=repeat_index,
        order_position=1,
        unstable_condition=False,
        pre_cell_mem_mb=pre_cell_mem_mb,
        idle_watts=18.0,
        duration_sec=duration_sec,
        gross_joules=gross_joules,
        incremental_joules=incremental_joules,
        total_tasks=40,
        total_correct=total_correct,
        total_valid=40,
        total_truncated=0,
        total_generated_tokens=total_generated_tokens,
        total_padded_slot_tokens=total_padded_slot_tokens,
        peak_mem_mb=8000.0,
        mean_watts=71.9,
    )


def test_generate_v03_schedule_alternates_precision_across_repeats() -> None:
    sched = generate_v03_schedule(concurrencies=[1, 4, 16], include_bnb_vllm=True, n_repeats=2)
    assert len(sched) == 22
    r1_c1 = [
        s["precision_config"]
        for s in sched
        if s["repeat_index"] == 1 and s["concurrency"] == 1 and s["engine"] == "vllm"
    ]
    r2_c1 = [
        s["precision_config"]
        for s in sched
        if s["repeat_index"] == 2 and s["concurrency"] == 1 and s["engine"] == "vllm"
    ]
    assert r1_c1 == ["bf16", "awq_marlin", "bnb_nf4"]
    assert r2_c1 == ["bnb_nf4", "awq_marlin", "bf16"]

    sched_no_bnb = generate_v03_schedule(concurrencies=[1, 16], include_bnb_vllm=False, n_repeats=1)
    assert len(sched_no_bnb) == 6
    assert all(s["precision_config"] != "bnb_nf4" for s in sched_no_bnb)


def test_decompose_v03_ablation_separates_kernel_engine_and_scheduling() -> None:
    # Exact multiplicative test case:
    # Block 2 (BF16):
    # - c=1: HF = 1000 J/ok (20 tok/s), vLLM = 500 J/ok (40 tok/s) -> eng=0.50, spd=2.0
    # - c=16: HF = 200 J/ok (100 tok/s, 30% pad), vLLM = 60 J/ok (300 tok/s)
    #   -> total=0.30, spd=3.0 -> pure scheduling ratio=0.60, spd=1.5
    # Block 1 (vLLM c=1):
    # - BF16 = 500 J gross / 300 J inc; AWQ-Marlin = 300 J gross / 210 J inc
    records = [
        _cell(
            "hf_1_r1",
            "block2_engine",
            "hf_static",
            "bf16",
            1,
            1,
            duration_sec=500.0,
            gross_joules=36000.0,
            incremental_joules=18750.0,
        ),
        _cell(
            "vllm_bf16_1_r1",
            "block1_precision",
            "vllm",
            "bf16",
            1,
            1,
            duration_sec=250.0,
            gross_joules=18000.0,
            incremental_joules=10800.0,
        ),
        _cell(
            "vllm_awq_1_r1",
            "block1_precision",
            "vllm",
            "awq_marlin",
            1,
            1,
            duration_sec=160.0,
            gross_joules=10800.0,
            incremental_joules=7560.0,
            total_correct=36,
        ),
        _cell(
            "hf_16_r1",
            "block2_engine",
            "hf_static",
            "bf16",
            16,
            1,
            duration_sec=100.0,
            gross_joules=7200.0,
            incremental_joules=3750.0,
            total_generated_tokens=10000,
            total_padded_slot_tokens=14286,
        ),
        _cell(
            "vllm_bf16_16_r1",
            "block1_precision",
            "vllm",
            "bf16",
            16,
            1,
            duration_sec=33.3333,
            gross_joules=2160.0,
            incremental_joules=1010.0,
        ),
    ]
    out = decompose_v03_ablation(records)
    assert out["all_teardowns_clean"] is True
    assert out["unstable_cells"] == 0

    b1 = out["block1_precision_comparisons"]
    assert isinstance(b1, list) and len(b1) == 1
    assert b1[0]["candidate"] == "vllm:awq_marlin"
    assert b1[0]["r_e_gross"] == pytest.approx(0.6, rel=1e-3)
    assert b1[0]["r_e_incremental"] == pytest.approx(0.7, rel=1e-3)
    assert b1[0]["raw_gross_energy_ratio"] == pytest.approx(0.6, rel=1e-3)
    assert b1[0]["accuracy_bf16_label"] == "36/40"
    assert b1[0]["beats_bf16_gross"] is True
    assert b1[0]["range_available"] is False

    b2 = out["block2_engine_scheduling_decomposition"]
    assert isinstance(b2, dict)
    assert b2["engine_effect_c1_gross_energy_ratio"] == pytest.approx(0.5, rel=1e-3)
    assert b2["engine_effect_c1_speedup"] == pytest.approx(2.0, rel=1e-3)
    assert b2["total_c16_gross_energy_ratio"] == pytest.approx(0.3, rel=1e-3)
    assert b2["scheduling_effect_c16_gross_energy_ratio"] == pytest.approx(0.6, rel=1e-3)
    assert b2["scheduling_effect_c16_speedup"] == pytest.approx(1.5, rel=1e-3)
    assert b2["hf_b16_padding_waste_ratio"] == pytest.approx(0.3, rel=1e-2)
    assert "vllm_c16_padding_waste_ratio" not in b2


def test_range_reporting_without_pseudo_replicated_accuracy() -> None:
    records = [
        _cell(
            "r1",
            "block1_precision",
            "vllm",
            "bf16",
            1,
            1,
            duration_sec=200.0,
            gross_joules=14400.0,
            incremental_joules=10800.0,
            total_correct=35,
            pre_cell_mem_mb=1500.0,
        ),
        _cell(
            "r2",
            "block1_precision",
            "vllm",
            "bf16",
            1,
            2,
            duration_sec=210.0,
            gross_joules=15120.0,
            incremental_joules=11340.0,
            total_correct=35,
            pre_cell_mem_mb=100.0,
        ),
        _cell(
            "r3",
            "block1_precision",
            "vllm",
            "bf16",
            1,
            3,
            duration_sec=205.0,
            gross_joules=14760.0,
            incremental_joules=11070.0,
            total_correct=35,
            pre_cell_mem_mb=100.0,
        ),
    ]
    out = decompose_v03_ablation(records)
    assert out["all_teardowns_clean"] is False
    cells = out["cells"]
    assert isinstance(cells, list) and len(cells) == 1
    cell = cells[0]
    assert cell["tasks_per_repeat"] == 40
    assert cell["correct_per_repeat"] == (35, 35, 35)
    assert cell["accuracy_label"] == "35/40"
    assert cell["range_available"] is True
    assert cell["e_success_gross_range"] == (411.429, 432.0)


def test_load_v03_ablation_manifest_roundtrip(tmp_path: Path) -> None:
    payload = {
        "run_id": "v03_test",
        "cells": [
            {
                "cell_id": "b1_vllm_awq_marlin_c16_r1",
                "block_name": "block1_precision",
                "engine": "vllm",
                "precision_config": "awq_marlin",
                "model_id": "Qwen/Qwen3-4B-AWQ",
                "model_revision_sha": "deadbeef",
                "active_quant_kernel": "auto_awq",
                "concurrency": 16,
                "repeat_index": 1,
                "order_position": 1,
                "unstable_condition": False,
                "pre_cell_mem_mb": 210.5,
                "idle_watts": 18.2,
                "duration_sec": 13.6,
                "gross_joules": 975.0,
                "incremental_joules": 727.5,
                "total_tasks": 40,
                "total_correct": 33,
                "total_valid": 40,
                "total_truncated": 0,
                "total_generated_tokens": 11089,
                "total_padded_slot_tokens": 11089,
                "peak_mem_mb": 19500.0,
            }
        ],
    }
    p = tmp_path / "v03_manifest.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_v03_ablation_manifest(p)
    assert len(loaded) == 1
    assert loaded[0].active_quant_kernel == "auto_awq"
    assert loaded[0].total_correct == 33
