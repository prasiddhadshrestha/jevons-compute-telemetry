"""v0.3.0 Kernel, Engine, and Scheduling Ablation Aggregator.

Strictly operates on v0.3.0 cells only (never mixes v0.2.0 cold-start B=1 or
n=32 B=16 measurements into the decomposition):
- Block 1 (Precision / Kernel, engine fixed = vLLM): BF16 vs AWQ-Marlin vs
  optional bitsandbytes NF4 at c = 1, 4, 16.
- Block 2 (Engine vs Scheduling, precision fixed = BF16): HF static vs vLLM
  at B = c = 1 (engine stack effect) and B = c = 16 (engine + scheduling).

Audit-hardened reporting rules:
- Greedy decoding repeats are timing/energy repeats only, never pooled into
  120 pseudo-replicated accuracy tasks (accuracy is reported per 40-item sample).
- Small-n repeats (n = 3) report exact [min, max] ranges, never bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from jct.econ import compute_breakeven_multiplier


@dataclass(frozen=True)
class AblationCellRecord:
    """Single subprocess-isolated GPU measurement cell for v0.3.0."""

    cell_id: str
    block_name: str
    engine: str
    precision_config: str
    model_id: str
    model_revision_sha: str
    active_quant_kernel: str
    concurrency: int
    repeat_index: int
    order_position: int
    unstable_condition: bool
    pre_cell_mem_mb: float
    idle_watts: float
    duration_sec: float
    gross_joules: float
    incremental_joules: float
    total_tasks: int
    total_correct: int
    total_valid: int
    total_truncated: int
    total_generated_tokens: int
    total_padded_slot_tokens: int
    peak_mem_mb: float
    mean_watts: float = 0.0
    mean_gpu_util_pct: float = 0.0

    @property
    def accuracy(self) -> float:
        if self.total_tasks <= 0:
            return 0.0
        return round(self.total_correct / self.total_tasks, 4)

    @property
    def e_success_inc(self) -> float | None:
        if self.total_correct <= 0:
            return None
        return round(self.incremental_joules / self.total_correct, 3)

    @property
    def e_success_gross(self) -> float | None:
        if self.total_correct <= 0:
            return None
        return round(self.gross_joules / self.total_correct, 3)

    @property
    def tokens_per_sec(self) -> float:
        if self.duration_sec <= 0:
            return 0.0
        return round(self.total_generated_tokens / self.duration_sec, 3)

    @property
    def tokens_per_joule_inc(self) -> float | None:
        if self.incremental_joules <= 0:
            return None
        return round(self.total_generated_tokens / self.incremental_joules, 4)

    @property
    def tokens_per_joule_gross(self) -> float | None:
        if self.gross_joules <= 0:
            return None
        return round(self.total_generated_tokens / self.gross_joules, 4)

    @property
    def padding_waste_ratio(self) -> float:
        if self.total_padded_slot_tokens <= 0:
            return 0.0
        ratio = 1.0 - (self.total_generated_tokens / self.total_padded_slot_tokens)
        return round(max(0.0, min(1.0, ratio)), 4)


@dataclass(frozen=True)
class AggregatedCell:
    """Aggregated timing/energy repeats for one (engine, precision, concurrency)."""

    engine: str
    precision_config: str
    model_id: str
    active_quant_kernel: str
    concurrency: int
    n_repeats: int
    range_available: bool
    unstable_cells: int
    tasks_per_repeat: int
    correct_per_repeat: tuple[int, ...]
    accuracy_label: str
    accuracy_single_sample: float
    truncations_per_repeat: tuple[int, ...]
    mean_duration_sec: float
    mean_watts: float
    mean_idle_watts: float
    mean_gross_joules: float
    mean_incremental_joules: float
    mean_tokens_per_sec: float
    tokens_per_sec_range: tuple[float, float] | None
    mean_e_success_inc: float | None
    mean_e_success_gross: float | None
    e_success_gross_range: tuple[float, float] | None
    e_success_inc_range: tuple[float, float] | None
    mean_padding_waste_ratio: float
    peak_mem_mb: float


def _min_max_range(values: list[float]) -> tuple[float, float] | None:
    """Return exact [min, max] range over repeats when n >= 2; None for single-pass."""
    if len(values) < 2:
        return None
    return (round(min(values), 3), round(max(values), 3))


def generate_v03_schedule(
    *,
    concurrencies: list[int] | None = None,
    include_bnb_vllm: bool = True,
    n_repeats: int = 3,
) -> list[dict[str, object]]:
    """Build precision-alternating subprocess schedule for Block 1 and Block 2."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1.")
    conc = concurrencies or [1, 4, 16]
    if any(c < 1 for c in conc):
        raise ValueError("All concurrencies must be >= 1.")

    b1_configs = ["bf16", "awq_marlin"] + (["bnb_nf4"] if include_bnb_vllm else [])
    schedule: list[dict[str, object]] = []
    order_pos = 0

    for rep in range(1, n_repeats + 1):
        for c in conc:
            cfgs = list(b1_configs) if rep % 2 == 1 else list(reversed(b1_configs))
            for cfg in cfgs:
                order_pos += 1
                schedule.append(
                    {
                        "cell_id": f"b1_vllm_{cfg}_c{c}_r{rep}",
                        "block_name": "block1_precision",
                        "engine": "vllm",
                        "precision_config": cfg,
                        "concurrency": c,
                        "repeat_index": rep,
                        "order_position": order_pos,
                    }
                )

        hf_concs = [1, 16] if rep % 2 == 1 else [16, 1]
        for b_size in hf_concs:
            order_pos += 1
            schedule.append(
                {
                    "cell_id": f"b2_hf_static_bf16_b{b_size}_r{rep}",
                    "block_name": "block2_engine",
                    "engine": "hf_static",
                    "precision_config": "bf16",
                    "concurrency": b_size,
                    "repeat_index": rep,
                    "order_position": order_pos,
                }
            )

    return schedule


def _aggregate_cell_group(records: list[AblationCellRecord]) -> AggregatedCell:
    ordered = sorted(records, key=lambda r: r.repeat_index)
    first = ordered[0]
    n_rep = len(ordered)
    tasks_per_rep = first.total_tasks
    correct_per_rep = tuple(r.total_correct for r in ordered)
    trunc_per_rep = tuple(r.total_truncated for r in ordered)
    unstable = sum(1 for r in ordered if r.unstable_condition)

    lo_c, hi_c = min(correct_per_rep), max(correct_per_rep)
    acc_label = f"{lo_c}/{tasks_per_rep}" if lo_c == hi_c else f"{lo_c}-{hi_c}/{tasks_per_rep}"
    acc_single = (
        round(statistics.fmean(r.total_correct / r.total_tasks for r in ordered), 4)
        if tasks_per_rep > 0
        else 0.0
    )

    gross_es = [r.e_success_gross for r in ordered if r.e_success_gross is not None]
    inc_es = [r.e_success_inc for r in ordered if r.e_success_inc is not None]
    tps_vals = [r.tokens_per_sec for r in ordered]

    return AggregatedCell(
        engine=first.engine,
        precision_config=first.precision_config,
        model_id=first.model_id,
        active_quant_kernel=first.active_quant_kernel,
        concurrency=first.concurrency,
        n_repeats=n_rep,
        range_available=n_rep >= 2,
        unstable_cells=unstable,
        tasks_per_repeat=tasks_per_rep,
        correct_per_repeat=correct_per_rep,
        accuracy_label=acc_label,
        accuracy_single_sample=acc_single,
        truncations_per_repeat=trunc_per_rep,
        mean_duration_sec=round(statistics.fmean(r.duration_sec for r in ordered), 3),
        mean_watts=round(statistics.fmean(r.mean_watts for r in ordered), 2),
        mean_idle_watts=round(statistics.fmean(r.idle_watts for r in ordered), 2),
        mean_gross_joules=round(statistics.fmean(r.gross_joules for r in ordered), 2),
        mean_incremental_joules=round(statistics.fmean(r.incremental_joules for r in ordered), 2),
        mean_tokens_per_sec=round(statistics.fmean(tps_vals), 3),
        tokens_per_sec_range=_min_max_range(tps_vals),
        mean_e_success_inc=round(statistics.fmean(inc_es), 3) if inc_es else None,
        mean_e_success_gross=round(statistics.fmean(gross_es), 3) if gross_es else None,
        e_success_gross_range=_min_max_range(gross_es),
        e_success_inc_range=_min_max_range(inc_es),
        mean_padding_waste_ratio=round(statistics.fmean(r.padding_waste_ratio for r in ordered), 4),
        peak_mem_mb=round(max(r.peak_mem_mb for r in ordered), 1),
    )


def decompose_v03_ablation(records: list[AblationCellRecord]) -> dict[str, object]:
    """Compute Block 1 precision ratios and Block 2 engine/scheduling decomposition."""
    if not records:
        raise ValueError("records must be non-empty.")

    grouped: dict[tuple[str, str, int], list[AblationCellRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.engine, rec.precision_config, rec.concurrency), []).append(rec)

    agg: dict[tuple[str, str, int], AggregatedCell] = {
        k: _aggregate_cell_group(v) for k, v in sorted(grouped.items())
    }

    # Block 1: Precision comparisons inside vLLM (quantized vs BF16 at each concurrency)
    vllm_concs = sorted({c for (eng, _, c) in agg if eng == "vllm"})
    block1_comparisons: list[dict[str, object]] = []
    for c in vllm_concs:
        bf = agg.get(("vllm", "bf16", c))
        if bf is None:
            continue
        for q_cfg in ("awq_marlin", "bnb_nf4"):
            q = agg.get(("vllm", q_cfg, c))
            if q is None:
                continue
            r_inc = (
                round(q.mean_e_success_inc / bf.mean_e_success_inc, 4)
                if q.mean_e_success_inc is not None
                and bf.mean_e_success_inc is not None
                and bf.mean_e_success_inc > 0
                else None
            )
            r_gross = (
                round(q.mean_e_success_gross / bf.mean_e_success_gross, 4)
                if q.mean_e_success_gross is not None
                and bf.mean_e_success_gross is not None
                and bf.mean_e_success_gross > 0
                else None
            )
            raw_gross_ratio = (
                round(q.mean_gross_joules / bf.mean_gross_joules, 4)
                if bf.mean_gross_joules > 0
                else None
            )
            wall_time_speedup = (
                round(bf.mean_duration_sec / q.mean_duration_sec, 4)
                if q.mean_duration_sec > 0
                else None
            )
            speedup = (
                round(q.mean_tokens_per_sec / bf.mean_tokens_per_sec, 4)
                if bf.mean_tokens_per_sec > 0
                else None
            )
            idle_gap_pp = (
                round((r_gross - r_inc) * 100.0, 2)
                if r_gross is not None and r_inc is not None
                else None
            )
            block1_comparisons.append(
                {
                    "concurrency": c,
                    "baseline": "vllm:bf16",
                    "candidate": f"vllm:{q_cfg}",
                    "candidate_model_id": q.model_id,
                    "active_quant_kernel": q.active_quant_kernel,
                    "n_repeats": min(bf.n_repeats, q.n_repeats),
                    "range_available": bf.range_available and q.range_available,
                    "throughput_speedup_ratio": speedup,
                    "wall_time_speedup_ratio": wall_time_speedup,
                    "raw_gross_energy_ratio": raw_gross_ratio,
                    "r_e_incremental": r_inc,
                    "r_e_gross": r_gross,
                    "idle_gap_pp": idle_gap_pp,
                    "m_star_incremental": (
                        compute_breakeven_multiplier(r_inc) if r_inc and r_inc > 0 else None
                    ),
                    "m_star_gross": (
                        compute_breakeven_multiplier(r_gross) if r_gross and r_gross > 0 else None
                    ),
                    "accuracy_bf16_label": bf.accuracy_label,
                    "accuracy_candidate_label": q.accuracy_label,
                    "accuracy_bf16": bf.accuracy_single_sample,
                    "accuracy_candidate": q.accuracy_single_sample,
                    "accuracy_delta_pp": round(
                        (q.accuracy_single_sample - bf.accuracy_single_sample) * 100.0, 2
                    ),
                    "beats_bf16_gross": (r_gross < 1.0) if r_gross is not None else None,
                }
            )

    # Block 2: Engine (B=c=1) vs. Scheduling (extra gain at B=c=16 beyond B=c=1) on BF16
    hf_1 = agg.get(("hf_static", "bf16", 1))
    vllm_1 = agg.get(("vllm", "bf16", 1))
    hf_16 = agg.get(("hf_static", "bf16", 16))
    vllm_16 = agg.get(("vllm", "bf16", 16))

    engine_e_ratio_1: float | None = None
    engine_tps_ratio_1: float | None = None
    if (
        hf_1 is not None
        and vllm_1 is not None
        and hf_1.mean_e_success_gross
        and vllm_1.mean_e_success_gross
        and hf_1.mean_tokens_per_sec > 0
    ):
        engine_e_ratio_1 = round(vllm_1.mean_e_success_gross / hf_1.mean_e_success_gross, 4)
        engine_tps_ratio_1 = round(vllm_1.mean_tokens_per_sec / hf_1.mean_tokens_per_sec, 4)

    total_e_ratio_16: float | None = None
    total_tps_ratio_16: float | None = None
    if (
        hf_16 is not None
        and vllm_16 is not None
        and hf_16.mean_e_success_gross
        and vllm_16.mean_e_success_gross
        and hf_16.mean_tokens_per_sec > 0
    ):
        total_e_ratio_16 = round(vllm_16.mean_e_success_gross / hf_16.mean_e_success_gross, 4)
        total_tps_ratio_16 = round(vllm_16.mean_tokens_per_sec / hf_16.mean_tokens_per_sec, 4)

    sched_e_ratio_16 = (
        round(total_e_ratio_16 / engine_e_ratio_1, 4)
        if total_e_ratio_16 is not None and engine_e_ratio_1 is not None and engine_e_ratio_1 > 0
        else None
    )
    sched_tps_ratio_16 = (
        round(total_tps_ratio_16 / engine_tps_ratio_1, 4)
        if total_tps_ratio_16 is not None
        and engine_tps_ratio_1 is not None
        and engine_tps_ratio_1 > 0
        else None
    )

    block2_decomposition = {
        "precision_config": "bf16",
        "engine_effect_c1_gross_energy_ratio": engine_e_ratio_1,
        "engine_effect_c1_speedup": engine_tps_ratio_1,
        "total_c16_gross_energy_ratio": total_e_ratio_16,
        "total_c16_speedup": total_tps_ratio_16,
        "scheduling_effect_c16_gross_energy_ratio": sched_e_ratio_16,
        "scheduling_effect_c16_speedup": sched_tps_ratio_16,
        "hf_b16_padding_waste_ratio": hf_16.mean_padding_waste_ratio if hf_16 else None,
    }

    return {
        "total_cells": len(records),
        "unstable_cells": sum(1 for r in records if r.unstable_condition),
        "all_teardowns_clean": all(r.pre_cell_mem_mb < 1000.0 for r in records),
        "max_pre_cell_mem_mb": round(max(r.pre_cell_mem_mb for r in records), 1),
        "cells": [asdict(cell) for cell in agg.values()],
        "block1_precision_comparisons": block1_comparisons,
        "block2_engine_scheduling_decomposition": block2_decomposition,
    }


def load_v03_ablation_manifest(path: str | Path) -> list[AblationCellRecord]:
    """Load AblationCellRecord rows from a v0.3.0 Colab L4 manifest JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_cells = data.get("cells", [])
    records: list[AblationCellRecord] = []
    for row in raw_cells:
        records.append(
            AblationCellRecord(
                cell_id=str(row["cell_id"]),
                block_name=str(row["block_name"]),
                engine=str(row["engine"]),
                precision_config=str(row["precision_config"]),
                model_id=str(row["model_id"]),
                model_revision_sha=str(row["model_revision_sha"]),
                active_quant_kernel=str(row["active_quant_kernel"]),
                concurrency=int(row["concurrency"]),
                repeat_index=int(row["repeat_index"]),
                order_position=int(row["order_position"]),
                unstable_condition=bool(row["unstable_condition"]),
                pre_cell_mem_mb=float(row["pre_cell_mem_mb"]),
                idle_watts=float(row["idle_watts"]),
                duration_sec=float(row["duration_sec"]),
                gross_joules=float(row["gross_joules"]),
                incremental_joules=float(row["incremental_joules"]),
                total_tasks=int(row["total_tasks"]),
                total_correct=int(row["total_correct"]),
                total_valid=int(row["total_valid"]),
                total_truncated=int(row["total_truncated"]),
                total_generated_tokens=int(row["total_generated_tokens"]),
                total_padded_slot_tokens=int(row["total_padded_slot_tokens"]),
                peak_mem_mb=float(row["peak_mem_mb"]),
                mean_watts=float(row.get("mean_watts", 0.0)),
                mean_gpu_util_pct=float(row.get("mean_gpu_util_pct", 0.0)),
            )
        )
    return records
