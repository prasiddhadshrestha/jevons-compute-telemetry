"""Batch-size crossover sweep aggregator for JCT v0.2.0.

Measures how static batching (B = 1, 2, 4, 8, ...) shifts:
- throughput (tok/s) and static-batching straggler padding waste,
- incremental vs gross energy per correct answer (E_success) and the wall-plug gap,
- Layer B Jevons break-even demand multiplier (m*) and critical elasticity (eps*).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from jct.econ import compute_breakeven_multiplier, compute_critical_elasticity


@dataclass(frozen=True)
class BatchBlockRecord:
    """Single counterbalanced GPU measurement block at a fixed batch size."""

    block_id: str
    batch_size: int
    pair_index: int
    order_position: int
    precision_config: str
    unstable_condition: bool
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
class BatchConditionSummary:
    """Aggregated metrics across all blocks for one (batch_size, precision_config)."""

    batch_size: int
    precision_config: str
    blocks: int
    unstable_blocks: int
    total_tasks: int
    total_correct: int
    accuracy: float
    coverage: float
    truncations: int
    duration_sec: float
    gross_joules: float
    incremental_joules: float
    total_generated_tokens: int
    total_padded_slot_tokens: int
    padding_waste_ratio: float
    tokens_per_sec: float
    e_success_inc: float | None
    e_success_gross: float | None
    tokens_per_joule_inc: float | None
    tokens_per_joule_gross: float | None
    peak_mem_mb: float


@dataclass(frozen=True)
class BatchPairComparison:
    """Paired BF16 vs NF4 comparison at a single batch size."""

    batch_size: int
    baseline: BatchConditionSummary
    optimized: BatchConditionSummary
    throughput_speedup_ratio: float | None
    r_e_incremental: float | None
    r_e_gross: float | None
    m_star_incremental: float | None
    m_star_gross: float | None
    eps_star_incremental_by_price: dict[str, float | None]
    eps_star_gross_by_price: dict[str, float | None]
    wall_plug_gap_pp: float | None
    regime_label: str


def compute_padding_waste_ratio(
    generated_lengths_by_batch: list[list[int]],
) -> tuple[int, int, float]:
    """Return (actual_tokens, padded_slot_tokens, padding_waste_ratio).

    In static batched autoregressive decoding, every sequence in a batch runs
    for `max(lengths)` decode steps, so shorter sequences sit idle waiting for
    the straggler. At batch_size=1, waste is always 0.0.
    """
    actual = 0
    slots = 0
    for batch_lens in generated_lengths_by_batch:
        if not batch_lens:
            continue
        if any(length < 0 for length in batch_lens):
            raise ValueError("Generated token lengths must be non-negative.")
        actual += sum(batch_lens)
        # WHY: Static batching locks every lane to max(lengths), so short answers burn padded
        # idle cycles waiting for stragglers.
        slots += len(batch_lens) * max(batch_lens)
    if slots <= 0:
        return 0, 0, 0.0
    waste = max(0.0, min(1.0, 1.0 - (actual / slots)))
    return actual, slots, round(waste, 4)


def generate_counterbalanced_schedule(
    batch_sizes: list[int],
    *,
    pairs_per_batch: int = 1,
    baseline_config: str = "bf16",
    optimized_config: str = "nf4_4bit",
) -> list[tuple[int, int, int, str]]:
    """Build counterbalanced AB/BA schedule: (batch_size, pair_index, order_pos, config)."""
    if not batch_sizes or any(b < 1 for b in batch_sizes):
        raise ValueError("batch_sizes must be a non-empty list of positive integers.")
    if pairs_per_batch < 1:
        raise ValueError("pairs_per_batch must be >= 1.")

    schedule: list[tuple[int, int, int, str]] = []
    global_pair = 0
    for b in batch_sizes:
        for p in range(1, pairs_per_batch + 1):
            global_pair += 1
            if global_pair % 2 == 1:
                order = (baseline_config, optimized_config)
            else:
                order = (optimized_config, baseline_config)
            schedule.append((b, p, 1, order[0]))
            schedule.append((b, p, 2, order[1]))
    return schedule


def _aggregate_condition(
    batch_size: int,
    precision_config: str,
    blocks: list[BatchBlockRecord],
) -> BatchConditionSummary:
    n_blocks = len(blocks)
    unstable = sum(1 for b in blocks if b.unstable_condition)
    tasks = sum(b.total_tasks for b in blocks)
    correct = sum(b.total_correct for b in blocks)
    valid = sum(b.total_valid for b in blocks)
    trunc = sum(b.total_truncated for b in blocks)
    dur = sum(b.duration_sec for b in blocks)
    gross_j = sum(b.gross_joules for b in blocks)
    inc_j = sum(b.incremental_joules for b in blocks)
    gen_toks = sum(b.total_generated_tokens for b in blocks)
    slot_toks = sum(b.total_padded_slot_tokens for b in blocks)
    peak_mem = max((b.peak_mem_mb for b in blocks), default=0.0)

    waste = round(max(0.0, min(1.0, 1.0 - (gen_toks / slot_toks))), 4) if slot_toks > 0 else 0.0
    return BatchConditionSummary(
        batch_size=batch_size,
        precision_config=precision_config,
        blocks=n_blocks,
        unstable_blocks=unstable,
        total_tasks=tasks,
        total_correct=correct,
        accuracy=round(correct / tasks, 4) if tasks > 0 else 0.0,
        coverage=round(valid / tasks, 4) if tasks > 0 else 0.0,
        truncations=trunc,
        duration_sec=round(dur, 3),
        gross_joules=round(gross_j, 2),
        incremental_joules=round(inc_j, 2),
        total_generated_tokens=gen_toks,
        total_padded_slot_tokens=slot_toks,
        padding_waste_ratio=waste,
        tokens_per_sec=round(gen_toks / dur, 3) if dur > 0 else 0.0,
        e_success_inc=round(inc_j / correct, 3) if correct > 0 else None,
        e_success_gross=round(gross_j / correct, 3) if correct > 0 else None,
        tokens_per_joule_inc=round(gen_toks / inc_j, 4) if inc_j > 0 else None,
        tokens_per_joule_gross=round(gen_toks / gross_j, 4) if gross_j > 0 else None,
        peak_mem_mb=round(peak_mem, 1),
    )


def _classify_regime(
    speedup: float | None,
    r_e_gross: float | None,
) -> str:
    if speedup is None or r_e_gross is None:
        return "incomplete"
    faster = speedup > 1.0
    # WHY: Judge savings by gross GPU-board Joules (idle-inclusive), not incremental Joules alone.
    greener = r_e_gross < 1.0
    if faster and greener:
        return "faster_and_greener"
    if (not faster) and greener:
        return "slower_but_greener"
    if faster and (not greener):
        return "faster_but_hungrier"
    return "slower_and_hungrier"


def summarize_batch_sweep(
    blocks: list[BatchBlockRecord],
    *,
    baseline_config: str = "bf16",
    optimized_config: str = "nf4_4bit",
    price_ratios: list[float] | None = None,
) -> dict[str, object]:
    """Aggregate counterbalanced batch-sweep blocks into crossover & rebound curves."""
    ratios = price_ratios or [0.75, 0.50, 0.40, 0.25]
    batch_sizes = sorted({b.batch_size for b in blocks})

    comparisons: list[BatchPairComparison] = []
    for b_size in batch_sizes:
        base_blocks = [
            x for x in blocks if x.batch_size == b_size and x.precision_config == baseline_config
        ]
        opt_blocks = [
            x for x in blocks if x.batch_size == b_size and x.precision_config == optimized_config
        ]
        base_sum = _aggregate_condition(b_size, baseline_config, base_blocks)
        opt_sum = _aggregate_condition(b_size, optimized_config, opt_blocks)

        speedup = (
            round(opt_sum.tokens_per_sec / base_sum.tokens_per_sec, 4)
            if base_sum.tokens_per_sec > 0 and opt_sum.tokens_per_sec > 0
            else None
        )

        r_e_inc = (
            round(opt_sum.e_success_inc / base_sum.e_success_inc, 4)
            if base_sum.e_success_inc is not None
            and opt_sum.e_success_inc is not None
            and base_sum.e_success_inc > 0
            and opt_sum.e_success_inc > 0
            else None
        )
        r_e_gross = (
            round(opt_sum.e_success_gross / base_sum.e_success_gross, 4)
            if base_sum.e_success_gross is not None
            and opt_sum.e_success_gross is not None
            and base_sum.e_success_gross > 0
            and opt_sum.e_success_gross > 0
            else None
        )

        m_star_inc = compute_breakeven_multiplier(r_e_inc) if r_e_inc is not None else None
        m_star_gross = compute_breakeven_multiplier(r_e_gross) if r_e_gross is not None else None

        eps_inc: dict[str, float | None] = (
            {f"{p:.2f}": compute_critical_elasticity(r_e_inc, p) for p in ratios}
            if r_e_inc is not None
            else {}
        )
        eps_gross: dict[str, float | None] = (
            {f"{p:.2f}": compute_critical_elasticity(r_e_gross, p) for p in ratios}
            if r_e_gross is not None
            else {}
        )

        wall_plug_gap_pp = (
            round((r_e_gross - r_e_inc) * 100.0, 2)
            if r_e_gross is not None and r_e_inc is not None
            else None
        )

        comparisons.append(
            BatchPairComparison(
                batch_size=b_size,
                baseline=base_sum,
                optimized=opt_sum,
                throughput_speedup_ratio=speedup,
                r_e_incremental=r_e_inc,
                r_e_gross=r_e_gross,
                m_star_incremental=m_star_inc,
                m_star_gross=m_star_gross,
                eps_star_incremental_by_price=eps_inc,
                eps_star_gross_by_price=eps_gross,
                wall_plug_gap_pp=wall_plug_gap_pp,
                regime_label=_classify_regime(speedup, r_e_gross),
            )
        )

    crossover_batch = next(
        (c.batch_size for c in comparisons if c.regime_label == "faster_and_greener"),
        None,
    )

    return {
        "baseline_config": baseline_config,
        "optimized_config": optimized_config,
        "batch_sizes": batch_sizes,
        "crossover_batch_size": crossover_batch,
        "wall_plug_gap_trend": [
            {
                "batch_size": c.batch_size,
                "r_e_incremental": c.r_e_incremental,
                "r_e_gross": c.r_e_gross,
                "wall_plug_gap_pp": c.wall_plug_gap_pp,
                "m_star_incremental": c.m_star_incremental,
                "m_star_gross": c.m_star_gross,
                "regime_label": c.regime_label,
            }
            for c in comparisons
        ],
        "comparisons": [asdict(c) for c in comparisons],
    }


def load_batch_sweep_manifest(path: str | Path) -> list[BatchBlockRecord]:
    """Load BatchBlockRecord entries from a Colab L4 batch-sweep JSON manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_blocks = data.get("blocks", [])
    records: list[BatchBlockRecord] = []
    for row in raw_blocks:
        records.append(
            BatchBlockRecord(
                block_id=str(row["block_id"]),
                batch_size=int(row["batch_size"]),
                pair_index=int(row["pair_index"]),
                order_position=int(row["order_position"]),
                precision_config=str(row["precision_config"]),
                unstable_condition=bool(row["unstable_condition"]),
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
