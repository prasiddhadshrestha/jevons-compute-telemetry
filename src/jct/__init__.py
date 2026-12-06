"""jevons-compute-telemetry: hardware-level Jevons Paradox benchmark."""

from jct.econ import (
    ReboundPoint,
    ReboundThresholdSummary,
    compute_breakeven_multiplier,
    compute_critical_elasticity,
    evaluate_rebound_point,
    generate_rebound_surface,
    summarize_phase1_economics,
)
from jct.eval_phase1 import (
    BlockResult,
    TaskTrace,
    classify_task_outcome,
    extract_strict_answer,
    summarize_pilot_blocks,
    verify_numeric_answer,
)
from jct.roofline import compare_27b_tiers, estimate_decode_roofline_tps
from jct.telemetry import (
    EnergySummary,
    GpuPowerMonitor,
    PowerSample,
    StabilityCheck,
    compute_incremental_joules,
    evaluate_stability,
    integrate_joules,
)

__all__ = [
    "BlockResult",
    "EnergySummary",
    "GpuPowerMonitor",
    "PowerSample",
    "ReboundPoint",
    "ReboundThresholdSummary",
    "StabilityCheck",
    "TaskTrace",
    "classify_task_outcome",
    "compare_27b_tiers",
    "compute_breakeven_multiplier",
    "compute_critical_elasticity",
    "compute_incremental_joules",
    "estimate_decode_roofline_tps",
    "evaluate_rebound_point",
    "evaluate_stability",
    "extract_strict_answer",
    "generate_rebound_surface",
    "integrate_joules",
    "summarize_phase1_economics",
    "summarize_pilot_blocks",
    "verify_numeric_answer",
]
