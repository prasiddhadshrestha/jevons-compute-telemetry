"""Phase 1 correctness verification, Phase 2-ready trace schema, and pilot sizing."""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Literal

FailureReason = Literal["malformed_schema", "wrong_value", "truncated"] | None

_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")


@dataclass(frozen=True)
class TaskTrace:
    """Per-task trace schema (Phase 2 retry fields reserved; disabled in Phase 1)."""

    run_id: str
    block_id: str
    pair_index: int
    order_position: int
    task_id: str
    dataset_source: str
    difficulty_stratum: str
    precision_config: str
    attempt_index: int
    retry_count: int
    raw_output: str
    parsed_answer: str | None
    schema_valid: bool
    is_correct: bool
    truncated: bool
    failure_reason: FailureReason
    generated_tokens: int
    task_latency_sec: float
    block_energy_ref: str


@dataclass(frozen=True)
class BlockResult:
    """Aggregate block-level telemetry & stratified correctness counts."""

    block_id: str
    pair_index: int
    order_position: int
    precision_config: str
    unstable_condition: bool
    idle_watts: float
    duration_sec: float
    gross_joules: float
    incremental_joules: float
    total_tokens: int
    gsm8k_total: int
    gsm8k_correct: int
    gsm8k_valid: int
    gsm8k_truncated: int
    math_total: int
    math_correct: int
    math_valid: int
    math_truncated: int

    @property
    def total_tasks(self) -> int:
        return self.gsm8k_total + self.math_total

    @property
    def total_correct(self) -> int:
        return self.gsm8k_correct + self.math_correct

    @property
    def total_valid(self) -> int:
        return self.gsm8k_valid + self.math_valid

    @property
    def e_success_inc(self) -> float | None:
        if self.total_correct <= 0:
            return None
        return round(self.incremental_joules / self.total_correct, 3)


def extract_strict_answer(text: str) -> str | None:
    """Extract final numeric string from `#### <answer>` or fallback `\\boxed{...}`."""
    clean = re.sub(r"</?numeric_answer>", "", text)
    matches = _HASH_ANS_RE.findall(clean)
    if matches:
        raw = matches[-1].strip()
    else:
        boxed_top = _BOXED_RE.findall(clean)
        if not boxed_top:
            return None
        raw = boxed_top[-1].strip()
    raw = _LATEX_FRAC_RE.sub(r"\1/\2", raw)
    boxed = _BOXED_RE.search(raw)
    if boxed:
        raw = boxed.group(1).strip()
    raw = raw.replace(",", "").replace("$", "").strip()
    if raw.endswith("."):
        raw = raw[:-1].strip()
    return raw or None


def _to_fraction(val: str) -> Fraction | None:
    s = val.strip().replace(",", "").replace("$", "")
    if not s:
        return None
    try:
        if "/" in s and s.count("/") == 1:
            num, den = s.split("/")
            return Fraction(Decimal(num.strip())) / Fraction(Decimal(den.strip()))
        return Fraction(Decimal(s))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def verify_numeric_answer(parsed: str | None, gold: str) -> bool:
    """Independent deterministic check via exact rational equivalence."""
    if parsed is None:
        return False
    p_frac = _to_fraction(parsed)
    g_frac = _to_fraction(gold)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac
    return parsed.strip().lower() == gold.strip().lower()


def classify_task_outcome(
    raw_output: str,
    gold: str,
    *,
    truncated: bool,
) -> tuple[str | None, bool, bool, FailureReason]:
    """Return (parsed_answer, schema_valid, is_correct, failure_reason)."""
    parsed = extract_strict_answer(raw_output)
    if parsed is None:
        reason: FailureReason = "truncated" if truncated else "malformed_schema"
        return None, False, False, reason
    correct = verify_numeric_answer(parsed, gold)
    if not correct:
        reason = "truncated" if truncated else "wrong_value"
        return parsed, True, False, reason
    return parsed, True, True, None


def _summarize_condition(blocks: list[BlockResult]) -> dict[str, float | int | None]:
    n_blocks = len(blocks)
    total_tasks = sum(b.total_tasks for b in blocks)
    total_correct = sum(b.total_correct for b in blocks)
    total_valid = sum(b.total_valid for b in blocks)
    gsm_tot = sum(b.gsm8k_total for b in blocks)
    gsm_cor = sum(b.gsm8k_correct for b in blocks)
    gsm_val = sum(b.gsm8k_valid for b in blocks)
    gsm_tr = sum(b.gsm8k_truncated for b in blocks)
    m_tot = sum(b.math_total for b in blocks)
    m_cor = sum(b.math_correct for b in blocks)
    m_val = sum(b.math_valid for b in blocks)
    m_tr = sum(b.math_truncated for b in blocks)

    inc_j = sum(b.incremental_joules for b in blocks)
    gross_j = sum(b.gross_joules for b in blocks)
    toks = sum(b.total_tokens for b in blocks)
    dur = sum(b.duration_sec for b in blocks)
    unstable_n = sum(1 for b in blocks if b.unstable_condition)

    return {
        "blocks": n_blocks,
        "unstable_blocks": unstable_n,
        "gross_joules": round(gross_j, 2),
        "incremental_joules": round(inc_j, 2),
        "duration_sec": round(dur, 2),
        "total_tokens": toks,
        "joules_per_token_inc": round(inc_j / toks, 4) if toks > 0 else None,
        "e_success_inc": round(inc_j / total_correct, 3) if total_correct > 0 else None,
        "pooled_accuracy": round(total_correct / total_tasks, 4) if total_tasks > 0 else 0.0,
        "pooled_coverage": round(total_valid / total_tasks, 4) if total_tasks > 0 else 0.0,
        "pooled_failure_rate": round(1.0 - (total_correct / total_tasks), 4)
        if total_tasks > 0
        else 1.0,
        "gsm8k_accuracy": round(gsm_cor / gsm_tot, 4) if gsm_tot > 0 else 0.0,
        "gsm8k_coverage": round(gsm_val / gsm_tot, 4) if gsm_tot > 0 else 0.0,
        "gsm8k_truncations": gsm_tr,
        "math_accuracy": round(m_cor / m_tot, 4) if m_tot > 0 else 0.0,
        "math_coverage": round(m_val / m_tot, 4) if m_tot > 0 else 0.0,
        "math_truncations": m_tr,
    }


def summarize_pilot_blocks(
    blocks: list[BlockResult],
    *,
    baseline_config: str = "bf16",
    optimized_config: str = "nf4_4bit",
    mde_rel: float = 0.10,
) -> dict[str, object]:
    """Summarize counterbalanced pilot blocks with separate strata & provisional sizing."""
    base_blocks = sorted(
        [b for b in blocks if b.precision_config == baseline_config],
        key=lambda x: x.pair_index,
    )
    opt_blocks = sorted(
        [b for b in blocks if b.precision_config == optimized_config],
        key=lambda x: x.pair_index,
    )

    base_summary = _summarize_condition(base_blocks)
    opt_summary = _summarize_condition(opt_blocks)

    e0 = base_summary["e_success_inc"]
    e1 = opt_summary["e_success_inc"]
    r_e = (
        round(float(e1) / float(e0), 4)
        if isinstance(e0, (int, float)) and isinstance(e1, (int, float)) and e0 > 0
        else None
    )

    # Paired differences in E_success across matched pair_index
    opt_by_pair = {b.pair_index: b for b in opt_blocks}
    paired_diffs: list[float] = []
    for b in base_blocks:
        o = opt_by_pair.get(b.pair_index)
        if o is not None and b.e_success_inc is not None and o.e_success_inc is not None:
            paired_diffs.append(b.e_success_inc - o.e_success_inc)

    provisional_b_req: int | None = None
    paired_sd: float | None = None
    if len(paired_diffs) >= 2 and isinstance(e0, (int, float)) and e0 > 0:
        paired_sd = round(statistics.stdev(paired_diffs), 3)
        delta_target = mde_rel * float(e0)
        # Normal approximation (z_alpha/2=1.96, z_beta=0.8416) + 1 df conservative margin
        z_sum = 1.96 + 0.8416
        provisional_b_req = max(
            3, math.ceil((z_sum * paired_sd / delta_target) ** 2) + 1
        )

    return {
        baseline_config: base_summary,
        optimized_config: opt_summary,
        "engineering_energy_ratio_r_e": r_e,
        "paired_diff_mean_joules": round(statistics.fmean(paired_diffs), 3)
        if paired_diffs
        else None,
        "paired_diff_sd_joules": paired_sd,
        "provisional_required_pairs_80pct_power_10pct_mde": provisional_b_req,
        "sizing_note": (
            "Provisional estimate from n<=3 pilot pairs; variance CI is wide. "
            "Run additional calibration pairs before locking final N."
        ),
    }
