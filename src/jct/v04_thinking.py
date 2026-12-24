"""v0.4.0 thinking-budget energy & accuracy accounting (SPEC.md / docs/PREREG_v040.md)."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from jct.telemetry import compute_incremental_joules

# ---------------------------------------------------------------------------
# Locked preregistration constants (do NOT edit after first pilot manifest)
# ---------------------------------------------------------------------------
VLLM_PIN = "0.35.0"
REASONING_START_STR = "<think>"
REASONING_END_STR = "I have to give the solution based on the thinking directly now.</think>"
BUDGETS: tuple[str | int, ...] = ("off", 256, 512, 1024, 2048, 4096, "uncapped")
BUDGET_LABELS: tuple[str, ...] = ("off", "256", "512", "1024", "2048", "4096", "uncapped")
BLOCK_P_LENGTHS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
MAX_MODEL_LEN = 17408
CONCURRENCY_DEFAULT = 16
BOOTSTRAP_DRAWS = 10000
KNEE_MARGIN_PP = 2.0
HEADLINE_CELL: tuple[str, str, int] = ("math500", "bf16", 16)
HARD_STOP_UNITS = 350.0
PILOT_UNIT_CEILING = 300.0
PROMPT_SHARE_THRESHOLD = 0.03

# Model / KV cache constants for P3 memory-traffic prediction (Qwen3-4B)
QWEN3_4B_BF16_WEIGHT_BYTES = 8.0e9
QWEN3_4B_AWQ_WEIGHT_BYTES = 2.67e9
QWEN3_4B_KV_BYTES_PER_TOK = 2 * 36 * 8 * 128 * 2  # 147,456 B/token (BF16 KV)

SAMPLING_SETTINGS: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
}

# Verbatim regexes from v0.3.0 notebook worker (jct_v030_vllm_awq_l4.ipynb Cell 4)
_HASH_RE = re.compile(r"####\s*([^\n]+)")
_BOX_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")


# ---------------------------------------------------------------------------
# Record schemas (per-request, per-block, Block P position probe)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThinkingRequestRecord:
    """One generated answer row archived in the v0.4.0 manifest."""

    dataset: str
    precision: str
    seed: int
    budget: str
    task_id: str
    prompt_tokens: int
    thinking_tokens: int
    answer_tokens: int
    gen_tokens: int
    forced_end: bool
    finish_reason: str
    parsed_answer: str | None
    correct: bool
    grade_reason: str | None
    session_id: str
    concurrency: int = CONCURRENCY_DEFAULT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThinkingBlockRecord:
    """One measured generation block row archived in the v0.4.0 manifest."""

    dataset: str
    precision: str
    seed: int
    budget: str
    order_position: int
    concurrency: int
    config_hash: str
    session_id: str
    gpu_name: str
    enforced_power_limit_w: float
    counter_start_mj: int
    counter_end_mj: int
    counter_joules: float
    integrated_joules: float
    duration_sec: float
    idle_clear_w: float
    idle_loaded_w: float
    idle_stable: bool
    mean_watts: float
    peak_watts: float
    mean_sm_clock_mhz: float
    mean_temp_c: float
    max_temp_c: float
    pstates_observed: tuple[int, ...]
    peak_mem_mb: float
    preemptions: int
    drain_tail_sec: float | None
    total_gen_tokens: int
    total_prompt_tokens: int
    correct_count: int
    n_requests: int
    forced_end_count: int
    truncated_in_thinking_count: int
    length_finish_count: int
    pre_load_vram_mb: float | None = None
    completions_gz_relpath: str | None = None
    completions_sha256: str | None = None
    power_trace_gz_relpath: str | None = None
    power_trace_sha256: str | None = None
    is_repeat: bool = False

    @property
    def incremental_joules(self) -> float:
        return compute_incremental_joules(self.counter_joules, self.idle_clear_w, self.duration_sec)

    @property
    def e_success_gross(self) -> float:
        return self.counter_joules / max(self.correct_count, 1)

    @property
    def e_success_inc(self) -> float:
        return self.incremental_joules / max(self.correct_count, 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["incremental_joules"] = self.incremental_joules
        d["e_success_gross"] = round(self.e_success_gross, 4)
        d["e_success_inc"] = round(self.e_success_inc, 4)
        return d


@dataclass(frozen=True)
class PositionProbeRecord:
    """One Block P measurement (16 fixed prompts, ignore_eos=True, c=16)."""

    precision: str
    length: int
    repeat: int
    concurrency: int
    counter_start_mj: int
    counter_end_mj: int
    counter_joules: float
    integrated_joules: float
    duration_sec: float
    idle_clear_w: float
    preemptions: int
    gpu_name: str
    enforced_power_limit_w: float
    session_id: str
    pre_load_vram_mb: float | None = None
    power_trace_gz_relpath: str | None = None
    power_trace_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers required by REVIEW-PACK.md Part 1
# ---------------------------------------------------------------------------
def budget_label(budget: str | int) -> str:
    return str(budget)


def sampling_max_tokens(budget: str | int) -> int:
    """Locked max_tokens policy (SPEC.md Section 4)."""
    if budget == "off":
        return 2048
    if budget == "uncapped":
        return 16384
    if isinstance(budget, int) and budget > 0:
        return budget + 1100
    raise ValueError(f"Unsupported thinking budget: {budget!r}")


def derive_request_seed(run_seed: int, task_id: str) -> int:
    """Deterministic per-request seed derived from (seed, task_id)."""
    digest = hashlib.sha256(f"{run_seed}:{task_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def generate_block_order(seed: int, budgets: tuple[str, ...] = BUDGET_LABELS) -> list[str]:
    """Deterministic seed-randomized block order for an engine instance."""
    order = list(budgets)
    random.Random(seed).shuffle(order)
    return order


def make_config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def counter_delta_joules(start_mj: int, end_mj: int) -> float:
    """Convert NVML nvmlDeviceGetTotalEnergyConsumption millijoules delta to joules."""
    if end_mj < start_mj:
        raise ValueError(f"NVML energy counter wrapped or decreased: {start_mj} -> {end_mj}")
    return round((end_mj - start_mj) / 1000.0, 4)


def compute_incremental_energy_j(
    gross_joules: float,
    idle_clear_w: float,
    duration_sec: float,
) -> float:
    """Delegate above-idle accounting strictly to v0.3.0 compute_incremental_joules."""
    return compute_incremental_joules(gross_joules, idle_clear_w, duration_sec)


def _find_subsequence(seq: list[int], sub: list[int], start: int = 0) -> int:
    if not sub or start >= len(seq):
        return -1
    n = len(sub)
    for i in range(start, len(seq) - n + 1):
        if seq[i : i + n] == sub:
            return i
    return -1


def count_thinking_tokens(
    token_ids: list[int],
    start_token_id: int,
    end_token_id: int,
    forced_phrase_ids: list[int] | None = None,
    prompt_token_ids: list[int] | None = None,
) -> tuple[int, int, bool]:
    """Count (thinking_tokens, answer_tokens, forced_end) by token IDs (not decoded strings).

    - Counting starts immediately after <think> and ends at </think> (inclusive of the forced
      phrase tokens if present, exclusive of the <think> and </think> delimiter tokens themselves).
    - If <think> was placed inside prompt_token_ids by the chat template, counting starts at
      token index 0 of token_ids (the completion stream).
    - If </think> is missing, all tokens after <think> count as thinking tokens and
      answer_tokens = 0.
    - If <think> is missing from both completion and prompt tail, thinking_tokens = 0 and all
      tokens are answer_tokens.
    """
    if start_token_id in token_ids:
        s_idx = token_ids.index(start_token_id)
        think_start = s_idx + 1
    elif prompt_token_ids is not None and start_token_id in prompt_token_ids:
        # Chat template opened <think> inside the prompt without closing it in the prompt.
        last_p_start = len(prompt_token_ids) - 1 - prompt_token_ids[::-1].index(start_token_id)
        if end_token_id in prompt_token_ids[last_p_start + 1 :]:
            return 0, len(token_ids), False
        think_start = 0
    else:
        return 0, len(token_ids), False

    try:
        e_idx = token_ids.index(end_token_id, think_start)
    except ValueError:
        return len(token_ids) - think_start, 0, False

    thinking_ids = token_ids[think_start:e_idx]
    answer_ids = token_ids[e_idx + 1 :]
    forced = False
    if forced_phrase_ids:
        # Check whether the exact forced phrase sits immediately before </think>
        # (forced_phrase_ids may optionally include the trailing </think> token).
        phrase = (
            forced_phrase_ids[:-1]
            if forced_phrase_ids and forced_phrase_ids[-1] == end_token_id
            else forced_phrase_ids
        )
        if phrase and len(thinking_ids) >= len(phrase) and thinking_ids[-len(phrase) :] == phrase:
            forced = True
        elif phrase and _find_subsequence(thinking_ids, phrase, start=0) != -1:
            forced = True
    return len(thinking_ids), len(answer_ids), forced


def verify_output_v030(
    raw_text: str,
    gold: str,
    truncated: bool,
) -> tuple[str | None, bool, bool, str | None]:
    """Verbatim GSM8K verifier copied from jct_v030_vllm_awq_l4.ipynb Cell 4."""
    clean = re.sub(r"</?numeric_answer>", "", raw_text)
    m = _HASH_RE.findall(clean)
    if m:
        cand = m[-1].strip()
    else:
        bx_top = _BOX_RE.findall(clean)
        if not bx_top:
            return None, False, False, ("truncated" if truncated else "malformed_schema")
        cand = bx_top[-1].strip()
    raw = _FRAC_RE.sub(r"\1/\2", cand)
    bx = _BOX_RE.search(raw)
    if bx:
        raw = bx.group(1).strip()
    parsed = raw.replace(",", "").replace("$", "").rstrip(".").strip()
    try:

        def frac(x: str) -> Fraction:
            if "/" in x and x.count("/") == 1:
                a, b = x.split("/")
                return Fraction(Decimal(a.strip())) / Fraction(Decimal(b.strip()))
            return Fraction(Decimal(x))

        ok = frac(parsed) == frac(gold)
    except Exception:
        ok = parsed.lower() == gold.lower()
    return parsed, True, ok, (None if ok else ("truncated" if truncated else "wrong_value"))


def extract_after_last_think(
    raw_text: str, *, thinking_enabled: bool
) -> tuple[str | None, str | None]:
    """Return (post_think_text, error_reason).

    When thinking_enabled is True, missing </think> returns (None, 'truncated_in_thinking').
    When thinking_enabled is False, strips optional empty <think></think> block if present.
    """
    marker = "</think>"
    if marker in raw_text:
        return raw_text.rsplit(marker, 1)[1], None
    if thinking_enabled:
        return None, "truncated_in_thinking"
    return raw_text, None


def grade_math500_answer(
    post_think_text: str,
    gold: str,
    *,
    timeout_sec: float = 5.0,
) -> tuple[str | None, bool, str | None]:
    """Grade MATH-500 using Hugging Face Math-Verify (gold first, wrapped in $...$)."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    extraction_cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
    gold_wrapped = gold if (gold.startswith("$") and gold.endswith("$")) else f"${gold}$"
    gold_parsed = parse(
        gold_wrapped,
        extraction_config=extraction_cfg,
        parsing_timeout=int(max(1, round(timeout_sec))),
    )
    pred_parsed = parse(
        post_think_text,
        extraction_config=extraction_cfg,
        parsing_timeout=int(max(1, round(timeout_sec))),
    )
    if not pred_parsed:
        return None, False, "no_parseable_answer"
    ok = bool(verify(gold_parsed, pred_parsed, timeout_seconds=int(max(1, round(timeout_sec)))))
    return str(pred_parsed[0]), ok, (None if ok else "wrong_value")


def grade_after_think(
    raw_text: str,
    dataset: str,
    gold: str,
    *,
    thinking_enabled: bool = True,
    truncated: bool = False,
    timeout_sec: float = 5.0,
) -> tuple[str | None, bool, str | None]:
    """Unified v0.4.0 grader enforcing the strict after-</think> rule."""
    post_text, err = extract_after_last_think(raw_text, thinking_enabled=thinking_enabled)
    if err is not None or post_text is None:
        return None, False, err
    if dataset == "gsm8k":
        parsed, _has_fmt, ok, reason = verify_output_v030(post_text, gold, truncated=truncated)
        return parsed, ok, reason
    if dataset == "math500":
        return grade_math500_answer(post_text, gold, timeout_sec=timeout_sec)
    raise ValueError(f"Unsupported dataset: {dataset!r}")


# ---------------------------------------------------------------------------
# Pilot go/no-go checks & Colab unit re-projection
# ---------------------------------------------------------------------------
def check_pilot_budget_enforced(
    records: list[ThinkingRequestRecord],
    n_phrase: int,
) -> list[dict[str, Any]]:
    """Pilot Check 1: every budgeted request must have thinking_tokens <= b + n_phrase."""
    violations: list[dict[str, Any]] = []
    for r in records:
        if r.budget in ("off", "uncapped"):
            continue
        limit = int(r.budget) + n_phrase
        if r.thinking_tokens > limit:
            violations.append(
                {
                    "dataset": r.dataset,
                    "precision": r.precision,
                    "budget": r.budget,
                    "task_id": r.task_id,
                    "thinking_tokens": r.thinking_tokens,
                    "limit": limit,
                }
            )
    return violations


def compute_p3_prediction(length: int, concurrency: int = CONCURRENCY_DEFAULT) -> float:
    """Memory-traffic model per decode step per sequence: bytes ~= W/c + L*k."""
    kv = length * QWEN3_4B_KV_BYTES_PER_TOK
    bf16_bytes = (QWEN3_4B_BF16_WEIGHT_BYTES / concurrency) + kv
    awq_bytes = (QWEN3_4B_AWQ_WEIGHT_BYTES / concurrency) + kv
    return round(awq_bytes / bf16_bytes, 4)


def reproject_colab_units(
    pilot_mean_tokens: dict[tuple[str, str, str], float],
    pilot_tps: dict[tuple[str, str], float],
    *,
    dataset_counts: dict[str, int] | None = None,
    n_seeds: int = 3,
    n_engine_instances: int = 12,
    block_p_hours: float = 0.85,
    units_per_hour: float = 9.0,
    safety_factor: float = 1.3,
) -> dict[str, Any]:
    """Pilot Check 8 re-projection formula from REVIEW-PACK.md Part 2."""
    counts = dataset_counts or {"gsm8k": 1319, "math500": 500}
    hours_by_cell: dict[str, float] = {}
    for (dataset, precision), tps in pilot_tps.items():
        total_toks_per_q = 0.0
        for b in BUDGET_LABELS:
            if (dataset, precision, b) in pilot_mean_tokens:
                total_toks_per_q += pilot_mean_tokens[(dataset, precision, b)]
            elif b == "256" and (dataset, precision, "512") in pilot_mean_tokens:
                total_toks_per_q += pilot_mean_tokens[(dataset, precision, "512")]
            elif b in ("1024", "4096") and (dataset, precision, "2048") in pilot_mean_tokens:
                total_toks_per_q += pilot_mean_tokens[(dataset, precision, "2048")]
            else:
                raise KeyError(f"Missing pilot mean token estimate for {(dataset, precision, b)}")
        tokens_full = total_toks_per_q * counts[dataset] * n_seeds
        hours_by_cell[f"{dataset}_{precision}"] = round(tokens_full / max(tps, 1e-6) / 3600.0, 3)

    total_hours = sum(hours_by_cell.values()) + (0.13 * n_engine_instances) + block_p_hours
    units = total_hours * safety_factor * units_per_hour
    return {
        "hours_by_cell": hours_by_cell,
        "engine_load_hours": round(0.13 * n_engine_instances, 3),
        "block_p_hours": round(block_p_hours, 3),
        "total_hours_raw": round(total_hours, 3),
        "total_hours_with_margin": round(total_hours * safety_factor, 3),
        "projected_units": round(units, 2),
        "go": units <= PILOT_UNIT_CEILING,
    }


def check_no_double_think_end(
    raw_texts: list[tuple[str, str]],
    forced_phrase: str = REASONING_END_STR,
) -> list[dict[str, Any]]:
    """MF1 pilot check: every output has at most one </think> and no forced phrase after it."""
    marker = "</think>"
    phrase_body = forced_phrase.replace(marker, "")
    violations: list[dict[str, Any]] = []
    for task_id, text in raw_texts:
        count = text.count(marker)
        if count > 1:
            violations.append({"task_id": task_id, "reason": "multiple_think_end", "count": count})
            continue
        if count == 1 and phrase_body:
            after = text.split(marker, 1)[1]
            if phrase_body in after:
                violations.append({"task_id": task_id, "reason": "forced_phrase_after_think_end"})
    return violations


def compute_drain_tail_sec(last_token_timestamps: list[float], concurrency: int) -> float | None:
    """MF2 drain tail: max(last_token_ts) - sorted(last_token_ts)[N - c]."""
    valid = [float(t) for t in last_token_timestamps if t is not None]
    if not valid or len(valid) < 2:
        return None
    ordered = sorted(valid)
    idx = max(0, len(ordered) - concurrency)
    return round(max(0.0, ordered[-1] - ordered[idx]), 4)


def check_resume_completed_keys(
    blocks_jsonl: Path,
) -> set[tuple[str, str, int, str, int, str]]:
    """Return completed (dataset, precision, seed, budget, concurrency, config_hash) keys."""
    done: set[tuple[str, str, int, str, int, str]] = set()
    if not blocks_jsonl.exists():
        return done
    for line in blocks_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add(
            (
                str(rec["dataset"]),
                str(rec["precision"]),
                int(rec["seed"]),
                str(rec["budget"]),
                int(rec.get("concurrency", CONCURRENCY_DEFAULT)),
                str(rec["config_hash"]),
            )
        )
    return done


def prune_orphan_requests(blocks_jsonl: Path, requests_jsonl: Path) -> int:
    """MF5: drop request rows with no matching completed block row (atomic temp + replace)."""
    if not requests_jsonl.exists():
        return 0
    valid_keys: set[tuple[str, str, int, str, int]] = set()
    if blocks_jsonl.exists():
        for line in blocks_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("is_repeat", False):
                continue
            valid_keys.add(
                (
                    str(rec["dataset"]),
                    str(rec["precision"]),
                    int(rec["seed"]),
                    str(rec["budget"]),
                    int(rec.get("concurrency", CONCURRENCY_DEFAULT)),
                )
            )
    kept: list[str] = []
    dropped = 0
    for line in requests_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (
            str(rec["dataset"]),
            str(rec["precision"]),
            int(rec["seed"]),
            str(rec["budget"]),
            int(rec.get("concurrency", CONCURRENCY_DEFAULT)),
        )
        if key in valid_keys:
            kept.append(line)
        else:
            dropped += 1
    if dropped > 0:
        tmp_path = requests_jsonl.with_suffix(".jsonl.tmp")
        tmp_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        tmp_path.replace(requests_jsonl)
    return dropped


# ---------------------------------------------------------------------------
# Primary metric, paired question bootstrap, decision rule, knee b*
# ---------------------------------------------------------------------------
def compute_marginals_and_knee(
    requests: list[dict[str, Any]],
    blocks: list[dict[str, Any]],
    *,
    dataset: str,
    precision: str,
    concurrency: int | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = 0,
    include_prompt_tokens: bool = False,
) -> dict[str, Any]:
    """Compute locked v0.4.0 marginal energy-per-extra-correct and knee b*.

    Matches SPEC.md Section 5 and scripts/audit_recompute_v040.py identically.
    Filters strictly by concurrency when provided (MF6) so C1 (c=1) and c=8 never collide.
    """
    blk_map: dict[tuple[int, str], dict[str, Any]] = {}
    for blk_item in blocks:
        if (
            blk_item["dataset"] != dataset
            or blk_item["precision"] != precision
            or blk_item.get("is_repeat", False)
        ):
            continue
        if (
            concurrency is not None
            and int(blk_item.get("concurrency", CONCURRENCY_DEFAULT)) != concurrency
        ):
            continue
        key = (int(blk_item["seed"]), str(blk_item["budget"]))
        if key in blk_map:
            raise ValueError(f"Duplicate block {dataset}/{precision}/c={concurrency}/{key}")
        blk_map[key] = blk_item

    req_map: dict[tuple[int, str], dict[str, tuple[int, int]]] = defaultdict(dict)
    for r in requests:
        if r["dataset"] != dataset or r["precision"] != precision:
            continue
        if (
            concurrency is not None
            and int(r.get("concurrency", CONCURRENCY_DEFAULT)) != concurrency
        ):
            continue
        key = (int(r["seed"]), str(r["budget"]))
        tid = str(r["task_id"])
        if tid in req_map[key]:
            raise ValueError(f"Duplicate request {dataset}/{precision}/c={concurrency}/{key}/{tid}")
        tok = int(r["gen_tokens"]) + (
            int(r.get("prompt_tokens", 0)) if include_prompt_tokens else 0
        )
        req_map[key][tid] = (int(bool(r["correct"])), tok)

    seeds = sorted({k[0] for k in blk_map})
    budgets = [b for b in BUDGET_LABELS if any((s, b) in blk_map for s in seeds)]
    tasks: set[str] | None = None
    for s in seeds:
        for b in budgets:
            key = (s, b)
            if key not in blk_map or key not in req_map:
                raise ValueError(f"Missing block or requests for {dataset}/{precision}/{key}")
            cur = set(req_map[key])
            if tasks is None:
                tasks = cur
            elif cur != tasks:
                raise ValueError(f"Question set mismatch in {dataset}/{precision}/{key}")

    if not tasks:
        raise ValueError(f"No tasks found for {dataset}/{precision}")

    ordered_tasks = sorted(tasks)
    nq, nb, ns = len(ordered_tasks), len(budgets), len(seeds)
    c_arr = np.zeros((nq, nb, ns))
    e_gross = np.zeros((nq, nb, ns))
    e_inc = np.zeros((nq, nb, ns))
    for si, s in enumerate(seeds):
        for bi, b in enumerate(budgets):
            blk = blk_map[(s, b)]
            gross = float(blk["counter_joules"])
            idle_w = float(blk["idle_clear_w"])
            dur = float(blk["duration_sec"])
            inc = compute_incremental_joules(gross, idle_w, dur)
            toks = np.array([req_map[(s, b)][t][1] for t in ordered_tasks], dtype=np.float64)
            if toks.sum() <= 0:
                raise ValueError(f"Zero total tokens for {dataset}/{precision}/{s}/{b}")
            share = toks / toks.sum()
            c_arr[:, bi, si] = [req_map[(s, b)][t][0] for t in ordered_tasks]
            e_gross[:, bi, si] = gross * share
            e_inc[:, bi, si] = inc * share

    per_budget: dict[str, Any] = {}
    for bi, b in enumerate(budgets):
        correct_per_seed = [int(c_arr[:, bi, si].sum()) for si in range(ns)]
        gross_j_per_correct = [
            round(float(e_gross[:, bi, si].sum() / max(c_arr[:, bi, si].sum(), 1)), 2)
            for si in range(ns)
        ]
        inc_j_per_correct = [
            round(float(e_inc[:, bi, si].sum() / max(c_arr[:, bi, si].sum(), 1)), 2)
            for si in range(ns)
        ]
        per_budget[b] = {
            "correct_per_seed": correct_per_seed,
            "gross_j_per_correct_range": [min(gross_j_per_correct), max(gross_j_per_correct)],
            "inc_j_per_correct_range": [min(inc_j_per_correct), max(inc_j_per_correct)],
        }

    def _run_bootstrap(e_arr: np.ndarray, seed_offset: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(rng_seed + seed_offset)
        c_q = c_arr.mean(axis=2)
        e_q = e_arr.mean(axis=2)
        idx = rng.integers(0, nq, size=(draws, nq))
        out: list[dict[str, Any]] = []
        for k in range(nb - 1):
            dc_q = c_q[:, k + 1] - c_q[:, k]
            de_q = e_q[:, k + 1] - e_q[:, k]
            dc_pt = float(dc_q.sum())
            de_pt = float(de_q.sum())
            dc_draws = dc_q[idx].sum(axis=1)
            de_draws = de_q[idx].sum(axis=1)
            lo_c, hi_c = (float(x) for x in np.percentile(dc_draws, [2.5, 97.5]))
            step_label = f"{budgets[k]} -> {budgets[k + 1]}"
            if lo_c > 0.0:
                pos = dc_draws > 0.0
                frac_nonpos = float(1.0 - pos.mean())
                m_draws = de_draws[pos] / dc_draws[pos]
                lo_m = float(np.percentile(m_draws, 2.5))
                hi_m: float | str = (
                    "unbounded"
                    if frac_nonpos > 0.025
                    else round(float(np.percentile(m_draws, 97.5)), 2)
                )
                out.append(
                    {
                        "step": step_label,
                        "delta_c_mean": round(dc_pt, 4),
                        "delta_c_ci95": [round(lo_c, 4), round(hi_c, 4)],
                        "delta_e_j": round(de_pt, 3),
                        "status": "positive_gain",
                        "m_j_per_correct": round(de_pt / dc_pt, 2),
                        "m_ci95": [round(lo_m, 2), hi_m],
                    }
                )
            else:
                de_per_q = de_draws / nq
                lo_e, hi_e = (float(x) for x in np.percentile(de_per_q, [2.5, 97.5]))
                out.append(
                    {
                        "step": step_label,
                        "delta_c_mean": round(dc_pt, 4),
                        "delta_c_ci95": [round(lo_c, 4), round(hi_c, 4)],
                        "delta_e_per_q_j": round(de_pt / nq, 3),
                        "delta_e_per_q_ci95": [round(lo_e, 3), round(hi_e, 3)],
                        "status": "no_detectable_accuracy_gain",
                    }
                )
        return out

    marginals_gross = _run_bootstrap(e_gross, seed_offset=0)
    marginals_inc = _run_bootstrap(e_inc, seed_offset=1)

    knee_result: dict[str, Any] = {"knee_budget": None, "gross_energy_saved_pct": None}
    if "uncapped" in budgets:
        rng_k = np.random.default_rng(rng_seed + 2)
        c_q, e_q = c_arr.mean(axis=2), e_gross.mean(axis=2)
        u = budgets.index("uncapped")
        idx_k = rng_k.integers(0, nq, size=(draws, nq))
        for bi, b in enumerate(budgets[:-1]):
            deficit_pp = 100.0 * (c_q[idx_k, u] - c_q[idx_k, bi]).sum(axis=1) / nq
            if float(np.percentile(deficit_pp, 97.5)) < KNEE_MARGIN_PP:
                saved = 1.0 - e_q[idx_k, bi].sum(axis=1) / e_q[idx_k, u].sum(axis=1)
                pt = float(1.0 - e_q[:, bi].sum() / e_q[:, u].sum())
                lo, hi = (float(x) for x in np.percentile(saved, [2.5, 97.5]))
                knee_result = {
                    "knee_budget": b,
                    "gross_energy_saved_pct": round(100.0 * pt, 2),
                    "gross_energy_saved_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                }
                break

    return {
        "dataset": dataset,
        "precision": precision,
        "n_questions": nq,
        "seeds": seeds,
        "budgets": budgets,
        "include_prompt_tokens": include_prompt_tokens,
        "per_budget": per_budget,
        "marginals_gross": marginals_gross,
        "marginals_inc": marginals_inc,
        "knee": knee_result,
    }


def export_audit_csvs(
    requests: list[dict[str, Any]],
    blocks: list[dict[str, Any]],
    out_dir: Path,
    *,
    concurrency: int | None = None,
) -> tuple[Path, Path]:
    """Write flat requests.csv and blocks.csv for scripts/audit_recompute_v040.py (MF6-safe)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    req_path = out_dir / "requests.csv"
    blk_path = out_dir / "blocks.csv"
    with req_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "precision",
                "seed",
                "budget",
                "task_id",
                "correct",
                "gen_tokens",
            ],
        )
        w.writeheader()
        for r in requests:
            if (
                concurrency is not None
                and int(r.get("concurrency", CONCURRENCY_DEFAULT)) != concurrency
            ):
                continue
            w.writerow(
                {
                    "dataset": r["dataset"],
                    "precision": r["precision"],
                    "seed": int(r["seed"]),
                    "budget": str(r["budget"]),
                    "task_id": str(r["task_id"]),
                    "correct": int(bool(r["correct"])),
                    "gen_tokens": int(r["gen_tokens"]),
                }
            )
    with blk_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "precision",
                "seed",
                "budget",
                "gross_j",
                "idle_clear_w",
                "duration_s",
            ],
        )
        w.writeheader()
        for b in blocks:
            if b.get("is_repeat", False):
                continue
            if (
                concurrency is not None
                and int(b.get("concurrency", CONCURRENCY_DEFAULT)) != concurrency
            ):
                continue
            w.writerow(
                {
                    "dataset": b["dataset"],
                    "precision": b["precision"],
                    "seed": int(b["seed"]),
                    "budget": str(b["budget"]),
                    "gross_j": float(b["counter_joules"]),
                    "idle_clear_w": float(b["idle_clear_w"]),
                    "duration_s": float(b["duration_sec"]),
                }
            )
    return req_path, blk_path
