"""Reproduce KV-cache & FP8 crossover summary JSON from reports/kv_crossover_a100/."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from jct.v04_thinking import (
    QWEN3_4B_AWQ_WEIGHT_BYTES,
    QWEN3_4B_BF16_WEIGHT_BYTES,
    QWEN3_4B_KV_BYTES_PER_TOK,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "reports" / "kv_crossover_a100"
ROWS_PATH = DATA_DIR / "kv_crossover_rows.jsonl"
OUT_JSON = DATA_DIR / "kv_crossover_summary.json"
LENGTHS_MAIN = (512, 1024, 2048, 4096, 8192)
ARMS = ("bf16_kv_bf16", "awq_kv_bf16", "awq_kv_fp8")


def p3_midpoint_ratio(l_mid: float, concurrency: int, *, fp8_kv: bool) -> float:
    k_bf16 = QWEN3_4B_KV_BYTES_PER_TOK
    k_arm = (k_bf16 / 2.0) if fp8_kv else k_bf16
    num = (QWEN3_4B_AWQ_WEIGHT_BYTES / concurrency) + l_mid * k_arm
    den = (QWEN3_4B_BF16_WEIGHT_BYTES / concurrency) + l_mid * k_bf16
    return round(num / den, 4)


def main() -> None:
    meta = json.loads((DATA_DIR / "manifest_meta.json").read_text(encoding="utf-8"))
    lock = json.loads((DATA_DIR / "gpu_lock.json").read_text(encoding="utf-8"))
    units = json.loads((DATA_DIR / "units_spent.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in ROWS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    conc = int(meta["concurrency"])

    by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_key[(str(r["arm"]), int(r["length"]))].append(r)

    bands: list[dict[str, Any]] = []
    prev = 0
    for L in LENGTHS_MAIN:
        l_mid = (prev + L) / 2.0
        arm_stats: dict[str, Any] = {}
        for arm in ARMS:
            cur = {int(r["repeat"]): r for r in by_key[(arm, L)]}
            prv = {int(r["repeat"]): r for r in by_key[(arm, prev)]} if prev > 0 else {}
            marg_vals: list[float] = []
            for rep, rc in sorted(cur.items()):
                if prev == 0:
                    marg_vals.append(float(rc["counter_joules"]) / (conc * L))
                elif rep in prv:
                    dj = float(rc["counter_joules"]) - float(prv[rep]["counter_joules"])
                    marg_vals.append(dj / (conc * (L - prev)))
            arm_stats[arm] = {
                "mean_j_per_tok": round(sum(marg_vals) / len(marg_vals), 5),
                "min_j_per_tok": round(min(marg_vals), 5),
                "max_j_per_tok": round(max(marg_vals), 5),
                "n_repeats": len(marg_vals),
            }

        b_mean = arm_stats["bf16_kv_bf16"]["mean_j_per_tok"]
        a_mean = arm_stats["awq_kv_bf16"]["mean_j_per_tok"]
        f_mean = arm_stats["awq_kv_fp8"]["mean_j_per_tok"]
        bands.append(
            {
                "l_prev": prev,
                "l_cur": L,
                "l_mid": l_mid,
                "label": f"{prev}->{L}",
                "arms": arm_stats,
                "ratio_awq_over_bf16": round(a_mean / b_mean, 4),
                "pred_awq_over_bf16": p3_midpoint_ratio(l_mid, conc, fp8_kv=False),
                "ratio_awq_fp8_over_bf16": round(f_mean / b_mean, 4),
                "pred_awq_fp8_over_bf16": p3_midpoint_ratio(l_mid, conc, fp8_kv=True),
            }
        )
        prev = L

    # Bonus L=16384 (awq_kv_fp8 only, n=1)
    r16 = by_key[("awq_kv_fp8", 16384)][0]
    r8 = next(r for r in by_key[("awq_kv_fp8", 8192)] if int(r["repeat"]) == int(r16["repeat"]))
    bonus_marg = (float(r16["counter_joules"]) - float(r8["counter_joules"])) / (
        conc * (16384 - 8192)
    )

    gaps_30s = [
        (float(r["counter_joules"]) - float(r["integrated_joules"]))
        / float(r["counter_joules"])
        * 100.0
        for r in rows
        if float(r["duration_sec"]) >= 30.0
    ]

    summary: dict[str, Any] = {
        "schema_version": "kv_crossover_v1",
        "gpu_name": lock["gpu_name"],
        "power_limit_w": lock["power_limit_w"],
        "driver": lock["driver"],
        "vllm": meta["vllm"],
        "torch": meta["torch"],
        "transformers": meta["transformers"],
        "model_shas": meta["model_shas"],
        "concurrency": conc,
        "total_rows": len(rows),
        "total_preemptions": sum(int(r["preemptions"]) for r in rows),
        "unstable_idle_rows": sum(1 for r in rows if not bool(r["idle_stable"])),
        "counter_vs_trace_gap_30s_pct_range": [round(min(gaps_30s), 2), round(max(gaps_30s), 2)],
        "total_units_spent": round(float(units["total_units"]), 4),
        "bands": bands,
        "bonus_awq_kv_fp8_16384": {
            "l_prev": 8192,
            "l_cur": 16384,
            "n_repeats": 1,
            "mean_j_per_tok": round(bonus_marg, 5),
            "counter_joules": float(r16["counter_joules"]),
            "duration_sec": float(r16["duration_sec"]),
            "tok_per_sec": float(r16["tok_per_sec"]),
            "mean_watts": float(r16["mean_watts"]),
            "preemptions": int(r16["preemptions"]),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {OUT_JSON}")
    print(f"GPU: {summary['gpu_name']} ({summary['power_limit_w']} W) | vLLM {summary['vllm']}")
    print(
        f"Rows: {summary['total_rows']} | Preemptions: {summary['total_preemptions']} | "
        f"Units: {summary['total_units_spent']:.2f}"
    )
    print(
        f"{'Band':>11} | {'BF16':>8} | {'AWQ':>8} | {'AWQ+FP8':>8} | "
        f"{'AWQ/BF16 (pred)':>16} | {'FP8/BF16 (pred)':>16}"
    )
    print("-" * 82)
    for b in bands:
        a = b["arms"]
        print(
            f"{b['label']:>11} | {a['bf16_kv_bf16']['mean_j_per_tok']:8.5f} | "
            f"{a['awq_kv_bf16']['mean_j_per_tok']:8.5f} | "
            f"{a['awq_kv_fp8']['mean_j_per_tok']:8.5f} | "
            f"{b['ratio_awq_over_bf16']:.3f} ({b['pred_awq_over_bf16']:.3f})    | "
            f"{b['ratio_awq_fp8_over_bf16']:.3f} ({b['pred_awq_fp8_over_bf16']:.3f})"
        )
    bm = summary["bonus_awq_kv_fp8_16384"]
    print(f"BONUS awq_kv_fp8 8192->16384 (n=1): {bm['mean_j_per_tok']:.5f} J/tok")


if __name__ == "__main__":
    main()
