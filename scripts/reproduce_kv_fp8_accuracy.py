"""Reproduce paired MATH-500 accuracy and energy tables for Option A."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "reports" / "kv_fp8_accuracy_a100"
SUMMARY_PATH = DATA_DIR / "kv_fp8_accuracy_summary.json"


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial test on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def load_correct_map(path: Path) -> dict[str, int]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {
            row["task_id"]: int(row["correct"])
            for row in (json.loads(line) for line in f if line.strip())
        }


def main() -> None:
    blocks_path = DATA_DIR / "blocks.jsonl"
    if not blocks_path.exists():
        raise FileNotFoundError(f"Missing {blocks_path}. Extract Colab Drive output first.")

    blocks = {
        b["arm"]: b
        for b in (
            json.loads(line)
            for line in blocks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    arm_order = ["bf16_kv_bf16", "awq_kv_bf16", "awq_kv_fp8"]
    print("=== OPTION A: MATH-500 PAIRED FP8 KV ACCURACY + ENERGY ===")
    for name in arm_order:
        if name not in blocks:
            continue
        b = blocks[name]
        print(
            f"{name:14s} | acc={b['correct_count']}/{b['n_items']} ({b['accuracy']*100:.1f}%) "
            f"| trunc={b['trunc_count']} | mean_tok={b['mean_gen_tokens']} "
            f"| J/tok={b['j_per_tok']:.5f} | J/correct={b['j_per_correct']:.2f} "
            f"| {b['tok_per_sec']} tok/s | preempt={b['preemptions']}"
        )

    paired = []
    for a_name, b_name in [
        ("bf16_kv_bf16", "awq_kv_bf16"),
        ("awq_kv_bf16", "awq_kv_fp8"),
        ("bf16_kv_bf16", "awq_kv_fp8"),
    ]:
        if a_name not in blocks or b_name not in blocks:
            continue
        ca = load_correct_map(DATA_DIR / f"completions/{a_name}.jsonl.gz")
        cb = load_correct_map(DATA_DIR / f"completions/{b_name}.jsonl.gz")
        ids = sorted(set(ca) & set(cb))
        wins = sum(cb[i] == 1 and ca[i] == 0 for i in ids)
        losses = sum(ca[i] == 1 and cb[i] == 0 for i in ids)
        diff_pp = round((wins - losses) / len(ids) * 100.0, 2)
        p_val = round(exact_mcnemar_p(wins, losses), 4)
        paired.append(
            {
                "comparison": f"{b_name} - {a_name}",
                "diff_pp": diff_pp,
                "wins": wins,
                "losses": losses,
                "n_items": len(ids),
                "mcnemar_p_two_sided": p_val,
            }
        )
        print(
            f"PAIRED {b_name} - {a_name}: {diff_pp:+.2f} pp "
            f"(wins={wins}, losses={losses}, p={p_val:.4f})"
        )

    summary = {"blocks": blocks, "paired": paired}
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
