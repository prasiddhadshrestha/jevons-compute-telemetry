"""Reproduce Sweet Spot thinking-cost tables from reports/v040_sweetspot_a100/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "reports" / "v040_sweetspot_a100"
SUMMARY_PATH = DATA_DIR / "sweetspot_summary.json"
BUDGET_ORDER = ("off", "512", "1024", "2048", "4096", "uncapped")


def main() -> None:
    blocks_path = DATA_DIR / "blocks.jsonl"
    if not blocks_path.exists():
        raise FileNotFoundError(f"Missing {blocks_path}. Extract Colab Drive output first.")

    rows = [
        json.loads(line)
        for line in blocks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out: dict[str, dict[str, list[dict[str, object]]]] = {}
    for ds in ("math500", "gsm8k"):
        out[ds] = {}
        for arm in ("bf16", "awq", "awq_kv_fp8"):
            sub = {r["budget"]: r for r in rows if r["dataset"] == ds and r["arm"] == arm}
            if "off" not in sub:
                continue
            base = sub["off"]
            print(f"\n=== {ds.upper()} / {arm} ===")
            entries = []
            for b in BUDGET_ORDER:
                if b not in sub:
                    continue
                r = sub[b]
                dc = r["correct_count"] - base["correct_count"]
                dj = r["counter_joules"] - base["counter_joules"]
                j_extra = round(dj / dc, 1) if dc > 0 else None
                marg = f"{j_extra:,.1f} J/extra" if j_extra is not None else (
                    "worse" if dc < 0 else "tie"
                )
                acc_pct = r["accuracy"] * 100
                print(
                    f"  {b:8s} | {r['correct_count']:3d}/{r['n_items']} ({acc_pct:5.1f}%) "
                    f"| J={r['counter_joules']:9.1f} | d_corr={dc:+3d} | {marg:18s} "
                    f"| trunc_th={r['truncated_in_thinking_count']:3d} "
                    f"| mf1={r['mf1_warning_count']} | preempt={r['preemptions']}"
                )
                entries.append(
                    {
                        "budget": b,
                        "correct_count": r["correct_count"],
                        "n_items": r["n_items"],
                        "accuracy": r["accuracy"],
                        "counter_joules": r["counter_joules"],
                        "d_corr_vs_off": dc,
                        "d_joules_vs_off": round(dj, 2),
                        "j_per_extra_correct": j_extra,
                        "trunc_in_thinking": r["truncated_in_thinking_count"],
                        "mf1_warnings": r["mf1_warning_count"],
                        "preemptions": r["preemptions"],
                    }
                )
            out[ds][arm] = entries

    SUMMARY_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
