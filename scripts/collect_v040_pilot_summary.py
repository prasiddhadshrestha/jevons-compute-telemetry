"""Collect pilot summary JSON (MF3) and stage Drive outputs into reports/v040_thinking/."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def build_pilot_summary(run_dir: Path, n_phrase: int | None = None) -> dict[str, Any]:
    blocks = _load_jsonl(run_dir / "blocks.jsonl")
    reqs = _load_jsonl(run_dir / "requests.jsonl")
    meta_path = run_dir / "manifest_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if n_phrase is None and meta.get("n_phrase_tokens") is not None:
        n_phrase = int(meta["n_phrase_tokens"])

    uncapped_lens: dict[str, list[int]] = defaultdict(list)
    forced_counts: dict[str, list[int]] = defaultdict(list)
    budget_violations: list[dict[str, Any]] = []
    for r in reqs:
        ds_p = f"{r['dataset']}_{r['precision']}"
        b_str = str(r["budget"])
        if b_str == "uncapped":
            uncapped_lens[ds_p].append(int(r["thinking_tokens"]))
        if b_str not in ("off", "uncapped"):
            forced_counts[f"{ds_p}_{b_str}"].append(int(bool(r["forced_end"])))
            if n_phrase is not None:
                limit = int(b_str) + n_phrase
                if int(r["thinking_tokens"]) > limit:
                    budget_violations.append(
                        {
                            "dataset": r["dataset"],
                            "precision": r["precision"],
                            "budget": b_str,
                            "task_id": r["task_id"],
                            "thinking_tokens": int(r["thinking_tokens"]),
                            "limit": limit,
                        }
                    )

    if n_phrase is None:
        check_1_status = "MISSING_N_PHRASE"
        violation_count: int | None = None
    else:
        check_1_status = "PASS" if not budget_violations else "FAIL"
        violation_count = len(budget_violations)

    mean_uncapped = {k: round(sum(v) / len(v), 1) for k, v in sorted(uncapped_lens.items()) if v}
    forced_rates = {k: round(sum(v) / len(v), 4) for k, v in sorted(forced_counts.items()) if v}
    total_gen = sum(int(b.get("total_gen_tokens", 0)) for b in blocks if not b.get("is_repeat"))
    total_prompt = sum(
        int(b.get("total_prompt_tokens", 0)) for b in blocks if not b.get("is_repeat")
    )
    total_preemptions = sum(int(b.get("preemptions", 0)) for b in blocks)
    unstable_idle_blocks = sum(1 for b in blocks if not bool(b.get("idle_stable", False)))
    drain_shares = {}
    for b in blocks:
        if b.get("drain_tail_sec") is not None and float(b.get("duration_sec", 0)) > 0:
            key = f"{b['dataset']}_{b['precision']}_{b['budget']}"
            drain_shares[key] = round(float(b["drain_tail_sec"]) / float(b["duration_sec"]), 4)

    summary = {
        "n_phrase_tokens": n_phrase,
        "check_1_budget_enforced": check_1_status,
        "budget_violation_count": violation_count,
        "budget_violations_sample": budget_violations[:5],
        "mean_uncapped_thinking_tokens": mean_uncapped,
        "forced_end_rate_by_budget": forced_rates,
        "prompt_token_share": round(total_prompt / max(total_gen + total_prompt, 1), 4),
        "total_preemptions": total_preemptions,
        "unstable_idle_blocks": unstable_idle_blocks,
        "check_6_idle_stable": "PASS" if unstable_idle_blocks == 0 else "FAIL",
        "drain_tail_share_by_block": drain_shares,
        "n_blocks": len(blocks),
        "n_requests": len(reqs),
    }
    (run_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Drive pilot/main directory")
    ap.add_argument("--dst", type=Path, default=Path("reports/v040_thinking"))
    ap.add_argument("--n-phrase", type=int, default=None, help="Override forced-phrase token count")
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    for name in ("manifest_meta.json", "blocks.jsonl", "requests.jsonl", "position_probe.jsonl"):
        src_file = args.src / name
        if src_file.exists():
            shutil.copy2(src_file, args.dst / name)
    summary = build_pilot_summary(args.dst, n_phrase=args.n_phrase)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
