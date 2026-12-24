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

    bad_grade_reasons = {"no_parseable_answer", "malformed_schema", "truncated_in_thinking"}
    uncapped_lens: dict[str, list[int]] = defaultdict(list)
    forced_counts: dict[str, list[int]] = defaultdict(list)
    budgeted_stop_ok: list[int] = []
    forced_stop_ok: list[int] = []
    budget_violations: list[dict[str, Any]] = []
    for r in reqs:
        conc = int(r.get("concurrency", 16))
        ds_p = f"{r['dataset']}_{r['precision']}_c{conc}"
        b_str = str(r["budget"])
        if b_str == "uncapped":
            uncapped_lens[ds_p].append(int(r["thinking_tokens"]))
        if b_str not in ("off", "uncapped"):
            forced_counts[f"{ds_p}_{b_str}"].append(int(bool(r["forced_end"])))
            if str(r.get("finish_reason", "")) == "stop":
                survived = int(r.get("grade_reason") not in bad_grade_reasons)
                budgeted_stop_ok.append(survived)
                if bool(r.get("forced_end", False)):
                    forced_stop_ok.append(survived)
            if n_phrase is not None:
                limit = int(b_str) + n_phrase
                if int(r["thinking_tokens"]) > limit:
                    budget_violations.append(
                        {
                            "dataset": r["dataset"],
                            "precision": r["precision"],
                            "concurrency": conc,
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

    all_stop_rate = (
        round(sum(budgeted_stop_ok) / len(budgeted_stop_ok), 4) if budgeted_stop_ok else None
    )
    forced_stop_rate = (
        round(sum(forced_stop_ok) / len(forced_stop_ok), 4) if forced_stop_ok else None
    )
    check_2_status = (
        "PASS"
        if (forced_stop_rate is None or forced_stop_rate >= 0.95)
        and (all_stop_rate is not None and all_stop_rate >= 0.95)
        else "FAIL"
    )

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
        if b.get("is_repeat", False):
            continue
        if b.get("drain_tail_sec") is not None and float(b.get("duration_sec", 0)) > 0:
            conc = int(b.get("concurrency", 16))
            key = f"{b['dataset']}_{b['precision']}_c{conc}_{b['budget']}"
            drain_shares[key] = round(float(b["drain_tail_sec"]) / float(b["duration_sec"]), 4)

    summary = {
        "n_phrase_tokens": n_phrase,
        "check_1_budget_enforced": check_1_status,
        "budget_violation_count": violation_count,
        "budget_violations_sample": budget_violations[:5],
        "check_2_answers_survive": check_2_status,
        "check_2_all_budgeted_stop_rate": all_stop_rate,
        "check_2_all_budgeted_stop_n": len(budgeted_stop_ok),
        "check_2_forced_end_survival_rate": forced_stop_rate,
        "check_2_forced_end_survival_n": len(forced_stop_ok),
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
