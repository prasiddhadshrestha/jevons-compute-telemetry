"""Reproduce v0.4.0 summary JSON directly from archived blocks.jsonl and requests.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from jct.v04_thinking import (
    BOOTSTRAP_DRAWS,
    HEADLINE_CELL,
    KNEE_MARGIN_PP,
    compute_marginals_and_knee,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def rebuild_v040_summary(
    run_dir: Path,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = 0,
    include_prompt_tokens: bool = False,
) -> dict[str, Any]:
    blocks = _load_jsonl(run_dir / "blocks.jsonl")
    requests = _load_jsonl(run_dir / "requests.jsonl")
    meta_path = run_dir / "manifest_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # Separate c=16 main cells from optional Block C1 (c=1) cells
    main_blocks = [b for b in blocks if int(b.get("concurrency", 16)) != 1]
    main_reqs = [r for r in requests if int(r.get("concurrency", 16)) != 1]
    combos = sorted(
        {(b["dataset"], b["precision"]) for b in main_blocks if not b.get("is_repeat", False)}
    )

    cells: dict[str, Any] = {}
    for dataset, precision in combos:
        cells[f"{dataset}_{precision}"] = compute_marginals_and_knee(
            main_reqs,
            main_blocks,
            dataset=dataset,
            precision=precision,
            draws=draws,
            rng_seed=rng_seed,
            include_prompt_tokens=include_prompt_tokens,
        )

    c1_blocks = [b for b in blocks if int(b.get("concurrency", 16)) == 1]
    c1_reqs = [r for r in requests if int(r.get("concurrency", 16)) == 1]
    c1_summary: dict[str, Any] = {}
    for dataset, precision in sorted({(b["dataset"], b["precision"]) for b in c1_blocks}):
        c1_summary[f"{dataset}_{precision}"] = compute_marginals_and_knee(
            c1_reqs,
            c1_blocks,
            dataset=dataset,
            precision=precision,
            draws=draws,
            rng_seed=rng_seed,
            include_prompt_tokens=include_prompt_tokens,
        )

    probe_rows = _load_jsonl(run_dir / "position_probe.jsonl")
    summary: dict[str, Any] = {
        "schema_version": "0.4.0",
        "headline_cell": {
            "dataset": HEADLINE_CELL[0],
            "precision": HEADLINE_CELL[1],
            "concurrency": HEADLINE_CELL[2],
        },
        "bootstrap_draws": draws,
        "knee_margin_pp": KNEE_MARGIN_PP,
        "meta": meta,
        "cells": cells,
        "block_c1": c1_summary,
        "position_probe_rows": len(probe_rows),
    }
    out_path = run_dir / "v040_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        type=Path,
        default=Path("reports/v040_thinking"),
        help="Directory containing blocks.jsonl, requests.jsonl, manifest_meta.json",
    )
    ap.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-prompt-tokens", action="store_true")
    args = ap.parse_args()
    summary = rebuild_v040_summary(
        args.dir,
        draws=args.draws,
        rng_seed=args.seed,
        include_prompt_tokens=args.include_prompt_tokens,
    )
    print(f"Wrote {args.dir / 'v040_summary.json'} ({len(summary['cells'])} main cells)")


if __name__ == "__main__":
    main()
