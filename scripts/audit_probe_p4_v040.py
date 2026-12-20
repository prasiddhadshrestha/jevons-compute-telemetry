"""Independent check of jevons v0.4's P2, P3 and P4 (SPEC.md Section 2). numpy only.

Reads the branch's raw files directly (field names from src/jct/v04_thinking.py @ e90b6ac):
  position_probe.jsonl: precision, length, repeat, concurrency, counter_joules, ...
  requests.jsonl:       dataset, precision, seed, budget, task_id, thinking_tokens, concurrency, ...

P2: marginal GPU-board J per generated token in each length band (L_prev, L]:
    (E(L) - E(L_prev)) / (concurrency * (L - L_prev)), per precision, [min, max] over repeats.
    The first band (0, 512] also carries prefill, so it is labelled and kept out of the P2 trend.
P3: AWQ/BF16 ratio of the band marginal J/token for the band ending at L, against the locked
    memory-traffic prediction at L (0.42 at 512, 0.70 at 4096, 0.80 at 8192, from
    bytes = W/c + L*k). "within" = |measured - predicted| <= 0.10. Claim the direction and this flag only.
P4: paired uncapped thinking-length difference AWQ - BF16 per question (seed-averaged),
    per dataset and concurrency: median, mean, and 95% bootstrap interval of the mean.

Run: python3 audit_probe_p4.py position_probe.jsonl requests.jsonl [--draws 10000] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

W_BF16, W_AWQ, KV_PER_TOK = 8.0e9, 2.67e9, 2 * 36 * 8 * 128 * 2  # bytes; 147,456 B/token


def p3_prediction(length: int, c: int) -> float:
    kv = length * KV_PER_TOK
    return (W_AWQ / c + kv) / (W_BF16 / c + kv)


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def band_costs(rows: list[dict]) -> dict:
    """precision -> {(L_prev, L): [J/token per repeat]}, plus concurrency."""
    by = defaultdict(dict)  # (precision, repeat) -> {L: J}
    conc = set()
    for r in rows:
        key = (r["precision"], int(r["repeat"]))
        L = int(r["length"])
        if L in by[key]:
            sys.exit(f"FAIL duplicate probe row {key} L={L}")
        by[key][L] = float(r["counter_joules"])
        conc.add(int(r["concurrency"]))
    if len(conc) != 1:
        sys.exit(f"FAIL probe rows mix concurrencies {sorted(conc)}")
    c = conc.pop()
    out = defaultdict(lambda: defaultdict(list))
    lengths_ref = None
    for (prec, _rep), m in sorted(by.items()):
        Ls = sorted(m)
        if lengths_ref is None:
            lengths_ref = Ls
        elif Ls != lengths_ref:
            sys.exit(f"FAIL probe lengths differ between repeats/precisions: {Ls} vs {lengths_ref}")
        prev_L, prev_E = 0, 0.0
        for L in Ls:
            out[prec][(prev_L, L)].append((m[L] - prev_E) / (c * (L - prev_L)))
            prev_L, prev_E = L, m[L]
    return out, c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("probe_jsonl")
    ap.add_argument("requests_jsonl")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    bands, c = band_costs(read_jsonl(a.probe_jsonl))
    print(f"=== P2: marginal GPU-board J per token by band (c={c}, gross, energy counter) ===")
    for prec in sorted(bands):
        for (lo, hi), vals in sorted(bands[prec].items()):
            tag = "  (includes prefill; not in trend)" if lo == 0 else ""
            print(f"  {prec:>5} ({lo:>5}, {hi:>5}]: mean {np.mean(vals):.5f} J/tok "
                  f"[{min(vals):.5f}, {max(vals):.5f}] n={len(vals)}{tag}")
        trend = [np.mean(v) for (lo, _), v in sorted(bands[prec].items()) if lo > 0]
        rises = all(b >= a_ for a_, b in zip(trend, trend[1:]))
        print(f"  {prec}: marginal cost rises across bands after the first: {rises}")

    print("\n=== P3: AWQ/BF16 band marginal J/token vs memory-traffic prediction at L ===")
    if "awq" in bands and "bf16" in bands:
        for (lo, hi) in sorted(bands["bf16"]):
            r = np.mean(bands["awq"][(lo, hi)]) / np.mean(bands["bf16"][(lo, hi)])
            p = p3_prediction(hi, c)
            print(f"  band ({lo:>5}, {hi:>5}]: measured {r:.3f} | predicted at {hi} {p:.3f} | "
                  f"within 0.10: {abs(r - p) <= 0.10}")
    else:
        print("  needs both bf16 and awq probe rows")

    print("\n=== P4: uncapped thinking tokens, AWQ - BF16, paired per question ===")
    acc = defaultdict(lambda: defaultdict(list))  # (dataset, c) -> (task, prec) -> lengths over seeds
    for r in read_jsonl(a.requests_jsonl):
        if r["budget"] != "uncapped":
            continue
        acc[(r["dataset"], int(r["concurrency"]))][(r["task_id"], r["precision"])].append(
            int(r["thinking_tokens"]))
    rng = np.random.default_rng(a.seed)
    for (ds, cc), d in sorted(acc.items()):
        tasks = sorted({t for t, _ in d})
        paired = [t for t in tasks if (t, "awq") in d and (t, "bf16") in d]
        if len(paired) != len(tasks):
            print(f"  {ds} c={cc}: WARNING {len(tasks) - len(paired)} questions lack one precision")
        if not paired:
            continue
        diff = np.array([np.mean(d[(t, "awq")]) - np.mean(d[(t, "bf16")]) for t in paired])
        boot = diff[rng.integers(0, len(diff), size=(a.draws, len(diff)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {ds} c={cc}: n={len(diff)} | median {np.median(diff):+.1f} | "
              f"mean {diff.mean():+.1f} tokens [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
