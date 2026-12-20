"""Independent recompute of jevons v0.4's primary metric (REVIEW-PACK.md, Part 3).

Written against SPEC.md Section 5. It reads two flat CSVs that the auditor builds
from GIT's manifest, so it never imports the repo's own analysis code.

requests.csv, one row per generated answer:
    dataset,precision,seed,budget,task_id,correct,gen_tokens
blocks.csv, one row per measured block:
    dataset,precision,seed,budget,gross_j,idle_clear_w,duration_s

budget values: off, 256, 512, 1024, 2048, 4096, uncapped
correct: 0 or 1. gross_j: energy-counter joules for the generation block.

Run:  python3 audit_recompute.py requests.csv blocks.csv [--draws 10000] [--seed 0]
Needs numpy only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np

ORDER = ["off", "256", "512", "1024", "2048", "4096", "uncapped"]
KNEE_MARGIN_PP = 2.0


def load(req_path: str, blk_path: str):
    blocks = {}
    with open(blk_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["precision"], int(r["seed"]), r["budget"])
            if key in blocks:
                sys.exit(f"FAIL duplicate block {key}")
            blocks[key] = (float(r["gross_j"]), float(r["idle_clear_w"]), float(r["duration_s"]))
    reqs = defaultdict(dict)  # (d,p,s,b) -> task_id -> (correct, tokens)
    with open(req_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["precision"], int(r["seed"]), r["budget"])
            if r["task_id"] in reqs[key]:
                sys.exit(f"FAIL duplicate request {key} {r['task_id']}")
            reqs[key][r["task_id"]] = (int(r["correct"]), int(r["gen_tokens"]))
    return blocks, reqs


def build_arrays(blocks, reqs, dataset, precision):
    seeds = sorted({k[2] for k in blocks if k[0] == dataset and k[1] == precision})
    budgets = [b for b in ORDER if any((dataset, precision, s, b) in blocks for s in seeds)]
    tasks = None
    for s in seeds:
        for b in budgets:
            key = (dataset, precision, s, b)
            if key not in blocks or key not in reqs:
                sys.exit(f"FAIL missing block or requests for {key}")
            t = set(reqs[key])
            if tasks is None:
                tasks = t
            elif t != tasks:
                sys.exit(f"FAIL question set differs in {key} (pairing broken)")
    tasks = sorted(tasks)
    nq, nb, ns = len(tasks), len(budgets), len(seeds)
    C = np.zeros((nq, nb, ns))
    Eg = np.zeros((nq, nb, ns))
    Ei = np.zeros((nq, nb, ns))
    for si, s in enumerate(seeds):
        for bi, b in enumerate(budgets):
            key = (dataset, precision, s, b)
            gross, idle_w, dur = blocks[key]
            inc = gross - idle_w * dur
            toks = np.array([reqs[key][t][1] for t in tasks], dtype=float)
            if toks.sum() <= 0:
                sys.exit(f"FAIL zero tokens in {key}")
            share = toks / toks.sum()
            C[:, bi, si] = [reqs[key][t][0] for t in tasks]
            Eg[:, bi, si] = gross * share
            Ei[:, bi, si] = inc * share
    return tasks, budgets, seeds, C, Eg, Ei


def bootstrap(C, E, budgets, draws, rng):
    nq = C.shape[0]
    c_q = C.mean(axis=2)  # per question, seed-averaged
    e_q = E.mean(axis=2)
    idx = rng.integers(0, nq, size=(draws, nq))
    rows = []
    for k in range(len(budgets) - 1):
        dc_q = c_q[:, k + 1] - c_q[:, k]
        de_q = e_q[:, k + 1] - e_q[:, k]
        dC_pt, dE_pt = dc_q.sum(), de_q.sum()
        dC = dc_q[idx].sum(axis=1)
        dE = de_q[idx].sum(axis=1)
        lo_c, hi_c = np.percentile(dC, [2.5, 97.5])
        if lo_c > 0:
            pos = dC > 0
            frac_nonpos = 1.0 - pos.mean()
            m = dE[pos] / dC[pos]
            lo_m = np.percentile(m, 2.5)
            hi_m = "unbounded" if frac_nonpos > 0.025 else f"{np.percentile(m, 97.5):.1f}"
            verdict = f"M = {dE_pt / dC_pt:.1f} J per extra correct [{lo_m:.1f}, {hi_m}]"
        else:
            de_per_q = dE / nq
            lo_e, hi_e = np.percentile(de_per_q, [2.5, 97.5])
            verdict = (f"no detectable accuracy gain; dE per question = {dE_pt / nq:.2f} J "
                       f"[{lo_e:.2f}, {hi_e:.2f}]")
        rows.append((f"{budgets[k]} -> {budgets[k + 1]}", dC_pt, lo_c, hi_c, verdict))
    return rows


def knee(C, E, budgets, draws, rng):
    if "uncapped" not in budgets:
        return "n/a (no uncapped condition)"
    nq = C.shape[0]
    c_q, e_q = C.mean(axis=2), E.mean(axis=2)
    u = budgets.index("uncapped")
    idx = rng.integers(0, nq, size=(draws, nq))
    for bi, b in enumerate(budgets[:-1]):
        deficit_pp = 100.0 * (c_q[idx, u] - c_q[idx, bi]).sum(axis=1) / nq
        if np.percentile(deficit_pp, 97.5) < KNEE_MARGIN_PP:
            saved = 1.0 - e_q[idx, bi].sum(axis=1) / e_q[idx, u].sum(axis=1)
            pt = 1.0 - e_q[:, bi].sum() / e_q[:, u].sum()
            lo, hi = np.percentile(saved, [2.5, 97.5])
            return f"b* = {b}; gross energy saved vs uncapped {100 * pt:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return "no budget below uncapped meets the 2-point margin"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("requests_csv")
    ap.add_argument("blocks_csv")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    blocks, reqs = load(a.requests_csv, a.blocks_csv)
    combos = sorted({(k[0], k[1]) for k in blocks})
    for d, p in combos:
        rng = np.random.default_rng(a.seed)
        tasks, budgets, seeds, C, Eg, Ei = build_arrays(blocks, reqs, d, p)
        print(f"\n=== {d} | {p} | n={len(tasks)} questions | seeds={seeds} ===")
        for bi, b in enumerate(budgets):
            per_seed = [int(C[:, bi, si].sum()) for si in range(len(seeds))]
            gj = [Eg[:, bi, si].sum() / max(C[:, bi, si].sum(), 1) for si in range(len(seeds))]
            print(f"  {b:>8}: correct per seed {per_seed} | gross J/correct "
                  f"[{min(gj):.1f}, {max(gj):.1f}]")
        for label, E in (("gross", Eg), ("above-idle", Ei)):
            print(f"  -- marginal steps ({label}) --")
            for step, dC, lo, hi, verdict in bootstrap(C, E, budgets, a.draws, rng):
                print(f"  {step:>20}: dC(seed-mean)={dC:+.2f} [{lo:+.2f}, {hi:+.2f}] | {verdict}")
        print(f"  knee: {knee(C, Eg, budgets, a.draws, rng)}")


if __name__ == "__main__":
    main()
