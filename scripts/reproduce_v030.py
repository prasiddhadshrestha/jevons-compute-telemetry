"""Reproduce v0.3.0 Block 1 and Block 2 tables from archived L4 manifest JSON."""

from __future__ import annotations

import json
from pathlib import Path

from jct import decompose_v03_ablation, load_v03_ablation_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "v030_ablation" / "jct_v030_ablation_manifest.json"
SUMMARY_OUT = ROOT / "reports" / "v030_ablation" / "v030_ablation_summary.json"


def main() -> None:
    records = load_v03_ablation_manifest(MANIFEST)
    summary = decompose_v03_ablation(records)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Loaded {summary['total_cells']} cells | unstable={summary['unstable_cells']} | "
        f"all_teardowns_clean={summary['all_teardowns_clean']} "
        f"(max pre-cell VRAM {summary['max_pre_cell_mem_mb']} MB)\n"
    )

    print("=== PER-CONDITION MEANS (3 timing/energy repeats; accuracy = single 40-item sample) ===")
    hdr = (
        f"{'Condition':24s} | {'Acc':6s} | {'tok/s':7s} | {'Mean W':6s} | "
        f"{'Gross J/ok [min, max]':25s} | {'Above-Idle J/ok [min, max]':26s}"
    )
    print(hdr)
    print("-" * len(hdr))
    cells = summary["cells"]
    assert isinstance(cells, list)
    for c in cells:
        lbl = f"{c['engine']} {c['precision_config']} c={c['concurrency']}"
        gr = c["e_success_gross_range"]
        ir = c["e_success_inc_range"]
        gr_s = f"{c['mean_e_success_gross']:.2f} [{gr[0]:.2f}, {gr[1]:.2f}]" if gr else "n/a"
        ir_s = f"{c['mean_e_success_inc']:.2f} [{ir[0]:.2f}, {ir[1]:.2f}]" if ir else "n/a"
        print(
            f"{lbl:24s} | {c['accuracy_label']:6s} | {c['mean_tokens_per_sec']:7.2f} | "
            f"{c['mean_watts']:6.2f} | {gr_s:25s} | {ir_s:26s}"
        )

    print("\n=== BLOCK 1: AWQ-MARLIN vs BF16 INSIDE vLLM 0.35.0 ===")
    b1 = summary["block1_precision_comparisons"]
    assert isinstance(b1, list)
    for row in b1:
        gross_cut = (1.0 - float(row["r_e_gross"])) * 100.0
        raw_cut = (1.0 - float(row["raw_gross_energy_ratio"])) * 100.0
        inc_cut = (1.0 - float(row["r_e_incremental"])) * 100.0
        print(
            f"c={row['concurrency']:2d} | Gross J/ok cut: -{gross_cut:.1f}% "
            f"(Raw gross cut: -{raw_cut:.1f}%) | Above-idle cut: -{inc_cut:.1f}% | "
            f"Wall-time speedup: {row['wall_time_speedup_ratio']:.2f}x | "
            f"Acc: {row['accuracy_candidate_label']} vs {row['accuracy_bf16_label']}"
        )

    print("\n=== BLOCK 2: ENGINE vs SCHEDULING DECOMPOSITION (BF16 ONLY) ===")
    b2 = summary["block2_engine_scheduling_decomposition"]
    assert isinstance(b2, dict)
    eng_cut = (1.0 - float(b2["engine_effect_c1_gross_energy_ratio"])) * 100.0
    tot_cut = (1.0 - float(b2["total_c16_gross_energy_ratio"])) * 100.0
    print(
        f"vLLM c=1 vs HF B=1   : -{eng_cut:.1f}% gross J/ok "
        f"({b2['engine_effect_c1_speedup']:.2f}x tok/s)"
    )
    print(
        f"vLLM c=16 vs HF B=16 : -{tot_cut:.1f}% gross J/ok "
        f"({b2['total_c16_speedup']:.2f}x tok/s) | "
        f"HF B=16 measured pad waste: {float(b2['hf_b16_padding_waste_ratio']) * 100:.1f}%"
    )
    print(
        f"Scheduling residual  : energy ratio {b2['scheduling_effect_c16_gross_energy_ratio']:.3f} "
        f"({b2['scheduling_effect_c16_speedup']:.2f}x tok/s)"
    )
    print(f"\nSaved summary JSON to {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
