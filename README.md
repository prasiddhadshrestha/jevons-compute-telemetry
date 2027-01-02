# jevons-compute-telemetry (`jct`)

> **On one NVIDIA L4 running at its 72 W board limit, Qwen's AWQ checkpoint of Qwen3-4B with vLLM's Marlin kernel finished 40 GSM8K questions 2.6-2.9x faster than BF16 Qwen3-4B in the same vLLM setup, so it used 58.8%-62.9% less GPU-board energy per correct answer (3 repeats, spread under 0.3 points). It answered 33/40 correctly vs. 35-36/40 for BF16, a gap that 40 questions are too few to confirm or rule out.**
>
> **Block 2 (BF16 only):** On the same L4 and questions, BF16 under vLLM used 35.1% less GPU-board energy per correct answer than Hugging Face `generate` at batch 1, and 53.7% less at 16 concurrent prompts (offline).

[![CI](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Case Study:** [4-Bit Saved 43% Above Idle, but Only 5.7% Counting the Whole GPU Board](https://prasi.dev/notes/jevons-gpu-board-gap) ([prasi.dev/projects#jct](https://prasi.dev/projects#jct))

**Disclosure & System Boundary:** GPU-board energy from NVML on one NVIDIA L4 (72 W limit), Qwen3-4B, 40 GSM8K questions, greedy decoding, vLLM 0.35.0; steady-state generation only (model load and compile excluded). AWQ uses Qwen's published AWQ checkpoint (Qwen/Qwen3-4B-AWQ), not on-the-fly quantization. `bitsandbytes` could not be loaded in vLLM 0.35.0, so kernel and engine effects are not separated. Idle baseline (~18 W) is measured differently from v0.2 (~34.8 W); above-idle numbers are not comparable across versions. CPU, host RAM, storage, and datacenter cooling/PUE are excluded.

---

## v0.4.0 Sweet Spot: Thinking-Budget Energy & Accuracy Curve (A100-40GB, New)

![v0.4.0 Sweet Spot Pareto Frontier on MATH-500 and GSM8K-500](docs/assets/v040_sweetspot_a100.png)

Measured on one `NVIDIA A100-SXM4-40GB` (`400.0 W`, `vLLM 0.35.0`, `c=16`, `Qwen3-4B`, `36` blocks, **`18,000` completions**, `0` preemptions, `0` unstable idle, `108/108` SHA-256 verified, counter-vs-trace gap `-0.223%` to `+0.392%`, `58.02` Colab units). Full tables, McNemar tests, and caveats live in [`docs/V040_SWEETSPOT_A100.md`](docs/V040_SWEETSPOT_A100.md).

- **`MATH-500` forced-end dip:** Capping thinking at `512` tokens **hurt accuracy and burned ~44% more GPU-board energy** than turning thinking `off` (`bf16`: **`-5.20 pp`**, `p = 0.00219`, `92.7` vs. `64.5 kJ`; `awq`: **`-4.80 pp`**, `p = 0.01163`, `58.3` vs. `40.2 kJ`; `awq_kv_fp8`: `-2.80 pp`, `p = 0.156`).
- **`GSM8K-500` early ceiling:** On `bf16`, `512` matched `uncapped` accuracy exactly (**`465/500 = 93.0%`**, `p = 1.00000`) at **`4.0x` less energy** (`62.3` vs. `249.9 kJ`).
- **Uncensored `MATH-500` precision gap:** With `max_tokens=16384` (`uncapped`), `awq_kv_fp8` (`92.4%`) trails `bf16` (`95.4%`) by **`-3.00 pp`** (`p = 0.01067`) while cutting energy **`-41.0%`** (`426.9` vs. `723.0 kJ`), correcting the `8,192`-censored Option A tie.

---

## A100-40GB KV-Cache & FP8 Crossover Study (New Telemetry)

![A100 KV-Cache Energy Tax and FP8 Crossover](docs/assets/kv_crossover_a100.png)

Measured on one `NVIDIA A100-SXM4-40GB` (`400.0 W` board limit, `vLLM 0.35.0`, `c=16`, `Qwen/Qwen3-4B` vs. `Qwen/Qwen3-4B-AWQ`, `46` rows, `0` preemptions, `0` unstable idle rows, `6.41` Colab units). Full metadata, caveats, and raw-trace notes live in [`docs/KV_CROSSOVER_A100.md`](docs/KV_CROSSOVER_A100.md).

| Band | `bf16_kv_bf16` J/tok | `awq_kv_bf16` J/tok | `awq_kv_fp8` J/tok | `AWQ/BF16` (model) | `AWQ+FP8/BF16` (model) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0->512` | `0.15809 [0.15268, 0.16884]` | `0.09890 [0.09145, 0.11343]` | `0.09518 [0.08742, 0.10985]` | `0.626` (`0.381`) | `0.602` (`0.345`) |
| `512->1024` | `0.15662 [0.13167, 0.17065]` | `0.09417 [0.07088, 0.10602]` | `0.08478 [0.06201, 0.09639]` | `0.601` (`0.457`) | `0.541` (`0.364`) |
| `1024->2048` | `0.19493 [0.19137, 0.19756]` | `0.13531 [0.13238, 0.13773]` | `0.11046 [0.10801, 0.11170]` | `0.694` (`0.541`) | `0.567` (`0.386`) |
| `2048->4096` | `0.25324 [0.25056, 0.25542]` | `0.19129 [0.18820, 0.19406]` | `0.14859 [0.14671, 0.15023]` | `0.755` (`0.650`) | `0.587` (`0.413`) |
| `4096->8192` | `0.37215 [0.37130, 0.37294]` | `0.31150 [0.31030, 0.31295]` | `0.22207 [0.22099, 0.22273]` | `0.837` (`0.763`) | `0.597` (`0.441`) |

- **Long-context tax & AWQ decay:** BF16 marginal energy/token rose **2.38x** from `512->1024` to `4096->8192`, while `AWQ/BF16` rose from `0.601` to `0.837` (a shrinking ~40% to ~16% saving under BF16 KV).
- **FP8 KV flattened the curve:** `AWQ+FP8/BF16` stayed flat at **`0.541-0.602`** (`-40.3%` vs. BF16, `-28.7%` vs. AWQ-BF16 at `4096->8192`).
- **Bonus `8192->16384` (`n=1`):** `awq_kv_fp8` ran at **`0.37096 J/tok`** (`240.98 s`, `1,087.83 tok/s`, `0` preemptions), matching BF16 at half the context length (`4096->8192`: `0.37215 J/tok`) on a 40 GB card where both BF16-KV arms OOM at `16k`.
- **Paired `MATH-500` accuracy follow-up (`n=500`, `c=16`, `max_tokens=8192`, `13.0` units):** `awq_kv_fp8` scored **`424/500 (84.8%)`**, matching `awq_kv_bf16` (`424/500`, **`+0.00 pp`**, `14` wins / `14` losses, exact McNemar `p = 1.0000`) and `bf16_kv_bf16` (`422/500 (84.4%)`, `+0.40 pp`, `p = 0.8642`), while cutting end-to-end GPU-board energy per correct answer by **`-43.0%` vs. BF16** (`709.03` vs. `1,244.08 J`, `1.66x` faster) and **`-20.9%` vs. AWQ-BF16** (`896.08 J`, `1.24x` faster). Non-truncated accuracy was `99.06%-99.53%`; most misses were `truncated_in_thinking` at `8,192` tokens (`65 / 62 / 62`).

![MATH-500 Paired FP8 KV Accuracy and Energy per Correct Answer](docs/assets/kv_fp8_accuracy_a100.png)

- **Caveats:** Ranges in the probe table are `[min, max]` over `n=3` (no 95% CIs); `L=512` has `10.2%-23.6%` warm-up spread (`0.81%-3.57%` at `4k-8k`); measured ratios sit `+0.07` to `+0.24` above the naive `W/c + L*k` bandwidth model; `MATH-500` accuracy used single seed `0` (`n=500`), so small sub-1-2 pp effects cannot be ruled out.
- **Reproduce:** `uv run python scripts/reproduce_kv_crossover.py` and `uv run python scripts/reproduce_kv_fp8_accuracy.py`.

---

## v0.3.0 Results: AWQ-Marlin vs. BF16 in vLLM 0.35.0 & Engine Stack Comparison

![v0.3.0 AWQ-Marlin vs BF16 in vLLM on NVIDIA L4](docs/assets/v030_awq_marlin_vs_bf16.png)

![v0.3.0 Block 2 Engine and Scheduling Decomposition](docs/assets/v030_engine_scheduling_decomposition.png)

Measured on NVIDIA L4 (72 W board limit, Qwen/Qwen3-4B vs. Qwen/Qwen3-4B-AWQ with `MarlinLinearKernel` verified on all 144 linear layers in vLLM 0.35.0, GSM8K-40, greedy decoding, 3 timing/energy repeats with precision order alternated across repeats; accuracy is a single 40-question sample; 0/24 unstable cells) in [`reports/v030_ablation/jct_v030_ablation_manifest.json`](reports/v030_ablation/jct_v030_ablation_manifest.json):

### Block 1: AWQ-Marlin vs. BF16 Inside vLLM 0.35.0 (concurrency = max_num_seqs, offline)

| Concurrency (c) | BF16 Gross J/correct (range, 3 repeats) | AWQ-Marlin Gross J/correct (range, 3 repeats) | Gross J/correct Cut | Raw Gross J Cut | Wall-Time Speedup | Mean Power (BF16 / AWQ) | Accuracy (AWQ vs. BF16, n=40) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 732.84 J [732.77, 732.88] | 301.77 J [301.45, 302.16] | **-58.8%** | -61.2% | 2.58x | 71.92 W / 71.97 W | 33/40 vs. 35/40 |
| 4 | 210.03 J [209.81, 210.19] | 80.87 J [80.58, 81.05] | **-61.5%** | -63.7% | 2.75x | 71.93 W / 71.91 W | 33/40 vs. 35/40 |
| 16 | 79.57 J [79.51, 79.63] | 29.52 J [29.49, 29.54] | **-62.9%** | -66.0% | 2.93x | 71.91 W / 71.72 W | 33/40 vs. 36/40 |

- **Same power, less time:** Both configs sat at the L4's 72 W board limit (71.7-72.0 W), so energy fell because runtime fell (2.58x-2.93x less wall time). With both at the 72 W limit, above-idle (-59.0% to -63.2%) and gross (-58.8% to -62.9%) savings coincide.
- **Accuracy not resolved at n = 40:** AWQ answered 33/40 vs. `35-36/40` for BF16 (n = 40 cannot distinguish these; per-question traces were not archived in v0.3.0).

### Block 2: Engine & Scheduling Comparison (BF16 Only, HF static vs. vLLM 0.35.0)

| Condition | HF static Gross J/correct (range, 3 repeats) | vLLM Gross J/correct (range, 3 repeats) | Gross J/correct Cut | Throughput Ratio | Measured HF Pad Waste |
|---|---:|---:|---:|---:|---:|
| B = c = 1 (engine stack) | 1,128.54 J [1,118.11, 1,139.52] | 732.84 J [732.77, 732.88] | **-35.1%** | 1.70x | 0.0% |
| B = c = 16 (engine + scheduling) | 171.83 J [170.34, 173.29] | 79.57 J [79.51, 79.63] | **-53.7%** | 2.24x | 41.4% |

- **Relation to v0.2:** v0.2 found that bitsandbytes NF4 under Hugging Face static batching used more GPU-board energy than BF16 at batch >= 2, consistent with Poddar et al. (NAACL 2025). v0.3.0 found the opposite for an AWQ checkpoint with the Marlin kernel under vLLM. Quantizer, kernel, and engine all changed, and `bitsandbytes` could not be run inside vLLM 0.35.0, so this does not show which change mattered.
- **Literature placement:** Consistent with Frantar et al. (MARLIN, PPoPP 2025) for the 2.6-2.9x speedup mechanism, Chung et al. (ML.ENERGY, NeurIPS 2025) for batching as a dominant lever, Basta (2026) for energy tracking runtime (measured vs. FP32, in Hugging Face), and Yu et al. (Orca, OSDI 2022) for the static-batching padding waste mechanism. To my knowledge, there is no published AWQ-vs.-BF16 energy-per-correct-answer measurement with an idle split under vLLM on an L4.

---

## v0.2.0 Result: Batching BF16 vs. bitsandbytes NF4 in Hugging Face `generate` (Consistent with Poddar et al., NAACL 2025)

![Batch Size vs Energy per Correct Answer and Throughput](docs/assets/batch_crossover_energy_throughput.png)

![Jevons Break-Even Multiplier m* and Idle Gap Across Batch Sizes](docs/assets/jevons_rebound_surface.png)

This matches published findings that `bitsandbytes` 4-bit is slower and uses more energy at a fixed batch size, and that batching is a dominant lever (Poddar et al., NAACL 2025; Chung et al., ML.ENERGY, NeurIPS 2025). The part this run adds is the accounting: on the same stability-gated run, bitsandbytes NF4 saved 42.8% of above-idle energy but only 5.7% of total GPU-board energy at B=1.

### Key Observations (v0.2.0, Single-Pass Static Batching on NVIDIA L4)
1. **bitsandbytes NF4 used more gross GPU-board energy than BF16 at B >= 2 (despite drawing less power):** At B=1, bitsandbytes NF4 saved 4.5% (sweep) to 5.7% (Phase 1) in gross GPU-board energy, and I expected batching to widen that lead. Instead, once BF16 amortized its weight-loading cost across 2+ prompts, NF4's on-the-fly dequantization lag kept the GPU running longer, so bitsandbytes NF4 used more total GPU-board energy (Joules) per correct answer at every batch size B = 2..16 in this single-pass sweep even though its average power draw (W) was lower. Poddar et al. (NAACL 2025) already reported this total-energy penalty for `bitsandbytes` 4-bit at fixed batch sizes.
2. **Batching BF16 cut gross GPU-board energy by 89.5%:** I expected quantization to be the bigger lever than batching. Instead, consistent with ML.ENERGY (Chung et al., NeurIPS 2025), scaling native BF16 from B=1 (n=40) to B=16 (n=32) dropped gross GPU-board energy per correct answer from 1,272.5 J to 133.3 J (9.5x less energy) and lifted throughput 9.8x. At equal B=16, BF16 used 2.06x less energy than bitsandbytes NF4.
3. **bitsandbytes NF4 used more peak VRAM than BF16 at B=16 (13.1 GB vs 11.3 GB):** I expected 4-bit weights to keep peak VRAM lower at every batch size. Instead, one slow NF4 answer hit the 768-token limit and held 15 finished prompts in static batching (56.6% padding waste vs 33.0% on BF16), the static-batching straggler problem addressed by continuous batching (Yu et al., Orca, OSDI 2022).

Measured on NVIDIA L4 (24 GB, Qwen3-4B, GSM8K-40 at B=1..8, first 32 items at B=16; **one block per precision per batch size, single pass n=1 per cell, no confidence intervals**; v0.2.0 ships block-level summaries only) in `reports/v020_batch_sweep/`:

| Batch (B) | BF16 tok/s | NF4 tok/s | Throughput ratio (NF4/BF16) | BF16 Gross `E_success` | NF4 Gross `E_success` | `r_e` (Inc / Gross) | m* (Inc / Gross) | Idle Gap | NF4 Pad Waste | Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (n=40)* | 15.17 | 12.25 | 0.807x | 1,272.5 J | 1,215.4 J | 0.491 / 0.955 | 2.04x / 1.05x | +46.5 pp | 0.0% | slower_but_lower_energy |
| 2 (n=40) | 22.89 | 19.04 | 0.832x | 816.9 J | 853.3 J | 0.748 / 1.045 | 1.34x / 0.96x | +29.7 pp | 17.6% | slower_and_hungrier |
| 4 (n=40) | 40.46 | 31.25 | 0.772x | 462.0 J | 592.5 J | 1.000 / 1.282 | 1.00x / 0.78x | +28.2 pp | 31.9% | slower_and_hungrier |
| 8 (n=40) | 76.74 | 59.99 | 0.782x | 242.9 J | 274.8 J | 0.904 / 1.131 | 1.11x / 0.88x | +22.7 pp | 34.7% | slower_and_hungrier |
| 16 (n=32) | 149.21 | 79.38 | 0.532x | **133.3 J** | 274.9 J | 1.841 / 2.062 | 0.54x / 0.49x | +22.1 pp | 56.6% | slower_and_hungrier |

*\*Note on B=1 incremental row:* `b1_p1_pos1_bf16` was the first block of the run (idle_watts = 28.85 W vs 33.57-35.15 W, median 34.81 W, across the other 9 blocks). Recomputing B=1 incremental energy with the median idle gives r_e_inc ~= 0.59 and an idle gap of ~37 pp; gross energy figures (1,272.5 J, -89.5%) are unaffected.

---

## 5-Pair L4 Phase 1 Results (Qwen3-4B, GSM8K-40 + MATH-20, B=1)
Measured across 10 alternating blocks (5 `AB / BA / AB / BA / AB` pairs; 60 unique math items answered 5 times per precision = 600 evaluations, 0 unstable blocks; full task traces and per-poll power samples archived) in `reports/phase01_clean/`:

| Metric | BF16 | bitsandbytes NF4 | Delta |
|---|---|---|---|
| Total Duration (5 blocks) | 6,449.06 s | 8,322.76 s | +29.05% slower |
| Gross GPU-Board Energy (idle-inclusive) | 412,238.63 J | 388,627.54 J | -5.73% |
| Incremental GPU-Board Energy (above idle) | 212,831.64 J | 121,844.37 J | -42.75% |
| `E_success` (incremental) | 925.36 J | 529.76 J | **r_e = 0.5725** |
| GSM8K-40 Accuracy (cov / trunc) | 90.0% (1.0 / 0) | 87.5% (1.0 / 0) | -2.5 pp |
| MATH-20 Accuracy (cov / trunc) | 50.0% (0.85 / 20) | 55.0% (0.85 / 15) | +5.0 pp |
| Pooled Accuracy | 76.67% (46/60) | 76.67% (46/60) | Exact tie |

## Measurement Layers & Break-Even Sensitivity (`m* = 1 / r_e`)
`jct` separates hardware telemetry from demand-rebound sensitivity into two layers:
- **Layer A (GPU-board energy, NVML):** Measure NVML GPU-board energy per verified correct answer (`E_success = incremental_joules / total_correct` and gross idle-inclusive energy) on an NVIDIA L4 under a thermal stability gate (`|dT/dt| <= 0.1 C/s` and <= 5% idle power spread over 20s) and alternating precision order.
- **Layer B (Break-Even Sensitivity Identity):** Given the measured energy ratio `r_e = E_success(candidate) / E_success(BF16)`, report how much demand growth would cancel the saving (`m* = 1 / r_e`, the algebraic backfire threshold) and the corresponding constant-elasticity threshold `eps* = ln(1 / r_e) / ln(p0 / p1)` where aggregate energy `E1 / E0 >= 1`.

### Layer B Sensitivity Table (Phase 1, r_e = 0.5725 Incremental)
- **Break-even demand multiplier:** m* = 1.7467x (savings vanish once demand grows by 74.7%; on gross GPU-board energy r_e = 0.9427, m* = 1.0608x).
- **Critical price elasticity (eps*, incremental):**
  - 25% price drop (`p1/p0 = 0.75`): eps* = 1.9387
  - 50% price drop (`p1/p0 = 0.50`): eps* = 0.8047
  - 60% price drop (`p1/p0 = 0.40`): eps* = 0.6087
  - 75% price drop (`p1/p0 = 0.25`): eps* = 0.4023

## Architecture
```mermaid
flowchart LR
    A["L4 GPU Telemetry (pynvml)"] --> B["telemetry.py: Thermal Gate & Joules"]
    B --> C["eval_phase1.py: GSM8K/MATH Verifier"]
    C --> D["batch_sweep.py & v03_ablation.py: v0.2 & v0.3 Aggregators"]
    D --> E["econ.py & roofline.py: m*, eps* & 2-Regime Ceiling"]
```
- `src/jct/telemetry.py`: Trapezoidal Watts x dt integrator (`integrate_joules`), `compute_incremental_joules`, thermal/idle stability gate (`evaluate_stability`), and background `GpuPowerMonitor` (`pynvml`).
- `src/jct/eval_phase1.py`: Stratified GSM8K + MATH `\boxed{}` verifier (`verify_numeric_answer`), failure taxonomy (`classify_task_outcome`), and `summarize_pilot_blocks()` power/sizing aggregator.
- `src/jct/batch_sweep.py`: v0.2.0 B=1..16 aggregator (`BatchBlockRecord`, `padding_waste_ratio`, `wall_plug_gap_pp`, `summarize_batch_sweep`).
- `src/jct/v03_ablation.py`: v0.3.0 24-cell vLLM AWQ-Marlin vs. BF16 and HF static aggregator (`AblationCellRecord`, `decompose_v03_ablation`, `load_v03_ablation_manifest`).
- `src/jct/econ.py`: Layer B analytical sensitivity identity (`compute_breakeven_multiplier`, `compute_critical_elasticity`, `evaluate_rebound_point`, `summarize_phase1_economics`).
- `src/jct/roofline.py`: First-principles 2-regime (memory_bound vs compute_bound, dense 121.0 TFLOPS L4) decode ceiling across DDR5, L4, RTX 4090, A100, and H100.
- `notebooks/jct_v030_vllm_awq_l4.ipynb` (+ `jct_v020_batch_sweep_l4.ipynb`, `jct_phase0_phase1_l4.ipynb`, `jct_phase01_pairs4_5_l4.ipynb`): Reproducible Colab L4 runners (max_new_tokens=768).
- `scripts/reproduce_v030.py`: Reproduces all v0.3.0 Block 1 and Block 2 tables directly from `reports/v030_ablation/jct_v030_ablation_manifest.json`.
- `scripts/generate_v030_plots.py` & `scripts/generate_v020_plots.py`: Generate `docs/assets/` PNGs directly from committed JSON telemetry (requires `pip install -e '.[plots]'`).

## Quickstart (Local CPU Tests & Checks)
```bash
uv sync --dev                        # or: pip install -e '.[dev]'
uv run python scripts/reproduce_v030.py  # prints all v0.3.0 Block 1 & Block 2 tables
uv run pytest -v --cov=src           # 21 passed, ~89% coverage
uv run ruff check src tests scripts
uv run mypy src
```
