# jevons-compute-telemetry (`jct`)

> **Quantizing an AI model to 4-bit (`bitsandbytes NF4`) looked 43% greener on above-idle energy, until GPU idle power was counted: gross GPU-board savings shrank to 5.7% at `B=1`, and batching `BF16` cut gross GPU energy by 89.5% and beat `bitsandbytes NF4` at every batch size above 1 in our single-pass sweep.**
> Phase 1 measures real NVIDIA `L4` GPU Joules per verified correct math answer (`GSM8K-40 + MATH-20`, `60` unique items x `5` pairs = `600` evaluations at `B=1`); `v0.2.0` sweeps `GSM8K-40` across static batch sizes `B = 1..8` and the first `32` items at `B = 16`, and reports how much demand growth would cancel the saving (`m* = 1 / r_e`).

[![CI](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Case Study:** [Why -42.8% GPU Compute Savings Shrank to -5.7% Once Idle Power Counted](https://prasi.dev/notes/jevons-wall-plug-gap) ([`prasi.dev/projects#jct`](https://prasi.dev/projects#jct))

**System Boundary & Scope:** Energy measurements are NVML GPU-board energy only; CPU, host RAM, storage, and datacenter cooling/PUE are excluded. Results are for `bitsandbytes NF4` through Hugging Face `generate` with static batching on one 72 W L4. Fused or non-bitsandbytes 4-bit methods (`GPTQ`, `AWQ`, `llama.cpp`) have been reported to save energy (Basta 2026; Laskowski et al. 2026), and continuous batching removes the straggler waste seen at `B=16` (Orca, OSDI 2022).

## Visual Summary (`v0.2.0` Single-Pass Batch-Size Sweep on NVIDIA `L4`)

![Batch Size vs Energy per Correct Answer and Throughput](docs/assets/batch_crossover_energy_throughput.png)

![Jevons Break-Even Multiplier m* and Idle Gap Across Batch Sizes](docs/assets/jevons_rebound_surface.png)

## `v0.2.0` Result: Batching `BF16` Beats `bitsandbytes NF4` on Gross GPU Energy (Consistent with Poddar et al., NAACL 2025)

This matches published findings that `bitsandbytes` 4-bit is slower and uses more energy at a fixed batch size, and that batching is the dominant lever (Poddar et al., NAACL 2025; Chung et al., ML.ENERGY, NeurIPS 2025). The part this repo adds is the accounting: on the same stability-gated run, `bitsandbytes NF4` saved `42.8%` of above-idle energy but only `5.7%` of total GPU-board energy at `B=1`.

### What Actually Surprised Me (30 Seconds)
1. **`bitsandbytes NF4` used MORE gross GPU energy than `BF16` at `B >= 2` (despite drawing less power):** At `B=1`, `bitsandbytes NF4` saved `4.5%` (sweep) to `5.7%` (Phase 1) in gross GPU energy, and we expected batching to widen that lead. Instead, once `BF16` amortized its weight-loading cost across `2+` prompts, `NF4`'s on-the-fly dequantization lag kept the GPU running longer, so `bitsandbytes NF4` used **more total energy (Joules)** per correct answer at every batch size `B = 2..16` in this single-pass sweep even though its average power draw (`W`) was lower. Poddar et al. (NAACL 2025) already reported this total-energy penalty for `bitsandbytes` 4-bit at fixed batch sizes; seeing it firsthand alongside the `B=1` idle-accounting flip was the main takeaway here.
2. **Simply batching `BF16` cut gross GPU energy by `89.5%`:** We expected quantization to be the bigger lever than batching. Instead, consistent with ML.ENERGY (Chung et al., NeurIPS 2025), scaling native `BF16` from `B=1` (`n=40`) to `B=16` (`n=32`) dropped gross GPU energy per correct answer from `1,272.5 J` to `133.3 J` (`9.5x` less energy) and boosted throughput `9.8x`. That used `9.1x` less energy per correct answer than `bitsandbytes NF4` at `B=1` (batching plus precision); at equal `B=16`, `BF16` still used `2.06x` less energy.
3. **`bitsandbytes NF4` used MORE peak VRAM than `BF16` at `B=16` (`13.1 GB` vs `11.3 GB`):** We expected 4-bit weights to keep peak VRAM strictly lower at every batch size. Instead, one slow `NF4` answer hit the `768`-token limit and held `15` finished prompts hostage in static batching (`56.6%` dead waiting slots vs `33.0%` on `BF16`), likely because the longest sequence keeps the whole batch's KV cache allocated (the static-batching straggler problem that continuous batching removes; Yu et al., Orca, OSDI 2022).

Measured on NVIDIA `L4` (`24 GB`, `Qwen3-4B`, `GSM8K-40` at `B=1..8`, first `32` items at `B=16`; **one block per precision per batch size, single pass `n=1` per cell, no confidence intervals**; `v0.2.0` ships block-level summaries only) in `reports/v020_batch_sweep/`:

| Batch (`B`) | `BF16` `tok/s` | `NF4` `tok/s` | Speedup (`NF4/BF16`) | `BF16` Gross `E_success` | `NF4` Gross `E_success` | `r_e` (Inc / Gross) | `m*` (Inc / Gross) | Idle Gap | `NF4` Pad Waste | Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1` (`n=40`)* | `15.17` | `12.25` | `0.807x` | `1,272.5 J` | `1,215.4 J` | `0.491` / `0.955` | `2.04x` / `1.05x` | `+46.5 pp` | `0.0%` | `slower_but_greener` |
| `2` (`n=40`) | `22.89` | `19.04` | `0.832x` | `816.9 J` | `853.3 J` | `0.748` / `1.045` | `1.34x` / `0.96x` | `+29.7 pp` | `17.6%` | `slower_and_hungrier` |
| `4` (`n=40`) | `40.46` | `31.25` | `0.772x` | `462.0 J` | `592.5 J` | `1.000` / `1.282` | `1.00x` / `0.78x` | `+28.2 pp` | `31.9%` | `slower_and_hungrier` |
| `8` (`n=40`) | `76.74` | `59.99` | `0.782x` | `242.9 J` | `274.8 J` | `0.904` / `1.131` | `1.11x` / `0.88x` | `+22.7 pp` | `34.7%` | `slower_and_hungrier` |
| `16` (`n=32`) | `149.21` | `79.38` | `0.532x` | **`133.3 J`** | `274.9 J` | `1.841` / `2.062` | `0.54x` / `0.49x` | `+22.1 pp` | `56.6%` | `slower_and_hungrier` |

*\*Note on `B=1` incremental row:* `b1_p1_pos1_bf16` was the very first block of the run (`idle_watts = 28.85 W` vs `33.57-35.15 W`, median `34.81 W`, across the other 9 blocks). Recomputing `B=1` incremental energy with the median idle gives `r_e_inc ~= 0.59` and an idle gap of `~37 pp`; gross energy figures (`1,272.5 J`, `-89.5%`, `9.1x`) are unaffected.

- **No `bitsandbytes NF4` crossover (`B = 1..16`):** On-the-fly `bitsandbytes` dequantization keeps `NF4` slower at every batch size (`0.53x-0.83x`) and makes `bitsandbytes NF4` **use more gross GPU energy than `BF16` at every `B >= 2` in this single-pass sweep** (`m*_gross < 1.0`).
- **Batching `BF16` is the real lever:** Scaling `BF16` from `B=1` (`n=40`) to `B=16` (`n=32`) cuts gross GPU `E_success` by **`-89.5%`** (`1,272.5 -> 133.3 J`, `9.5x` less energy) and boosts throughput **`9.8x`** (`15.2 -> 149.2 tok/s`) with `90.6%` accuracy (`29/32`).
- **Static-batching straggler amplification (`B=16`):** One `NF4` truncation (`max_new_tokens=768`) held 15 other prompts hostage, driving `NF4` padding waste to **`56.6%`** (vs `33.0%` `BF16`) and pushing `NF4` peak VRAM (`13.1 GB`) above `BF16` (`11.3 GB`).

## 5-Pair L4 Phase 1 Results (`Qwen3-4B`, `GSM8K-40 + MATH-20`, `B=1`)
Measured across `10` counterbalanced blocks (`5` `AB / BA / AB / BA / AB` pairs; `60` unique math items answered `5` times per precision = `600` evaluations, `0` unstable blocks; full task traces and per-poll power samples archived) in `reports/phase01_clean/`:

| Metric | `BF16` | `bitsandbytes NF4` | Delta |
|---|---|---|---|
| Total Duration (`5` blocks) | `6,449.06 s` | `8,322.76 s` | `+29.05%` slower |
| Gross GPU Energy (idle-inclusive) | `412,238.63 J` | `388,627.54 J` | `-5.73%` |
| Incremental GPU Energy (above idle) | `212,831.64 J` | `121,844.37 J` | `-42.75%` |
| `E_success` (incremental) | `925.36 J` | `529.76 J` | **`r_e = 0.5725`** |
| `GSM8K-40` Accuracy (cov / trunc) | `90.0%` (`1.0` / `0`) | `87.5%` (`1.0` / `0`) | `-2.5 pp` |
| `MATH-20` Accuracy (cov / trunc) | `50.0%` (`0.85` / `20`) | `55.0%` (`0.85` / `15`) | `+5.0 pp` |
| Pooled Accuracy | `76.67%` (`46/60`) | `76.67%` (`46/60`) | Exact tie |

## Measurement Layers & Break-Even Sensitivity (`m* = 1 / r_e`)
`jct` separates hardware telemetry from demand-rebound sensitivity into two layers:
- **Layer A (Hardware Watt-Meter):** Measure NVML GPU-board energy per verified correct answer (`E_success = incremental_joules / total_correct` and gross idle-inclusive energy) on an NVIDIA `L4` under a thermal stability gate (`|dT/dt| <= 0.1 C/s` and `<= 5%` idle power spread over `20s`) and counterbalanced `AB / BA` blocks.
- **Layer B (Break-Even Sensitivity Identity):** Given the measured engineering energy ratio `r_e = E_success(NF4) / E_success(BF16)`, report how much demand growth would cancel the saving (`m* = 1 / r_e`, the algebraic backfire threshold) and the corresponding constant-elasticity threshold `eps* = ln(1 / r_e) / ln(p0 / p1)` where aggregate energy `E1 / E0 >= 1`.

### Layer B Sensitivity Table (`r_e = 0.5725` Incremental)
- **Break-even demand multiplier:** `m* = 1.7467x` (savings vanish once demand grows by `74.7%`; on gross GPU energy `r_e = 0.9427`, `m* = 1.0608x`).
- **Critical price elasticity (`eps*`, incremental):**
  - `25%` price drop (`p1/p0 = 0.75`): `eps* = 1.9387`
  - `50%` price drop (`p1/p0 = 0.50`): `eps* = 0.8047`
  - `60%` price drop (`p1/p0 = 0.40`): `eps* = 0.6087`
  - `75%` price drop (`p1/p0 = 0.25`): `eps* = 0.4023`

## Architecture
```mermaid
flowchart LR
    A["L4 GPU Telemetry (pynvml)"] --> B["telemetry.py: Thermal Gate & Joules"]
    B --> C["eval_phase1.py: GSM8K/MATH Verifier"]
    C --> D["batch_sweep.py: B=1..16 Crossover & Padding Waste"]
    D --> E["econ.py & roofline.py: m*, eps* & 2-Regime Ceiling"]
```
- `src/jct/telemetry.py`: Trapezoidal `Watts x dt` integrator (`integrate_joules`), `compute_incremental_joules`, thermal/idle stability gate (`evaluate_stability`), and background `GpuPowerMonitor` (`pynvml`).
- `src/jct/eval_phase1.py`: Stratified `GSM8K` + `MATH` `\boxed{}` verifier (`verify_numeric_answer`), failure taxonomy (`classify_task_outcome`), and `summarize_pilot_blocks()` power/sizing aggregator.
- `src/jct/batch_sweep.py`: `v0.2.0` `B=1..16` aggregator (`BatchBlockRecord`, `padding_waste_ratio`, `wall_plug_gap_pp`, `summarize_batch_sweep`).
- `src/jct/econ.py`: Layer B analytical rebound surface (`compute_breakeven_multiplier`, `compute_critical_elasticity`, `evaluate_rebound_point`, `summarize_phase1_economics`).
- `src/jct/roofline.py`: First-principles 2-regime (`memory_bound` vs `compute_bound`, dense `121.0` TFLOPS L4) decode ceiling across `DDR5`, `L4`, `RTX 4090`, `A100`, and `H100`.
- `notebooks/jct_v020_batch_sweep_l4.ipynb` (+ Phase 1 `jct_phase0_phase1_l4.ipynb`, `jct_phase01_pairs4_5_l4.ipynb`): Reproducible Colab `L4` runners (`max_new_tokens=768`).
- `scripts/generate_v020_plots.py`: Generates both `docs/assets/` PNGs directly from `reports/v020_batch_sweep/batch_sweep_summary.json` (requires `pip install -e '.[plots]'`).

## Quickstart (Local CPU Tests & Checks)
```bash
uv sync --dev                 # or: pip install -e '.[dev]'
uv run pytest -v --cov=src    # 17 passed, ~89% coverage
uv run ruff check src tests
uv run mypy src
```
