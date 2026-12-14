# jevons-compute-telemetry (`jct`)

> **Shrinking an AI model to 4-bit looked 43% greener on paper, yet on an NVIDIA L4, simply batching full precision cut wall-plug energy by 90% and beat 4-bit at every batch size above 1.**
> We measure real NVIDIA `L4` GPU Joules per verified correct math answer (`GSM8K-40 + MATH-20`) across `BF16` vs. `NF4 4-bit` and batch sizes `B = 1..16`, then solve the exact Jevons break-even demand multiplier (`m*`).

[![CI](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Case Study:** [Why -42.8% GPU Compute Savings Shrank to -5.7% at the Wall](https://prasi.dev/notes/jevons-wall-plug-gap) ([`prasi.dev/projects#jct`](https://prasi.dev/projects#jct))

## Visual Summary (`v0.2.0` Batch-Size Crossover Sweep on NVIDIA `L4`)

![Batch Size vs Energy per Correct Answer and Throughput](docs/assets/batch_crossover_energy_throughput.png)

![Jevons Break-Even Multiplier m* and Wall-Plug Gap Across Batch Sizes](docs/assets/jevons_rebound_surface.png)

## `v0.2.0` Key Discovery: Batching `BF16` Beats 4-Bit `NF4` by `9.1x` at the Wall Plug

### What Actually Surprised Me (30 Seconds)
1. **4-bit burned MORE wall-plug power than full precision at `B >= 2`:** At `B=1`, 4-bit saved a tiny `4.5%-5.7%` at the outlet. We expected batching to widen that lead. Instead, once `BF16` shared its heavy weight-loading cost across `2+` prompts, `NF4`'s on-the-fly unpacking lag kept the GPU awake longer burning idle watts, making 4-bit **slower AND hungrier** at every batch size `B = 2..16`.
2. **Simply batching `BF16` cut wall-plug energy by `89.5%`:** Scaling native `BF16` from `B=1 -> 16` dropped gross energy per correct answer from `1,272.5 J` to `133.3 J` (`9.5x` greener) and boosted speed `9.8x`, beating 4-bit at `B=1` by `9.1x` without quantizing a single weight.
3. **4-bit actually used MORE VRAM than `BF16` at `B=16` (`13.1 GB` vs `11.3 GB`):** One slow `NF4` answer hit the `768`-token limit and held `15` finished prompts hostage in static batching (`56.6%` dead waiting slots), keeping memory and dequantization buffers pinned longer.

Measured on NVIDIA `L4` (`24 GB`, `10/10` thermally stable counterbalanced `AB / BA` blocks, `Qwen3-4B`, `GSM8K-40`, `n=32` at `B=16`) in `reports/v020_batch_sweep/`:

| Batch (`B`) | `BF16` `tok/s` | `NF4` `tok/s` | Speedup (`NF4/BF16`) | `BF16` Gross `E_success` | `NF4` Gross `E_success` | `r_e` (Inc / Gross) | `m*` (Inc / Gross) | Wall-Plug Gap | `NF4` Pad Waste | Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1` (`n=40`) | `15.17` | `12.25` | `0.807x` | `1,272.5 J` | `1,215.4 J` | `0.491` / `0.955` | `2.04x` / `1.05x` | `+46.5 pp` | `0.0%` | `slower_but_greener` |
| `2` (`n=40`) | `22.89` | `19.04` | `0.832x` | `816.9 J` | `853.3 J` | `0.748` / `1.045` | `1.34x` / `0.96x` | `+29.7 pp` | `17.6%` | `slower_and_hungrier` |
| `4` (`n=40`) | `40.46` | `31.25` | `0.772x` | `462.0 J` | `592.5 J` | `1.000` / `1.282` | `1.00x` / `0.78x` | `+28.2 pp` | `31.9%` | `slower_and_hungrier` |
| `8` (`n=40`) | `76.74` | `59.99` | `0.782x` | `242.9 J` | `274.8 J` | `0.904` / `1.131` | `1.11x` / `0.88x` | `+22.7 pp` | `34.7%` | `slower_and_hungrier` |
| `16` (`n=32`) | `149.21` | `79.38` | `0.532x` | **`133.3 J`** | `274.9 J` | `1.841` / `2.062` | `0.54x` / `0.49x` | `+22.1 pp` | `56.6%` | `slower_and_hungrier` |

- **No `NF4` crossover (`B = 1..16`):** On-the-fly `bitsandbytes` dequantization keeps `NF4` slower at every batch size (`0.53x-0.83x`) and flips `NF4` to **more energy-hungry than `BF16` at the wall plug for every `B >= 2`** (`m*_gross < 1.0`).
- **Batching `BF16` is the real lever:** Scaling `BF16` from `B=1 -> 16` cuts gross wall-plug `E_success` by **`-89.5%`** (`1,272.5 -> 133.3 J`, `9.5x` greener) and boosts throughput **`9.8x`** (`15.2 -> 149.2 tok/s`) with `90.6%` accuracy (`29/32`).
- **Static-batching straggler amplification (`B=16`):** One `NF4` truncation (`max_new_tokens=768`) held 15 other prompts hostage, driving `NF4` padding waste to **`56.6%`** (vs `33.0%` `BF16`) and pushing `NF4` peak VRAM (`13.1 GB`) above `BF16` (`11.3 GB`).

## The Intuition (30 Seconds)
Quantizing an LLM from `BF16` to `NF4 4-bit` cuts incremental energy per correct answer (`E_success`), even when dequantization slows wall-clock latency down.

Rather than forcing fake retry loops to manufacture a rebound, `jct` separates the problem into two clean layers:
- **Layer A (Hardware Watt-Meter):** Measure true GPU energy per verified correct answer (`E_success = incremental_joules / total_correct`) on an NVIDIA `L4` under a strict thermal stability gate (`|dT/dt| <= 0.1 C/s` and `<= 5%` idle power spread over `20s`) and counterbalanced `AB / BA / AB / BA / AB` pairs.
- **Layer B (Economic Rebound Model):** Given the measured engineering energy ratio `r_e = E_success(4-bit) / E_success(BF16)`, compute the exact break-even demand multiplier `m* = 1 / r_e` and critical price elasticity `eps* = ln(1 / r_e) / ln(p0 / p1)` where aggregate energy `E1 / E0 >= 1`.

## 5-Pair L4 Phase 1 Results (`Qwen3-4B`, `GSM8K-40 + MATH-20`)
Measured across `10` counterbalanced blocks (`5` `AB / BA / AB / BA / AB` pairs, `600` total task evaluations, `0` unstable blocks) in `reports/phase01_clean/`:

| Metric | `BF16` | `NF4 4-bit` | Delta |
|---|---|---|---|
| Total Duration (`5` blocks) | `6,449.06 s` | `8,322.76 s` | `+29.05%` slower |
| Gross Energy | `412,238.63 J` | `388,627.54 J` | `-5.73%` |
| Incremental Energy (above idle) | `212,831.64 J` | `121,844.37 J` | `-42.75%` |
| `E_success` (incremental) | `925.36 J` | `529.76 J` | **`r_e = 0.5725`** |
| `GSM8K-40` Accuracy (cov / trunc) | `90.0%` (`1.0` / `0`) | `87.5%` (`1.0` / `0`) | `-2.5 pp` |
| `MATH-20` Accuracy (cov / trunc) | `50.0%` (`0.85` / `20`) | `55.0%` (`0.85` / `15`) | `+5.0 pp` |
| Pooled Accuracy | `76.67%` (`46/60`) | `76.67%` (`46/60`) | Exact tie |

### Layer B Economic Thresholds (`r_e = 0.5725`)
- **Break-even demand multiplier:** `m* = 1.7467x` (savings vanish once demand grows by `74.7%`).
- **Critical price elasticity (`eps*`):**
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
- `src/jct/batch_sweep.py`: `v0.2.0` counterbalanced `B=1..16` aggregator (`BatchBlockRecord`, `padding_waste_ratio`, `wall_plug_gap_pp`, `summarize_batch_sweep`).
- `src/jct/econ.py`: Layer B analytical rebound surface (`compute_breakeven_multiplier`, `compute_critical_elasticity`, `evaluate_rebound_point`, `summarize_phase1_economics`).
- `src/jct/roofline.py`: First-principles 2-regime (`memory_bound` vs `compute_bound`, dense `121.0` TFLOPS L4) decode ceiling across `DDR5`, `L4`, `RTX 4090`, `A100`, and `H100`.
- `notebooks/jct_v020_batch_sweep_l4.ipynb` (+ Phase 1 `jct_phase0_phase1_l4.ipynb`, `jct_phase01_pairs4_5_l4.ipynb`): Reproducible Colab `L4` runners (`max_new_tokens=768`, counterbalanced schedule).
- `scripts/generate_v020_plots.py`: Generates both `docs/assets/` PNGs directly from `reports/v020_batch_sweep/batch_sweep_summary.json`.

## Quickstart (Local CPU Tests)
```bash
PYTHONPATH=src python -m pytest -v  # 17 passed
```
