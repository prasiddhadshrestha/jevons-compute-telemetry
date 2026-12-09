# jevons-compute-telemetry (`jct`)

Hardware-level telemetry and economic sensitivity benchmark for **Jevons Paradox** in quantized LLM inference.

[![CI](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/jevons-compute-telemetry/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Case Study:** [Why -42.8% GPU Compute Savings Shrank to -5.7% at the Wall](https://prasi.dev/notes/jevons-wall-plug-gap) ([`prasi.dev/projects#jct`](https://prasi.dev/projects#jct))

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
    C --> D["econ.py: Break-Even m* & eps* Surface"]
    D --> E["roofline.py: Batch=1 Bandwidth Ceiling"]
```
- `src/jct/telemetry.py`: Trapezoidal `Watts x dt` integrator (`integrate_joules`), `compute_incremental_joules`, thermal/idle stability gate (`evaluate_stability`), and background `GpuPowerMonitor` (`pynvml`).
- `src/jct/eval_phase1.py`: Stratified `GSM8K` + `MATH` `\boxed{}` verifier (`verify_numeric_answer`), failure taxonomy (`classify_task_outcome`), and `summarize_pilot_blocks()` power/sizing aggregator.
- `src/jct/econ.py`: Layer B analytical rebound surface (`compute_breakeven_multiplier`, `compute_critical_elasticity`, `evaluate_rebound_point`, `summarize_phase1_economics`).
- `src/jct/roofline.py`: First-principles batch=1 memory-bandwidth decoder ceiling across `DDR5`, `L4`, `RTX 4090`, `A100`, and `H100` (`compare_27b_tiers`).
- `notebooks/jct_phase0_phase1_l4.ipynb` & `notebooks/jct_phase01_pairs4_5_l4.ipynb`: Reproducible Colab `L4` runners (`max_new_tokens=768`, counterbalanced schedule).

## Quickstart (Local CPU Tests)
```bash
PYTHONPATH=src python -m pytest -v
```
