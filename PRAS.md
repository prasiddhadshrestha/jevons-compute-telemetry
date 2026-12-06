# PRAS.md: Code Ownership & Failure Modes (`jevons-compute-telemetry`)

## Ownership Status Map (`v0.1.0` Pilot Verified)

| Module | Status | What I Know / Verified | Link |
| :--- | :--- | :--- | :--- |
| `src/jct/telemetry.py` | `UNDERSTOOD` | Verified trapezoidal `Watts x dt` integrator, `evaluate_stability` cooldown bouncer (`<= 0.1 C/s`, `<= 5%` idle spread), and why ignoring idle power (`~27-34 W`) hides `+28.9%` batch=1 `NF4` latency (`-6.6%` wall-plug vs. `-46.4%` compute). | [telemetry.py](src/jct/telemetry.py) |
| `src/jct/econ.py` | `UNDERSTOOD` | Verified break-even multiplier `m* = 1 / r_e` and critical elasticity `eps*`: wall-plug savings (`-6.6%`) vanish at just `+7.1%` extra usage (`1.07x`), whereas pure compute savings (`-46.4%`) survive up to `+86.5%` (`1.8646x`). | [econ.py](src/jct/econ.py) |
| `src/jct/eval_phase1.py` | `D1/D2` | `GSM8K` + `MATH` `\boxed{}` verifier, failure taxonomy, and `B_req = 5` power/sizing plumbing (`10/10` pytest). | [eval_phase1.py](src/jct/eval_phase1.py) |
| `src/jct/roofline.py` | `D1/D2` | Batch=1 memory-bandwidth decoder ceiling calculator across `DDR5`, `L4`, `RTX 4090`, `A100`, `H100`. | [roofline.py](src/jct/roofline.py) |

## 1. Core Thesis & Boundary
`jevons-compute-telemetry` does **not** force synthetic retry loops in software and call that Jevons Paradox. Instead:
1. **Layer A (Hardware)** measures `r_e = E_success(4-bit) / E_success(BF16)` under controlled GPU power telemetry.
2. **Layer B (Economics)** computes the exact demand multiplier `m* = 1 / r_e` and critical price elasticity `eps*` where aggregate energy `E1 / E0 >= 1`.

## 2. Key Engineering Invariants
- **Stability Gate Before Every Block (`evaluate_stability`):** A block only starts once `20s` of NVML polling shows `|dT/dt| <= 0.1 C/s` and idle power spread `<= 5%` (`max_wait = 120s`). Without this, thermal throttling or residual boost clocks from the previous run bias the second block in a pair.
- **Counterbalanced `AB / BA / AB` Order:** Eliminates systematic warm-up / cache / thermal drift bias between `BF16` and `NF4`.
- **Incremental vs. Gross Energy:** Idle GPU baseline (`~27-34 W` on `L4`) is subtracted per block (`incremental_joules = gross_joules - idle_watts * duration_sec`). Because `NF4` took `+28.9%` longer (`4,957.2 s` vs `3,846.5 s` across 3 blocks) due to `bitsandbytes` dequantization overhead at batch=1, `NF4` looks only `-6.6%` cheaper on gross Joules (`r_e_gross = 0.934`) versus `-46.4%` cheaper on incremental compute Joules (`r_e_inc = 0.5363`). Reporting both prevents hiding latency-induced idle power burn.

## 3. Known Failure Modes & Honest Caveats
1. **Pilot Sample Size (`N = 3` vs `B_req = 5`):** `summarize_pilot_blocks()` calculates `5` pairs for `80%` power at a `10%` MDE (`df = 4`). Our `3`-pair pilot (`df = 2`) has a wide variance CI (`sd = 65.36 J`), though the observed `-46.4%` (`427.3 J`) drop is much larger than `10%`.
2. **Batch=1 Dequantization Overhead:** On `L4` with `bitsandbytes` `NF4`, `NF4` was `+28.9%` slower than `BF16` (`18.4%` vs `52.2%` mean GPU util in Pair 1). Weight-only quantization saves compute Joules, not necessarily wall-clock time, at batch=1 without fused CUDA kernels.
3. **`MATH` Truncation Ceiling (`max_new_tokens=768`):** Raising the cap from `512` to `768` fixed `GSM8K` (`0` truncations), while `MATH-20` still had `12` (`BF16`) and `9` (`NF4`) truncations across `3` blocks (`60` prompts each).
4. **NVML Board-Level Power:** `pynvml` measures total board power (`GPU + VRAM + VRMs`), not isolated SM-core power, and polls discretely (`poll_interval_sec`), integrated via trapezoidal rule.
