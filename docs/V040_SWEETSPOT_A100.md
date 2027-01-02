# v0.4.0 Sweet Spot: Thinking-Budget Energy & Accuracy Curve (A100-40GB)

**Summary:** Across **`36` measured blocks (`18,000` completions, `0` preemptions, `0` unstable idle blocks, `108/108` SHA-256 verified, `58.02` Colab units)** on `NVIDIA A100-SXM4-40GB` (`400.0 W` board limit, `vLLM 0.35.0`, `c=16`, Qwen3-4B), capping thinking tokens creates two opposite regimes:
1. **`MATH-500` forced-end dip:** Capping thinking at `512` tokens **hurt accuracy and burned ~44% more GPU-board energy** than turning thinking completely **`off`** across all three arms (`bf16`: **`-5.20 pp`**, `p = 0.00219`; `awq`: **`-4.80 pp`**, `p = 0.01163`; `awq_kv_fp8`: `-2.80 pp`, `p = 0.15566`).
2. **`GSM8K-500` early ceiling:** On `bf16`, `512` tokens matched `uncapped` accuracy exactly (**`465/500 = 93.0%`**, `8` wins / `8` losses, **`p = 1.00000`**) while using **`4.0x` less energy** (`62.3 kJ` vs. `249.9 kJ`).
3. **Uncensored `MATH-500` precision gap:** When thinking is `uncapped` (`max_tokens=16384`, avoiding the `8,192`-token truncation censoring of Option A), `awq_kv_fp8` (`462/500 = 92.4%`) trails `bf16` (`477/500 = 95.4%`) by **`-3.00 pp`** (`p = 0.01067`) while saving **`-41.0%` total energy** (`426.9 kJ` vs. `723.0 kJ`).

![v0.4.0 Sweet Spot Pareto Frontier on MATH-500 and GSM8K-500](assets/v040_sweetspot_a100.png)

## 1. Data Integrity Audit
- **Blocks / completions:** `36 / 36` blocks (`18,000` completions), `108 / 108` `.jsonl.gz` SHA-256 hashes verified.
- **Preemptions / unstable idle:** `0` / `0`.
- **Counter vs. 10 Hz NVML trace gap (`n=36`, all `>= 30 s`):** **`-0.223%` to `+0.392%`**.
- **Drain-tail share:** `MATH-500` median **`3.6%`** (`3.0%-7.5%`); `GSM8K-500` median **`3.8%`** (`2.5%-7.9%`).
- **`MF1` double-`</think>` echoes:** `35 / 18,000` (`0.194%`).

## 2. Verified `MATH-500` (`n=500`) & `GSM8K-500` (`n=500`) Tables

### `MATH-500` (`n=500`)
| Arm | `off` | `512` | `1024` | `2048` | `4096` | `uncapped` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `82.8%` (`64.5 kJ`) | `77.6%` (`92.7 kJ`) | `80.2%` (`141.3 kJ`) | `82.2%` (`236.7 kJ`) | `88.2%` (`386.2 kJ`) | `95.4%` (`723.0 kJ`) |
| `awq` | `79.4%` (`40.2 kJ`) | `74.6%` (`58.3 kJ`) | `77.2%` (`91.8 kJ`) | `82.4%` (`156.8 kJ`) | `88.0%` (`262.8 kJ`) | `94.2%` (`565.9 kJ`) |
| `awq_kv_fp8` | `77.2%` (`37.7 kJ`) | `74.4%` (`54.2 kJ`) | `76.8%` (`82.0 kJ`) | `83.0%` (`135.2 kJ`) | `85.6%` (`215.8 kJ`) | `92.4%` (`426.9 kJ`) |

### `GSM8K-500` (`n=500`, fixed shuffle `seed=42`)
| Arm | `off` | `512` | `1024` | `2048` | `4096` | `uncapped` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `85.6%` (`22.8 kJ`) | `93.0%` (`62.3 kJ`) | `91.8%` (`102.6 kJ`) | `92.4%` (`152.3 kJ`) | `93.0%` (`203.0 kJ`) | `93.0%` (`249.9 kJ`) |
| `awq` | `83.2%` (`14.6 kJ`) | `89.6%` (`38.9 kJ`) | `90.8%` (`65.1 kJ`) | `90.8%` (`99.4 kJ`) | `91.4%` (`139.3 kJ`) | `92.2%` (`171.8 kJ`) |
| `awq_kv_fp8` | `86.4%` (`14.3 kJ`) | `88.4%` (`36.2 kJ`) | `90.4%` (`60.5 kJ`) | `91.4%` (`92.2 kJ`) | `91.0%` (`123.3 kJ`) | `92.4%` (`149.0 kJ`) |

## 3. Exact Paired McNemar Tests
- `MATH-500 bf16: 512 vs off`: **`-5.20 pp`** (`21` wins, `47` losses, `p = 0.00219`)
- `MATH-500 awq: 512 vs off`: **`-4.80 pp`** (`30` wins, `54` losses, `p = 0.01163`)
- `MATH-500 awq_kv_fp8: 512 vs off`: `-2.80 pp` (`35` wins, `49` losses, `p = 0.15566`)
- `MATH-500 uncapped: awq vs bf16`: `-1.20 pp` (`11` wins, `17` losses, `p = 0.34493`)
- `MATH-500 uncapped: awq_kv_fp8 vs bf16`: **`-3.00 pp`** (`8` wins, `23` losses, `p = 0.01067`)
- `MATH-500 uncapped: awq_kv_fp8 vs awq`: `-1.80 pp` (`9` wins, `18` losses, `p = 0.12208`)
- `GSM8K-500 bf16: 512 vs uncapped`: **`+0.00 pp`** (`8` wins, `8` losses, `p = 1.00000`)

## 4. Claim Boundaries & Reproduce
- NVML GPU-board energy only (model load, compile, CPU, host RAM, storage, and cooling/PUE excluded).
- Single sampling seed (`RUN_SEED=0`, `T=0.6`, `top_p=0.95`, `top_k=20`, `n=500` per cell); `0.194%` of completions (`35/18,000`) emitted a second `</think>` echo.
- Reproduce locally:
```bash
uv run python scripts/reproduce_v040_sweetspot.py
uv run --with matplotlib python scripts/generate_v040_sweetspot_plots.py
```
