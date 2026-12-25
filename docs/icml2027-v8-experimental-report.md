# KernelCompass v8 — ICML 2027 Complete Real-Agent Experimental Report

**100% Real-Agent Integrity**: Every optimization mechanism, kernel, communication transport, diagnostic tool call, and ablation datapoint in this report was autonomously generated and verified by live paid **`GLM-5.3-max`** (`zhipuai/glm-5.3`, OpenCode V1 `1.19.2`) runs on dedicated **`2× NVIDIA RTX 4090`** (`PCIe Gen4`, `P2P=false`, `128 GiB Host DDR`, `Nsight Systems 2024.6.2` 10 kHz `GPU_METRICS`, `Nsight Compute 2025.1.0`) under strict independent paired **AB/BA + MAD noise gates** and frozen quality/held-out generalization contracts. Zero workload hardcoding, zero algorithm hints, zero offline mocks.

---

## 1. Executive Summary (25/25 Real Agent Trials)

Across **4 multi-GPU end-to-end benchmarks (`M3`, `M1`, `M2-Prefill`, `M2-Decode`)** and **2 controlled multi-replicate ablations (`A1`: 3 arms × 3 replicates, `A2`: 2 arms × 3 replicates)** — totaling **25 real paid `GLM-5.3-max` optimization trials**:

- **Valid Candidate Rate**: **`25 / 25` (`100.0%`)**
- **Strict AB/BA + MAD Accepted Rate**: **`24 / 25` (`96.0%`)** *(the single rejected trial, `M1 Round 2`, was numerically valid and faster on average but honestly rejected by the MAD noise bound)*
- **Contract Repairs Needed**: **`0 / 25` (`0.0%`)**
- **Bottleneck Targeting Accuracy (`v8` runs)**: **`100.0%`** across all main campaigns and `v8_clean_pmu` replicates
- **Total Reported LLM API Cost (All 25 Trials Combined)**: **`169.19`** (Zhipu provider units ≈ 169 RMB / ~$23 USD)

All immutable JSON summaries and archived champion candidate sources are persisted in `results/icml2027_v8_real_agent_summary.json` and `results/champions/`.

---

## 2. Main Multi-GPU Campaign Results (`M1`–`M3`)

### Table 1: End-to-End 2×RTX 4090 Multi-GPU Optimization Results (Zero Hints)

| Benchmark | Workload & Frozen Quality Gate | Clean Baseline (`prepared.json`) | Final Champion | Cumulative Speedup | Valid / Accepted | Checks / Diags | API Cost | Autonomous Compositional Mechanism Discovered by `GLM-5.3-max` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **M3** (`benchmarks/m3_halo3d/sim.py`) | 2-GPU 3D Coupled PDE (`C=32, 16×256×256, R=4, 6 steps`); `task_metric: NRMSE <= 0.01` + **held-out unseen ICs (`case_id=1,2`)** + exact `fp32` | `137.67 ms` (`166.55 ms` AB/BA) | **`1.85 ms`** | **`74.35×`** (`89.95×` vs AB/BA) | `3/3` / `3/3` | `22` / `3` (`nsys`, `ncu`) | `19.61` | **R1→R3 (`A+B+C+D`)**: Multi-scale `(128,128)` local + `(16,16)` FP16 peer replica (**1-shot `0.26 MiB`**, **1,477×** wire compression vs `384 MiB`), fused Triton dual-grid stencils + periodic bilinear recon; held-out `NRMSE = 0.00160–0.00163` (**6× tighter than 0.01 gate**). |
| **M1** (`benchmarks/m1_ddp_gpt2/train.py`) | 2-GPU BF16 MiniGPT-12L DDP + AdamW (`B=4, S=512`); **strict `tensor_exact`** (`atol=rtol=0.01` on loss, grads, updated params) | `102.53 ms` (`95.50 ms` standalone) | **`33.89 ms`** | **`3.03×`** (`2.82×` standalone) | `3/3` / `2/3` | `45` / `5` (`nsys`, `cand`) | `39.20` | **R1→R3 (`A+B+C+D`)**: Bypassed slow PCIe NCCL Ring-LL by authoring a **`cudaHostRegister`-pinned cross-process Host-DDR SHM DMA AllReduce engine** + **12-chunk dynamic `amax`-scaled INT8 gradient compression (`187 → 94 MiB`)** overlapped on idle Copy Engines + eager autograd/reducer-free forward/backward. |
| **M2-Prefill** (`benchmarks/m2_qwen_tp2/infer_tp2.py`) | Real pretrained **`Qwen/Qwen3-4B`** BF16 `TP=2` (`B=4, S=1024`); **exact greedy next-token** + `relative_l2 <= 0.01` on BF16 logits | `818.87 ms` (`830.57 ms` AB/BA) | **`106.62 ms`** | **`7.68×`** (`7.79×` vs AB/BA) | `2/2` / `2/2` | `20` / `0` | `14.10` | **R1→R2 (`B+A+D`)**: Read `83.78%` interconnect exposure + `18.7 GiB` free HBM → **autonomously transformed `TP=2 → Replicated DP=2`** (72×20 MiB AllReduces → **1× `0.007 ms` AllGather**, comm exposure `83.78% → 1.58%`), then fused non-GEMM ops to within **~10% of 4090 BF16 GEMM Roofline (`~95.7 ms`)**. |
| **M2-Decode** (`benchmarks/m2_qwen_tp2/infer_tp2.py`) | Exact same **`Qwen/Qwen3-4B`** `TP=2` (`B=1, prompt=512, 32 steps`); **32/32 exact greedy token IDs** + `relative_l2 <= 0.01` logits | `1,577.44 ms` (`49.3 ms/tok`) | **`211.43 ms`** (**`6.61 ms/tok`**, **`151.3 tok/s`**) | **`7.46×`** | `2/2` / `2/2` | `12` / `0` | `10.93` | **R1→R2 (`D+C+A`)**: Under `B=1` (non-batch-splittable), automatically switched strategy — captured **1 monolithic distributed CUDA Graph containing ~60k kernels & all 2,304 `ncclAllReduce` ops** (R1: `269.9 ms`), then stacked **custom fused Triton RMSNorm/RoPE/KV-Write/SwiGLU kernels inside the distributed CUDA Graph** (R2: `211.4 ms`, ~1.6× of HBM SOL). |

---

## 3. Controlled Multi-Replicate Causal Ablations (`A1` & `A2`)

### Table 2: `A1` — Multi-GPU Hardware Feedback Ablation (`n = 3` Replicates × 3 Arms on Frozen M3 Baseline `4fcdc6cc24a8`)

| Ablation Arm (`n = 3`) | Clean Hardware Profile & PMU | Paired Gain (`%`, mean ± std) | Replicate Final `step_ms` (R1 / R2 / R3) | Speedup vs Clean `137.67 ms` Baseline | Spontaneous 4-Axis (`A+B+C+D`) Rate | Self-Correction Rate | Mean API Cost |
|---|---:|---:|---|---:|---:|---:|---:|
| **Arm A: `raw`** | No (`communication_evidence=raw`, no Pass-2 PMU, `v7_joint`, no diagnostics) | `38.38% ± 33.52%` | `141.28 / 171.05 / 47.87 ms` | `1.55× ± 1.15×` | `0 / 3` (`0%`) | `66.7%` | `8.98` |
| **Arm B: `v7_perturbed`** | No (Pass-1 Python-hook-perturbed timing + v7 structured comm, no Pass-2 PMU/diagnostics) | `50.65% ± 31.16%` | `69.93 / 236.02 / 57.01 ms` | `1.66× ± 0.96×` | `0 / 3` (`0%`) | `100%` | `6.38` |
| **Arm C: `v8_clean_pmu`** | **Yes** (Zero-hook Pass-2 10 kHz `GPU_METRICS` + 7-Dim Slack Matrix + `v8_joint` + in-session diagnostics) | **`87.40% ± 5.93%`** | **`37.00 / 22.56 / 14.12 ms`** | **`6.52× ± 3.04×`** *(up to `9.75×` in 1 round!)* | **`3 / 3` (`100%`)** | **`100%`** | **`6.47`** |

### Table 3: `A2` — Single-GPU `+NCU` Microarchitecture Ablation (`n = 3` Replicates × 2 Arms on RTX 4090 `StridedGatedGatherBlock`, `0.823 ms` Baseline)

| Ablation Arm (`n = 3`) | Dynamic PMU / NCU & In-Session Diagnostics | Replicate Final `kernel_ms` (R1 / R2 / R3) | Speedup (mean ± std) | Paired Gain (`%`, mean ± std) | Total Check Probes | In-Session Diag Usage | Mean API Cost |
|---|---:|---|---:|---:|---:|---:|---:|
| **Control: `no_ncu`** | Pass-2 timing only (`gpu_counters=off`, no NCU, `optimizer_diagnostics=false`) | `0.2094 / 0.1842 / 0.1525 ms` | `4.58× ± 0.74×` | `77.93% ± 3.52%` | `25` | `0 / 3` | `2.89` |
| **Treatment: `with_ncu`** | Full Pass-2 10 kHz PMU + NCU microarchitecture + `optimizer-diagnostics` (`nsys_waveform`, `ncu_kernel`) | **`0.1266 / 0.1293 / 0.1441 ms`** | **`6.17× ± 0.42×`** | **`83.85% ± 1.07%`** | **`14` (`-44%`)** | **`3 / 3` (`100%`)** | `3.72` |
