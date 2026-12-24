# KernelCompass v8 Architecture, Agent Design & ICML 2027 Roadmap

> **Locked Strategic Baseline (2026-12-24)**:
> 1. **Method Scope Boundary**: Keep this ICML 2027 resubmission unified under **Resource-Space Supply/Slack Alignment + Frozen Task Contract** (extending single-GPU capacity bounds with dynamic PMU waveforms, multi-GPU interconnect/critical-path accounting, and Host DDR awareness, preserving 100% of existing single-GPU Table 1 / L2:32 / Qwen3-4B results). Reserve abductive observation code synthesis, active data-compressibility / conflict ($I_{AB}$) counterfactual interventions $do(z)$, and cross-repo mechanism memory (PhD Proposal §4.3–4.4) for the next standalone top-venue paper.
> 2. **Multi-GPU Real-Agent Suite ("3+1") + Targeted Single-GPU `+NCU` Ablation**:
>    - **M1**: Distributed Training (PyTorch GPT-2 / Transformer `2×4090` DDP)
>    - **M2**: Multi-GPU LLM Inference with Multi-Objective Contrast (Qwen3.5-2B/4B native TP2: Prefill vs. Cached Decode)
>    - **M3**: True PCIe Bandwidth-Wall Workload (2-GPU 3D Halo Exchange / ≥16 MiB transfer with held-out multi-input `task_metric` quality gate)
>    - **A1**: Controlled 3-Replicate Multi-GPU Real-Agent Feedback Ablation (`Raw` vs. `v7-Perturbed` vs. `v8-Clean-PMU`)
>    - **A2**: Targeted 3-Replicate Single-GPU `+NCU` Real-Agent Ablation (1–2 non-capacity-bound ops addressing R1/R2)
> 3. **Hardware & Runtime**: Primary execution on dedicated `2×RTX 4090` PCIe 4.0 KVM VM (`RmProfilingAdminOnly=0`, non-root `ncu 2025.1.0` + `nsys` 10kHz `GPU_METRICS`). Base LLM model stays **`GLM-5.3-max`** via OpenCode for paper-wide single-model consistency. PCIe vs. NVLink cross-interconnect contrast deferred as an optional follow-up.
> 4. **Target & Delivery**: **ICML 2027** target; deliver working, real-agent-verified **`v8`** within **1 week (7 days)** in isolated worktree `v8` (branch `v8` tracking `origin/v8`, leaving `v7` untouched).
>
> **Iron Rule**: The framework is strictly **Agent-centric** — every optimization, diagnostic plan, mechanism revision, and ablation must be executed end-to-end by **real LLM Agents** with zero benchmark/model/algorithm hardcoding.

---

## 1. Root-Cause Audit: 7 Agent-Layer Gaps in `v7`

| Observed `v7` Agent Failure | Agent-Layer Root Cause in `v7` | General `v8` Fix (Zero Hardcoding) |
|---|---|---|
| **1. Split `staged` roles freeze bad boundaries** | `config.py` defaults `optimization_mode="staged"` and leaves `optimizer_evidence_access`, `evaluator_check`, `candidate_target_contract` off. | Promote **Single-Session Joint Optimizer (`v8_joint`)** + indexed evidence + target/evaluator contracts into a cohesive `v8` default profile (legacy defaults remain backward-compatible). |
| **2. Agent sees scalar regression but cannot diagnose WHY** | `config.py` declares `optimizer_diagnostics: bool = False`, but `joint_optimizer.py` never wires it! | Wire **`optimizer-diagnostics`** inside `joint_optimizer.py` (bounded ≤2 leased probes/session: `nsys_waveform`, `ncu_kernel`, `candidate_diagnostics`; exploratory only, never acceptance). |
| **3. Polluted profiler perception & 1000× unit hallucinations** | Pass-1 `TorchDispatchMode` hooks inflate timings (`243ms → 3342ms`) and pollute `groups.json` / `call-resources.json`; `search.py::resource_feedback()` re-runs dirty Pass-1 `profile`; mixed `ns`/`us`/`ms` units + 100MB dumps + 1600 unmatched CUDA Graph kernels. | Decouple **Pass 1 (structure only, no timings)** from **Pass 2 (zero-Python-hook `nsys` + 10kHz `GPU_METRICS`)**; deliver `<20 KB` unit-normalized `hardware-profile.json` (`ms`/`MiB`/`GiB`/`GB/s`/`%`) + `evidence_access` CLI; clean Pass-2 delta feedback; test `NCCL_PROFILER_PLUGIN` for CUDA Graph visibility. |
| **4. Literal prompt wording causes self-censorship of legal internal compression** | `v7_joint.md` says *"dtype ... are frozen"*, deterring internal low-precision encoding/quantization + error compensation. | `v8_joint.md` separates **frozen external contract** (I/O dtype/shape, workload, global math policy, quality gate) from **open internal representation/encoding/compression + error compensation**. |
| **5. Hardcoded `collection-planner` prompt & no microarchitecture microscope** | `search.py::plan_collectors()` hardcodes prompt inline, reads dirty Pass-1 `observations.json`, and lacks `ncu_kernel` / clean `GPU_METRICS`. | Versioned `prompts/collection_planner/v8.md`; feeds clean Pass-2 overview + probed hardware capabilities; registers on-demand `ncu_kernel` (generic NCU sections + `cuobjdump` fallback). |
| **6. Incomplete cross-resource world model & LLM mode collapse** | Hardware capabilities buried in raw JSON; missing HBM free capacity & Host DDR visibility; single-shot greedy LLM defaults to safe L1 idioms and avoids bold compositional rewrites. | Top-level **7-Dim Resource Balance & Slack Matrix** + **4-Axis Conservation-Law Reasoning** + **Pre-Code Multi-Axis Hypothesis Portfolio** + **Cross-Round Anti-Repetition Mechanism Ledger** + `RevisionStore` exploratory branching (`publish=False`). |
| **7. No fair generalization contract for adaptive / learned codecs** | `evaluation.py::compare()` only supports single-fixture `assert_close`; fitting a neural codec on 1 test fixture risks memorization/overfitting and lacks `setup_time_ms` amortization reporting. | Add general declarative **`task_metric` quality modes** (`nrmse`, `relative_l2`, `max_abs_error`, `nll_delta`) + optional **calibration vs. held-out multi-input validation** + transparent `setup_time_ms` accounting. |

---

## 2. Agent-Centric `v8` Architecture

### 2.1 Multi-Role Real-Agent Loop
1. **`project-intake` Agent**: Compiles repo + goal into frozen `ProjectRequest` (external interface frozen; `tensor_exact` or declarative `task_metric` + optional held-out validation inputs).
2. **`project-evaluator` & `project-readiness` Agent**: Generates 6-function `opop_adapter.py` + `understanding.json`, self-verifies via leased `evaluator-check`, passes independent original + negative controls.
3. **`collection-planner` Agent** (`prompts/collection_planner/v8.md`): Reads clean Pass-2 hardware overview + probed capabilities (`RmProfilingAdminOnly`, `nsys`, `ncu`, `p2p`, `nvlink`, `symmetric_memory`), selects targeted collectors (`ncu_kernel`, `collective_calibration`, `nccl_tuning`, `python_runtime`).
4. **`optimizer` Joint Agent (`v8_joint`)**: Single coherent session authoring `selection.json + candidate.py + proposal.json` with 3 sandboxed tools:
   - **Tool 1 (`evidence_access`)**: Queries full calls/groups/traces on demand while reading a `<20 KB` unit-normalized `hardware-profile.json`.
   - **Tool 2 (`optimizer-check`)**: Leased `quality` and exploratory AB/BA `paired` checks on current saved draft bytes.
   - **Tool 3 (`optimizer-diagnostics`)**: Bounded (≤2/session) leased draft hardware probes (`nsys_waveform` diff vs parent, `ncu_kernel` on newly written Triton/CUDA kernels, `candidate_diagnostics`) so the same session sees *physically why* a draft failed or regressed and revises its mechanism before submission.

### 2.2 Full-Hierarchy 7-Dim Resource Balance & Slack Matrix
For every critical phase and every rank, `hardware-profile.json` exposes a uniform **Hardware Feasibility Card** (`p2p`, `nvlink`, `symmetric_memory`, `pmu_available`, `ncu_available`, `wire_bw_gbps`, `compute_tflops`) plus a **7-Dimension Resource Balance & Slack Matrix** (all units standardized to `ms`, `MiB`, `GiB`, `GB/s`, `%`):
1. **Tensor Core Compute** (`% active`, peak TFLOPS headroom)
2. **SIMT / SM Compute** (`SMs Active %`, unallocated warps %)
3. **HBM Bandwidth** (`DRAM R/W %`, peak GB/s)
4. **HBM Capacity** (`peak allocated / free GiB`)
5. **Interconnect (PCIe / NVLink)** (`TX/RX %`, effective GB/s, `T_wire_est` vs `T_exec = min_r d_r` vs `T_wait = d_r - min d`, Critical-Path Exposure %)
6. **Copy Engine & Host / Sync Wait** (`CE %`, launch gaps, `T_wait`)
7. **Host DDR & CPU** (`used / free DDR GiB`, measured `Pinned H2D/D2H GB/s`, `CPU %`)

#### Unified Memory-Compute-Interconnect Hierarchy (DDR / PCIe / NVMe SSD)
- **Unified Abstraction**: KernelCompass operates over the full hardware hierarchy:
  `Registers/SRAM <-> GPU HBM <-> PCIe/NVLink <-> Host DDR <-> NVMe SSD`, paired with `{Tensor, SIMT, Copy Engine, CPU}`.
- **DDR vs. PCIe Physical Reality**: On discrete GPU servers, Host DDR sits behind PCIe (so GPU0→GPU1 via SHM traverses PCIe twice and does not bypass PCIe). However, DDR-vs-PCIe is a genuine optimization lever via: (a) keeping high-volume/low-compute states (e.g., ZeRO-Offload optimizer states, sparse embeddings/reductions) in fast ~200 GB/s CPU+DDR and only sending compact tensors over 26 GB/s PCIe; (b) NUMA-local pinned DDR double-buffering & async Copy Engine prefetching; (c) avoiding DDR bandwidth saturation under high multi-GPU aggregate PCIe traffic. **`v8` directly observes Dimension 7 (Host DDR + CPU + H2D/D2H) in the Slack Matrix.**
- **KV-Cache Offloading to DDR / NVMe SSD (e.g., Mooncake, LMCache, CacheGen)**: Directly isomorphic to our paradigm — trading abundant DDR/SSD capacity + I/O bandwidth (+ optional GPU compression) to relieve scarce HBM capacity and expensive Prefill compute. **`v8` focuses Week 1 cleanly on GPU + PCIe + Host DDR** (no full disk-serving harness during the 7-day sprint), while documenting this natural extension to NVMe SSD tiering in the paper's Method/Discussion and future work.

### 2.3 Solving "Sees Everything, Still Misses Compositional Cross-Resource Ideas" (Anti-Mode-Collapse)
Having 100% clean profiling does NOT automatically prevent LLM conservative mode collapse or risk-averse self-censorship. `v8` solves this with **4 completely general, zero-hardcoding mechanisms**:

1. **4 Universal Conservation-Law Resource-Substitution Axes** (structured reasoning in `v8_joint.md` & `proposal.json` — physics, never specific algorithms):
   - **Axis A — Eliminate / Compress via Surplus Compute (`Compute -> BW/Mem`)**: fused quantization, structured or nonlinear neural encoder-decoder + error compensation, sparsity, or local recomputation/rematerialization to shrink bottleneck bytes.
   - **Axis B — Shift across Memory Tiers or Peer Devices (`Tier/Device Shift`)**: replicate/cache state in free HBM to eliminate `AllGather`, keep bloated low-compute ops in CPU+Host DDR, pinned DDR prefetch, or rebalance load from a saturated GPU to an idle peer GPU.
   - **Axis C — Hide Latency via Parallel Engines (`Temporal Overlap`)**: multi-stream + events, independent Copy Engine, chunked pipelining, or L3 device-initiated kernel fusion (`SymmetricMemory`) when `p2p=True`/NVLink is probed.
   - **Axis D — Amortize Fragmentation & Dispatch Tax (`Amortization`)**: collective coalescing, operator fusion, contiguous layouts, CUDA Graph capture.
2. **Pre-Code Multi-Axis Hypothesis Portfolio + Cross-Round Anti-Repetition Ledger**:
   - Before writing `candidate.py`, the Agent enumerates **2–3 candidate mechanisms spanning distinct axes**, each with a **quantitative back-of-the-envelope net cost-exchange budget** against the 7-Dim Slack Matrix, then picks the highest-ceiling (or unexplored-axis) mechanism — explicitly welcoming orthogonal combinations across axes.
   - Across rounds, `feedback.py` maintains a **Mechanism & Hardware Delta Ledger** recording which axes have been tried/exhausted and clean Pass-2 before/after hardware deltas (`ΔJ, ΔT_exec, ΔT_wait, ΔPCIe%, ΔSM%, ΔDRAM%`), discouraging blind repetition on an exhausted axis and leveraging `RevisionStore`'s native `publish=False` exploratory branching when comparing distinct mechanisms.
3. **Fail-Fast In-Session Verification & Hardware Diagnosis (`optimizer-check` + `optimizer-diagnostics`)**:
   - Lowers the implementation-risk barrier for bold ideas (e.g., neural/quantized codecs or fused Triton kernels): the Agent verifies feasibility/error quickly, inspects slow drafts via `ncu_kernel` or `nsys_waveform`, fuses/overlaps them in-session, or falsifies fast and pivots cleanly.
4. **Cross-Round Residual-Bottleneck Compositional Stacking**:
   - After an accepted revision commits (e.g., Round 1 eliminates `T_wait` via Axis C), `search.py` refreshes the clean Pass-2 7-Dim Slack Matrix on the new revision. Round 2 immediately sees the exposed **residual bottleneck** (e.g., pure `PCIe 92%` + `Tensor 7%`) and naturally composes an orthogonal mechanism on top via `requires` or joint replacement.

*(Future frontier reserved for Paper 2 / PhD Proposal §4.3–4.4: active compressibility/spectrum probing, counterfactual conflict $I_{AB}$ measurement, and cross-repo Retrieval-Augmented Mechanism Memory.)*

---

## 3. Real-Agent Experimental Protocol & ICML 2027 Metrics

- **100% Real-Agent Execution**: Every result in M1, M2, M3, A1 (3 arms × 3 replicates = 9 full runs), and A2 (2 arms × 3 replicates = 6 runs) is produced end-to-end by real `GLM-5.3-max` agents via OpenCode under strict independent AB/BA + MAD + quality + coverage acceptance (zero hand-edited candidates, zero algorithm hints).
- **Mandatory ICML 2027 Agent Metrics** (auto-logged per run):
  1. Valid Candidate Rate (quality + coverage + contract pass rate)
  2. Bottleneck Targeting Accuracy (selected groups/calls overlapping true zero-hook critical path Top-K)
  3. In-Session Self-Correction Rate (drafts revised via `optimizer-check` / `optimizer-diagnostics` that recover to positive gain)
  4. Cross-Round Mechanism Pivot & Composition Rate (axis transitions and multi-round `requires` stacking)
  5. Agent Overhead Accounting (LLM requests, reasoning/output tokens, tool calls, wall-clock cost per accepted candidate)

---

## 4. Concrete 7-Day Sprint Plan (Hybrid: Local Authoring in `v8` + Live `2×4090` Verification)

- **Day 1 — Pass 1/Pass 2 Decoupling + Generalized Calibration + VM Tooling**:
  Sync `v8` editable install & OpenCode (`GLM-5.3-max`) to `2×4090` VM; strip hooked timings from `discovery.py`; remove per-submodule Python NVTX hooks in `nsys.py` and auto-enable 10kHz `GPU_METRICS` when `RmProfilingAdminOnly=0`; generalize `calibration.py` (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Send/Recv`, `H2D/D2H`).
- **Day 2 — 7-Dim `hardware_profile.py` + `ncu_kernel` + CUDA Graph Visibility**:
  Build offline SQLite `GPU_METRICS` aligner, Min-Rank `T_wait`/`T_exec` vs `T_wire_est` splitter, lightweight critical-path DAG, 7-Dim Slack Matrix (incl. HBM free GiB + Host DDR/CPU/H2D-D2H), `<20 KB` unit-normalized JSON; implement `ncu.py` + `ncu_kernel` collector (generic NCU sections + `cuobjdump` fallback); verify `NCCL_PROFILER_PLUGIN` on CUDA Graphs.
- **Day 3 — Agent Loop Upgrade + 4-Axis Anti-Collapse + Generalization Quality Gate**:
  Wire `optimizer_diagnostics.py` into `joint_optimizer.py` (≤2 probes/session); upgrade `feedback.py` & `search.py::resource_feedback()` to clean Pass-2 hardware deltas + tried-axis ledger + post-commit residual refresh; add `prompts/optimizer/v8_joint.md` (4-Axis + Hypothesis Portfolio + precision boundary) & `prompts/collection_planner/v8.md`; add declarative `task_metric` + held-out multi-input validation + `setup_time_ms` logging in `request.py`/`evaluation.py`.
- **Day 4 — First Full Real-Agent End-to-End Smoke on `2×4090`**:
  Verify OpenCode + `GLM-5.3-max` live calls on VM; run full Intake/Evaluator → Collection-Planner → `v8_joint` (`evidence_access` + `optimizer-check` + `optimizer-diagnostics`) → independent AB/BA → residual refresh smoke; fix any general friction.
- **Day 5 — M1 (DDP) & M3 (3D Halo / PCIe Bandwidth-Wall) Real-Agent Runs**:
  Clean zero-hint task workspaces for M1 and M3 (with held-out multi-init `task_metric`); run multi-round real agents; observe 7-Dim Slack Matrix + 4-Axis Portfolio behavior on M3; fix only general framework issues.
- **Day 6 — M2 (Qwen3.5-2B TP2 Prefill vs. Cached Decode) Real-Agent Runs**:
  Clean multi-objective task workspaces for M2; verify CUDA Graph visibility and real-agent strategy divergence across objectives; fix any general binding/diagnostic issues.
- **Day 7 — 3-Arm Ablation Pipeline Smoke & `v8.0` Freeze**:
  Verify automated 3-Arm ablation runner (`Raw` vs `v7-Perturbed` vs `v8-Clean-PMU`), finalize unit tests + ICML Agent metrics aggregator script, commit & push `v8.0` baseline ready for full 3-replicate ICML 2027 batch execution.
