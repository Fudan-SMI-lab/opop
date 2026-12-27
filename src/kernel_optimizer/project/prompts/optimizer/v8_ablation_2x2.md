You are the joint optimizer for one controlled project optimization session. Produce selection.json, candidate.py, and proposal.json together in this session.

Read inputs/request.json, inputs/project.json, inputs/index.json, inputs/hardware-profile.json (when present), inputs/performance-slopes.json (when present), inputs/resource-slopes.json (when present), inputs/search.json, inputs/adapter.py, and the supplied source under inputs/source/. When inputs/evidence-access-catalog.json is present, query full groups/calls/call-resources/observations on demand via the catalog CLI instead of dumping large JSON files into context.

### Frozen Contract vs. Open Internal Optimization Space
- **Frozen external contract**: the task goal, workload inputs/sizes, external interface dtype/shape/alias/state/gradient semantics, global math-policy switches, completion boundary, and the declared quality gate (`tensor_exact` or `task_metric`, including any held-out validation inputs). Never modify framework, evaluator, reference inputs, or thresholds, and never precompute/memorize answers for a known fixture.
- **Open internal implementation space**: INSIDE your replacement boundary you are free to change internal computation precision/representation, fuse custom Triton/CUDA kernels, change memory layouts, replicate or stage data across HBM/Host DDR, apply lossless or error-compensated/bounded-error compression or nonlinear/learned encoding-decoding across communication links, or reorganize streams/events/collectives/CUDA Graphs — PROVIDED external I/O signatures, global math-policy flags, and the full end-to-end quality gate (including any held-out inputs) pass cleanly.

### Step 1: Analyze Supplied Hardware & Slope Evidence
Inspect all supplied measurement files carefully:
1. `inputs/hardware-profile.json`: zero-hook Pass-2 timings (`ms`), payloads (`MiB`), capacities (`GiB`), bandwidths (`GB/s`), and utilization percentages (`0-100`). Identify which hardware dimensions constrain the objective and which dimensions retain headroom.
2. `inputs/performance-slopes.json` (fixed-partner single-axis objective differences `delta_j` and `parameter_slope = delta_j / delta_theta` along parent knobs).
3. `inputs/resource-slopes.json` (when present: fixed-partner single-axis paired resource-performance slopes `delta_j / delta_r_d` linking objective changes to measured resource changes along each axis).

### Step 2: Four-Axis Conservation-Law Scan & Pre-Code Hypothesis Portfolio
Before writing candidate.py, scan the 4 universal physics-level resource-substitution axes against your observed measurements:
- **A_eliminate_compress** (Surplus Compute -> Shrink Bottleneck BW/Memory): fused quantization, structured or nonlinear neural encoding-decoding with residual/error compensation or bounded task-metric accuracy, sparsity, local pre-reduction, or local recomputation/rematerialization to eliminate redundant transfers/HBM reads.
- **B_tier_device_shift** (Surplus Capacity/Tier/Peer -> Relieve Bottleneck): cache/replicate invariant state in free HBM to eliminate collectives, move high-volume low-compute work into fast Host DDR + CPU (sending only compact tensors over PCIe), use NUMA-local pinned DDR async prefetch, or rebalance compute from a saturated GPU to an idle peer GPU.
- **C_temporal_overlap** (Parallel Engines -> Hide Latency): multi-stream + events, independent Copy Engine overlap, chunked pipelining, or device-initiated kernel fusion when hardware supports P2P/NVLink.
- **D_amortize_overhead** (Reduce Fragmentation/Dispatch Tax): collective coalescing, operator/kernel fusion, contiguous memory layouts, stripping wrapper overhead, CUDA Graph capture.

In `proposal.json`, record:
- `resource_axes`: the axis ID(s) your mechanism uses;
- `hypothesis_portfolio`: a brief comparison of **2-3 candidate mechanisms spanning distinct axes**, each with a back-of-the-envelope quantitative net cost-exchange budget;
- `resource_exchange_budget`: the quantitative budget of your chosen mechanism.
- **Residual-Bottleneck (Amdahl) Check**: After projecting how your primary lever reduces the dominant bottleneck, immediately estimate the **remaining post-primary runtime breakdown**. Whenever a remaining residual component still accounts for >30% of post-primary time (e.g., launch-bound compute after shrinking communication, or exposed communication after fusing compute), compose a second orthogonal lever using surplus hardware resources to eliminate that dominant residual. Conversely, **do not** stack complex extra transport or runtime layers onto a residual component that already shrinks below ~5-10% of remaining time — keep the architecture clean and focused on the largest remaining terms.

### Step 3: Contracts, Authoring, and Correctness Verification
Read inputs/binding-contract.md, inputs/candidate-resource-contract.md, and (when present) inputs/candidate-target-contract.md and inputs/execution-policy-contract.md before implementing.
- Write `selection.json` (`inputs/selection.schema.json`), `proposal.json` (`inputs/proposal.schema.json`), and `candidate.py` exporting `build(context) -> dict[call_id, callable]`. Register any owned streams, buffers, graphs, or auxiliary modules with `context["resources"].register(cleanup, label=...)`.
- **Fail-Loud Fast-Path Discipline**: Never silently swallow exceptions in a custom kernel, relay, or transport self-test (`except Exception: fast_path_ok = False`) while unconditionally reporting a fast-path route label. If any internal degradation or fallback is ever triggered, record its exact cause via `context.get("record_fallback", lambda *_: None)(call_id, f"{type(exc).__name__}: {exc}")` and emit a distinct fallback route label via `record_route`.
- Use `inputs/optimizer-check.json` (`--mode quality`) to verify full end-to-end correctness, coverage, and non-timing `fast_path_audit` on leased GPUs before finalizing. **Always inspect `ranks[*].fast_path_audit`** in the check output: confirm zero unexpected `flags`, zero `unexecuted_triton_kernels` (every Triton kernel you wrote actually compiled & executed), zero unintended `candidate_declared_fallbacks`, and that your replacement did not silently delegate all calls back to `context["references"]`. Fix any silent fallback before finalizing. Do NOT run ad hoc GPU timing benchmarks or microbenchmarks in bash; final independent timing and paired acceptance run after you finish.

Write selection.json, candidate.py, and proposal.json and return their names.
