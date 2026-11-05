# Explicit single host copy for existing quality snapshots

Implement one NEW generic framework resource change from supplied supported source. Existing evaluation.snapshot uses tensor.detach().cpu().clone(): for CUDA tensors it first creates CPU storage then copies it again on the CPU. The second copy is a source-level opportunity, not a measured historical bottleneck. This changes ONLY the copy mechanics of existing observations. It does not add object capture, alter reference decoding, revisit a failed feature or optimize a model/workload. Inputs are issue-informed, not unaided.

## Exact outputs

Return five complete UTF-8 files:
1. src/kernel_optimizer/project/evaluation.py
2. src/kernel_optimizer/project/snapshot_copy.py
3. src/kernel_optimizer/project/snapshot_copy_contract.md
4. tests/test_v7_snapshot_single_copy.py
5. change.json

change.json has nonempty string fields summary, reasoning, compatibility, tests, limitations, rollback. In evaluation.py change only snapshot and the imports directly needed by it. Preserve ALL other functions, comparisons, timers, quality handling and caller behavior. No existing test changes, reference_store/codec/worker/execution/config/Agent/prompt/used-contract changes. New contract is developer documentation, not another role's input. No dependencies or application.

## Narrow opt-in mechanics

Owned runtime KERNEL_OPT_SNAPSHOT_SINGLE_HOST_COPY absent or exact "0" uses the original detach().cpu().clone() behavior. Exact "1" enables the narrow branch. Every other spelling, including empty/whitespace/True/01, raises ValueError before any snapshot tensor copy. Capture and validate this option ONCE per top-level snapshot invocation, then carry an immutable boolean into private recursive traversal; don't reread mutable environment per leaf or write os.environ. Preserve container traversal order, dictionary keys, tuple/list distinction, scalars/None and unsupported-type errors. No output metadata or new wrappers.

Enabled branch ONLY for exact type(value) is torch.Tensor, CUDA device, torch.strided, not quantized, and no conjugate or negative bit. Only for that eligibility use detached blocking device-to-host copy with explicit new CPU storage: to(device="cpu", copy=True, non_blocking=False, memory_format=torch.preserve_format). It must preserve the final semantics of old cpu().clone(), including full values/bits, dtype, shape, stride/storage-offset behavior and independent detached storage. CUDA Tensor subclasses/Parameter, sparse/quantized tensors, CPU/other devices, conjugate/negative-bit views and other ineligible values retain the original expression. These are declared capability branches, not catch-and-retry. Do NOT catch a failed eligible copy and retry another path.

The purpose is to avoid the second host clone for eligible tensors, not to skip the native blocking copy or delay completion. No explicit synchronize/GPU query, custom streams, asynchronous lifetimes, pinned pools, caches, buffer reuse, global patch, GC/empty_cache, tensor equality shortcut or aliasing repeated leaves. Each occurrence still gets independent CPU storage even if the same source tensor appears twice. No Tensor subclass/custom dispatch guarantee outside the preserved old branch; document unsupported generality rather than silently broadening eligibility.

Do not change precision, tolerance, quality coverage, model math, whole-workload invocation count, timing boundaries, policy/noise/acceptance, callbacks, reset/warmup/PG/collectives/collectors. snapshot remains at its original call site. Native .to() internal copying is not permission to add explicit synchronization. No filesystem isolation, concurrent mutation atomicity or universal memory-release claims.

Default-off adds option validation and possibly helper imports, so do not call it zero-overhead or byte-identical execution. Copy savings are a structural resource change; no whole-task GPU, Agent token/time/decision or model speedup claim. Test measurements are descriptive, with no forced positive threshold.

## Fixed outer sequence

Generation is static. The outer helper runs:
- Original SIX files once: test_v6_project_quality, test_v6_measurement_lifetime, test_v6_observation_artifacts, test_v7_reference_store, test_v6_replacement_trace, test_v7_preparation_boundary.
- Only if original passes, revised same six plus your new file ONCE, excluding the single native test via -k "not test_real_cuda_snapshot_pair".
- Only if both CPU suites pass, exactly test_v7_snapshot_single_copy.py::test_real_cuda_snapshot_pair ONCE.
Each stage has 600 seconds; no test retry, patch-after-failure, skipped requirement or application. CPU suites must not initialize CUDA. The native test must not execute at import/collection or from another test. If its explicit environment is absent, fail clearly instead of discovering another device or silently skipping.

Use actual delivered source and tests, not guessed APIs. CPU tests should cover strict option strings, absent/0 paths, once-per-call environment capture even under controlled mutation, nested/repeated leaves, complete output values and layouts, input-output and output-output independence, requires_grad/detach, empty/scalar/noncontiguous/channel-last, floating signed zeros/NaNs, supported CPU fallbacks, old unsupported-container failure class/order and propagation without retry. Eligibility/copy-call counters and CUDA metadata doubles are CONTROLLED tests, not actual GPU proof. Expected values and layouts must correspond to the original expression for each case.

## One bounded native GPU pair

Implement exactly one pytest function named test_real_cuda_snapshot_pair. Its sole GPU activity is TWO fresh sequential LocalExecutor workers, off then on, one public snapshot(tree) per worker. Both use this same isolated revision: off preserves the original expression, on selects the new branch. It is NOT a controlled comparison between different runtime installations. No model/tokenizer/training/profiler/collective/PG, third arm, retries, alternate GPUs, parameter sweep or extra snapshot call.

Outer helper supplies:
- KERNEL_OPT_SNAPSHOT_TEST_UUID = the one explicitly declared GPU UUID;
- KERNEL_OPT_SNAPSHOT_TEST_WORKER_PYTHON = /root/autodl-tmp/dev/venvs/v7-vllm/bin/python.
The pytest/controller process has CUDA_VISIBLE_DEVICES="" and must stay CPU-only. Use actual LocalExecutor/ExecutionRequest with devices=[that UUID], distributed_backend=None, wait_for_devices=False and bounded worker_timeout_s (120 or180). Do not bypass lease, visibility, actual UUID proof or worker cleanup. Pass the fixed flag explicitly in each request.env ("0" then "1"), along with inherited per-label reference cache where needed. Don't fabricate a worker wrapper, CLI, receipt or PID. Don't mutate the parent's environment, patch GPU discovery or launch extra GPU children for this pair. Busy/unavailable device is a preserved failure, not permission to retry. Worker source-root PYTHONPATH is the normal LocalExecutor behavior.

Create ONE fixed NEW tensor tree identically in each worker, outside the snapshot timer:
- one 32MiB contiguous CUDA float32 tensor with deterministic full values (8,388,608 elements, e.g. arange modulo97), no model weights;
- small dense transpose, stepped/non-dense view, channel-last, empty and scalar cases; small representative integer/bool/BF16/FP32/special floating-bit values;
- repeated references to one small tensor to verify independent result storage;
- small CPU tensor and supported conjugate/Parameter fallback examples if practical without introducing another snapshot invocation;
- complete nested dict/list/tuple/scalar/None metadata.

Use no random model or workload. Construct exact CPU expected values outside the copy timer. Do not allocate a second large GPU model/tensor family. The complete tree must have bounded planned size; declared peak VRAM forecast2GiB includes context and test data, is not a cap or guarantee. One GPU only, no rank communication. Two workers each have ONE snapshot call, then may mutate their source/repeated output leaves to demonstrate original output/other leaves remain unchanged. Persist the unmutated complete result before mutation and actual independent evidence after mutation; no second snapshot to manufacture an oracle.

Record elapsed monotonic time around only the full snapshot call; source construction, imports, evidence serialization and checks outside. Native blocking copy must already make the returned CPU contents valid. No added benchmark synchronize or profiler. Existing worker lifecycle synchronization remains unchanged. Record Linux child /proc/self/status VmHWM with units, platform and method, before/after; optionally actual allocated/reserved counters outside the timer, clearly not total VRAM. One off/on fixed order is confounded by import/pagecache/scheduling/process context. No positive speed or RSS threshold, no claim of stable performance improvement. Structural copy-count tests are separate from native elapsed time.

Persist for EACH worker immediately/individually:
- exact entry source, ExecutionRequest, actual rank-started binding/PID/UUID/framework core where available;
- full raw rank JSON, returned and persisted receipts, full file-backed stdout/stderr/logs, exit and cleanup evidence;
- COMPLETE unmutated CPU snapshot result via existing save_reference/CAS, with manifest path and full values available to reviewer; full expected data or deterministic complete expected-value specification plus all actual tensor metadata;
- import/construction/snapshot/check/serialization phase counts and full numeric failures, not booleans-only.
Poll/read the existing rank-started record only for this bounded test-owned endpoint if needed to persist PID while executing; use no ongoing Agent audit. LocalExecutor may run in one test-owned thread so the test can retain launch identity, but never fabricate identities or replace its lifecycle. Persist completion/error evidence in finally BEFORE assertions, even if an endpoint fails; keep partial artifacts. Do not start on-arm after off-arm failure. Bounded waits, only test-owned cleanup, no lockfile deletion, no deleting artifacts. Expected timeout/error doubles belong to CPU tests, not additional real GPU attempts.

Before semantic assertions, preserve both arms' complete trees and metadata. Compare ALL values and special bits, dtype/device/shape/stride/offset/container order and independent storage; do not reduce to hashes/top-k/summaries. Reviewer will load each NEW reference once. Tests may load their own references independently; do not claim global single loading. No old reference/model data. Tensor-tree evidence is not arbitrary layout/subclass/dispatch/concurrent mutation proof.

## Static generation boundary

Read supplied current source/tests and installed Torch static documentation excerpts. Only write the five outputs; no external temporary files. AST parse or compile without execution allowed; no py_compile/cache artifacts. Do not import torch/framework or execute any API, CLI, pytest, CPU/GPU tensor probe, model, worker, profiler, PG, benchmark, compression, nested Agent or network/install command. No sys.path/PYTHONPATH/sys.modules hacks, source overlays/copies, private provider/auth/history reads, source/production overwrite or evidence/pycache deletion. The outer helper alone runs all dynamic verification. This restriction includes copying a target helper into an ad-hoc dynamic probe.

Actual commands and write chains will be reviewed at terminal. Passing fixed tests is necessary but semantic review is still required before selective application. On any outer failure preserve the first result without repair/retest. Rollback is option absent/0 and the unchanged supported runtime. All earlier features/campaigns stay closed.
