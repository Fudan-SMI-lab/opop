# Independent generic development: explicit project collection retrieval API

Implement one additive framework API in the supported current source. This is static code generation followed by one external fixed regression execution, not an optimization contest. Evidence is issue-informed, not unaided discovery. No historical workload, model, adapter, trace, failed-feature implementation, reviewer algorithm or benchmark is relevant.

## Input and output boundary

Read delivered inputs/current/src/kernel_optimizer/agents/runtime.py, inputs/current/src/kernel_optimizer/project/runtime_config.py, delivered current tests, inputs/evidence.json, inputs/task.json and inputs/worker-environment.json as needed. Full public runtime source is supplied to preserve unrelated bytes; historical comments are not new target evidence. Never read private provider/config/auth bodies, histories, older sessions/snapshots/caches/task roots or unrelated temporary sources. No tensor references are needed. Inputs are immutable.

Produce exactly FOUR nonempty UTF-8 outputs:
- src/kernel_optimizer/agents/runtime.py
- src/kernel_optimizer/agents/project_list_contract.md
- tests/test_v7_project_list.py
- change.json

The runtime file is the complete delivered module plus ONLY the new method and narrow adjacent documentation. No imports change: Any is already imported. Every old definition/import/default/caller, including accepted abort_checked, old abort/_abort_and_close, SID validation, HTTP reuse, watchdog, constructor, usage and permission policy, stays literally unchanged. Do not edit existing tests/configs/prompts/wiring/workers/evaluators/storage/snapshot/materialization/codec/reference-store infrastructure. change.json contains six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Describe implemented code/tests without claiming generation executed them or inventing results.

## Exact additive capability

The supported OpencodeClient has no public project collection retrieval method. Official OpenCode documents GET /project. Add:

OpencodeClient.list_projects(self) -> Any

Required sequence: ONE self._http.get("/project") with the literal URL as sole positional argument and NO keyword arguments; save the response. Call ORIGINAL response.raise_for_status() ONCE with no arguments and ignore its return. Then call ORIGINAL response.json() ONCE with no arguments; return the SAME decoded object, without inspecting or copying it. Do not chain through the status return. Do not inspect its truthiness, length, repr, attributes or compare it. Do not inspect/filter/validate/convert/normalize decoded output: empty lists, scalars, None and mappings keep identity in controlled units. Documented Project[] is background, not a runtime schema guarantee.

Failed GET stops status and JSON; failed status stops JSON; failed JSON has no returned value. Every original exception instance, independent preset cause, ordinary context and BaseException propagates without catch/wrap/suppress/retry/fallback/cause mutation. Signature is self only: no project_id, directory, worktree, filter, params or other argument. No input coercion, URL construction/encoding, project selection/change/creation/deletion, directory/file access, Git command, session/history retrieval, polling, liveness interpretation, pagination, caching, new client, close, extra I/O, caller migration or flag. Existing transport timeout/header/auth/environment/redirect/permission/abort policy stays unchanged.

This explicit project collection resource is distinct from closed current-project/session readers and filesystem root mechanisms, not a repair or substitute. No actual project/session/history/provider query or Codex agent spawning during validation. Full HTTPbody/decodedobject memory remains. No provider compatibility, real project state, completeness/stable ordering, immutability, atomic snapshot, security, universal cleanup, bounded RSS/time, token/cost, whole-task or GPU performance guarantee.

Official background paraphrase only: https://opencode.ai/docs/server/#project documents GET /project returning Project[]. https://www.python-httpx.org/quickstart/#response-status-codes describes non-2xx status errors and successful response return. https://www.python-httpx.org/advanced/transports/#mock-transports describes test-owned predetermined responses without realnetwork. Do not browse/probe/import interfaces during generation.

## STATIC ONLY generation and fixed execution

Allowed generation: text reads/writes, in-memory source assembly, ast.parse/compile without execution. No pytest/CLI/framework imports (including path/version inspection), third-party imports/interface inspection, copied GET/status/JSON/contextmanager experiments, descriptor/clock/process/thread/lock probes, childAgent/network/worker/model/Torch/CUDA/PG/profiler/benchmark, path overlays, sys.path/sys.modules/__file__ hacks, dependency/install changes or py_compile. No extra checker, patcher, assembly-snippet or /tmp script files, no /dev/null experiment. Only four output files may be created/edited. Preserve real tool errors. Static typo corrections before delivery are allowed; no repair/retest after external execution.

The helper runs original ONCE and revision ONCE only if original passed, 600s per suite. Fixed six files: test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py. Revision adds this new test file to the same six. Per-label TMP/reference paths and native per-RunStore CAS are isolated; shared artifact env and all new flags start unset. No old campaign suites, extra arms, retries or GPU budget. The required native test below MUST be implemented in your test file; the helper will not supply it.

## In-process tests

Exercise actual list_projects with explicit OpencodeClient.__new__ constructor bypass and narrow instance-owned HTTP/response doubles only. Set the test-owned _http binding; acknowledge bypass. No global httpx/stdlib/builtin/env patches, copied algorithms/AST execution or actual FS/process/lock/network/GPU experiments. Do not invoke old framework APIs.

Verify one GET with the complete direct URL, no other args/kwargs, then noarg status, then noarg JSON on the ORIGINAL response, in exact order/counts. Status-return sentinel must be hostile to bool/len/repr/comparison/attribute/JSON inspection and safely ignored. JSON output must be returned by identity, including None, booleans, numeric/string values, empty/nonempty lists, dicts and a hostile opaque object; never inspect it in the method. Verify noarg API signature/call and unchanged instance attributes; there is no session-ID interpolation. Use independent saved preset causes for GET/status/JSON errors, active-handler ordinary contexts where relevant, and catchable BaseException cases. Assert later stages do not run after failure. Keep every claim bounded to actual checks. Static preservation may compare actual module bytes/AST without executing extracted code; all old definitions must remain literal.

## Required ONE native CPU child / ONE actual API call

Parent creates a fresh owned fixture root with response.json containing EXACT these ASCII JSON bytes plus the indicated trailing newline (the backslash-u sequence is literal JSON text):

```python
b'[{"id":"project-a","worktree":"/owned/\\u9879\\u76ee A","vcs":"git","time":{"created":1,"updated":2},"sandboxes":["/owned/a"]},{"id":"project-b","worktree":"/owned/b","vcs":"git","time":{"created":3,"updated":4},"sandboxes":[]}]\n'
```

All values are fictional owned fixtures, not provider project/session/history data. Expected decoded value is a list of two ordinary ordered dicts. First: id project-a; worktree /owned/ followed by Unicode U+9879 U+76EE then space A; vcs git; time ordinary dict created integer1 then updated integer2; sandboxes ordinary list containing /owned/a. Second: id project-b; worktree /owned/b; vcs git; time created integer3 then updated integer4; sandboxes empty ordinary list. Both outer key orders id,worktree,vcs,time,sandboxes; nested time key orders created,updated; list order as declared. Worktree/sandbox strings are fictional and MUST NOT be accessed, and vcs is only a string, not an instruction to run Git. Independent literal expected values only, no second parser/framework oracle. Evidence is OUTSIDE the fixture root. Child reads the parent's owned response.json bytes once and supplies those actual bytes to MockTransport; do not replace them with a separate embedded fixture. This finite owned decoding does not prove remote Project[] schema, actual project state or collection completeness.

Spawn EXACTLY ONE fresh Linux CPU child using /root/autodl-tmp/dev-venv/bin/python, no fallback. Normal revision src is first in PYTHONPATH (revision root may follow), CUDA_VISIBLE_DEVICES empty. No source/path/module overlay or sys.path/sys.modules/__file__ manipulation. Child imports actual revised runtime normally. EXPLICIT OpencodeClient.__new__ bypass; ONE real httpx.Client(base_url='http://mock.invalid', trust_env=False, finite test-owned timeout) plus ONE real httpx.MockTransport(handler), assigned to _http. Handler receives ONE real Request and returns ONE real Response200 with owned fixture bytes and Content-Type application/json. Never substitute API/response.json/raise_for_status or global HTTPX. No network/provider/history/model action.

Increment attempt immediately before EXACTLY ONE actual instance.list_projects() call. Only that API's response.json decodes the fixture; no extra parse oracle, second call, native error arm, old API or retry. Record returned presence separately from value, full actual list/dict/nested-list values, list/key ordering, recursive concrete types/modules, actual empty positional/keyword call arguments, attempt count, handler count, bypass fact, and unexpected errors with actual class/module/message/structured args/cause/context. Native object identity across an unobserved decoder cannot be independently asserted; record that limitation, while identity is directly tested with unit doubles.

Retain full actual HTTPX Request method, URL, raw path/query, ordered raw headers and empty body bytes/base64/hex/SHA; full Response status/ordered headers/complete fixture bytes. Keep references to actual handler Request/Response so response.request identity can be observed AFTER the real client attaches it, with unknown facts explicit if unavailable; do not invent identity. Record exact imported module path/full bytes SHA/import root, sys.executable/sys.argv/PID/PPID/Python/sys.platform/HTTPX version.

Test-owned client closes in its own finally even on call/recording failure; actual is_closed before/after and close errors are recorded BEFORE initial outcome/assertions. This is test resource ownership, not framework cleanup. Child needs encompassing partial-state finally around setup/import/input/client/API/observations, preserving primary/report/cleanup separately. Persist complete initial outcome ONCE before any semantic assertions, never overwrite it with positive summaries; separate verification record follows. Reporting/verification failure must be nonzero. Keep missing facts unknown, no guessed modules or fabricated booleans. Error serialization must not silently erase primary or prevent remaining cleanup. Normal successful SystemExit must not become an error. JSON-safe base64/hex encodes raw bytes, not bytes objects in json.dump. Child code is written during generation and executed only externally.

Parent retains full fixture UTF8/base64/hex/SHA and lstat dev/inode/nlink/full mode/size/mtime_ns BEFORE and AFTER excluding atime; full ordered owned root/directory/file inventory includes root/dir stats and complete file bytes. Preserve actual changes, do not replace evidence with equality booleans. No shared files or deletion.

Parent records full revision src/kernel_optimizer package .py/.md inventory BEFORE and AFTER: sorted package-relative paths (agents/runtime.py, not kernel_optimizer/agents/runtime.py), size and SHA. Aggregate SHA256 feeds relativePathUTF8 + NUL + raw32-byte digest in sorted order. Both full inventories and aggregate persist. No framework_source API, extra framework call or source-stats claim when only hashes/sizes exist. Imported module SHA must match actual inventory.

Ownership starts at FIRST stdout/stderr FILE open inside try/finally, including second-open/raw-fd-handoff failure. FILE logs, full child script bytes and launch argv retained. Immediately after Popen write proc.pid (actual CHILD PID) to a SEPARATE file before waits/assertions; parent PID separately. PID-write failure enters cleanup. Each wait bounded. On any BaseException ownership exit, attempt terminate/bounded wait then kill/bounded wait as needed; one signal/format/report error must not skip remaining cleanup. Actual returncode/wait/reap mode and emergency facts remain separate; never invent reapedTrue. No deleting evidence/source.

Parent enclosing partial finally captures after-fixture/source and initial primary/report/cleanup evidence BEFORE semantic assertions even when child fails or records are missing. Report failure fails the test; no positive summary overwrite. Assert against persisted actual values; child sys.argv normally equals launch argv without interpreter. Retain complete FILE logs, distinguish ordinary versus emergency cleanup, and do not claim universal bounded work from finite waits. One MockTransport200 list proves only this finite owned case, not remote schema/completeness/security/Windows/cleanup/RSS/performance.

## Delivery

After all four outputs exist, return requested summary only. Explain the explicit resource retrieval, same decoded-object return, literal old code preservation, no automatic caller change, native MockTransport limits and rollback of only new method/contract/test. Do not claim generation ran tests or the helper provides omitted native code. All old failed/accepted features stay closed and frozen baselines stay unchanged. No automatic application.
