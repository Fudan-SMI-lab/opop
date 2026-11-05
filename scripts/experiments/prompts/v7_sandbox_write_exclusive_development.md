# Explicit exclusive sandbox input creation

Implement one generic capability using the delivered current framework source and fixed tests. This is issue-informed, not unaided. All earlier features and failed experiments are CLOSED: do not read their histories, revisions, code, or test failures and do not repair them. The reviewer has identified only a source capability difference: `Sandbox.write_input` uses write_bytes/write_text, which can overwrite an existing resolved target. This is not evidence of historical loss, security incidents, OOM, or a performance bottleneck.

Generation is STATIC ONLY. Write the four allowed outputs and use in-memory ast.parse/compile without execution if useful. Do not run pytest, project APIs/CLI, framework imports, copied file/contextmanager examples, filesystem or descriptor experiments, JSON/hash dynamic probes, process/thread/worker/model/Torch/GPU/PG, network, profilers, benchmarks, or child agents. No extra checker files, even in TMP. Do not read private provider configuration, auth, histories, old source copies, unrelated model/workload code. No source overwrites outside allowed outputs, overlays, sys.path/sys.modules tricks, deletes or cleanup. Existing generic source inputs can be read. Do not claim a test ran during generation. Tests are executed once later by the frozen helper.

Allowed outputs only:

- `src/kernel_optimizer/agents/sandbox.py`: only add the new method and strictly necessary narrow imports.
- `src/kernel_optimizer/agents/sandbox_write_exclusive_contract.md`.
- `tests/test_v7_sandbox_write_exclusive.py`.
- `change.json`: nonempty string fields summary, reasoning, compatibility, tests, limitations, rollback.

All existing definitions, including write_input, read_output, exists, list_outputs, _resolve, SandboxFactory, PermissionAutoResponder and permission configuration, must remain LITERALLY unchanged. No existing tests, config, used Markdown, Agent delivery/callers, runtime, worker, evaluator, store, usage, snapshot or codec changes. Do not add any closed feature implementation.

## Required API and precise semantics

Add `Sandbox.write_input_exclusive(self, rel: str, content: str | bytes) -> Path`. It is explicit and has no flag or automatic callsite migration. Existing callers continue using their existing behavior.

Call existing `self._resolve(rel)` exactly once. Then call the resolved path's parent `mkdir(parents=True, exist_ok=True)` as write_input does. Select the same ordinary branch rule, `isinstance(content, bytes)`: bytes use one `path.open('xb')`; otherwise use one `path.open('x', encoding='utf-8')`. Inside that ordinary context call `write(content)` once, without conversion, encoding copies, appended newline, buffering changes, manual flush, fsync, or an invented write-all retry. Return the EXACT resolved Path object only after successful context exit. Support ordinary str/bytes and empty values; preserve text default newline behavior, UTF8, binary NUL/nonUTF8 bytes, and ordinary stream exceptions. Do not invent validation or promises for unsupported content types.

Existing resolved destination causes the native exclusive open error, with no exists/stat precheck, read, truncation, replacement, chmod, copy, unlink, rename, temp file or fallback. Parent mkdir may already have occurred. A newly created file can remain empty/partial after later write/close failure: no rollback/delete/atomic complete-publication claim. Do not retry any acquisition/write/close; ordinary context close can mask write failure while retaining Python context. Do not catch/wrap/suppress errors, create exception groups, overwrite causes or attach ad hoc fields. _resolve/mkdir/open/write/context errors and BaseException follow ordinary control flow.

This promises exclusive creation of the RESOLVED destination, not the original lexical path. Existing _resolve can follow a contained symlink, including a dangling link to a missing contained destination; no symlink policy change. Resolved path checks plus later open are not a race-free sandbox. A successful exclusive open does not make the complete contents atomically visible; another reader may see partial data while writing. Do not claim security isolation, hardlink/mount provenance, power-cut durability, filesystem snapshots, concurrent path race safety, universal cleanup, memory caps, RSS/speed/token/Agent/GPU whole-task gain. No pool, lock, registry, GC, backup, migration or permission change.

Official Python 3.12 documentation, already paraphrased here, says open mode x is exclusive creation and fails if the file exists; binary b and text UTF8 follow ordinary open semantics; Path.open works like open. This is API documentation, not a native experiment. Do not browse during generation:
https://docs.python.org/3.12/library/functions.html#open
https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.open

## Fixed execution contract

The helper freezes two small src/tests/pyproject copies before generation. Original SIX files run ONCE, then only if all pass, revision SAME SIX plus this new file ONCE, each with 600s timeout:
test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py.

Per-label TMP and reference directories and per-run CAS are isolated; shared artifact cache and all new flags are unset. Do not alter existing tests or frozen baseline. First outer failure is final: no patch/retest/application or further arms. Fixed existing loopback probes remain unchanged and do not authorize new provider work.

New tests other than the one native case are IN-PROCESS actual method tests with narrow instance/path/file doubles. No extra real filesystem experiments, processes or threads. Test full operation order/cardinality, resolve once, mkdir arguments, binary/text modes/encoding, exact content object passed to write, empty content, exact returned path identity after close, no existence precheck, collision before write/no close for acquisition failure, resolve/mkdir/open/enter/write/exit faults, BaseException and ordinary close masking/context. Preserve full exception objects/causes rather than only class names where identity is relevant. Doubles must be explicit, not global pathlib/os/builtins patches, duplicated algorithms or AST-extracted execution. Use static literal comparison to establish old methods unchanged; no invented test count or universal completeness claim.

## Exactly ONE native CPU child, exactly TWO public calls

Use one fresh Linux Python child with normal root-first PYTHONPATH importing the actual isolated revision. No framework import inside an extra launcher/controller, no second child/off arm/retry. Parent prepares a NEW small Sandbox root and evidence directory; the target `inputs/nested/value.txt` is initially absent. Parent does not call the new API, old write_input or any extra framework API to compute provenance.

Child constructs one Sandbox and calls actual write_input_exclusive exactly twice on that same relative path:

1. Create with a small deterministic str containing Unicode, NUL, supplementary/combining characters, CRLF/CR/LF and no invented trailing newline. Save exact argument text/UTF8, returned Path type/string, full actual file bytes/base64/SHA, stat dev-inode-nlink-mode-size-mtime, and actual result/error. On Linux the expected file bytes are the input UTF8 with ordinary newline semantics. Persist in this call's OWN finally BEFORE semantic checks or the second call. Verify full bytes and returned path after persistence. Any unexpected error, wrong result, or reporting failure stops before call 2.
2. Attempt a different deterministic bytes payload containing NUL and nonUTF8 at the SAME path. It must raise actual FileExistsError. Save full exception type/module/message/args/errno/filename without inventing cross-platform fixed strings. Save complete file bytes/stat again. Persist in its OWN finally BEFORE assertions. Verify existing first bytes and inode/stat remain unchanged and no success Path was returned. No third call, fallback or repair. This is a deliberate collision endpoint, not an automatic retry of failure.

Both calls must be real: no method/resolve/open/path substitutions, source overlays, __file__ changes, sys.path/sys.modules hacks or manual writes to simulate results. Observer reads and stat of the owned fixture are evidence only, not additional API calls. Parent performs full owned fixture inventory before/after, capturing regular bytes/base64/SHA and metadata; distinguish expected new directories/file from unchanged evidence/source. Do not traverse unrelated paths. All fixtures and logs remain preserved.

Parent independently computes correct framework source identity over sorted package-relative `.py`/`.md` paths: UTF8 relative path, NUL byte, raw 32-byte SHA256 of each file, in that order. Save complete ordered path/size/SHA inventories BEFORE and AFTER. Do not prepend `kernel_optimizer/` to the package-relative names and do not include arbitrary non-source files. Child records actual imported module path/SHA, sys.executable, sys.argv (not the parent interpreter prefix), Python/platform, actual PID/PPID. No extra framework_source call solely for reporting.

Actual parent Popen PID must be persisted IMMEDIATELY in a separate file inside an ownership try/finally that already covers Popen return and PID-record failure. Record full argv, script bytes/SHA, root-first environment entries, FILE stdout/stderr in full, exit/wait/reaping facts, actual outcomes, source inventories and unknown missing facts. Open and close log handles under ownership too. Parent and child each need an enclosing partial finally, not only successful-path reports. Per-call and parent reports must be saved before semantic assertions; tests must not fabricate missing PID, receipts, statuses or successful reaping.

On any BaseException, bound only the test-owned child cleanup: terminate/wait, then kill/wait as necessary, with every wait bounded, including post-kill. Record emergency cleanup distinctly from API context-close behavior. Keep primary operation failure and secondary report/cleanup failures separately inspectable, don't blindly suppress or overwrite them. Report failure must not count as successful evidence. No requirement can guarantee persistence under OS kill, resource exhaustion or failed storage; state limitations honestly. Do not delete evidence or retry the experiment to obtain a pass.

No LocalExecutor, Tensorrefs, model/Torch/GPU/PG, provider/server/network, performance profiler/benchmark, timing threshold or positive gain requirement. Linux exclusive-create/collision evidence is finite API evidence, not a Windows/concurrent-race/security/durability or whole-task proof. The runtime source remains c468199, observe-only GLM5.3 settings remain request_timeout=None/idle0/memory.92, and accepted HTTPReuse/EventFsync ordinary controller use is unchanged. No GPU budget is declared.
