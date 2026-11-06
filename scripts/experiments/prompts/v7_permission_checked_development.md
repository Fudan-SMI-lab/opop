# Independent generic framework task: explicit checked permission response

Work from the delivered CURRENT public code and evidence only. This is ONE real GLM code-generation task. Write the four outputs below. There is no repair turn after external validation. All previous campaigns and failed features are CLOSED; do not inspect, fix, rerun, reframe or integrate them. Issue-informed, not unaided.

## Output boundary

Only these sandbox outputs may be created or edited:
1. `src/kernel_optimizer/agents/runtime.py`: only NEW `OpencodeClient.respond_permission_checked` and a narrow adjacent docstring/comment; no imports needed.
2. `src/kernel_optimizer/agents/permission_checked_contract.md`.
3. `tests/test_v7_permission_checked.py`.
4. `change.json`: nonempty string fields summary, reasoning, compatibility, tests, limitations, rollback.

EVERY existing definition, class, import and byte outside the insertion stays literal, including accepted create_session SID handling, old respond_permission, prompt/collect_usage/abort/close, server startup and HTTP reuse/watchdog. No config/permission defaults, PermissionAutoResponder, callers, old tests, store, worker, evaluator, usage, provider queue, snapshots, codecs, references or used MD changes. Full public runtime source is delivered solely to preserve its bytes; historical comments are not new task targets. Do not use unsupported old source or tests as an oracle.

## Exact new API

`OpencodeClient.respond_permission_checked(self, session_id: str, permission_id: str, response: str = "always") -> None` is explicit and has no automatic call-site change or flag. It:
- calls `self._http.post` exactly once with the SAME URL expression as old respond_permission, `f"/session/{session_id}/permissions/{permission_id}"`, and only the same `json={"response": response}` keyword;
- holds the actual returned response and calls its `raise_for_status()` exactly once, without arguments, strictly after post returns;
- ignores the status method's successful return and returns None only after success. Do not return the Response, a boolean, decoded body or summary.

Do not call old respond_permission (it discards its response). No manual status comparison, text/JSON/body inspection, truthiness test of the response or returned status value, extra request, query/timeout/header/redirect override, string normalization, URL encoding, validation, retry, fallback, catch/wrap/suppression/ExceptionGroup or cause modification. Native post/raise_for_status failures, including catchable BaseException and preset causes/ordinary contexts, propagate unchanged. Ordinary str arguments and inherited HTTPX behavior only; no invented unsupported-type guarantees.

HTTPX raise_for_status uses its own non-2xx semantics and exception messages/attributes; the new method does not duplicate that implementation. The unchanged old method still ignores status. Callers opt into the new method themselves. HTTP success is not proof that a remote permission decision had the intended effect; response-body semantics are unvalidated. No new permission policy, authentication, provider availability check or security guarantee. No universal cleanup, memory bound, atomicity, deadline, remote compatibility, Agent-token/time/decision/GPU or whole-task performance claim.

Official background, paraphrase only:
- https://www.python-httpx.org/quickstart/#response-status-codes documents raise_for_status for non-2xx, successful Response return, HTTPStatusError.request/response.
- https://www.python-httpx.org/advanced/transports/#mock-transports describes a test handler returning predefined HTTP responses without network.
No browsing or dynamic third-party interface inspection during generation; those descriptions do not authorize probes.

## Generation is STATIC ONLY

Read delivered generic inputs as needed; write ONLY allowed outputs. You may AST-parse and compile allowed Python sources and an embedded script in memory WITHOUT executing it. Do NOT run pytest, a CLI, target/framework imports, copied target logic, HTTPX/Pydantic/JSON/URL/context-manager/hash/filesystem/descriptor/clock probes, library interface inspection, worker/process/thread/socket/HTTP/network, models/Torch/GPU/PG, profiling, benchmarks or a child Agent. No py_compile, extra checker/assembly files, /dev/null experiment, deletion, private opencode/provider config body/history/snapshot body, unrelated /tmp or old source copies. Ordinary reading/copying the delivered file into its one allowed output and static source edits are allowed; don't execute copied behavioral algorithms. No sys.path/sys.modules/__file__ replacement, alternate import overlays or production writes. Filesystem access is not hermetic; only observed actions establish compliance. Do not claim tests ran during generation.

## Fixed external validation

External helper makes two small src/tests/pyproject copies BEFORE Agent work. It runs original fixed six files ONCE; only on success runs revision SAME six plus your new test ONCE, 600s per label. Fixed files: test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py. Do not edit or add to that list; no old failed/schema/campaign suites. TMP/ref paths are isolated, shared artifact cache and experimental flags unset initially. On any first failure preserve evidence; no automatic correction/retest/application. Existing fixed tests are allowed as frozen dependencies, not additional native arms. New native work uses no Tensor references.

## New in-process cases

Use ACTUAL imported new method on an instance created with `OpencodeClient.__new__` and a narrow instance-owned `_http` double. Explicitly document constructor bypass. Do not copy the method into a probe or AST-exec it. No global stdlib/HTTPX patch and no real HTTP/FS/process experiments in these unit cases.

Record complete post URL/positional and keyword arguments, body field/value identity, full ordered operations and once counts. Cover omitted default always and a supplied ordinary Unicode response value without normalization; actual method returns None after status check even if the status double returns an opaque hostile object that must not be inspected. Preserve session/permission argument order; no extra calls or old method invocation. Observe post failure stopping before status, status failure after exactly one post, and normal return ordering. Raise supplied exception objects with independently saved explicit causes and contexts; assert SAME exception and SAME saved cause, not a tautological alias comparison. Include catchable BaseException. No invented OS-kill equivalence or universal error guarantee. Keep test resource ownership outside assertions.

## Exactly ONE native Linux CPU child and ONE actual new method call

Parent creates a fresh owned evidence directory and one response fixture file containing exactly `b"owned refusal\n"` (14 bytes). It does not call the new or old API or a response-parser oracle. Capture complete fixture bytes/base64/hex/SHA, lstat dev/inode/nlink/mode/size/mtime_ns and owned directory inventory before and after, excluding atime. Evidence files live outside the fixture. If actual metadata changes, preserve the differences.

One fresh child, normal root-first imports of actual revision, no source-root hacks or target method/response substitution. It constructs ONE actual HTTPX Client and ONE actual MockTransport(handler), base_url `http://mock.invalid`, trust_env=False, a finite TEST-owned HTTPX timeout. Bind that client ONLY to the `_http` of `OpencodeClient.__new__(OpencodeClient)`; framework constructor is explicitly bypassed. Do not start Runtime/server/provider/network or another client.

Handler records its actual Request, increments its own call counter and returns ONE actual httpx.Response(status_code=403, content=owned fixture bytes, headers={"Content-Type":"text/plain; charset=utf-8"}). Call the ACTUAL `respond_permission_checked("session-owned", "permission-owned", "once")` exactly ONCE with an increment immediately before it. No second success arm, old method call, fallback or retries. Expected actual HTTPStatusError/no successful method return. Do not monkeypatch response.raise_for_status or json. Record actual exception type/module/full message/structured args/cause/context, its request and response identity relationships to handler records, response status/headers/full bytes, the full actual POST URL/raw path/query/body bytes/base64hexSHA/parsed JSON, and full argument values/types. State clearly this is MockTransport, not real network/provider service.

Child owns its test HTTP client and closes it in enclosing partial-acquisition finally BEFORE any semantic assertion. Persist first initial outcome once without replacing it, then separate verification; include client acquired/closed states and cleanup errors independently of primary API errors. A report failure MUST yield nonzero; partial/error reports must preserve the original known result and separate reporting faults. Do not silently exit0 when record construction fails. No repr-only positive summary replacing initial facts. Full stdout/stderr FILE logs retained. Do not change framework close behavior or claim GC/resource-release guarantees.

Parent captures complete script bytes/SHA, launch argv/cwd/allowlisted env and actual `Popen` process CHILD pid IMMEDIATELY in a separate file inside ownership try starting at FIRST log acquisition (including rawFD-to-file ownership if used). It is `proc.pid`, not os.getpid or eventual child self-report. A PID-write failure still owns the child and must trigger bounded emergency cleanup before escaping. No allocation of a second child as an emergency arm. Persist actual executable/sys.argv/PID/PPID/Python/platform/HTTPX version/importroot/runtime-module SHA. sys.argv does not include the interpreter; compare the appropriate argv suffix without inventing a match.

Parent and child must complete enclosing ownership finally before semantic assertions, including wait/reap/log close and evidence observations. Preserve primary, observation, report and cleanup failures separately. All terminate/wait/kill/wait paths must be bounded, including after kill; signal failure must not prevent necessary later attempts. Record unknown/failed reap honestly, never set True just because a cleanup helper returned. Native normal completion and test-owned emergency behavior must be distinguished. Do not promise universal cleanup under OS kill, pre-return acquisition gaps or hostile reporting failures. No extra experiment to test that claim.

Parent independently computes complete ordered source inventories BEFORE and AFTER: every .py/.md file under actual revision `src/kernel_optimizer`, sorted by package-relative POSIX path without a kernel_optimizer/ prefix. Record every path, byte count and SHA; aggregate SHA256 receives each path UTF8 + one NUL + the raw32-byte SHA256 digest, in sorted order. Keep inventories and aggregate fields correctly unpacked; do not label path-size-hash records as full stat records. Do not invoke framework_source or any extra target API for this. Child separately records actual imported module bytes/SHA. Avoid reading unrelated source outside actual revision.

After initial evidence persistence and client/process ownership cleanup, assert complete request/response/error properties, one method/handler call, expected HTTPStatusError using actual class identity (do not guess its implementation module), no returned value, and actual close outcome. Full fixture/source equality and pid/argv/importroot/exit/reap facts must be backed by records. No real service, valid native arm, descriptor sweep, LocalExecutor/worker, Torch/model/GPU/PG, references, extra child, timing comparisons, benchmark/tuning/repeats or gain threshold. Finite 403 delegation proof only, not all HTTP statuses, Windows, permission effects, security, universal cleanup or performance.

## Delivery

Finish the four outputs. State exactly what changed and what was not run. Keep code minimal; scale comments to the narrow new method. Contract must distinguish delegation, fixed in-process coverage, and the single native MockTransport case. Positive JSON is not semantic proof; external review will inspect every new command, write/edit chain, assertion and actual output. No repair/optimization/report role or synthetic workload loop.
