# Explicit raw-byte Sandbox output reading

Implement one new generic public capability from current delivered source. This is issue-informed, not unaided. The fresh supported `agents/sandbox.py` provides only `read_output(rel)->str` using strict UTF8 text decoding; binary output has no raw-byte counterpart. This is an API capability difference, not a historical failure, security incident, memory bottleneck or performance result. All prior experiments and failed features are CLOSED. Do not repair or read their histories/code/tests. In particular do not add any bounded text reader, alternate decoder, confined listing or artifact-storage feature.

Generation is STATIC ONLY. Read delivered generic inputs; write exactly the four allowed outputs. In-memory ast.parse/compile without execution is permitted. No pytest/CLI/project API/framework imports, copied read/decode/filesystem/contextmanager probes, JSON/hash/codec dynamic experiments, process/thread/worker/childAgent/model/Torch/GPU/PG/profiler/benchmark/network. No extra checker files or /dev/null experiments. Do not read private provider configuration/auth/history or unrelated old/workload/model/candidate code. No source overlays, sys.path/sys.modules/__file__ hacks, evidence deletion or edits outside allowed outputs. Do not claim tests ran in generation.

Allowed outputs:

- `src/kernel_optimizer/agents/sandbox.py`: ONLY the new method and strictly necessary typing imports.
- `src/kernel_optimizer/agents/sandbox_output_bytes_contract.md`.
- `tests/test_v7_sandbox_output_bytes.py`.
- `change.json`: nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

Every old definition is LITERALLY unchanged, including accepted write_input_exclusive, write_input, read_output, exists, list_outputs, _resolve, factories, permission configuration and responder. No existing tests/config/Agent callers/runtime/wiring/worker/evaluator/UsageLedger/store/snapshot/materialization/codec/reference-store/used Markdown changes. No flag or automatic migration.

## Exact new behavior

Add `Sandbox.read_output_bytes(self, rel: str) -> bytes`. Delegate to existing `self._resolve(rel)` exactly once, then that resolved path's `read_bytes()` exactly once with no arguments. Return its result unchanged. This is the ordinary pathlib full binary read-and-close API. Do not replace it with a new reader, helper, decoder, path algorithm or file-size policy.

Empty input returns b''. All byte values, invalid/trailing UTF8, NUL, BOM, CRLF/CR/LF, codec-looking bytes and arbitrary binary contents remain raw and unchanged. No decode/re-encode, Unicode normalization, newline conversion, compression detection/decompression, JSON parsing, Torch loading or tensor interpretation. Do not call old read_output, stat/exists/is_file, seek, cache, second read or any write. Do not trim, summarize, truncate or retry. Path resolution and native failures are unchanged: resolve failure prevents read_bytes; otherwise native read_bytes exceptions/BaseException propagate with their exact identity/cause and ordinary context semantics. No catch/wrap/suppress/ExceptionGroup/ad hoc attributes. No new promises for malicious path doubles or unsupported input types.

Full input bytes are allocated and retained; there is NO acceptance-size bound, streaming promise, RSS limit, deadline or speed/Agent/GPU whole-task gain. Existing resolve may follow symlinks and has a resolve/open race; this is not a security sandbox, atomic snapshot, immutability/hash-integrity check, hardlink/mount policy or universal cleanup guarantee. Path.read_bytes owns its normal stream context, but OS kill, hangs and storage failures are not universally resolved by this wrapper. Ordinary close failure may mask earlier read failure with context; no new exception policy.

Official Python 3.12 pathlib documentation describes Path.read_bytes as returning binary contents and opening/closing the file. This is API documentation, not an observed syscall/descriptor/performance proof. Do not browse during generation:
https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.read_bytes

## Frozen CPU execution

Before generation, the helper makes two small src/tests/pyproject copies. Original SIX files ONCE, then only if all pass, revision SAME SIX plus new test ONCE, each timeout600s:
test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py.

Per-label TMP/reference directories and per-run CAS; shared artifact cache and all optional flags initially unset. First failure stops; no patch, repeat, alternate arm, repair or application. Existing fixed loopback tests remain unchanged. Existing tests do not authorize new provider/network/GPU work.

All new tests except the single native case are IN-PROCESS actual method tests with narrow instance resolve/path.read_bytes doubles ONLY. Prove resolve exactly once before read_bytes once with no arguments, exact bytes object identity passed through, empty/all-byte-values/invalidUTF8/CRLF unmodified, original relative argument passed to resolve, no extra precheck/old text read or alternate read, error identity and explicit causes at resolve/read stages, BaseException propagation, no read after resolve failure. These doubles observe delegation; do not claim they exercise pathlib's own implementation, descriptor lifetime or syscall count. No extra real filesystem experiment, process, thread, global stdlib patch, duplicated algorithm or AST-extracted execution. Static literal/slice comparison may verify old source definitions; do not make a tautological success check or invent test counts.

## Exactly ONE native Linux CPU child and ONE new API call

Parent creates a fresh owned Sandbox root and small deterministic binary fixture. Use the already accepted `Sandbox.write_input_exclusive` ONCE as ordinary fixture creation, not a new experiment of that closed accepted method: no collision arm, re-test or implementation change. This is setup only. Use a small payload containing every byte value 0..255 plus a fixed NUL/nonUTF8/newline suffix, with no decoder or large/performance fixture. Record exact full bytes/base64/hex/SHA and stat dev-inode-nlink-mode-size-mtime; exclude atime.

Spawn exactly ONE fresh Linux CPU child with normal root-first PYTHONPATH importing actual isolated revision. Child constructs one Sandbox and invokes actual read_output_bytes exactly ONCE on that fixture. No child old API or extra provenance API calls. No framework/path/read substitution or source/root/sys.path/sys.modules/__file__ hacks. Capture actual args, returned type/module, full returned bytes in base64 and hex (not a digest-only summary), size/SHA, actual error if any, imported module path/SHA, sys.executable/sys.argv/PID/PPID/Python/platform. Persist complete outcome in an enclosing child partial finally BEFORE any semantic assertion. After persistence compare every byte and actual type with the fixed expected payload. First unexpected failure/report failure stops, with no second call or retry. A failed report must not be counted as successful evidence.

Parent independently records correct source identity over sorted package-relative `.py`/`.md` files: each UTF8 relative path, NUL, then raw32B SHA256 digest, in order. Save full path/size/SHA inventories BEFORE and AFTER; no kernel_optimizer/ prefix and no arbitrary non-source files. Also save full fixture bytes/stat BEFORE and AFTER, keeping source identity separate from fixture identity. Do not call framework_source merely to report a core. Parent reads actual result and compares full bytes/type/args/import metadata, not only a positive flag.

Persist actual parent Popen PID IMMEDIATELY in a separate file inside an ownership try/finally already covering Popen return and PID-write failure. Record full argv, script bytes/SHA, relevant root-first PYTHONPATH, FILE stdout/stderr in full, real exit/wait/reaping and missing facts as unknown. Log opens themselves must have ownership coverage. Parent and child partial finally must enclose setup/import/report-sensitive work where feasible; save reports BEFORE semantic assertions. Do not overwrite the first recorded outcome merely to replace it with a positive summary. Keep primary errors and report/cleanup failures separately inspectable; don't mask or silently discard failures. No invented launch PID, status or reap receipt.

On any BaseException, clean up only the test-owned process using bounded terminate/wait then kill/wait as necessary; every wait including post-kill is bounded. Emergency cleanup is separate from library ownership behavior, and its execution must be recorded. Preserve all evidence. There is no universal evidence persistence/cleanup guarantee under OS kill, failed storage, allocation failure, arbitrary repr/getters or unresponsive children; document actual limits honestly.

No second native child/arm/API attempt, LocalExecutor, Tensorrefs, model/Torch/GPU/PG, provider/server/network, native descriptor sweeps, profiler/benchmark, gain threshold or tuning. Finite raw-byte API parity is not security, concurrency, Windows, memory release, syscall tracing or performance proof. Production remains unchanged. Real development GLM5.3 observe-only request_timeout=None/idle0/memory.92 and ordinary HTTPReuse1/EventFsync1 remain unchanged; no new GPU budget or stopping policy.
