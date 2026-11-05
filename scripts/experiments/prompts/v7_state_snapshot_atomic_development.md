# Explicit atomic publication of a state snapshot

Develop ONE new generic framework API from the delivered current source. This is issue-informed work, not unaided discovery. The existing `RunStore.write_state_snapshot` directly overwrites `state.json` with `Path.write_text`. This is a source-level publication capability gap, NOT evidence of historical truncation, loss, OOM, hangs, or performance problems. All older failed features and model campaigns are CLOSED; do not inspect or repair them. In particular this is not artifact ingestion/export, event recovery, reference validation, or event synchronization repair.

## Exact deliverables and generation boundary

Only these FOUR output paths:

1. `src/kernel_optimizer/store/run_store.py`: add `RunStore.write_state_snapshot_atomic(self, state: dict[str, Any]) -> None` and only necessary imports/private plumbing. Every existing method, including write_state_snapshot, accepted append and get_artifact, MUST remain literally unchanged.
2. `src/kernel_optimizer/store/state_snapshot_atomic_contract.md`: precise developer contract, boundaries, ordinary errors and limitations.
3. `tests/test_v7_state_snapshot_atomic.py`: new tests only.
4. `change.json`: six nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

No configuration flag, automatic callsite migration, existing test/config/Agent/worker/evaluator/UsageLedger/wiring/provider/snapshot infrastructure changes. Do not install dependencies, overwrite source/production, change frozen copies, delete evidence, or modify used prompts. You may copy the delivered run_store.py into its allowed output before editing. Do not copy it elsewhere.

Generation is STATIC ONLY. Read current delivered generic source/tests/evidence. No API/CLI/pytest/framework dynamic import or copied tempfile/contextmanager/exception-group/JSON/hash/filesystem probe, process/thread/network/socket/HTTP execution, model/Torch/GPU/PG/profiler/benchmark, childAgent, overlays, sys.path/sys.modules/PYTHONPATH hacks, auth/provider/history, old failed implementations, unrelated /tmp source copies, or evidence deletion. AST parsing and compile-without-execution in memory are permitted; no py_compile or extra checker files. Write tests but do NOT execute them. The outer helper runs the fixed suites exactly once, preserving first failure with no repair/retest/application. Delivery is not actual consumption or compliance; terminal command review decides.

## Public API behavior

This is a NEW explicit API, not a replacement for or alias of the old method. Existing callers retain the old behavior. There is no new environment option. The state is a derived snapshot, not the event-log recovery authority; do not change event semantics or replay.

- Target exactly `self.run_dir / "state.json"`; do not introduce another destination argument or create missing parent directories.
- Serialize the entire state once using the SAME existing JSON arguments: `json.dumps(state, indent=2, ensure_ascii=False, default=str)`. Serialization must finish BEFORE any target/path/temp/file I/O, with ordinary serialization errors and exact objects preserved. Do not stream, normalize, sort keys, replace nonfinite handling, change default=str, or add a schema/size cap. Full serialized text remains in memory.
- Create ONE privately and exclusively named temporary file in the SAME run directory, using standard tempfile ownership. Write the complete serialized text with UTF-8 and the same ordinary text newline behavior as the old write_text; do not add a trailing newline. Close successfully BEFORE one `os.replace(temp_path, state_path)`.
- Successful replacement returns None. Do not open, truncate, chmod, copy data into, or hardlink the previous target. Do not preserve old inode metadata by mutating it. The new target inherits the temp-file metadata, deliberately not old mode/owner/ACL/xattrs; standard private temporary permissions apply (native Linux normally 0600). This difference is part of the NEW API contract, not a drop-in metadata-equivalence claim.
- An old open handle or hardlink continues to refer to old bytes on POSIX after publication. A destination symlink is replaced as a directory entry rather than followed. Do not introduce symlink rejection/resolution, destination-content validation, ownership/security policy or race-proof claims. Directory/permission/platform replacement errors remain ordinary errors.
- No target modification before the replacement attempt. A successful `os.replace` is the namespace publication boundary on supported filesystems. An error from an actual OS replacement is not universal proof that no effect occurred; distinguish controlled failures before replacement from unknown remote/OS failure states. No compare-and-swap, locks, fairness or lost-update prevention: concurrent writers can overwrite one another, last successful replace wins. No native concurrency test is requested.
- Cleanup ONLY the temp path/handle successfully acquired by this invocation. Do not invent cleanup when creation returned no object. A close attempt that raises must not be blindly retried; do not reclose a transferred/already closed descriptor. If writing/closing/replacing raises BaseException, attempt removal of this owned temp pathname once; never delete state.json, user files or sweep siblings. After successful replace the pathname has transferred; no postcommit path deletion.
- Preserve the propagated operation exception instance/type/cause when cleanup succeeds. Ordinary file-context exit may itself replace an earlier write error with standard Python exception context; do not fabricate a universal original-write-error guarantee. If temp-unlink cleanup ALSO fails, raise standard BaseExceptionGroup with the propagated operation error FIRST and the exact cleanup error SECOND, preserving nested groups and automatic ExceptionGroup downcast. No ad-hoc exception attributes, cause overwrite, suppression, retry, or general exception framework. Do not add group wrapping when there is only one error.
- No fsync or directory sync, recovery journal, cache, backup, rollback after publication, codec/artifact migration, or modifications to global environment. Existing EVENT_FSYNC behavior is independent and unchanged. No power-cut/durability, all-failure-cleanup, filesystem snapshot, security, bounded RSS, speed or whole-task gain claim. Callback hangs, process death, pre-return resource creation failures, allocation failure, hostile filesystem races and arbitrary object reentrancy are outside guarantees.

Official documentation paraphrase only (do not access network during generation): Python 3.12 os.replace documents replacement, same-filesystem limits and successful atomic rename; tempfile documents private exclusive creation and explicit cleanup for persistent named temporaries. These do not prove crash durability or universal cleanup. URLs: https://docs.python.org/3.12/library/os.html#os.replace and https://docs.python.org/3.12/library/tempfile.html . No exact implementation is prescribed beyond the public requirements above.

## Fixed outer validation

Two small isolated copies of src/tests/pyproject are frozen BEFORE your generation. Original six once, then only if successful revision same six plus this new test file once, each 600s:

- test_store_replay
- test_v7_materialization
- test_v7_lossless_codec
- test_v6_generation_snapshot
- test_v6_observation_artifacts
- test_v6_feedback_artifacts

Existing tests are immutable. Each stage has separate TMP and reference cache, native per-RunStore CAS; shared artifact cache and all feature flags unset. No old failure fixes, extra tests/repeats, acceptance thresholds or testing during generation. A failed stage is preserved as failed.

New in-process tests exercise the ACTUAL new public API, with narrow module-owned filesystem/temp/replace doubles when needed, not a duplicate algorithm or AST-extracted execution. Cover complete ordered JSON/Unicode/default=str/None/empty state; one serialization before path access including serialization BaseException; create/write/close/replace/unlink order and counts; no old destination in-place writes; successful transfer; failure before replace preserves old target or absence; temp ownership and cleanup-only-owned-path; operation plus cleanup BaseException exact group member identities/causes/nested groups; close-only and write+context-close behavior; no fsync; old method and all other methods unchanged. Label fault/platform/concurrency doubles accurately. Do not globally patch stdlib or add sys.path/sys.modules/source overlays.

## Exactly ONE native CPU child and ONE new API call

One new Linux CPU child, importing the actual isolated revision through the normal root-first PYTHONPATH supplied by the runner. Do not rewrite import paths in the child, substitute __file__, redirect source roots or patch the new API/replace/temp operations. No extra child, arm, retry, real server/provider/network, LocalExecutor/model/Torch/GPU/PG/profiler/benchmark.

Parent creates ONE fresh small RunStore and an initial state using the existing write_state_snapshot ONCE as setup. Keep a real read-only old state file handle open across the child operation. Use fresh deterministic small nested old/new values including Unicode, integer, None, ordered dict/list and escaped newline; no large allocation or performance timing claim. Child calls actual write_state_snapshot_atomic EXACTLY ONCE, stores full input/result-or-error (including actual None return), imported source path/module SHA, Python/platform, and actual argv. No API call just to obtain provenance. Save complete old/new file bytes (base64 plus UTF-8 text), size/SHA/dev/inode/nlink/mode and a full small run-directory inventory before/after (exclude atime). After child finishes, parent verifies old held handle still reads old bytes and the new state path reads the full expected new bytes with a distinct inode on Linux; no temp remains on this actual success path and events/manifest/artifacts are unchanged. Native namespace replacement evidence is not an OS syscall trace, concurrent reader stress test, Windows proof or crash durability test.

Record complete ordered source inventory relative paths/size/SHA BEFORE and AFTER the operation, plus full framework core via the independent original path-NUL-rawSHA algorithm in the PARENT outside the API call. Do not label one module SHA as full core or fabricate child-origin measurements. Child source hash/importroot separately. Freeze exact argv and child script bytes/SHA. Parent must immediately persist its actual Popen PID in a SEPARATE launch record inside the ownership try, before waiting, without trusting child-reported PID alone. Use FILE stdout/stderr, bounded waits and bounded kill/reap on any BaseException; retain known missing facts as unknown. No invented receipts or PIDs.

Both parent and child need their own enclosing finally for partial evidence BEFORE semantic assertions. Save per-endpoint outcomes even on an API exception. Preserve primary failure and record reporting/cleanup errors separately; inability to write a report must not silently imply success. Distinguish emergency test-owned child cleanup from runtime temp cleanup. Do not kill unrelated PIDs or retry the operation. All actual full file logs, source inventory, JSON bytes, errors, PID/exit/reaping and evidence order will be reviewed after terminal completion. Positive JSON alone is not semantic proof.

## Reporting and rollback

Describe observed scope exactly. The code may improve namespace publication semantics but no throughput, RSS, Agent token/time/decision or GPU whole-task gain is requested or established. A test artifact is not proof of universal cleanup. Rollback is removal of only the NEW method/private plumbing/imports and new contract/test if later accepted; existing API and callers require no rollback because they never changed. No automatic application. Preserve the first unexpected outer failure, no self-repair loop.
