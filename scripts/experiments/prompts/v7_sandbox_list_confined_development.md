# Explicit per-entry confined output listing

Develop ONE generic additive Sandbox API from the delivered supported source. Current Sandbox.list_outputs resolves its directory argument, then uses each directory entry's is_file and suffix without resolving that entry through Sandbox._resolve. A file symlink can therefore be listed even when its target is outside root, whereas read_output applies its own _resolve before reading. This is a source-level listing consistency difference, not an observed exploit, historical data exposure, failed recovery or performance problem. This work is issue-informed. All older failed features and model campaigns are CLOSED; do not inspect or repair them.

## Exactly four output paths

1. src/kernel_optimizer/agents/sandbox.py: ONLY add Sandbox.list_outputs_confined(self, rel_dir: str, suffix: str = '.py') -> list[str], with necessary adjacent comments. All existing methods/classes/imports should remain literally unchanged unless a truly necessary typing import is needed. In particular leave list_outputs, _resolve, read_output, write_input, exists, SandboxFactory and PermissionAutoResponder unchanged.
2. src/kernel_optimizer/agents/sandbox_list_confined_contract.md.
3. tests/test_v7_sandbox_list_confined.py, new tests only.
4. change.json, six nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

No new flag or config, automatic callsite migration, Agent recovery/permission policy, role behavior, worker, evaluator, store, codec, snapshot infrastructure, usedMD or existing test changes. Do not modify source/production/frozen checkouts or delete evidence. Copy the delivered sandbox.py only to its permitted output before editing; not elsewhere.

Generation is STATIC ONLY: no API/CLI/pytest/framework imports, copied pathlib/symlink/path/JSON/hash/filesystem probes, process/thread/socket/network, model/Torch/GPU/PG/profiler/benchmark, childAgent, overlays/sys.path/sys.modules/PYTHONPATH hacks, old implementations, auth/provider/history or unrelated /tmp source reads. AST parse and compile without execution in memory are allowed; no py_compile, extra checker files or deletion. Write tests but do not execute them. The outer helper runs frozen original then revision suites once and preserves first failure without repair/retest/application. Actual terminal commands, not declarations, decide compliance.

## New public API

This method is explicit and additive. No current caller switches to it automatically. Ordinary str arguments, stable filesystem and the existing _resolve contract are the scope; no hostile-object or concurrent mutation equivalence guarantee.

- Resolve rel_dir through existing self._resolve once at entry. Catch only ValueError from that call and return [] as the old listing does. If the resolved base is not a directory, return []. Other errors, including OSError, RuntimeError from resolution loops and BaseException, propagate; do not blanket-catch them.
- Enumerate immediate entries once using the existing base.iterdir behavior, sort them with the same Path ordering, and process in that order. No recursion or target-content reads. Keep the same materialized sorted-directory behavior, not a streaming or bounded-memory claim.
- For each entry, first compare the ENTRY'S suffix to the requested suffix with ordinary exact case-sensitive equality. A mismatch is skipped without calling self._resolve on that candidate or is_file. Do not use the resolved target's suffix. No extension normalization or additional filename grammar.
- For a matching suffix, construct the same spelling used by existing list_outputs: rel_dir.rstrip('/') + '/' + entry.name. Resolve THIS candidate through existing self._resolve exactly once. Catch only ValueError from that candidate-resolution call and skip that entry. Do not catch ValueError from unrelated operations or rewrite _resolve.
- On a successfully resolved candidate, call is_file on the RESOLVED path. If true append the original candidate spelling, not the resolved absolute target path. False skips it. Preserve other ordinary errors; do not convert unknown/error to false. Return the complete list after traversal, with ordinary partial work possible before an error but no partial successful return.
- Therefore, on a stable filesystem: ordinary in-root regular files and links to in-root regular files are included; links resolving outside root are skipped; missing/broken in-root links and directories are skipped by ordinary is_file; suffix applies to the link/entry name. A contained base-directory symlink follows the same _resolve behavior. Input spelling, including trailing slash handling, is not canonicalized beyond the existing prefix expression. Existing _resolve decides which rel_dir forms are allowed; do not add separate argument validation, path normalization or lexical policy.
- No caller permission policy, symlink ban, realpath cache, root mutation, locks, openat/dirfd/O_NOFOLLOW, extra probes, retries, fallback, broad exception framework or filesystem writes. Do not read any returned file content in the method.
- This is a listing filter under a stable namespace, NOT a security sandbox or race-proof access check. resolve itself traverses filesystem metadata, including target paths; do not claim zero outside-root metadata access. A path can change after validation, a hardlink can share an inode with another name, and mount/bind behavior is not inode-origin containment. Read-output and provider permissions retain their separate existing checks. No TOCTOU, process isolation, atomic snapshot, ownership, security or whole-task gain claim.
- Additional resolution calls have costs; no performance/RSS/Agent token-time-decision/GPU whole-task improvement is asserted. It is not repair of closed reference validation, event iteration, artifact/state publication or recovery features.

Official Python 3.12 pathlib documentation paraphrase only, no generation network: resolve follows symbolic links and removes '..'; non-strict resolution can retain nonexistent trailing components; is_file follows a symlink to a regular file and returns false for missing/broken targets, with other errors propagated. https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.resolve and #pathlib.Path.is_file . These facts do not prove race-proof containment.

## Fixed outer validation

Two small isolated src/tests/pyproject copies are frozen before generation. Original six ONCE; only on success revision SAME six plus the new file ONCE; each stage 600s:

- test_store_replay
- test_v7_materialization
- test_v7_lossless_codec
- test_v6_generation_snapshot
- test_v6_observation_artifacts
- test_v6_feedback_artifacts

Existing tests stay immutable. Each stage uses separate TMP/reference cache and native per-run CAS; shared artifact cache and all new flags are unset. No tests during generation, repeats, alternate fixtures after failure, acceptance thresholds, extra suite or closed-feature repair.

All other NEW tests are in-process. Exercise the actual new API with narrow explicit Sandbox/path/entry doubles where required, not a duplicated algorithm or AST-extracted loop. No global stdlib monkeypatch. Cover base ValueError/missing/non-directory, exact sorted spelling and suffix behavior, empty/custom suffix, regular files, directory entries, contained/external/broken symlink semantics with clearly labeled controlled doubles, existing _resolve use and order, one base resolve and one candidate resolve for each matching suffix, no is_file before candidate resolution, no resolution for suffix mismatches, candidate-only ValueError skipping, propagation of enumerate/sort/resolve/is_file errors and BaseException without retry, all old definitions literally unchanged. Preserve exact error identity when the new method does not introduce context operations. Do not turn real tests into boolean-only assertions or weaken expected values to agree with generated behavior.

## Exactly ONE native Linux CPU child and ONE new API call

Parent prepares ONE fresh, small, explicitly test-owned filesystem fixture. No existing sandbox, provider log or historical directory is read. Include root/out with regular a.py and z.py, ignore.txt, a directory named folder.py, and these symlinks: b_internal.py to an in-root regular target whose suffix is .txt, c_external.py to a regular file in a separately test-owned sibling outside root, d_broken.py to a missing in-root path, e_internal_dir.py to an in-root directory, f_external_dir.py to a test-owned outside directory. Use fixed deterministic small bytes and record exact link target spellings. Do not probe permissions or create loops/concurrency/native Windows cases. No provider process, listen/connect or model import.

Exactly one fresh Linux CPU child imports actual isolated framework through the normal root-first PYTHONPATH supplied by the runner. It creates Sandbox(root) and invokes actual list_outputs_confined('out') EXACTLY ONCE with the default suffix. No new API/path/resolve/is_file substitutions, sys.path/sys.modules/__file__/source-root tricks, second call, old list_outputs call or framework_source call in the child. Persist complete returned list and each value's actual type BEFORE semantic assertions; expected names are precisely ['out/a.py', 'out/b_internal.py', 'out/z.py'] in that order. First unexpected failure is recorded, never retried. All other new cases stay in-process, no extra child.

Parent inventory before/after covers every test-owned regular file's full bytes/base64-SHA-size and stat dev/inode/nlink/mode/mtime_ns, all directories, and symlink lstat metadata plus exact readlink text WITHOUT following symlinks during traversal. Include the explicitly owned outside fixture files directly as fixtures, never general outside-root traversal. Exclude atime. The API must not write or alter these objects. Parent verifies expected output and unchanged complete inventories; do not treat hashes alone or positive JSON as semantic proof.

Record exact argv and child script bytes/SHA, actual PARENT Popen PID immediately in a separate launch record inside ownership protection covering that write, FILE stdout/stderr, actual exit/wait/reaping, Python/platform, importroot and module SHA, complete result/error and known missing facts. Parent independently calculates correct full framework core BEFORE/AFTER: sorted .py/.md under src/kernel_optimizer, relative POSIX UTF8 path + NUL + 32 raw SHA256 file digest bytes. Save full ordered path-size-SHA inventory; never call a provenance API merely for the core or label one module hash as full core.

Both child and parent have enclosing finally for partial records before semantic assertions. Keep primary and report/cleanup exceptions separate, no silently successful report failure. All waits and test-owned terminate/kill/reap are bounded, including after kill, and protected against any BaseException. No unrelated PID cleanup or invented receipts. Distinguish emergency test child cleanup from listing semantics. /proc/OS exit observations or one successful fixture are not universal cleanup, race, syscall-trace, Windows or security proof. No performance/RSS experiment, large fixture, additional native arm, LocalExecutor, Tensor refs, model/Torch/GPU/PG, provider/network, profiler, tuning or gain threshold.

## Reporting and rollback

Describe only the explicit filtering capability and finite validation scope. Source difference is not an observed security incident or historical failure. Rollback removes only the NEW method/necessary import and new contract/test if later accepted; old APIs/callers/permissions remain unchanged. No automatic application, self-repair loop or old-campaign continuation. Preserve first outer failure.
