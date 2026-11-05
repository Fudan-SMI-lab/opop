# Explicit bounded-memory file artifact ingestion

Implement ONE new generic public storage capability in the supplied supported source. This is a new file-to-CAS ingestion API, not a change to any closed export, codec, reference cache, event scan, worker limit or model campaign. Only current source/tests and generic evidence are supplied. Use the same real ProjectAgents developer session and existing tools. No child agent, report/integration role or synthetic optimization pipeline. Do not assume a performance improvement.

## Outputs and generation boundary

Write exactly these five outputs, complete files at their relative paths:

- `src/kernel_optimizer/store/run_store.py`
- `src/kernel_optimizer/store/artifact_file.py`
- `src/kernel_optimizer/store/artifact_file_contract.md`
- `tests/test_v7_artifact_file.py`
- `change.json`

Only add the new method and necessary imports to run_store.py; existing methods remain unchanged. Do not change existing tests, materialization.py, codecs, readers, configuration, Agent delivery, snapshots, runtime/worker/evaluation or any used Markdown contract. The new contract is developer documentation only. change.json has six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback.

Generation is STATIC ONLY. You may inspect supplied files and relevant current supported generic framework source. AST parse/compile without execution is allowed. Do not run pytest, a CLI, any target API, storage/read-write/compression probe, benchmark, Torch/model/GPU/PG/profiler, worker or subprocess fixture during generation. No py_compile, dynamic imports, network, nested Agent, source copies/overlays/path hacks, sys.path/sys.modules changes, private provider/config/history body reads, source/production overwrite or deletion of evidence. Do not read closed implementations, candidates, workload artifacts or old failures. The outer controller performs the fixed checks once after your final files; you cannot inspect outcomes and regenerate.

## Source facts and purpose

The current RunStore.put_artifact accepts bytes/str. A caller ingesting an existing file must first materialize its entire contents in memory. Existing store_blob supports raw/compressed representations and atomic publication; existing readers and representations must remain unchanged. Add an explicit API for byte-exact RAW file ingestion without a whole-source buffer. This may reduce caller-side retained memory; it can increase IO and does not establish Agent time/token/decision or whole-task/GPU improvement.

## New public API contract

`RunStore.put_artifact_file(source: Path, name: str = "artifact") -> str` returns the same `sha256:<lowercasehex>` identity as existing `put_artifact(source.read_bytes(), name)` for the same complete raw bytes. New helper implementation belongs in artifact_file.py. New API is opt-in by explicit call, no environment feature flag, no automatic callsite conversion.

The source must be an existing regular file. Explicitly reject a symlink source or nonregular source with a clear error, never silently follow an unsupported source. Record/check the opened-file identity and final pathname/open-file metadata sufficiently to detect observed replacement, truncation, size or mtime/ctime changes during ingestion; fail rather than publishing a known inconsistent source. Do not claim a filesystem snapshot or immunity to undetectable concurrent mutation. Reading an open descriptor does not make the source immutable.

Consume source data with bounded reads, each at most 1MiB. No unbounded read/read_bytes, mmap, full-file bytes/str/join/list retention, JSON parsing, decoder, encoder or content transformation in the new ingestion path. File size is not a memory budget. Small fixed metadata and hash state are permitted; retained memory scales with bounded buffers and runtime overhead, not a claimed RSS cap. Empty files and arbitrary raw bytes, including codec-looking prefixes, retain exactly those bytes; this API does not interpret source format.

Content identity is the full SHA256 of the bytes ingested and exact byte count. Complete a private staging object and verify its full bytes/hash/size before any final CAS name is published. Never publish partial bytes at a final digest name. Use exclusive no-clobber publication: an existing or concurrently winning digest pathname must not be replaced, truncated, chmodded or linked to mutable source. Verify an existing winner's full RAW bytes/hash/size with bounded reads before treating it as an identical object. Symlinks/nonregular targets or mismatches must fail, preserving the existing target. A preexisting compressed representation at that same raw-content digest is deliberately unsupported by this NEW raw-file API: return a clear conflict/error, do not decode/overwrite/repair/fallback. Existing APIs retain their previous behavior for those representations.

Never hardlink the user source into CAS. CAS storage must have independent inode identity from source, so later ordinary source writes do not mutate published content. Exact byte preservation and source/CAS independence are requirements; no power-loss durability, filesystem isolation or universal hostile-concurrency claim.

Capture existing KERNEL_OPT_ARTIFACT_CACHE selection once for this call. With it absent, publish in this store's artifacts directory. With it present, publish a fully verified raw object in that shared cache, then materialize a verified immutable alias into this run's artifacts directory without overwriting any existing object. Run/shared CAS hardlinks are allowed as existing intentional immutable aliases; user source must remain independent. Cross-filesystem fallback may use a bounded independent copy, with the same complete verification and no-clobber requirements; unsupported/native IO failures propagate, no automatic retry. Do not reuse an overwrite-on-replace path that violates the new exclusive target contract. Never remove user files, another writer's destination or unrelated staging files. Cleanup only a staging pathname created and owned by this call; preserve primary failure if cleanup itself fails, retaining separately inspectable cleanup context. This is limited staging ownership, not a new general cleanup subsystem.

Append the usual human-readable index entry only after successful publication in this run. Returned ref must point to the complete run-local raw object. Keep name/index semantics aligned with put_artifact; do not append a success index on earlier failures. If index append fails after CAS publication, surface failure and retain the published object; no transactional rollback fiction. No event append/replay/sequence changes. No old store_blob/materialize/codec/export behavior changes. No global/crosscall cache or skipped verification based on stat/filename alone.

## Fixed CPU checks

The outer helper freezes two small copies before generation. It runs the original six files ONCE, then the revision with those identical six plus the new test file ONCE, each 600s:

- test_store_replay.py
- test_v7_materialization.py
- test_v7_lossless_codec.py
- test_v6_generation_snapshot.py
- test_v6_observation_artifacts.py
- test_v6_feedback_artifacts.py

Original failure stops revision. Any suite failure remains failure. No existing-test edits, automatic repair, retry or application. Per-label temp/reference cache and per-RunStore CAS; shared artifact cache is unset by the outer helper except explicit test-owned cache fixtures.

New tests exercise the public API and complete raw byte equality, source/CAS inode independence, source mutation after successful ingest, empty/Unicode/binary/codec-looking bytes, exact ref/name index, shared/local CAS identity, existing equal/conflicting targets, concurrent-destination race, compressed-existing conflict, bounded reads, short write/read and permission/ENOSPC faults, source-change detection, cleanup-primary-error chains and untouched old methods. Use small in-process storage fixtures and labelled fault doubles for adversarial interleavings and cross-filesystem fallback. Do not claim those doubles are native concurrent/multiplatform proof. Preserve test inputs and reports; deliberate source mutation uses new test-owned files only.

There must be exactly TWO new child processes in this test file, not additional helper processes for unit cases. One fixed NEW 64MiB regular raw JSON fixture, created by parent before either child, then two fresh sequential CPU subprocesses on the SAME isolated revision: legacy source.read_bytes()+put_artifact once, then new put_artifact_file once. Use distinct fresh run/cache directories per arm and identical source bytes. No tuning, repeat, third arm, positive memory/time threshold, real Agent/model/workload/LocalExecutor/GPU/PG/profiler. This is a CPU storage fixture, not a synthetic optimization campaign.

Persist full child entry bytes and actual argv/PID immediately after successful launch, then each child's own full completion in a finally before assertions or the next arm. Use file stdout/stderr, bounded waits, and ownership-safe termination/reaping only for test-owned children. Never invent PID, exit, receipt or missing output. Evidence-writing failures must not silently mask the primary exception. Do not persist only after both children return. Record full stdout/stderr, exact source and destination paths, full-file SHA256/byte count, device/inode/nlink, complete returned ref/index records, actual exit/reaping, and child `/proc/self/status` VmHWM value with KiB/Linux/method identified. Child must report before semantic assertions. Record call elapsed from monotonic with units; constructor/import/fixture generation and post-call complete verification outside timer, legacy read_bytes explicitly INSIDE the legacy ingestion timer. Peak is whole child lifetime, not interval-attributed. Fixed arm order, imports, pagecache, verification and scheduling confound comparisons; no stable speedup/whole-task gain inference.

Use bounded full-byte comparison/hash verification of every source/destination, not top-k/prefix/stat-only proof. No large local artifacts; everything stays in outer test TMP/server. Structural bounded-read tests are distinct from measured RSS. Snapshot/replay regression evidence uses existing controlled providers, not a real model invocation. No new tensor references are required by this feature; any existing suite references are only current-batch artifacts.

## Review and limits

Success JSON and a passing suite are not semantic proof. Terminal review covers all commands/outputs/write chains, final code, exact original/revised assertions, complete native child IO and bytes, corruption/race/cleanup behavior and compatibility. Do not claim full task resource gain solely from CPU memory or IO counts. API offers explicit bounded ingestion of files, not automatic optimization, durability, security or source immutability. Exact selective application is possible only after supported semantic review; no production change or publication now.
