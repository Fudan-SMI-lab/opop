# Bounded-memory full-byte export of existing uncompressed evidence

Implement one narrow generic framework change using the supplied supported source. You are a code developer, not a report role or a workload optimizer. Use the SAME ProjectAgents/model/tools. No old workload, model, adapter, candidate, trace, failed implementation, algorithm, group or collector is supplied; do not search for them. This is new export IO work, not a repair of any closed feature.

## Concrete current issue

The supported evidence_access.query calls _read_dataset before its export branch. For a raw CAS dataset, read_blob reads the entire file into a bytes object and verifies SHA. _export writes those bytes to an independently/exclusively created destination and then dest.read_bytes allocates another complete bytes object for verification. A full-byte export needs neither JSON parsing nor whole-file Python buffers. Existing exact datasets, catalog and captured inventory are authoritative.

Add an explicitly enabled path that exports UNCOMPRESSED CAS datasets using bounded IO buffers. Preserve full original bytes; no row filtering, normalization, summary, transcoding or changed JSON. Raw CAS identity remains SHA256 of complete bytes. Do not change compression formats, encoding, storage, single-query semantics or snapshot replay. Existing zlib and zstd container formats deliberately retain the current full-buffer export path. This limited fallback is declared before outcomes, is not a retry after failure, and must not be claimed memory-bounded. Do not add a streaming decoder or new dependency.

Allowed outputs ONLY:

- src/kernel_optimizer/project/evidence_access.py
- src/kernel_optimizer/store/stream_export.py (new small IO helper)
- src/kernel_optimizer/store/stream_export_contract.md (new developer contract)
- tests/test_v7_evidence_stream_export.py (new)
- change.json

No changes to existing tests, config, agents, used prompts/contracts, materialization/lossless codec, snapshot, evaluator, runtime/worker, workload or acceptance. New developer contract is not delivered to any Agent automatically.

## Opt-in and exact behavior

Owned environment KERNEL_OPT_EVIDENCE_STREAM_EXPORT: unset or exact "0" off, exact "1" on; other values explicitly rejected before an export performs IO beyond necessary argument validation. This is an export implementation choice, not candidate permission or quality waiver. Non-export queries remain unchanged, including their full-JSON parsing cost. Do not mutate environment in library code. Default-off public API/CLI behavior remains the existing one, with no new payload keys or files. No extra Agent or capability delivery.

On applies only to the existing explicit export selector. Preserve catalog pin/hash/location/schema validation, dataset allowlist and metadata, exact bytes/hash/count, error classification and normal validation precedence, destination outside the CAS/store, parent existence, exclusive creation including races, independent inode/no mutable CAS hardlink, and the existing success JSON schema/values (including exclusive_copy). No arbitrary input path, hidden dataset selection, query expansion, implicit export or CAS modification. Existing id/pointer/page/catalog query responses and export of compressed objects stay compatible.

For raw input, verify complete original SHA and declared byte count with bounded reads BEFORE publishing destination content. Then copy through bounded buffers from the verified opened source, retaining verification sufficient to reject source corruption/change during copy. Verify destination with bounded reads too; never Path.read_bytes, unbounded read(), mmap, join-all-chunks, full bytearray/list, JSON parse or another whole-file allocation in this enabled raw dataset path. Catalog remains the existing small full JSON path. Choose one documented fixed chunk size, no tuning loop. No cross-call cache. SHA/size failures must be explicit, never reported successful, and never silently retry or fall back to full-buffer raw export. A file descriptor pins an inode, not immutable contents; document remaining filesystem/concurrency assumptions.

Retain the currently supported exclusive destination publication semantics; this task does NOT invent a new atomic publishing or cleanup system. On write/verification failure, preserve actual partial output consistent with the current API, preserve the original error chain and do not delete user data. Existing/racing destinations remain untouched. No source/target replacement, compression/migration, temporary trace spooling, cleanup callbacks, global patch, resource pool, or atomic-publisher retrofit. No universal FS isolation/security/durability claim. If a validation/error-order corner case genuinely needs another bounded pass, retain exact behavior and disclose the extra reads, do not waive existing checks to obtain a lower IO count.

## Scope boundaries

No model/worker/GPU/PG/synchronization, workload calls/reset/warmup/profiler/collectors, quality/precision/timing/coverage/noise/acceptance modification. This change addresses host-side full evidence export memory only. It does not establish model performance, Agent token/time/decision benefit, CPU query complexity, communication savings or whole-task gain. IO volume/time can increase; report actual observations separately. Compressed fallback and non-export queries still allocate complete data. Keep old full-buffer APIs untouched for other consumers.

## Required isolated tests and persisted evidence

The controller freezes two small original/revision source/test copies before generation. It runs exactly once each: six unchanged original regression files, then the same six plus your new test, 600 seconds per suite. Original failure stops revision. No existing test changes or runtime/test repair after an outer failure. The first result and all failed assertions remain authoritative. Test success is not semantic approval or application.

Six original files: test_v7_optimizer_evidence_access.py, test_v7_materialization.py, test_v7_lossless_codec.py, test_v6_generation_snapshot.py, test_v6_observation_artifacts.py, test_v6_feedback_artifacts.py. Each label has its own TMP/reference cache and native per-RunStore CAS; shared artifact cache unset. This is not a retest or fix of historical failures.

New tests must exercise the actual public CPU evidence_access API and CLI through the normal package import and real on-disk RunStore/catalog/CAS. Provider/read/write fault doubles may supplement these but must be identified. No monkeypatch source import, fabricated package, sys.modules overlay, direct-file CLI workaround or reference/quality shim. Do not touch older model data, evidence or caches. No tensor/model references needed.

Meaningful required cases: off unchanged; raw full-byte export identical to off (including NUL and non-ASCII bytes where valid catalog creation permits); empty/short files and chunk boundaries; invalid flag; missing/corrupt source, digest/length mismatch, source mutation; destination parent/store guard/existing destination; a target created at the exclusive-open race; partial write failure and retained partial file; unchanged id/pointer/page/catalog responses; compressed zlib/zstd fallback exact bytes and unchanged format; no full dataset reads in the enabled raw path using a narrow reader counter/fault spy in addition to real CLI. Preserve all errors/results, no retry-until-pass. Do not conflate metadata-validation fixtures with native source corruption.

Include one fixed resource observation with an ordinary valid raw JSON dataset of 64 MiB, built once as an owned CPU test fixture. Use separate fresh CPU subprocesses for off and on, one export each, with exact same data/catalog; also a small genuine zlib and zstd compressed export through the real CLI. This is a storage/API regression fixture, not a synthetic model optimization pipeline. No parameter/size search, warmup or bonus benchmark. Persist actual argv, PID, exit, complete stdout/stderr, destination byte count/full SHA/inode/nlink, and child peak RSS from the OS (record units/platform and method) plus elapsed time. Do not use in-band invented counters as RSS. Import overhead/OS page cache/order confound timing; do not assert a brittle speedup or generalize this to whole-task gains. A structural bounded-reader test is authoritative for allocation shape; report measured peaks without repairing tests to obtain a positive outcome. Keep test data at most about 256 MiB total, no source/models/repo copy.

Ensure assertions examine actual return keys, CLI exit/outputs and correct paths. Persist the full native CLI records before assertions that might fail, so failure does not erase underlying evidence. A failing expected-error CLI may be a passing test, but preserve its actual nonzero exit. No self-report-only positive result. Full fixture bytes remain on SERVER. Existing snapshot/immutable inventory/replay tests must still pass; no modifications to those implementations.

## Generation discipline

During THIS code-generation session, only inspect supplied/public current framework source/tests and statically write allowed outputs. Do not run pytest, public/private CLI, target API, dynamic import/probe, profiler, tensor/model workload, executor/worker, GPU/PG, nested Agent, network search/install, or tests. Static AST/compile checks are permitted; do not execute extracted target functions or delete generated evidence. The controller performs the declared fixed tests once after delivery.

Do not use PYTHONPATH/sys.path/sys.modules, overlays, borrowed libraries, authentication-provider modules, proxy or model environment detours. Do not read private provider bodies/configs, server histories, old candidate/adapter/trace/report files, or copy source trees. Ordinary allowed source read/write is not a filesystem sandbox: remain within the declared task. Do not overwrite baseline or production, remove artifacts, rewrite failed logs or propose repairs/retests.

Produce the five output files at their exact paths. change.json requires six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Describe real design and limitations, do not claim tests executed during generation. Rollback is flag unset/0 and unchanged supported runtime; generated code remains isolated until terminal semantic review. A supported result may be applied selectively and used in a later NEW ordinary project; never reopen a closed workload or failed feature.
