# One generic bounded-memory startup log tail change

You are the SAME real GLM framework developer, using the normal ProjectAgents/tools configuration. Produce the requested code and tests from current generic framework inputs. This is ONE generation, followed externally by fixed original and revision CPU suites. Do not run tests or probes yourself. No repair loop or automatic application is authorized.

## Source-supported problem

The supplied agents/runtime.py has OpencodeServer._wait_healthy. When the existing process poll reports exit, it executes `self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]`. Only the last 2000 decoded characters reach the existing AgentCallError, but the entire decoded log is retained first. This is a source-level memory cost, not evidence that any historical server failed from memory pressure. No old private log, provider config, session history, model, candidate, adapter, trace, failed feature implementation or workload feedback is supplied.

Implement a bounded-retention replacement at this one diagnostic read point. The Agent startup failure semantics and all unrelated runtime behavior must remain unchanged. This is ordinary framework resource work, not a workload optimizer, report role, new collector, historical recovery, or a repair of any closed feature.

## Required behavior

Add `kernel_optimizer.agents.log_tail.read_startup_log_tail(path: Path) -> str`, with the fixed existing 2000-character result. It must equal `Path(path).read_text(encoding="utf-8", errors="replace")[-2000:]` for an unchanged finite file, including empty and short files, UTF-8 BOM, supplementary characters, combining characters, embedded NULs, invalid UTF-8, incomplete trailing sequences, and text-mode universal newline conversion (CRLF and CR to LF). Count Python Unicode characters, not bytes or lines. Preserve trailing newlines. Other Unicode line separators must retain their original characters. Malformed UTF-8 is replaced exactly as the legacy decoder does; do not drop bytes, decode fragments independently, invent clock/encoding metadata, or silently switch encodings.

Read through normal EOF using bounded chunks, each requested read at most 65536 decoded characters (or at most 65536 bytes with equivalent incremental decoder/newline behavior). Retain only bounded working state and the result tail, not all prior chunks or lines. No read(-1), read_bytes, wholefile read_text, list/readlines/join of the full log, mmap, whole unbounded line buffering, cache, seek-from-end heuristic, repeated full read, source rewrite, new logfile, compression, deletion, migration or provider-log scan. Memory is bounded by chunk/decoder/tail state, not a claim about process RSS, allocator overhead, or a hard memory cap. All input still gets decoded; CPU/IO need not decrease. A very long line must not grow retained state with that line's length.

Use the helper ONLY in the existing exited-process branch of OpencodeServer._wait_healthy, replacing the read expression and adding necessary import(s). Leave the existing OSError catch and empty-tail fallback at the same caller boundary. Helper OSError, including a late read error, propagates; no partial tail success or second read/fallback. Other exceptions retain their actual type; do not broaden handling. Preserve the complete AgentCallError message, URL/returncode/spacing, conflict classification, configured startup attempts, sleep/HTTP/poll/deadline behavior, spawn/reap/stop ownership, and provider/runtime configuration. No real server or provider is started by tests. Existing startup retry implementation is untouched; this task adds no retry.

No new environment flag/config/Agent delivery/used contract changes. The small helper is explicit; the sole existing callsite uses it automatically. No workload/GPU/PG/synchronization/worker/collector/quality/timing/precision/noise/acceptance change. Source appends/truncation/replacement during reading are not an atomic snapshot; do not claim filesystem isolation, confidentiality redaction, durability, or universal cleanup. Do not add unrelated source stability checks that change the old API's behavior.

## Allowed five outputs

- src/kernel_optimizer/agents/runtime.py (only this diagnostic expression and necessary imports)
- src/kernel_optimizer/agents/log_tail.py
- src/kernel_optimizer/agents/log_tail_contract.md (new developer contract only)
- tests/test_v7_startup_log_tail.py
- change.json

Do not modify existing tests, config, ProjectAgents, server lifecycle, provider queues, workers, snapshots, storage codecs, or used Markdown. Return each file at the exact named sandbox-relative path. change.json has six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Describe actual limits; do not claim measured improvement before execution.

## Fixed external regression sequence

Two small src/tests/pyproject copies already exist outside your sandbox before generation. External helper first runs the original SIX files ONCE; only if all pass does it run the same SIX plus your new test file ONCE on the isolated revision. Each suite has a 600-second timeout. Original failure stops revision. First revision failure is retained, no patch/retest/application.

Fixed six: test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py. Each label has its own TMP/reference/per-run CAS, shared artifact cache unset. Existing socket/platform/provider fixtures remain what they are; do not widen them into external service/model/GPU tests. Existing generation replay tests use controlled clients, not historical sessions. Existing tests must not be rewritten.

## New CPU evidence, exactly two subprocesses

Use one NEW fixed 64MiB logfile fixture. Construct it in bounded chunks in the parent, with a long unbroken ASCII region and a predetermined small suffix containing CRLF, standalone CR, multibyte Unicode, malformed bytes, and incomplete trailing UTF-8. This fixture contains no private/provider/user data. Keep complete source bytes on the server. The source must be identical for both arms.

The new test file launches exactly TWO fresh CPU subprocesses, sequentially: legacy read_text(utf-8, errors=replace)[-2000:] once, then the new helper once, using the same isolated revision and interpreter. No third arm/repeat/tuning/benchmark loop/positive gain threshold. No additional child processes, LocalExecutor, model, Torch, GPU, PG, profiler, real opencode server, network or provider calls. All other new tests must be in-process pure API or clearly labelled IO/clock/process/HTTP doubles. New child-script entrypoints may import the framework normally from the helper's already configured PYTHONPATH; do not reconstruct or override it, use source copies, dynamic loaders or sys.path/sys.modules hacks.

Time exactly the single corresponding read call with time.monotonic(); construction/import/postverification outside. Save the FULL returned 2000-character-or-shorter string and its full UTF-8 encoding/hash, not a summary or truncated preview. Assert exact legacy/new equality only after both arms have independently persisted their evidence. Preserve source SHA256, full size and stat device/inode/nlink before and after; verification may stream the complete file. Capture each child's own Linux /proc/self/status VmHWM in KiB, method and platform, plus call elapsed time. Whole-child peak is not interval attribution. The legacy full string may be temporary and released before reporting; do not retain it intentionally to magnify memory differences. Fixed order/pagecache/import/scheduling confound time/RSS; no stable performance, Agent token/time/decision, GPU or whole-task gain claim.

Use ordinary FILE stdout/stderr, not PIPE. Record actual argv, complete script bytes/hash and PID immediately after successful launch, then put launch-evidence persistence inside the child-ownership try/finally. Persist each arm's completion, returncode, observed reaping, complete stdout/stderr, complete returned string/report and actual missing facts BEFORE assertions and BEFORE the next arm. Bound waits and cleanup of only owned children. Preserve the first failure if evidence IO or cleanup also fails; keep separate inspectable secondary failures without pretending persistence succeeded. Do not invent PIDs, exit codes, receipts or output when unavailable. Never delete failure evidence. This storage fixture is not an optimization pipeline.

## Meaningful in-process checks

- Exact parity with the legacy expression on fixed small binary cases and boundaries around the chosen chunk size: CR/CRLF split at boundaries, each UTF-8 sequence length split, invalid continuation/overlong/surrogate/too-large encodings, final incomplete sequence, BOM, NUL, non-newline Unicode separators, empty/short/exact2000/long strings, no trailing newline, and an oversized single line.
- Instrumented bounded reads that distinguish requested size from returned bytes/chars; normal EOF returns length zero. Do not fail a correct implementation merely because EOF has zero returned bytes. Establish complete traversal and bounded retention without counting test postverification reads as implementation IO. Do not impose brittle positive RSS/time thresholds.
- Late read OSError, missing path, directory/open failure propagate correctly; owned handles close on normal/error paths. Use labelled controlled faults, no real permission or global filesystem damage.
- Drive the actual OpencodeServer._wait_healthy exited-process branch with process/clock/HTTP doubles and only a NEW small fixture log. Verify the complete error text including exact tail and URL/rc; no HTTP request after an already exited process. Missing/late-fault log yields old empty-tail error. Healthy and timeout branches do not read logs. The helper's read failure must not become a new retry. Do not invoke actual start(), real server, real network, historical recovery or change existing retry algorithms.
- Verify all other runtime methods/exports remain unchanged, fresh generation snapshot/replay behavior comes from the fixed existing tests. Do not force private provider config/history reads to claim realistic integration.

## Generation restrictions and boundary

During THIS Agent generation you may read supplied/current generic source/tests and write only the five outputs. Static AST parse/compile WITHOUT execution is allowed; no py_compile/pycache. Do not execute the target/helper/storage API, decoder probes, CLI, pytest, subprocess, worker, compression/tensor/memory/benchmark tests, Torch/model/GPU/PG/profiler/network. Do not launch child Agents, make source overlays/copies, mutate path environment, dynamically import modules, read private provider config/history, overwrite source/production, or delete evidence. Normal tool host operation is not authorization for target execution. External fixed tests run after generation and are the only dynamic validation.

No after-test repair, no automatic application. Only full terminal semantic and actual execution review can support selective application and new ordinary use. Failure remains closed and cannot be used as a request to keep repairing. Rollback restores the one original diagnostic read and removes the new helper/contract; current source and production stay unchanged throughout this batch.
