# Explicit lazy event iteration

Develop ONE new generic API from the delivered supported source. Current RunStore.iter_events parses the file and accumulates all Event objects in a list. This is a source allocation fact, not evidence of historical OOM, a bottleneck, corruption, or performance gain. The new caller-selected API avoids that internal cumulative list. This work is issue-informed, not unaided. Every older failed feature and model campaign is CLOSED; do not inspect or repair those implementations. This is event reading, not event recovery, export, synchronization, artifact ingestion, reference validation or state publication repair.

## Four allowed outputs

1. src/kernel_optimizer/store/run_store.py: ONLY add RunStore.iter_events_lazy(self), with necessary typing imports and adjacent comments. Return a native synchronous generator of Event objects. All existing definitions and methods, including iter_events, replay, append and write_state_snapshot, MUST remain literally unchanged.
2. src/kernel_optimizer/store/event_iterator_contract.md: exact public semantics and limits.
3. tests/test_v7_event_iterator.py: new tests only.
4. change.json: six nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

No environment option, config, automatic callsite migration, existing test edit, Agent/worker/evaluator/UsageLedger/wiring/snapshot/codec/provider/usedMD change. You may copy delivered run_store.py into its allowed output, not elsewhere. Do not change source, production or frozen copies.

Generation is STATIC ONLY. No API/CLI/pytest/framework import or copied generator/contextmanager/JSON/filesystem/hash/proc-fd dynamic probe. No process, thread, network, socket, model, Torch, GPU, PG, profiler, benchmark, childAgent, sys.path/sys.modules/PYTHONPATH/source overlays, auth/provider/history reads, unrelated /tmp source copies, evidence deletion, or dependency installation. AST parsing and compile without execution in memory are permitted. No py_compile and no extra checker files. Write tests but never execute them during generation. The outer helper preserves the first failure with no repair/retest/application. Terminal actual command review determines compliance.

## Exact new API semantics

- This API is explicitly lazy. Calling it returns the generator without accessing self.events_path, exists, open, JSON, or a file iterator. Its body starts on first iteration. Closing a never-started generator performs no file I/O. Do not implement an eager wrapper that opens the file before returning.
- On first iteration, preserve the existing missing-file check. If events_path.exists() is false, exhaust normally without opening. Otherwise open the path ONCE in text read mode with encoding='utf-8', ordinary newline behavior and ordinary buffering. Keep this single file context owned while the generator is suspended.
- Process the ordinary text-file iterator in its existing order. For each line use the same strip; skip empty stripped lines; call the same module json.loads once for each consumed nonblank line; construct Event with raw['seq'], raw['ts'], raw['type'], raw['payload'] exactly as the old code, then yield that Event. No additional schema/type/sequence validation, sorting, deduplication, field normalization, codec, JSON option change or error recovery.
- Do not call iter_events, replay, list/tuple materialization, read/readlines/read_text/read_bytes for the whole file, or retain a collection of all past Events. Do not preparse the next record while suspended at a yield. A text stream may prefetch bytes internally: this is NOT a promise of one syscall or byte-level no-read-ahead. No custom decoder, chunk parser, cache, mmap, index, parallelism or file follower.
- Every yielded Event and parsed payload is independently constructed as in the old loop. Duplicate sequence numbers, unexpected field types, extra JSON keys, Unicode, nonfinite JSON and ordinary malformed input follow existing JSON/Event semantics. Do not make a stronger schema contract. Earlier records can already have been yielded when a later line fails; the new API is deliberately not an all-or-nothing list operation.
- The owned file context exits on normal exhaustion, explicit generator.close(), or an exception propagated from iteration/JSON/Event construction or generator.throw(). Use ordinary Python context semantics, without catching, retrying, wrapping or suppressing the operation exception. A close error may replace an earlier exception with normal Python context; do not invent primary-preservation or ExceptionGroup policy. No file is owned if open failed before returning an object. Do not manually close in addition to context exit.
- A caller that stops early MUST explicitly close the generator (or use contextlib.closing at the call site). A for-loop break alone does not deterministically close a retained generator. Do not depend on GC, reference counting, finalizers, new registries or background cleanup. Keep the generator alive in tests of explicit closure. Existing caller code is not changed by this task.
- No new locks or atomic read snapshot. Missing-check/open races and concurrent append/truncate/rename are ordinary filesystem behavior, not guaranteed parity under mutation. Stable source file scope only. No tail-following, recovery authority, permission or symlink policy.
- This removes an internal list of all records; the current line, parsed object, generator frame, stream buffers, consumer-retained Events and Python allocator remain. Long single lines are unbounded, transient old/new objects may overlap, and callers can accumulate everything. No total-memory/RSS bound or uniform speed claim. No Agent token/time/decision or GPU whole-task gain is requested.

Official Python 3.12 documentation paraphrase only, no generation network: a generator body starts when resumed; close injects GeneratorExit into a suspended generator and propagates other exceptions. This supports the ownership mechanism, not universal cleanup under OS death/hangs or consumer neglect. https://docs.python.org/3.12/reference/expressions.html#generator-iterator-methods . No exact implementation beyond these public requirements is supplied.

## Fixed outer checks

Two small src/tests/pyproject copies are frozen BEFORE generation. Original six files ONCE; only if they pass, revision SAME six plus the new file ONCE; each stage 600s:

- test_store_replay
- test_v7_materialization
- test_v7_lossless_codec
- test_v6_generation_snapshot
- test_v6_observation_artifacts
- test_v6_feedback_artifacts

Separate per-stage TMP/reference cache and per-RunStore CAS; shared artifact cache and all new flags unset. Existing tests remain immutable. No old failure fixes or extra suites, repeats, tuning or positive gain threshold.

All other new tests are IN PROCESS and exercise the actual new method, not a duplicated loop, AST-extracted execution or a patched implementation. Use narrow module-owned JSON/Event doubles and explicit self.events_path/file doubles where needed; do not globally patch pathlib, os, json or other stdlib modules. Cover no work until next, close before start, missing/empty/blank files, exact full ordered Event fields/payloads against old list API for a stable small fixture, one parse per yielded nonblank line, no parse of a later malformed record until resumed, subsequent valid content not visited after error, Unicode/newlines/nonfinite/duplicate keys, exact field lookup priority, one open and one context close. Cover normal exhaustion, early close with retained generator, ordinary read/parse/construct/open/close faults and BaseException, including combined context-close masking and generator.throw. Test doubles are not OS or concurrency proof. Do not weaken an assertion to fit implementation guesses; no dynamic probes during generation.

## Exactly ONE native Linux CPU child, TWO generator instances

One fresh Linux CPU child imports the ACTUAL isolated revision through the normal root-first PYTHONPATH supplied by the runner. No child import-path manipulation, __file__ rewrite, source root redirect, fake API, path/file substitution or generator implementation patch. No additional child, arm, retry, LocalExecutor, real provider/network, model/Torch/GPU/PG/profiler/benchmark. Other new tests must not spawn.

Parent creates ONE fresh small RunStore with all flags unset: the normal RUN_CREATED plus TWO explicit small deterministic append calls, including nested integer/Unicode/None/list/escaped-newline payloads. Persist full initial events bytes and the complete ordered expected Event values including actual timestamps using existing iter_events ONCE as fixture setup. Preserve manifest/events/artifacts and full run inventory with bytes, SHA, dev, inode, nlink, mode, size, mtime_ns; exclude atime. No preexisting run or private history is read.

The child opens this actual store once. Invoke iter_events_lazy EXACTLY TWICE, sequentially, over the same unchanged log:

1. Retain the first generator, consume it completely, save ALL three Event fields and full ordered nested payloads, completion/StopIteration, and the actual imported Event type. Retain the exhausted generator; do not use GC as closure proof. Record Linux /proc/self/fd entries pointing to the owned events file before iteration and after exhaustion, without opening that event file for these observations. No descriptor belonging to this iterator should remain after exhaustion.
2. Only after persisting the first outcome and verifying its expected values, create the second retained generator. Record no event-file descriptor before its first next, obtain and persist the complete first Event, record the actual open event-file descriptor(s) via /proc/self/fd and os.fstat, then explicitly close this generator ONCE. Immediately record the selected actual descriptor's fstat result/errno and the target fd entries after close while retaining the generator object; do not fabricate an fd or assume EBADF without recording it. No descriptor close by the observer and no test auto-close before the lifecycle observation. No further record consumption from this second generator. Persist the second outcome before assertions. First unexpected failure stops the second invocation; no repair or retry.

Native /proc FD observations are Linux-only, may race with unrelated descriptor activity, and are not a cross-platform or universal resource-release proof. Record actual facts rather than claimed close counts; controlled in-process tests establish method call counts. No event-file/API substitution, no extra get/list call in the child, and no syscall tracing, perf/RSS comparison or large fixture.

Save exact argv, child script bytes/SHA, immediate actual PARENT Popen PID in a SEPARATE file inside ownership protection BEFORE waiting, FILE stdout/stderr, Python/platform, import root and module SHA, real exit/wait/reaping and known missing facts. The Popen ownership protection must cover launch-record writes too; handle any BaseException with bounded test-owned terminate/kill/reap, never unrelated processes or unbounded postkill wait. Distinguish emergency test cleanup from generator close.

Parent independently calculates the complete framework core and ordered source inventory BEFORE and AFTER. Exact existing core algorithm: sorted .py/.md files under src/kernel_optimizer, each relative POSIX path encoded UTF-8 followed by NUL, then the 32 raw SHA256 digest bytes of that file; do NOT substitute full file bytes or hex text. Record file count and schema; do not call framework_source merely to obtain the core. Native child module SHA is separate from parent full core. Preserve source and run inventory bytes/stat unchanged, excluding atime only.

Both child and parent enclose partial evidence in their own finally BEFORE semantic assertions; failures of report writing/cleanup remain separate from the primary error and cannot silently report success. Include partial unknown facts explicitly, no invented results, PIDs, closure receipts or timestamps. Persist full results, fd observations, errors, logs and inventories, not just booleans or hashes. API-level success is not universal all-failure evidence persistence/cleanup proof. Hangs, process death, memory allocation failures and hostile callbacks are outside guarantees.

## Reporting

Report source capability and measured scope honestly. Native success is finite real file/generator lifecycle evidence, not performance or whole-task improvement. Rollback removes only this NEW method/typing imports/contract/test if later accepted; old APIs and call sites never change. No automatic application, no recovery rewrite, no closed-feature repair. The outer first failure is preserved.
