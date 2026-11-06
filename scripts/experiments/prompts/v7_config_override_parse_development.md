# Independent framework task: parse an override value before dictionary mutation

Use only delivered CURRENT generic source/tests/evidence. ONE real GLM static code-generation task, no repair turn. Earlier campaigns and failed features are CLOSED. Issue-informed, not unaided. This task concerns the ordering inside _apply_override only; it does not change configuration policy or the YAML root dispatch in load_config.

## Exactly four outputs

1. `src/kernel_optimizer/config.py`: only the narrow reordering inside `_apply_override` described below and necessary adjacent comment.
2. `src/kernel_optimizer/config_override_parse_contract.md`.
3. `tests/test_v7_config_override_parse.py`.
4. `change.json`: nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

Preserve all other bytes literally, including CRLF if present. All classes, fields, defaults, policies, imports, every other definition and all of load_config remain unchanged. In _apply_override retain the first dotted.split call, the existing node assignment, loop/setdefault arguments and final target expression. Do not add another helper, flag, caller change, parser, validator or exception framework. No existing test/config YAML/agents/worker/executor/usage/provider/store/snapshot/reference/codec/used MD change. Full public config source is supplied for preservation; historical comments are not new targets. Do not read historical artifacts or failed implementations.

## Required semantics

Keep `keys = dotted.split(".")` first. Immediately afterward, evaluate the existing `yaml.safe_load(value)` ONCE and save its returned object. Only AFTER it returns successfully, execute the existing `node = data`, loop through keys[:-1] with `node.setdefault(k, {})`, and assign the SAME parsed object to `node[keys[-1]]`. Keep implicit None return. Move the YAML parsing comment as appropriate. No reparse, coercion, truthiness check, copying of parsed objects, key normalization or new schema/type validation.

The old source can create empty nested dictionaries before YAML parsing fails. The narrow new boundary is that a parse failure occurs before ANY access or mutation of the input data dictionary. A dotted.split failure still precedes parsing. Exact parser exception object, independently saved explicit cause and ordinary context must propagate, including catchable BaseException. No catch, retry, fallback, wrap, suppression or cause overwrite. After successful parsing, existing traversal and assignment failures propagate normally and may leave partial dictionary mutations. This is NOT a transaction, rollback, general atomicity or immutable-input guarantee.

For successfully parsed values, preserve existing key splitting, dotted/empty key handling, traversal, setdefault behavior, overwritten values, parsed None/bool/numeric/string/list/dict objects and their identity. A malformed value now takes precedence over later traversal/assignment errors; state this intentional error-priority change. No promise for hostile or concurrent objects beyond the controlled tests. No global configuration error ordering or universal compatibility claim.

Source ordering is the evidence for this capability gap. It is not evidence of historical corruption, loss, incidents, security exposure, OOM, bottlenecks or performance gains. Full YAML input/parser/model memory remains. No Agent token/time/decision/GPU whole-task gain, size limit, security boundary, durability, atomic filesystem snapshot, universal cleanup or Windows guarantee.

Official background, paraphrase only: https://pyyaml.org/wiki/PyYAMLDocumentation documents safe_load returning standard Python objects and parsing errors as YAMLError, with Mark location information. Do not browse or run probes during generation.

## STATIC ONLY generation

Read delivered inputs, copy the one source to its allowed output, then edit only the four outputs. In-memory AST parse/compile of allowed Python files and embedded child code, without execution, is allowed. No pytest, CLI, framework import (including import just to print __file__), copied parsing/mutation algorithm, YAML/JSON/Pydantic/hash/filesystem/clock/descriptor/context-manager probe, third-party interface inspection, process/thread/worker/model/Torch/GPU/PG/provider/network/benchmark/profiler/child Agent. No extra checker or assembly files, py_compile, /dev/null experiments, private provider config/history/snapshot bodies, old source copies, unrelated /tmp reads, deletion, overlays, sys.path/sys.modules/__file__ hacks or production writes. Ordinary source reads/edits are not behavioral experiments. Delivery does not establish consumption/compliance; filesystem is nonhermetic.

## Fixed validation

The external helper creates two small src/tests/pyproject copies BEFORE generation. Original fixed six ONCE; only after success, revision SAME six plus the new test ONCE, 600s per label. Fixed: test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py. Do not edit or add old suites, especially historical configuration campaigns. Shared artifact cache and experimental flags unset; per-label TMP/reference paths. First failure preserved, no repair/retest/application. Existing fixed tests are dependencies, not additional new experimental arms.

## In-process actual API coverage

Call the actual imported _apply_override. Use narrow module-owned YAML facade binding and owned mapping/key doubles for controlled operation observation. Do not globally patch stdlib, copy the algorithm, execute an AST replacement, or run filesystem/process/lock/provider/GPU probes. Unit doubles may return preconstructed parsed objects or raise owned errors; actual YAML parsing is exercised in the one native case below.

Observe complete ordered operations: dotted.split, ONE safe_load with the original value object, each setdefault with its original key/default, final assignment, implicit None. Verify parsing precedes ALL dictionary access. With parse failure and a fresh nested key, the complete original mapping remains unchanged and no mapping method runs. Also use a mapping that would fail on traversal to verify parser failure takes priority. A split failure must prevent parser access. After parse success, traversal/assignment errors retain old partial-mutation behavior; do not assert rollback.

Cover scalar, None, bool, list and dict parsed values; final value is the very same returned object. Full before/after dictionary values and key order, old overwrite behavior, nested paths, empty segments and leaf-only keys. Verify exact exceptions, independently saved explicit causes, preexisting contexts and catchable BaseException at split, parse, traversal and assignment stages. Assertions must reflect actual Python evaluation order and count; do not infer unexecuted operations after the first exception. Do not change load_config root handling, defaults, policy or compatibility checks to support tests.

## ONE native Linux CPU child, ONE actual _apply_override call

Parent creates one fresh owned small UTF-8 JSON input plus a separate evidence directory. Input fields: data={"kept":{"value":"unchanged","n":3}}, dotted="fresh.branch.value", value="[". Parent does NOT parse the YAML value or call _apply_override/load_config as an oracle. No extra native valid arm, second call, retry, copied algorithm, Runtime/LocalExecutor/worker or provenance API.

Child normally imports the actual revision, reads the input once, records full argument values/types and a distinct immutable before snapshot, increments an attempt counter immediately BEFORE ONE `_apply_override(data, dotted, value)`. Expect an actual PyYAML YAMLError and no successful return. Record the ACTUAL exception class/module and full message rather than guessing an implementation module. Verify isinstance(error, yaml.YAMLError) and unchanged whole input mapping with no fresh branch. Do not invoke safe_load separately, substitute the API/parser/path, or use source overlays/sys.path/sys.modules/__file__ hacks.

Preserve full exception args structurally: simple values with their concrete types, and actual yaml.error.Mark values with name, index, line, column, buffer, pointer and their concrete types. Preserve context/problem marks if present, context/problem strings, note, actual cause/context (None when observed). Do not replace the error with repr-only text or boolean checks; these are small owned input diagnostics. No arbitrary-object serialization guarantee is required. A serialization/report failure must produce nonzero and separately preserve known primary outcome; it must never permit silent success or another API call.

Complete initial outcome written ONCE before semantic assertions; use separate verification/error records and never overwrite initial outcome with positive-only results. Include full raw input UTF8/base64/hex/SHA, filename/type, full arguments before/after with concrete recursive types/order, attempt count, invocation state, return presence or actual error, sys.executable/sys.argv/PID/PPID/Python/sys.platform/PyYAML version, actual config module path/bytes/SHA/import root. Constructor/module provenance is not another framework API call.

Parent captures full fixture bytes and lstat dev/inode/nlink/mode/size/mtime_ns BEFORE and AFTER, excluding atime, plus full owned directory inventory. Evidence outside fixture. Parent independently captures complete source inventory BEFORE and AFTER: all .py/.md under actual revision src/kernel_optimizer, sorted package-relative POSIX paths (no kernel_optimizer/ prefix), each path/size/SHA. Aggregate feeds UTF8 path + NUL + raw32-byte SHA256 digest. No framework_source API. Child module SHA is separate; path-size-SHA inventory is not source stat inventory.

Exactly ONE subprocess with delivered test Python, CUDA_VISIBLE_DEVICES empty and normal root-first PYTHONPATH; no overlay. Retain full script bytes/SHA, complete argv/cwd and allowlisted env, FILE stdout/stderr, actual exit and wait/reap facts. sys.argv omits interpreter switches; compare the actual suffix. Parent's separate immediate PID file contains Popen proc.pid, the CHILD PID, not os.getpid or eventual child self-report.

Parent ownership try begins before FIRST FILE acquisition and covers log opens, rawFD-to-file ownership if used, Popen and PID recording. PID-report failure still owns and cleans up the process. Parent and child enclosing partial finally must complete cleanup/reporting before semantic assertions. Preserve primary, observation, report and cleanup errors separately. Every wait is bounded; test-owned terminate/wait/kill/wait must continue needed escalation after signal errors and honestly retain unknown/reap failure. Never mark reaped True without actual wait/poll evidence. Distinguish ordinary completion from emergency cleanup. No additional process to exercise emergencies; no universal guarantee under OS kill, pre-return allocation or hostile reporting failures.

After persistence and ownership cleanup, verify one attempt, expected YAMLError, no successful result, full unchanged mapping/arguments, matching immediate PID/argv/importroot/module SHA/source inventory, full unchanged fixture bytes/stat and exit0/reap. This single malformed-value case is finite parse-before-mutation evidence, not all YAML errors, universal atomicity, configuration policy validation, security, cross-platform cleanup, syscall tracing, memory release or performance proof. No Tensorrefs/model/GPU/PG/provider network/profiler/benchmark/repeats/tuning/gain threshold.

## Deliver

Keep the source edit minimal and all unrelated bytes literal. Explain parse-before-mutation and the remaining partial mutations after a successful parse. Distinguish controlled unit observations from one actual native malformed-YAML invocation. Positive JSON is not semantic proof; external review inspects all commands, write/edit chains, assertions, logs and full evidence. No optimization/report role, synthetic loop or closed-feature repair.
