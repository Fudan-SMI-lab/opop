# One generic YAML configuration root-shape change

You are the sole real GLM development role. Produce code, a contract, and tests; the controller runs the fixed checks afterward. Do not execute the target code or tests during generation. This is issue-informed work on current generic code, not an unaided search or a historical experiment. No repair loop or application is authorized by this role.

## Exact outputs and source boundary

Write exactly these four paths in your sandbox:

1. `src/kernel_optimizer/config.py`
2. `src/kernel_optimizer/config_root_contract.md`
3. `tests/test_v7_config_root_mapping.py`
4. `change.json`

The delivered config.py is the complete current public source so that untouched bytes can be preserved. The only edit is the loaded-root dispatch inside `load_config`, plus a necessary adjacent comment. All classes, fields, defaults, `_apply_override`, imports, post-validation checks and other code remain literally unchanged. Read the relevant loader at the end; historical comments elsewhere are preservation context, not new objectives or experimental evidence. Do not read old configurations, source copies, closed histories, providers or past campaigns. No existing tests, YAML configuration files, runtime/agents/worker/CLI/store/evaluator/used prompts or policies may change. One copy from the declared current config input into the declared output is allowed; preserve its exact encoding/newlines and all non-target bytes.

`change.json` contains nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Describe actual authored code and distinguish proposed tests from completed execution. Do not claim that you ran tests.

## Source-supported problem

Current `load_config` performs `yaml.safe_load(Path(path).read_text(encoding="utf-8"))`, then assigns the result only under `if loaded:`. Thus a parsed false scalar, zero, empty sequence or empty string is treated as an empty configuration. This is a source-control-flow fact, not evidence of an actual historical misconfiguration, incident, security breach, resource failure or performance problem.

Make the root boundary explicit:

- `path is None` retains the existing no-file path and default empty dict.
- For a supplied path, keep exactly one existing UTF-8 read and one `yaml.safe_load` in the same order. Let their errors propagate normally, with identity/cause unchanged; no catches or retries.
- A loaded `None` (empty document or YAML null) keeps default empty dict, preserving existing behavior.
- A loaded `dict` according to `isinstance(loaded, dict)` is accepted and used as the same object, including an empty dict. No copying, normalization, truthiness check or mutation merely to validate the root.
- Every other loaded root raises exactly `ValueError("configuration root must be a mapping or null")` before touching overrides or calling `AppConfig.model_validate`. The message is fixed: no repr/str/type-name formatting of the rejected object. Do not call the rejected object's truthiness, conversion, iteration or comparison methods. The type test itself is ordinary isinstance; no general promise about malicious metaclasses, custom loader registries or reentrancy.
- Continue the original override iteration/partition/strip/YAML-value parsing and AppConfig validation unchanged for accepted roots. Do not silently coerce sequences to dicts, wrap values, drop values, add fallback, catch/wrap errors, or change duplicate-key/alias/tag/multidocument policy.
- All model schemas/defaults, nested unknown-key validation and existing final incompatibility check remain literally unchanged. Valid mapping/null/no-path inputs retain their configuration behavior. Invalid roots intentionally get an earlier fixed ValueError instead of defaults or later incidental errors. Error precedence against invalid overrides changes intentionally for invalid roots; there is no global error-priority claim for valid roots.

This validates only the top-level shape of data already parsed by the existing loader. It is not a security sandbox, new YAML parser, recursive schema, atomic file snapshot, memory/size bound, filesystem permission change, version validation, or policy change. Full text/YAML/model memory remain. No latency/RSS/token/GPU/whole-task gain claim. Existing registrations on the global YAML loader and concurrent filesystem mutation remain outside scope. Do not change the rejected ExecutionRequest version feature or any other closed feature.

Official API background, paraphrase only: https://pyyaml.org/wiki/PyYAMLDocumentation describes safe_load returning Python objects from standard YAML types, including mappings, sequences and scalars; an empty document returns None. This supports distinguishing roots, not historical incident or native correctness proof. Do not browse or fetch it during generation.

## Generation discipline

Static source work only. You may read delivered generic source/tests/evidence, write the four outputs, and run in-memory `ast.parse`/`compile` without execution. No py_compile, no extra checker/assembly files, no /dev/null experiment, no target import/API, pytest, CLI, copied YAML/Pydantic/config/parser/contextmanager/JSON/hash/filesystem probes, socket/network/provider calls, process/thread/worker, model/Torch/GPU/PG/profiler/benchmark or child agent. No overlays, sys.path/sys.modules/__file__ edits, dependency installs, source-baseline writes, private provider/config/history/snapshot-body reads, old campaign access, unrelated /tmp source copies, deletions or evidence cleanup. Own output static inspection is permitted; do not execute examples to settle semantics.

The fixed controller creates two small src/tests/pyproject checkouts before generation. It runs the six originals once, then only if all pass runs the same six plus your new file once, with 600 seconds each. Six fixed files: test_opencode_port_reservation.py, test_g18_cross_platform.py, test_v6_provider_recovery.py, test_v6_usage.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py. They remain unchanged. Their existing process/loopback probes remain baseline behavior, not new provider experiments. First failure is retained; no revision patch/retest/automatic application. Do not incorporate old shipped-config campaign suites or fetch their fixtures.

## In-process tests: actual loader

All new non-native cases run in process through the actual `load_config`, with narrow module-owned path/read/loader/model/override counters or fault doubles where needed. Do not duplicate the loader, AST-exec extracted code, monkeypatch global pathlib/yaml/stdlib, or create additional real filesystem experiments. Use actual YAML parsing with a narrow Path facade returning owned in-memory text to cover representative root syntax. A module-local yaml facade can delegate real safe_load when counting; it must not alter the global module.

Cover None/no-path with zero read/parse; empty document, comment-only, explicit null/~, empty and populated mappings; accepted mapping identity and no root truthiness; correct nested generic run.seed overrides and original override precedence; normal invalid nested keys still yield Pydantic errors. Use only generic fields, no historical experiment switches or policies.

Reject both falsy and truthy sequences/scalars: empty/nonempty list, false/true, zero/nonzero integer and float, empty/nonempty string, bytes, set, and a non-dict custom mapping from a controlled loader double. Include a hostile rejected object whose truthiness/repr/str/iteration/comparison/conversion would raise; the fixed root error must occur without those calls. No assertion that Pydantic or external error rendering never invokes user code.

Verify invalid-root rejection precedes override iteration and model validation, including a poisoned override iterable. Verify read and safe_load errors including a BaseException preserve exact object and preexisting cause; no later calls after either failure. Preserve native invalid-override error and original `_apply_override` behavior for accepted roots. The input dict may be mutated by original overrides; do not misstate that original behavior as immutable. Check whole relevant returned values with identical input fields, not differently populated constructor/default inputs. Inspect method bodies if useful for literal preservation, but no tautological static counts as semantic proof.

## Exactly one new native Linux CPU child

The only NEW native exercise is one fresh CPU child, one actual `load_config` call on ONE fresh owned UTF-8 file containing exactly `[]\n`, with no overrides. Expected fixed builtins.ValueError, not a Pydantic error; no AppConfig is returned. No second positive arm, second API call, retry, worker, Runtime, LocalExecutor, CLI, provider, model/Torch/GPU/PG, profiler, network or benchmark. Parent must not call load_config on the fixture to manufacture an oracle.

Parent creates fresh fixture/report directories and writes the fixed three bytes once. Child imports the actual isolated revision normally using the parent's root-first PYTHONPATH; no sys.path/sys.modules/__file__ manipulation, source overlays, API/path/read/parser substitutes or copies. Record the exact API attempt count before invoking it. Record full error type and defining module, message and args in JSON-safe form, the absence of a returned configuration, full input bytes/base64/SHA/size and actual path/args, sys.executable/sys.argv/PID/PPID/Python/PyYAML/Pydantic versions, config module path/hash and import root. Do not confuse a public alias with an exception's defining module or interpreter flags with child sys.argv.

The child must have an enclosing partial-record try/finally covering fixture/import/API work as far as feasible, with setup limitations stated. Persist initial actual outcome before assertions; do not overwrite it with a positive-only summary. Preserve primary exception facts separately from reporting/cleanup failures. An expected root rejection is recorded as the API outcome; test assertions are a separate layer. If report persistence fails, do not claim a complete record or silently exit success.

Parent owns both FILE log opens, actual Popen, immediate PARENT PID separate-file persistence and all waits inside a cleanup scope. The parent PID record must be written immediately after Popen returns, before waiting; a failed PID record still leaves an owned process that is cleaned up before rethrow. Capture full launch argv/cwd/allowlisted env/script bytes/hash, both stdout/stderr FILE bytes, return code and actual wait/reap result. Any BaseException must enter bounded test-owned terminate/kill/wait cleanup as needed. Every wait after terminate/kill is bounded; failures are recorded separately and should not suppress later cleanup attempts. Distinguish normal wait from an emergency backstop; backstop action is not framework cleanup proof.

Parent independently computes the full framework digest and ordered inventory BEFORE and AFTER the child without calling framework_source: package-relative sorted .py/.md paths, UTF-8 path + NUL + raw 32-byte SHA256 digest per file. Record each path, size and SHA (source stats if claimed). Record the complete fixture bytes/base64/SHA and dev/inode/nlink/mode/size/mtime_ns before/after (exclude atime), not only a hash/boolean. Keep all artifacts immutable. No actualmodel result substitution, no invented PID/identity/facts. Parent partial finally and process/log cleanup precede semantic assertions; report primary/report/cleanup errors separately, unknown facts explicitly. Full raw input and fixed message assertions follow persistence; if anything fails, preserve it without another child or API attempt.

Native fixture demonstrates one ordinary Linux YAML-root rejection and file/source identity; it is not a syscall trace, proof about all inputs/platforms, universal cleanup/persistence, security, YAML resource bounds or speed. Unit counters establish controlled call order only. Accepting this narrow code, if later supported, does not certify every generation or harness claim. No source/production application by this role.
