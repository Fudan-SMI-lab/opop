# Runtime normal-exit all-attempt shutdown

ONE real GLM developer, generic framework work on the delivered accepted source. All older campaigns and failed features are CLOSED. This is the previously unchanged NORMAL `Runtime.__exit__` boundary, not a repair of accepted failed-entry code, SessionResources, cleanup evidence, UsageLedger internals, or any failed feature. No extra Agent, retries or rounds. Issue-informed, not unaided.

## Fresh source fact and exact scope

Current `wiring.Runtime.__exit__` sequentially stops a truthy responder, closes a truthy client, unconditionally stops its server, then optionally exports usage summary with only OSError suppressed. An earlier cleanup exception prevents later phases. This source-level cleanup gap is not evidence of a historical leaked process, memory problem, descriptor count, deadlock or throughput loss.

Change ONLY `Runtime.__exit__` and strictly necessary private plumbing/imports so every original phase is ATTEMPTED once per invocation in the SAME order even after an earlier phase raises BaseException:

1. Original `if self.responder: self.responder.stop()` semantics.
2. Original `if self.client: self.client.close()` semantics.
3. Original unconditional `self.server.stop()`.
4. Original `if self.usage_ledger is not None` usage export: same path.with_suffix('.json'), summary call, json.dumps(indent=2), write_text(encoding='utf-8'); preserve the existing OSError suppression around the export expression. Other export exceptions are failures to retain.

Keep the original truthiness guards and attribute/method access within each phase, so false-valued responder/client objects remain skipped. A guard/getter failure is that phase's error and must not stop later phases. Do not pre-capture/reorder all resource fields, acquire anything new, retry any callback or call `__exit__` recursively. This is one attempt, not a verified release. Do not add idempotence/reentrancy/concurrent-call guarantees; repeated direct calls keep their existing possibility of repeated shutdown attempts.

For ordinary context-manager protocol arguments `(exc_type, exc_value, traceback)`:

- If all phases succeed (including an intentionally suppressed export OSError), return the original `None`. A body exception remains the SAME instance/type/cause/traceback passed through by the with statement; do not explicitly re-raise/rewrite it.
- If there is no body exception and exactly one unsuppressed phase failure, raise that same cleanup exception instance with its existing cause intact.
- If there is no body exception and multiple phase failures, raise one standard `BaseExceptionGroup` containing the original phase exceptions in attempt order. Builtin automatic ExceptionGroup downcast for ordinary Exceptions is acceptable and expected.
- If there is a body BaseException and any phase failure, raise one standard `BaseExceptionGroup` with the EXACT body exception FIRST, followed by EXACT phase exceptions in attempt order. Do not flatten nested groups, mutate members, overwrite cause chains, attach ad-hoc exception attributes, or silently discard a failure.

Composite failure intentionally has a new aggregate top-level type. Do not call that unchanged error type/byte identity. Success sequence, arguments, return, original export payload and suppression stay unchanged; failure now attempts phases previously skipped. Preserve the existing `__exit__(*exc)` signature; this contract concerns normal context-manager protocol use, not a new guarantee for malformed manual arguments. The accepted `__enter__`, `__init__`, and all other functions/classes must remain literal unchanged.

No resource-method implementation changes, new process-kill/join/timeout policy, GC, global registry, pool, resource introspection, connection management, usage SQL/accounting algorithm, provider permission change, configuration/flag, new stopping/admission rule, worker/evaluator/model/GPU/PG/quality/timing/noise changes. Existing resource methods may hang/fail; a later phase cannot be guaranteed after an unreturning call, process kill or allocation failure. No universal cleanup, security, durability, resource-free, performance or whole-task gain claim.

## Exactly four outputs

- `src/kernel_optimizer/wiring.py`: ONLY Runtime.__exit__ plus strictly necessary private plumbing/imports; do not modify accepted __enter__ or any other existing definition.
- `src/kernel_optimizer/runtime_exit_contract.md`: NEW accurate developer contract.
- `tests/test_v7_runtime_exit.py`: NEW tests only.
- `change.json`: nonempty strings summary, reasoning, compatibility, tests, limitations, rollback.

No existing tests/config/agents-runtime/sandbox/UsageLedger/worker/evaluator/providerqueue/snapshot/usedMD changes. Source and production frozen. No automatic application.

## Fixed outer regressions, not run during generation

Original SIX once, then only if passed revision SAME SIX plus new test once, each 600s: test_v6_usage.py, test_v6_provider_recovery.py, test_v6_generation_snapshot.py, test_v6_worker_environment.py, test_g18_cross_platform.py, test_opencode_port_reservation.py. Each label has isolated TMP/reference/native store paths and shared artifact env unset. Old experimental flags are unset for fixed tests. Existing fixed loopback failure probes unchanged. No skips/xfails, changed assertions, repair/retest or extra validation round. An original failure stops revision. Known closed failures are neither included as new repair work nor waived.

In-process new tests invoke ACTUAL Runtime.__exit__ or actual `with Runtime(...)` using clearly labelled narrow factory/resource doubles. No copied/AST-extracted decision loop. Cover normal enter/body/exit; body Exception and BaseException with successful cleanup; each phase failure separately; all phase failures; failures in guards/getters; falsy client/responder; no client/responder; ledger None; export OSError suppression versus nonsuppressed summary/serialization/write failures; exact single error identity, exact ordered group member identity and cause chains; nested groups not flattened; BaseExceptionGroup versus ExceptionGroup; all later phases attempted, no duplicate attempts, original parameters/output JSON bytes and return None. Distinguish method-attempt proof from release proof. Assert complete errors/groups/order, not only booleans or substrings. Current accepted failed-entry behavior is frozen; do not add a new failed-entry repair campaign.

## Exactly ONE new real CPU child resource

Use ONE fresh Linux CPU server-resource stand-in child, no framework/model/Torch import inside that child and no network/listener/provider. Parent runs exactly ONE actual `with Runtime(...)`: a narrow server factory starts that owned Python child ONCE, records actual argv/PID immediately inside the process-ownership try, waits for bounded ready IPC, then returns a URL string without making a connection. Client factory returns a double; responder may be a double. Actual successful __enter__ completes. Body is entered exactly once and raises one identifiable BodyFault. Client.close raises one identifiable CloseFault. Actual revised __exit__ must still call server double.stop once, which delegates to real bounded terminate/wait of only that child; subsequent usage export uses a small test-owned ledger double and real NEW JSON output. Expect standard group with body and client-close errors in exact order. No real provider failure is induced.

Record full ordered parent events (ready, entered body, body fault, responder stop if present, client close/fault, server terminate/wait returned, ledger summary/export), exact exceptions/group identities and cause relationships, body count, callback counts, actual child argv/script/SHA/PID/ready IPC/full FILE stdout-stderr/exit/reaping, parent FULL framework core + wiring SHA/root/Python/platform, complete expected usage export bytes, and emergency cleanup independently. A test emergency cleanup must never be presented as framework cleanup. Child identity/ready and exit evidence must be persisted rather than inferred from a successful test.

Process-ownership try must already cover the Popen result and immediate launch-record write. Persist parent and child partial facts in their own finally BEFORE semantic assertions, including missing facts and separate primary/report/cleanup errors. Use bounded IPC waits and bounded owned-child termination, FILE logs; no PIPE deadlock or invented PID/exit/success. A normal run is not universal OS-kill/report-I/O/callback-hang proof. Parent full core is not a child framework import claim. No second child/second Runtime scenario/retry/substitute port, model/Torch/GPU/PG/LocalExecutor/real HTTP/provider/network/profiler/benchmark/performance threshold. All other new cases stay in-process; old fixed regression process behavior is unchanged. No new tensor references needed.

## Generation boundary

Static only: read delivered/current supported generic code and relevant tests, write/edit only four outputs. AST parse/compile without execution allowed, in-memory preferred. NO pytest/CLI/target API/framework import/process-thread-socket-HTTP-SQLite-clock-storage probes, py_compile/pycache, extra TMP checker/source files, child Agent/network/private provider config-history-log bodies, old failed feature implementations/model-workload-candidate-trace, overlays/sys.path/sys.modules detours, frozen-source overwrite or evidence deletion. Keep failed static commands. Actual command/path/output/write chains are reviewed at terminal, not assumed compliant from prose. Return all four complete files. Only supported semantic review can permit exact selective application followed by bounded NEW ordinary real use.
