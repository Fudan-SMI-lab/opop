# Same-optimizer lossless, on-demand evidence access

Implement a substantive, reversible framework capability. One ordinary joint optimizer must be able to inspect complete evidence by group, call or exact JSON path, without receiving every large evidence document as a live sandbox input. This is input delivery and querying, not a reporting role, collector or workload optimization algorithm. Use the supplied CURRENT generic code. No workload, model, old candidate, selected group or successful implementation is supplied.

## Grounded problem and objective

An actual completed native optimization delivered about 100 MB across 26 input files to one optimizer. Delivery size is not consumed tokens. Large flat documents induce partial reads and ad hoc JSON scripts; full input copies and snapshots also consume storage. `ProjectSearch.trial_inputs` already provides complete structured evidence, an index, immutable source/contracts and authoritative decision inputs. Preserve all that information and its provenance, but make heavyweight evidence available on demand through the SAME optimizer and ordinary tools. Do not claim token, authoring-time or workload speed gains without later actual use.

Whole-task resource coordination remains the workload objective: a useful trade can increase communication or memory to reduce critical-path waits. Do not rank by bytes, collective count or maximum utilization. Do not choose groups, collectors or an algorithm for the optimizer. This change must not execute a workload or alter quality, timing, precision, policy, coverage, scope validation, parameter search or acceptance.

## Required behavior

1. Add default-false `project_defaults.optimizer_evidence_access`. Apply it ONLY to fresh ordinary `optimizer` input delivery, after the existing structured/raw evidence view has been applied. Default-off and all other roles keep exactly their existing input/prompt behavior. Keep all used role MD and existing contracts unchanged. Deliver a new additive capability/contract to the same optimizer explaining the indexed access and which input names were replaced. No extra Agent.
2. Move only an explicit allowlist of complete, read-only JSON evidence datasets to content-addressed backing artifacts. Suitable datasets are groups, calls, per-call resources, communication ownership/resources and full observation datasets. Preserve full original bytes/SHA/size in backing storage. Do not move task/request, source, adapter, schemas, search policy/eligible IDs/installed bundles, checks/diagnostic capabilities, selection/proposal/candidate outputs, previous failure feedback or contracts. Preserve the complete existing overview/index; no top-k, manual group selection, silent field pruning or invented summaries. Avoid another full raw copy in the live sandbox. An enabled catalog is explicit; do not masquerade a small pointer as the old array/object schema.
3. Provide a public read-only CPU CLI via the existing worker Python/framework-root bootstrap (a module CLI is sufficient). Advertise the exact invocation with a pinned catalog hash; no Agent path repair. The query must identify an allowed dataset, with deterministic pages/enumeration and exact-ID or exact-JSON-pointer retrieval as appropriate. Group/call queries must return their real relations/effect-boundary data, not heuristic relevance. Null, absent, unsupported, unmatched, aliases and empty fields must remain distinguishable. Unknown or duplicate/ambiguous identities fail explicitly. Returned values are exact data, not LLM summaries. Include source dataset SHA/size, original location/index/JSON pointer, returned count and explicit next-page information. No silent stdout truncation; allow requesting further pages or full exact bytes to a safe output file. Page size is output shaping, not a cap on evidence or model calls.
4. Reads must validate the catalog and selected artifact content hashes before returning evidence. Never open arbitrary caller paths or credential/private files through a query, accept arbitrary expressions, import workload modules, execute code from evidence, launch workers or mutate the original evidence. The catalog refers only to the explicitly delivered datasets, not any CAS object the caller happens to name. Safe export creates an independent file, not a mutable hardlink to CAS. Preserve errors with useful identity/hash/offset context, without echoing entire inputs or private configuration.
5. Snapshot/replay must actually retain these external artifact references and their full immutable bytes in the run's content-addressed store. New snapshots record the complete evidence dependency inventory explicitly; old snapshots/replay remain supported unchanged. Replay must use the captured datasets, never current discovery/latest-feedback or a stale live sandbox file. Tests must exercise a real new snapshot capture/load/replay preparation, not just assert a flag. No rewrite of prior snapshots, history or used prompts. Hashes are integrity evidence, not filesystem isolation or proof of no transient mutation.
6. Output-contract and real-worker checks must still use the original frozen discovery/request and selection/proposal rules. This API supplies evidence only; it cannot turn a query into acceptance or mutate current/prepared/discovery/latest-feedback. Querying absent Graph logical identities must not invent C10D/payload/ownership/rank joins. Keep the old evidence-view ablation semantics; indexed mode must not reintroduce fields withheld by raw mode.
7. Keep the implementation small and auditable. Prefer current RunStore/materialization helpers. No new dependencies, service, database, model, collector, general filesystem browser, background process or synchronization. Do not copy the repository. Do not alter any worker algorithm or existing acceptance rule.

## Allowed outputs

Write complete replacement files ONLY for:
- `src/kernel_optimizer/config.py`
- `src/kernel_optimizer/project/agents.py`
- `src/kernel_optimizer/project/generation_snapshot.py`
- `src/kernel_optimizer/project/evidence_access.py` (new)
- `src/kernel_optimizer/project/optimizer_evidence_access_contract.md` (new)
- `tests/test_v7_optimizer_evidence_access.py` (new)
- `change.json`

`change.json` has nonempty string fields `summary`, `reasoning`, `compatibility`, `tests`, `limitations`, `rollback`. These are development outputs, not a new runtime reporting role. Do not apply changes to the supplied source or production paths.

## Verification authored here, executed once by the outer controller

Write meaningful CPU tests covering:
- Default-off exact delivered bytes/prompt and other roles unchanged; opt-in same optimizer receives catalog/contract and can still choose every eligible group. Controlled provider doubles are acceptable and must be labelled as such.
- Actual public CLI subprocess, ordinary package import, saved catalog and content-addressed artifacts: pages reconstruct all original rows, ID/path retrieval matches complete source values, full export is byte-identical, absent/null/empty distinctions and ambiguous/missing IDs are preserved.
- Large representative nested data demonstrates lower initial live-input byte count with complete accessible content. This is a data/byte-accounting test, not a model/token/speed benchmark or invented workload optimization success.
- Changed artifact/catalog, traversal/non-delivered dataset, invalid pointer/cursor, safe export ownership; original bytes/pointers unmodified and no workload calls.
- New snapshot retains all dependency bytes and exact query results after live inputs/current data change; replay preparation uses captured inputs. Old snapshot behavior and raw-view exclusions remain unchanged. Do not assert all hexadecimal characters occur in a SHA; compare the exact digest to actual bytes.

The outer helper runs six existing test files ONCE on the original copy, then the same six plus your new test ONCE on the revision, at most 600 s each. It does not run revision tests if baseline fails. All failures remain; no automatic model repair after runtime test failure. Do not run pytest or integration tests yourself. Do not manufacture an old-bug reproduction in place of testing this new feature.

## Authoring constraints

Use only supplied generic code and ordinary read/edit/write tools. You may inspect supplied/current generic framework code and perform static syntax/AST checks. Do NOT execute pytest, framework CLI/worker, GPU/PG/model, nested Agent, full integration or benchmark during generation. Do NOT create source copies/overlays, change PYTHONPATH/sys.path/sys.modules or environment to make imports pass. Do NOT read private provider/configuration/history/old workload or candidate files; the presence of accessible paths is not permission. Do NOT delete evidence or alter source/production/used MD. Save initial/edited outputs normally so all actual tool commands and versions can be reviewed at terminal.

A passing CPU suite establishes only the tested input/query/replay behavior. It does not establish a better optimizer decision, less token consumption, faster authoring, native GPU gain or universal isolation. After actual review this remains a default-off isolated feature until ordinary real-project use provides evidence. No closed performance campaign is rerun by this development task.
