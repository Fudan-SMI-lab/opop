Candidate replacement target contract

install() may receive an explicit frozen rank-local replacement declaration:
install(file, parameters, expected_calls=[...]). The evaluator passes the
bundle's rank-specific declaration (expected_calls_by_rank, or its existing
global fallback) through unchanged; it never chooses, expands, reduces or
reorders the scope. expected_calls is a list or tuple of declared site IDs.

- None or omitted: the legacy direct-caller case. You choose which of this
  rank's observed targets to replace. It is NOT an inference that every site
  in targets/all_targets must be replaced.
- []: an explicit empty declaration. No replacement on this rank; build must
  return an empty mapping.
- Any other list: exactly those sites must be replaced on this rank.
  Malformed entries, duplicates, unknown IDs, and IDs that belong to the
  bundle but are absent from this rank's observed targets are rejected BEFORE your module is
  imported or built, without executing any candidate code: another rank's IDs
  are never reinterpreted as local, and missing rank membership is never
  invented. Errors retain bundle, rank and all offending IDs; unknown IDs
  do not trigger candidate import or build.

build(context) additive fields
------------------------------
- context['replacement_calls']: None in the legacy undeclared case; otherwise
  an immutable ordered tuple with exactly the supplied declaration, in
  declared order.
- context['replacement_targets']: None in the legacy undeclared case;
  otherwise a detached mapping of exactly those IDs to copied target specs.
  The outer mapping is read-only. Nested metadata values are independent
  copies, not deeply immutable objects; editing them cannot change the
  binding's target metadata. Models and references are not copied.
These carry the rank-local declaration only, never the full effect closure.
context['targets'], ['all_targets'], ['modules'], ['references'],
['parameters'], ['state'], ['models'], ['rank'], ['world_size'],
['record_route'] and ['resources'] keep their existing wider-context
semantics, including contextual descendants; nothing is removed, hidden or
rewritten, and the existing callables are unchanged.

Exact-result validation before installation
--------------------------------------------
After build(context) returns, and BEFORE any module wrapper, functional
replacement or dispatch mode is installed, the mapping's type, keys and
callability are checked, and with a declaration its key set must match the
declaration exactly. Missing and extra sites are rejected together with the
bundle id, rank and complete missing/extra ID lists. Results are never
filtered, padded with fabricated passthroughs, auto-corrected or retried, and
your original errors and tracebacks are preserved. The authoritative
declaration is frozen outside the candidate-accessible context: mutating or
rebinding context fields during build cannot relax it. The evaluator's
unchanged exact-acceptance comparison still applies after installation.

What this is not
----------------
Pre-install checking is not sandboxing or universal rollback. Your import and
build may themselves allocate resources, register session-owned cleanups
(candidate-resource-contract.md) or mutate live objects; prepared worker and
model construction may precede them. If build or this validation fails, the
session's existing close boundary still unwinds resources you registered
exactly once, with the primary failure and any cleanup failure both preserved.
This contract does not prove CUDA/NCCL safety, transient isolation,
asymmetric rank recovery, arbitrary concurrency support or source fidelity,
and it promises no token, time or workload gain. Diagnostic passthrough
follows the same frozen declared sites and never installs context-only
descendants.
