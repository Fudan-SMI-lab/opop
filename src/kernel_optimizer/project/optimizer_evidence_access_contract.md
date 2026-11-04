# Optimizer evidence access: additive read-only catalog contract (opt-in)

`inputs/evidence-access-catalog.json` and this file are ordinary immutable
inputs of the SAME joint optimizer session. They appear only when the
controller enabled `project_defaults.optimizer_evidence_access` for this
delivery, together with one appended instruction paragraph; the unchanged
base role prompt, every other role and the default-off behavior keep exactly
their previous inputs and prompt. A replayed generation snapshot keeps the
inputs captured with it, including the catalog and the complete bytes of
every dataset it indexes; a replay never silently gains or loses this
capability, and frozen evidence is never replaced by it.

The pinned catalog is itself a content-addressed artifact. Snapshots retain
its reference and the complete dataset inventory; a missing inventory or
dependency fails replay instead of silently consulting current evidence.

## What changed about delivery, precisely

The complete read-only JSON evidence datasets on the explicit allowlist --
the full `groups.json`, `calls.json`, `call-resources.json`,
`communication-ownership.json` and `observations/*.json` documents -- are no
longer written as live sandbox inputs. Their exact delivered bytes (same
SHA-256 and size, nothing pruned, ranked, pre-selected, summarized or
re-encoded) are retained in the run's content-addressed store, and the
catalog lists, for each replaced input name: its content hash, size, shape,
row count and supported query modes. No small pointer file imitates the old
array/object schema, and the complete existing overview/index inputs stay
live and unchanged.

Everything else remains an ordinary live input exactly as before: the frozen
request, project/contract documents, schemas, search policy with every
eligible group and installed bundle, adapter and source files, previous
failure feedback and prior candidate artifacts, check and diagnostic
capability descriptions, and every quality/timing/precision/coverage and
acceptance rule. The evidence view applied before this capability stays
authoritative: fields a `raw` view withheld are withheld here too, and the
indexed bytes are the surviving delivered bytes.

## When to call the command

Querying is an explicit tool decision for YOUR next authoring decision, and
it is optional: nothing requires you to invoke it. The advertised command is
exact, absolute and pins the catalog's content hash (`--catalog-sha256`);
run it verbatim -- no path repair, no other catalog, no other interpreter. A
modified or relocated catalog, a changed pinned hash or a tampered dataset
blob is rejected by hash before any evidence is returned. The catalog refers
only to the datasets explicitly delivered with it; you cannot name any other
content-addressed object, file path or expression through a query, and the
command never imports workload modules, never executes evidence, never
launches workers and never mutates evidence.

## What one query returns

* `--dataset NAME` (no selector): one deterministic page of rows at
  `--offset N` (default 0) with `--page-size N` (default 20, at most 200).
  Arrays keep the stored byte order; object datasets enumerate sorted keys.
  The response carries the dataset SHA-256 and size, the original input
  location, each row's JSON pointer and index, the returned count, the total
  and explicit `next_offset`/`has_next`. Paging shapes this one response
  only; it never caps evidence, coverage or model calls, and rows are
  complete exact values with no field pruning and no silent truncation.
* `--dataset NAME --id ID`: the exact stored row (groups, calls) or value
  (per-call resources) whose identity matches, with its index and JSON
  pointer. Returned values are exact data including the real relations and
  effect-boundary fields -- never relevance estimates or summaries. An
  unknown identity and a duplicate/ambiguous identity are explicit errors;
  a stored `null` is returned as `null` with `found: true` and stays
  distinguishable from an absent identity.
* `--dataset NAME --pointer POINTER`: the exact stored value at one RFC 6901
  JSON pointer (empty pointer = the whole document). Only literal tokens
  with `~0`/`~1` escapes are accepted; expressions are refused. An absent
  token is an explicit error and never folds into `null`.
* `--dataset NAME --export PATH`: the full exact dataset bytes written once
  to a NEW file of your choice outside the run store as an independent copy
  (its own inode, never a mutable hardlink into the store), verified against
  the catalogued hash. Existing files, missing parent directories and paths
  inside the content-addressed store are refused.

Exports contain the original decoded bytes even when storage is compressed.
Creation is exclusive: an existing file, including one created concurrently,
is never replaced. Partial output from an I/O failure remains an error.
* No `--dataset`: the catalog listing itself.

Errors print a structured JSON object with the failing dataset, identity,
pointer or cursor, hash prefixes and offsets -- never entire inputs, rows or
private configuration -- and exit nonzero.

## What this evidence does and does not prove

Queries are lossless input access for this session, not measurement and not
judgment: they add no observation, no collector, no workload run, no timing
sample and no acceptance. Diagnostic durations inside the indexed datasets
remain the nested/inclusive values the original collectors recorded; missing
metadata stays missing, logical identities that were never observed (for
example Graph-related joins, collective payload sizes or owners) are not
invented by retrieval, and a query result must never be read as a paired
gain or as acceptance. Inclusive durations overlap across ancestor and child
groups; use the complete overview/index inputs to navigate, and resolve the
exact rows here. Whole-task paired gains still come only from the
independent acceptance path that runs after you submit. Optimize whole-task
resource coordination: a useful trade can increase communication or memory
to reduce critical-path waits, and collective counts or byte totals alone do
not rank anything.

The current query implementation verifies and parses the whole selected JSON
dataset in CPU memory for each query. Paging reduces returned and initially
delivered bytes; it does not claim sublinear retrieval, lower model token
consumption or faster optimization decisions. The command constrains evidence
access, but the agent's surrounding filesystem remains non-hermetic.
