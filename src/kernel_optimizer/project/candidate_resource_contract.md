Candidate-owned resource lifecycle contract

build(context) installs replacements; it may also create resources that only
this candidate owns for the life of the binding session: captured collectives,
private caches, staging buffers, worker-local handles, derived weight copies.
context.resources is this session's registry for their explicit teardown.
Nothing else changes: old candidates that ignore the key, the call_id ->
callable replacement mapping, roles, phases, quality, coverage and measurement
semantics are untouched. Zero-registration sessions retain their restoration
order; cleanup errors now expose all failures together. This contract is
additive to binding-contract.md, which keeps
governing composition, capture and coverage.

Registering
-----------
context['resources'].register(cleanup, *, label=None) records one no-argument
callable owned by THIS BindingSession, the session that ran this build. The
same registry object reaches your lazy paths: capture context['resources'] in
your replacements and register when a resource is lazily created, until this
session closes. Registration concurrent with draining is either accepted and
drained, or rejected after closure. A reentrant or concurrent close returns
immediately; it does not wait for an already running close. Register at
creation time, before the resource can be observed
anywhere else. `cleanup` must take no arguments (a bound method such as
owned.close works directly); `label` is an optional nonempty string reproduced
verbatim in failure reporting. Registering after close raises RuntimeError
instead of silently leaking; if you release a resource earlier yourself, keep
its callback idempotent.

What the framework does and does not do
---------------------------------------
The framework calls exactly the callbacks you register. It does not inspect
them or their closures, does not call close()/reset()/__exit__ on any object
you did not hand it, does not synchronize devices or collectives, does not
destroy the default process group, does not force garbage collection, does not
empty caches and does not patch process-global teardown. Registering a
resource asserts nothing about its internals.

When cleanup runs
-----------------
After the final invocation and observation of this session's bundles, outside
the clean timed regions: the evaluator closes each binding before it releases
adapter state, and the outer worker destroys its default process group only
after the whole evaluation entry returns. Within one close, the session first
attempts removal of its module hooks in the existing order and restores every
patched callable in reverse installation order. A restoration failure is
reported; it cannot guarantee that a failed hook removal succeeded. Then
registered cleanups run in
reverse registration order (laziest first). Composed bundles unwind
child-before-parent, exactly as the existing close ordering already did. This
is the pre-existing close boundary, not a new timing privilege.

Guarantees
----------
* Close is once-only, idempotent and reentrant: a second close, including one
  re-entered from inside a cleanup, runs nothing again.
* Every hook removal, attribute restoration and registered cleanup is
  attempted even when an earlier one fails. All failures are aggregated into
  ResourceCleanupError (a RuntimeError) listing each labeled failure. The
  evaluator preserves errors from every composed binding, including when
  several cleanups fail after successful execution. Its error exposes the
  primary execution exception as primary_failure and chains it as the cause;
  individual cleanup errors remain inspectable in failures, possibly nested.
  A cleanup failure never becomes a valid quality, worker or acceptance
  outcome.
* A cleanup that registers another owned resource while close is still
  draining it is executed in the same unwind.
* After close, the registry drops callback registrations, and the binding
  drops its references after callbacks run. Propagated exceptions can retain
  traceback frames and their objects until the exception is released; this
  API does not promise immediate reclamation on failing cleanup paths.

Owner responsibilities, stated truthfully
-----------------------------------------
Resource-specific completion and cleanup are yours: make sure your own
asynchronous work (collectives you captured, streams or graphs you own) has
completed or is safely abandoned before your callback returns, and make
callbacks tolerant of partially initialized resources, because close also runs
after a failed build, install, workload or quality path. This API permits you
to release what you own; it does not solve asynchronous rank failures, every
teardown hang, universal CUDA/NCCL lifetime safety or arbitrary borrowed
state. CPU tests of this ordering are API and ordering evidence only, not
CUDA, NCCL or performance proof. Do not register teardown for objects you do
not own; their owner's lifecycle still governs them.

No measurement effect
---------------------
Registration and cleanup change no timed region, quality threshold, coverage
requirement, noise model or acceptance rule. Cleanup runs in the session's
pre-existing close boundary, which is outside measurement by construction.
