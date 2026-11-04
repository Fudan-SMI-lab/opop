"""Candidate callables are installed at observed sites, with actual-call coverage."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import threading
from pathlib import Path
from types import MappingProxyType

from kernel_optimizer.project.discovery import _phase, tensor_description
from kernel_optimizer.project.resource_lifecycle import ResourceCleanupError, SessionResources


# Stable identifier of the synthetic top-level project scope. Functional sites
# observed outside every module carry this parent, so it is a fixed digest: it
# is computed once here instead of on every dispatch call.
_PROJECT_SCOPE = hashlib.sha256(b"project.invoke|run").hexdigest()[:24]
_EMPTY = ()


def _resolve_operator(target: str):
    """Resolve a declared functional target to its live torch operator object."""
    import torch
    operator = torch.ops
    for part in target.split("."):
        operator = getattr(operator, part)
    return operator


class BindingSession:
    def __init__(self, adapter, state, specs: list[dict], *, rank=0, world_size=1, bundle_id=None,
                 backend="legacy"):
        if backend not in {"legacy", "scoped"}:
            raise ValueError(f"unknown binding backend: {backend}")
        self.backend = backend
        self.execution_plan = {"requested": backend, "effective": "direct",
                               "reason": "no functional replacements"}
        self.scope_enabled = False
        self._invoking = ContextVar("binding_invoking", default=False)
        self._scope_depth = ContextVar("binding_scope_depth", default=0)
        self._scope_frames = ContextVar("binding_scope_frames", default=())
        self.adapter, self.state = adapter, state
        self.rank, self.world_size = rank, world_size
        self.all_specs = {spec["id"]: spec for spec in specs}
        self.specs = {spec["id"]: {**spec, **spec.get("rank_specs", {}).get(str(rank), {})}
                      for spec in specs if rank in spec.get("ranks", range(world_size))}
        self.models = adapter.models(state)
        self.references, self.modules = {}, {}
        self.counts = Counter()
        self.fallbacks = Counter()
        self.reference_calls = Counter()
        self.routes = Counter()
        self.tracking = True
        self.diagnostic = False
        self.bundle_id = bundle_id
        self._closed = False
        # Candidate-owned resource registrations for exactly this session (see
        # candidate_resource_contract.md). build(context) receives this same
        # object, so registrations made during build and during later lazy
        # initialization share one unwind in close().
        self.resources = SessionResources(
            scope=f"binding session {bundle_id} resources" if bundle_id is not None
            else "binding session resources")
        self._close_scope = (f"binding session {bundle_id} close" if bundle_id is not None
                             else "binding session close")
        self.restores = []
        self.functionals = {}
        self.handles = []
        self.active_modules = ContextVar("candidate_module_context", default=())
        self._mode = None
        # Whether this session's activate() has entered its dispatch mode in
        # the current thread. Dispatch mode stacks are thread-local, so the
        # marker is too; unrelated threads start without an entry.
        self._mode_entered = threading.local()
        for ident, spec in self.specs.items():
            if spec["kind"] == "module":
                root, _, path = spec["target"].partition(".")
                module = self.models[root].get_submodule(path) if path else self.models[root]
                self.modules[ident] = module
                self.references[ident] = module.forward
            elif spec["kind"] == "project":
                self.references[ident] = adapter.run
            else:
                self.references[ident] = _resolve_operator(spec["target"])

    def _declaration_error(self, problem: str, **fields) -> ValueError:
        detail = ", ".join(f"{name}={list(value)!r}" if isinstance(value, tuple) else f"{name}={value!r}"
                           for name, value in fields.items())
        return ValueError(f"bundle {self.bundle_id!r} rank {self.rank}: {problem} ({detail})")

    def _declared_replacements(self, expected_calls) -> tuple | None:
        """Validate and freeze an explicit rank-local replacement declaration.

        ``None``/omission is the legacy direct-caller case: the candidate
        chooses its own replacement set inside this rank's observed targets.
        That is NOT an inference that every context site must be replaced.
        An explicit declaration -- including an empty one, which means no
        replacement on this rank -- is frozen into a tuple this frame owns,
        so candidate code can never relax it by mutating the exposed context.

        Rejected here, BEFORE any candidate import/build: malformed entries,
        duplicates, unknown IDs, and IDs absent from this rank's observed
        targets. Another rank's IDs are never reinterpreted as local and
        rank membership is never invented.
        """
        if expected_calls is None:
            return None
        if isinstance(expected_calls, str) or not isinstance(expected_calls, (list, tuple)):
            raise self._declaration_error(
                "expected_calls must be a list or tuple of declared site IDs, not a string or scatterable",
                received_type=type(expected_calls).__name__)
        malformed = tuple((index, entry) for index, entry in enumerate(expected_calls)
                          if not isinstance(entry, str) or not entry)
        if malformed:
            raise self._declaration_error(
                "malformed declared replacement site IDs; every entry must be a nonempty string",
                malformed_entries=malformed)
        seen, duplicated = set(), []
        for entry in expected_calls:
            if entry in seen and entry not in duplicated:
                duplicated.append(entry)
            seen.add(entry)
        if duplicated:
            raise self._declaration_error("duplicate declared replacement site IDs",
                                          duplicated=duplicated)
        unknown = tuple(entry for entry in expected_calls if entry not in self.all_specs)
        nonlocal_ranks = tuple(entry for entry in expected_calls
                               if entry in self.all_specs and entry not in self.specs)
        if unknown or nonlocal_ranks:
            raise self._declaration_error(
                "declared replacement site IDs are unknown or absent from this rank's observed targets; "
                "candidate import and build were not executed", unknown=unknown,
                absent_from_rank=nonlocal_ranks)
        return tuple(expected_calls)

    def install(self, file: Path, parameters: dict, *, diagnostic_passthrough=False,
                passthrough_calls=None, expected_calls=None) -> list[str]:
        # The authoritative declaration is frozen in this frame (never inside
        # the candidate-accessible context) before any candidate code runs.
        declaration = self._declared_replacements(expected_calls)
        observed_references = {}
        for ident, function in self.references.items():
            def reference(*args, _function=function, _ident=ident, **kwargs):
                if self.tracking:
                    self.reference_calls[_ident] += 1
                return _function(*args, **kwargs)
            observed_references[ident] = reference
        if diagnostic_passthrough:
            # Explicit ablation only: preserve the binding sites but omit the
            # candidate installer and computation. This cannot publish a version.
            # With a frozen declaration the passthrough installs exactly the
            # declared rank-local sites, never the wider contextual closure.
            if declaration is not None and passthrough_calls is not None \
                    and set(passthrough_calls) != set(declaration):
                raise self._declaration_error(
                    "diagnostic passthrough calls differ from the frozen rank-local replacement "
                    "declaration", declared=sorted(set(declaration)),
                    passthrough=sorted(set(passthrough_calls)))
            calls = set(declaration) if declaration is not None else (
                set(observed_references) if passthrough_calls is None else set(passthrough_calls))
            if calls - observed_references.keys():
                raise ValueError("passthrough references an undeclared local replacement site")
            replacements = {ident: observed_references[ident] for ident in calls}
        else:
            loader = importlib.util.spec_from_file_location("opop_candidate_" + str(len(self.restores)), file)
            module = importlib.util.module_from_spec(loader); loader.loader.exec_module(module)
            # context.resources lets the candidate register cleanup for resources
            # it owns across this session's invocations; it is additive, so old
            # build dictionaries that ignore it stay valid. The additive
            # replacement-contract fields carry EXACTLY the frozen rank-local
            # declaration (None/None in the legacy undeclared case), while
            # targets/all_targets/modules/references keep the wider observed
            # context the candidate still needs to implement the replacements.
            context = {"state": self.state, "models": self.models, "modules": self.modules,
                       "references": observed_references, "targets": self.specs, "parameters": parameters,
                       "rank": self.rank, "world_size": self.world_size, "all_targets": self.all_specs,
                       "record_route": self.record_route, "resources": self.resources,
                       "replacement_calls": declaration,
                       # Detached metadata, not copies of models or references.
                       # The outer mapping is read-only; nested values are owned
                       # copies whose edits cannot change binding metadata.
                       "replacement_targets": MappingProxyType({ident: deepcopy(self.specs[ident])
                                                                for ident in declaration}) if declaration is not None else None}
            replacements = module.build(context)
        if not isinstance(replacements, dict):
            raise ValueError("build(context) must return a call_id -> callable mapping")
        if declaration is not None:
            # Exact-set validation against the frozen declaration, BEFORE any
            # module wrapper, functional replacement or dispatch mode exists.
            # Nothing is filtered, padded, fabricated or retried; the complete
            # missing/extra ID lists stay inspectable in the error.
            missing = tuple(ident for ident in declaration if ident not in replacements)
            extra = tuple(sorted(set(replacements) - set(declaration), key=repr))
            if missing or extra:
                raise self._declaration_error(
                    "the mapping returned by build(context) does not match the frozen rank-local "
                    "replacement declaration, so installed candidate sites differ from the declared "
                    "bundle and nothing was installed", missing=missing, extra=extra)
        elif set(replacements) - set(self.specs):
            raise ValueError("candidate returned an undeclared replacement site")
        noncallable = [ident for ident, function in replacements.items() if not callable(function)]
        if noncallable:
            raise TypeError(f"bundle {self.bundle_id!r} rank {self.rank}: replacement must be callable; "
                            f"noncallable={noncallable!r}; nothing was installed")
        physical = {}
        for ident, function in replacements.items():
            spec = self.specs[ident]
            def wrapped(*args, _function=function, _ident=ident, **kwargs):
                if self.tracking:
                    self.counts[_ident] += 1
                if self.diagnostic:
                    import json
                    import torch
                    # Kineto versions may write range names into JSON without
                    # escaping embedded quotes. A hex payload preserves exact IDs.
                    label = "opop_candidate::"+json.dumps({"bundle": self.bundle_id, "call": _ident, "phase": _phase.get()}, separators=(",", ":")).encode().hex()
                    with torch.profiler.record_function(label):
                        return _function(*args, **kwargs)
                return _function(*args, **kwargs)
            if spec["kind"] == "functional":
                self.functionals[ident] = wrapped
            else:
                owner = self.modules[ident] if spec["kind"] == "module" else self.adapter
                attr = "forward" if spec["kind"] == "module" else "run"
                key = (id(owner), attr)
                entry = physical.setdefault(key, (owner, attr, getattr(owner, attr), []))
                if any(other["phase"] == spec["phase"] for other, _ in entry[3]):
                    raise ValueError("ambiguous replacements for one physical site and phase")
                entry[3].append((spec, wrapped))
        for owner, attr, original, variants in physical.values():
            # The guards run per call in the original order (phase first, then
            # the module signature); the per-variant fields they test are
            # resolved once here because every call would otherwise repeat the
            # same dict lookups and kind comparison.
            plan = tuple((spec["phase"], spec["id"], spec["kind"] == "module",
                          spec["signatures"] if spec["kind"] == "module" else (), replacement)
                         for spec, replacement in variants)
            def dispatch(*args, _plan=plan, _original=original, **kwargs):
                phase = _phase.get()
                for variant_phase, ident, guarded, signatures, replacement in _plan:
                    if variant_phase != phase:
                        continue
                    if guarded:
                        signature = {"args": tensor_description(args), "kwargs": tensor_description(kwargs)}
                        if signature not in signatures:
                            if self.tracking:
                                self.fallbacks[ident] += 1
                            continue
                    return replacement(*args, **kwargs)
                return _original(*args, **kwargs)
            namespace = getattr(owner, "__dict__", None)
            descriptor = inspect.getattr_static(type(owner), attr, None)
            introduced = (isinstance(namespace, dict) and attr not in namespace
                          and not hasattr(descriptor, "__set__"))
            self.restores.append((owner, attr, original, introduced))
            setattr(owner, attr, dispatch)
        if self.functionals:
            self._create_dispatch_mode()
        return list(replacements)

    def record_route(self, call_id, route):
        """Optional candidate-declared path telemetry; independent coverage stays mandatory."""
        if not self.tracking:
            return
        if call_id not in self.specs or not isinstance(route, str) or not route:
            raise ValueError("route telemetry requires a declared call and a nonempty path label")
        self.routes[(call_id, route)] += 1

    def path_telemetry(self):
        return {"reference_invocations": dict(self.reference_calls),
                "candidate_declared_routes": [{"call": c, "route": r, "count": n} for (c, r), n in sorted(self.routes.items())],
                "interpretation": "Reference counters observe calls through context.references only, not all possible captured aliases. A reference call may be fallback or part of a composite; declared route labels are candidate telemetry, not independent proof. Corroborate implementation with traces."}

    def _create_dispatch_mode(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        binding = self
        # A generated model candidate can address thousands of shape-specific
        # sites. Searching every site on every aten call makes binding itself
        # dominate the project; index by operator, phase and module context.
        # Operators are keyed by their live torch.ops object rather than by the
        # str(func) name: converting every intercepted operator to a string is
        # measurable bookkeeping on unrelated calls, while the resolved objects
        # are interned, so a single dictionary probe decides whether the
        # operator can match any declared site at all.
        operators, grouped = {}, {}
        for ident, replacement in self.functionals.items():
            spec = self.specs[ident]
            target = spec["target"]
            operator = operators.get(target)
            if operator is None:
                operator = operators[target] = _resolve_operator(target)
            phase_plans = grouped.setdefault(operator, {}).get(spec["phase"])
            if phase_plans is None:
                phase_plans = grouped[operator][spec["phase"]] = ({}, [])
            parent = spec.get("site_parent")
            if parent is None:
                phase_plans[1].append((spec, replacement))
            else:
                phase_plans[0].setdefault(parent, []).append((spec, replacement))
        plans = {operator: {phase: ({parent: tuple(entries) for parent, entries in parented.items()},
                                    tuple(unscoped))
                            for phase, (parented, unscoped) in phases.items()}
                 for operator, phases in grouped.items()}
        parents = {self.specs[ident].get("site_parent") for ident in self.functionals}
        phases = {self.specs[ident]["phase"] for ident in self.functionals}
        available = {hashlib.sha256((root + ("."+path if path else "")+"|"+phase).encode()).hexdigest()[:24]
                     for root, model in self.models.items() for path, _ in model.named_modules()
                     for phase in phases}
        self.scope_enabled = self.backend == "scoped" and bool(parents) and parents <= available
        self.execution_plan.update(
            effective="scoped" if self.scope_enabled else "legacy",
            reason="all functional sites have observed module boundaries" if self.scope_enabled else
                   "legacy requested" if self.backend == "legacy" else
                   "functional sites include an unscoped or unresolved boundary",
            functional_sites=len(self.functionals), scope_ids=sorted(p for p in parents if p))
        if any(spec.get("site_parent") for spec in self.specs.values() if spec["id"] in self.functionals):
            seen = set()
            idents = {}
            for root, model in self.models.items():
                for path, module in model.named_modules():
                    if id(module) in seen:
                        continue
                    seen.add(id(module))
                    target = root + ("."+path if path else "")
                    def before(mod, args, target=target):
                        phase = _phase.get()
                        key = (target, phase)
                        ident = idents.get(key)
                        if ident is None:
                            # Same digest as discovery's module site ids; the set
                            # of (module, phase) pairs is small and stable, so each
                            # digest is computed once per pair instead of per call.
                            ident = idents[key] = hashlib.sha256((target+"|"+phase).encode()).hexdigest()[:24]
                        binding.active_modules.set((*binding.active_modules.get(), ident))
                        if not binding.scope_enabled:
                            return
                        entered = binding._invoking.get() and ident in parents and binding._scope_depth.get() == 0
                        if entered:
                            binding._mode.__enter__()
                            binding._scope_depth.set(binding._scope_depth.get()+1)
                        binding._scope_frames.set((*binding._scope_frames.get(), (id(mod), entered)))
                    def after(mod, args, result):
                        if not binding.scope_enabled:
                            binding.active_modules.set(binding.active_modules.get()[:-1])
                            return
                        # Another pre-hook can fail before ours is called.
                        frames = binding._scope_frames.get()
                        if not frames or frames[-1][0] != id(mod):
                            return
                        _, entered = frames[-1]
                        binding._scope_frames.set(frames[:-1])
                        if entered:
                            binding._scope_depth.set(binding._scope_depth.get()-1)
                            binding._mode.__exit__(None, None, None)
                        binding.active_modules.set(binding.active_modules.get()[:-1])
                    self.handles.append(module.register_forward_pre_hook(before))
                    self.handles.append(module.register_forward_hook(after, always_call=True))
        class ReplacementMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                try:
                    operator_plans = plans.get(func)
                except TypeError:
                    # An unhashable dispatch object cannot be a declared site.
                    operator_plans = None
                if operator_plans is None:
                    return func(*args, **(kwargs or {}))
                phase_plans = operator_plans.get(_phase.get())
                if phase_plans is None:
                    return func(*args, **(kwargs or {}))
                parented, unscoped = phase_plans
                if parented:
                    stack = binding.active_modules.get()
                    matches = parented.get(stack[-1] if stack else _PROJECT_SCOPE, _EMPTY)
                    if unscoped:
                        matches = unscoped if not matches else (*matches, *unscoped)
                else:
                    matches = unscoped
                if not matches:
                    return func(*args, **(kwargs or {}))
                signature = None
                for spec, replacement in matches:
                    if signature is None:
                        signature = {"args": tensor_description(args), "kwargs": tensor_description(kwargs or {})}
                    if signature in spec["signatures"]:
                        return replacement(*args, **(kwargs or {}))
                return func(*args, **(kwargs or {}))
        self._mode = ReplacementMode()

    def use_legacy(self, reason):
        """Preserve global mode ordering when several functional bundles coexist."""
        self.scope_enabled = False
        if self._mode is not None:
            self.execution_plan.update(effective="legacy", reason=reason)

    @contextmanager
    def activate(self):
        token = self._invoking.set(True)
        try:
            if self._mode is not None and not self.scope_enabled:
                if getattr(self._mode_entered, "value", False):
                    # Re-entering this session's own activation scope (for
                    # example invoke() inside an active scope) must not push
                    # the same dispatch mode twice: every intercepted operation
                    # applies its replacement once per stack entry, silently
                    # doubling the computation and its coverage counts. The
                    # inner scope reuses the outer entry; its exit therefore
                    # leaves the outer active scope in place. Other threads
                    # have their own dispatch stacks and enter the mode again.
                    yield
                else:
                    self._mode_entered.value = True
                    try:
                        with self._mode:
                            yield
                    finally:
                        self._mode_entered.value = False
            else:
                yield
        finally:
            self._invoking.reset(token)

    def invoke(self):
        with self.activate():
            return self.adapter.run(self.state)

    def close(self):
        """Unwind this session completely: hooks, patched callables, owned resources.

        Ordering: module hooks are removed first and patched callables restored
        next, preserving the existing hook order and reversing attribute
        installation order. Every restoration is attempted; failures remain
        visible. The candidate-owned resource
        cleanups registered through context.resources run last, in reverse
        registration order (see candidate_resource_contract.md). This is the
        pre-existing close boundary -- after the final invocation/observation,
        outside the clean timed regions, before the evaluator releases adapter
        state and before the outer worker destroys its default process group.

        The call is once-only, idempotent and reentrant: a second entry,
        including one re-entered from inside a cleanup callback, returns
        without running anything again. Every hook removal, attribute
        restoration and registered cleanup is attempted even when an earlier
        one fails. Failures never become success: all of them are aggregated
        into one ResourceCleanupError listing each labeled failure, chained
        with the first failure and, through normal exception chaining, with
        any primary execution failure that was already propagating. All
        callbacks, patch records and model references are dropped whether
        close returns or raises.
        """
        if self._closed:
            return
        # Set before any work so a reentrant close (from a cleanup callback or
        # an error path) can never restart or duplicate the unwind.
        self._closed = True
        failures = []
        try:
            for position, handle in enumerate(self.handles):
                try:
                    handle.remove()
                except BaseException as exc:
                    failures.append((f"module hook {position}", exc))
            for owner, attr, original, introduced in reversed(self.restores):
                # Restoring an inherited bound method as an instance
                # attribute creates a new owner -> bound method -> owner
                # cycle. Remove only the attribute this binding introduced.
                try:
                    if introduced:
                        delattr(owner, attr)
                    else:
                        setattr(owner, attr, original)
                except BaseException as exc:
                    failures.append((f"restore {attr}", exc))
            try:
                self.resources.close()
            except ResourceCleanupError as error:
                failures.extend(error.failures)
        finally:
            self.handles.clear()
            self.restores.clear()
            self.functionals.clear()
            self._mode = None
            self.references.clear()
            self.modules.clear()
            # models() may return an adapter-owned mapping; only drop our
            # reference, never empty that mapping in place.
            self.models = {}
            self.adapter = self.state = None
        if failures:
            raise ResourceCleanupError(self._close_scope, failures) from failures[0][1]
