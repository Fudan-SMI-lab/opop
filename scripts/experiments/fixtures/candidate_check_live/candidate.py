"""Identity candidate for the candidate-authoring-check integration fixture.

build() binds the observed whole-project site (kind "project", target
"project.invoke", phase "run") to the current original reference the framework
supplies for exactly that site. Every invocation performs the complete original
workload through context["references"]; nothing is cached, precomputed or
answered from expected observations, and no alternative implementation exists.
The route label is a self-report only.
"""
from __future__ import annotations

ROUTE_LABEL = "identity.original_reference_passthrough"


def _is_whole_project_site(spec):
    return (spec.get("kind") == "project" and spec.get("target") == "project.invoke"
            and spec.get("phase") == "run")


def build(context):
    targets = context["targets"]
    references = context["references"]
    record_route = context.get("record_route")
    replacements = {}
    for ident in sorted(site for site, spec in targets.items() if _is_whole_project_site(spec)):
        parent = references[ident]

        def identity(state, _parent=parent, _ident=ident, _record_route=record_route):
            if _record_route is not None:
                _record_route(_ident, ROUTE_LABEL)
            return _parent(state)

        replacements[ident] = identity
    return replacements
