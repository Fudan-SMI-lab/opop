"""Identity candidate bundle: forwards every current call to its original reference.

build(context) is the binding installation contract from kernel_optimizer.project.binding.
Each replacement delegates to context.references[site], which wraps the live
original callable at that declared boundary, and declares route telemetry via
context.record_route. No output is saved, replayed or synthesized here.
"""
from __future__ import annotations


def build(context: dict) -> dict:
    references = context["references"]
    record_route = context["record_route"]

    def identity_for(site: str):
        parent = references[site]

        def replacement(*args, **kwargs):
            record_route(site, "identity.forward")
            return parent(*args, **kwargs)

        return replacement

    return {site: identity_for(site) for site in context["targets"]}
