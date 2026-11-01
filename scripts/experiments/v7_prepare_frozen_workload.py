"""Prepare a workload variant using the existing frozen-evaluator operation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.variants import prepare_variant
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "source", "variant-request", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh variant output")
    original = ProjectRequest.model_validate_json((args.source / "request.json").read_bytes())
    requested = ProjectRequest.model_validate_json(args.variant_request.read_bytes())
    # Only declared task dimensions and goal prose cross this boundary.
    # Source/evaluator/precision/quality/measurement remain the original contract.
    request = ProjectRequest.model_validate({**original.model_dump(),
        "workload": requested.workload, "goal": requested.goal})
    config = load_config(args.config, ["project_defaults.prompt_versions.candidate=v7"])
    protected = [args.source / n for n in ("request.json", "prepared.json", "project/current.json")]
    before = {str(p): digest(p) for p in protected}
    protocol = {
        "source": str(args.source), "variant_request": str(args.variant_request),
        "variant_request_sha256": digest(args.variant_request), "core": framework_source(),
        "changed_request_fields": [k for k in original.model_dump()
                                   if original.model_dump()[k] != request.model_dump()[k]],
        "request": request.portable(), "protected": before,
        "scope": "One existing prepare_variant: frozen evaluator, ordinary contract-only "
                 "adaptation and fresh controls for this workload. No evaluator/candidate "
                 "generation, ID mapping, optimizer/parameter changes, discovery or acceptance. "
                 "An incompatible independent-entry experiment remains unchanged.",
    }
    write_json(args.output.parent / "variant-preparation-protocol.json", protocol)
    try:
        result = prepare_variant(args.source, request, args.output, config=config)
        print(json.dumps({k: result[k] for k in ("status", "revision", "adapter_sha256")}), flush=True)
    finally:
        same = {p: digest(Path(p)) == value for p, value in before.items()}
        write_json(args.output.parent / "preservation.json", {
            "files": same, "all_unchanged": all(same.values())})


if __name__ == "__main__":
    main()
