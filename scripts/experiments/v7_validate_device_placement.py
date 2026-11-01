"""One native device-placement variant and accepted complete-version comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.project.variants import prepare_variant
from kernel_optimizer.project.versioning import promote_version
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--accepted-revision", required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output; never restart a placement comparison")
    config = load_config(args.config, [])
    config.usage.mode = "observe_only"
    source = ProjectSearch(config, args.source)
    accepted = source.revisions.revision(args.accepted_revision)
    decision_path = source.revisions.root / "transactions" / (accepted.id + ".json")
    decision = json.loads(decision_path.read_text())
    if not decision.get("accepted"):
        raise ValueError("The donor complete version must have an accepted decision")
    request = ProjectRequest.model_validate({**source.request.model_dump(),
        "devices": [x.strip() for x in args.devices.split(",")]})
    if request.devices == source.request.devices:
        raise ValueError("Device placement must differ from the original request")
    protected = [decision_path] + [args.source / n for n in (
        "request.json", "prepared.json", "project/current.json")]
    before = {str(p): digest(p) for p in protected}
    source_current = source.revisions.current().id
    write_json(args.output.parent / "placement-protocol.json", {
        "core": framework_source(), "source": str(args.source),
        "source_current": source_current, "accepted_revision": accepted.id,
        "previous_devices": source.request.devices, "devices": request.devices,
        "changed_request_fields": [k for k in source.request.model_dump()
            if source.request.model_dump()[k] != request.model_dump()[k]],
        "bundles": list(accepted.bundles),
        "parameters": {b: source.revisions.bundle(b).parameters for b in accepted.bundles},
        "protected": before,
        "scope": "One existing prepare_variant with only devices changed, then, if its "
            "original controls pass, one promote_version(publish=False). No contract-role "
            "generation (config omitted from prepare_variant), source/adapter rewrite, "
            "discovery, collector, selector, candidate, parameter search, reference copy or "
            "pointer publication. Same-anchor/frozen-contract checks remain native. Fresh "
            "controls and original AB then BA run sequentially on the new device placement. "
            "Original quality/noise/acceptance unchanged; retain every failure without retry.",
    })
    try:
        # No role configuration: if this would require a contract adaptation, the
        # native operation rejects it instead of silently generating a new one.
        prepared = prepare_variant(args.source, request, args.output)
        write_json(args.output.parent / "placement-preparation-summary.json", {
            k: prepared[k] for k in ("status", "revision", "contract_ref", "adapter_sha256", "reuse")})
        if prepared["status"] != "prepared":
            write_json(args.output.parent / "placement-summary.json", {
                "status": "preparation_rejected", "revision": prepared["revision"]})
            print(json.dumps({"status": "preparation_rejected"}), flush=True)
            return
        search = ProjectSearch(config, args.output)
        result = promote_version(search, args.source, revision_id=accepted.id, publish=False)
        write_json(args.output.parent / "placement-summary.json", {k: result[k] for k in (
            "trial", "revision", "parent", "source_revision", "quality", "coverage_errors",
            "measurement", "decision", "publication")})
        print(json.dumps({"trial": result["trial"], "decision": result["decision"],
                          "publication": result["publication"]}), flush=True)
    finally:
        same = {p: digest(Path(p)) == value for p, value in before.items()}
        write_json(args.output.parent / "preservation.json", {
            "files": same, "all_unchanged": all(same.values()),
            "source_current": source.revisions.current().id,
            "expected_source_current": source_current,
        })


if __name__ == "__main__":
    main()
