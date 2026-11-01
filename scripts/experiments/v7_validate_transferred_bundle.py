"""One original paired validation of an unchanged bundle on a frozen variant."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.branches import fork_run
from kernel_optimizer.project.replay import transfer_bundle
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "donor", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh validation output; never restart a trial")
    config = load_config(args.config, [])
    config.usage.mode = "observe_only"
    donor = ProjectSearch(config, args.donor)
    source = ProjectSearch(config, args.source)
    original = donor.revisions.bundle(args.bundle)
    old_code = donor.store.get_artifact(next(
        edit.content_ref for edit in original.edits if edit.path == original.installer))
    discovery = json.loads((args.source / "discovery.json").read_text())
    parent = source.revisions.current()
    if discovery["revision"] != parent.id:
        raise ValueError("Discovery must describe the actual target parent")
    protected = [root / name for root in (args.donor, args.source)
                 for name in ("request.json", "prepared.json", "project/current.json")]
    protected.append(args.source / "discovery.json")
    before = {str(path): digest(path) for path in protected}
    parent = fork_run(args.source, args.output, revision_id=parent.id)
    search = ProjectSearch(config, args.output)
    try:
        # Existing operation owns identity checks and current-signature packaging.
        # No dependency map, absent-replacement override or candidate code edits.
        bundle, provenance = transfer_bundle(args.donor, args.bundle, search,
                                             parent=parent, discovery=discovery)
        new_code = search.store.get_artifact(next(
            edit.content_ref for edit in bundle.edits if edit.path == bundle.installer))
        if new_code != old_code or bundle.parameters != original.parameters or bundle.calls != original.calls:
            raise ValueError("Frozen transfer changed implementation, parameters or selected sites")
        candidate = search.revisions.stage(bundle)
        protocol = {
            "kind": "one-frozen-bundle-variant-paired-validation", "core": framework_source(),
            "donor": str(args.donor), "source_bundle": original.id,
            "source": str(args.source), "parent": parent.id, "candidate": candidate.id,
            "trial": provenance["trial"], "bundle": bundle.model_dump(mode="json"),
            "candidate_sha256": hashlib.sha256(new_code).hexdigest(),
            "parameters": bundle.parameters, "shared_controls": search.prepared["controls_path"],
            "critical_before": before, "replay": provenance["replay"],
            "scope": "One existing transfer_bundle and validate_bundle(publish=False), fresh AB then BA. "
                     "Unchanged code/parameters/sites, current signatures from real discovery. "
                     "Original target quality, full workload, noise and acceptance; no new candidate, "
                     "selector, parameter search, fixed screen, source controls/reference copy, "
                     "ID mapping or pointer publication. Ordinary feedback planner chooses collectors. "
                     "Preserve errors and rejection without retry.",
        }
        write_json(args.output / "validation-protocol.json", protocol)
        result = search.validate_bundle(bundle, {**provenance, "scope": protocol["scope"]},
            discovery=discovery, candidate=candidate, publish=False)
        summary = {"decision": result["decision"], "publication": result["publication"],
                   "measurement": result["measurement"],
                   "result": str(args.output / "trials" / provenance["trial"] / "result.json")}
        write_json(args.output / "validation-summary.json", summary)
        print(json.dumps({k: summary[k] for k in ("decision", "publication")}), flush=True)
    finally:
        same = {path: digest(Path(path)) == value for path, value in before.items()}
        write_json(args.output / "preservation.json", {
            "files": same, "all_unchanged": all(same.values()),
            "donor_current": donor.revisions.current().id,
            "source_current": source.revisions.current().id,
            "branch_current": search.revisions.current().id,
            "expected_branch_current": parent.id,
        })


if __name__ == "__main__":
    main()
