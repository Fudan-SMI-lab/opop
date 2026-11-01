"""Run ordinary discovery once on an isolated fork of a prepared project."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.branches import fork_run
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh discovery output")
    config = load_config(args.config, ["project_defaults.prompt_versions.candidate=v7"])
    source = ProjectSearch(config, args.source)
    parent = source.revisions.current()
    protected = [args.source / name for name in ("request.json", "prepared.json", "project/current.json")]
    before = {str(p): digest(p) for p in protected}
    fork_run(args.source, args.output, revision_id=parent.id)
    search = ProjectSearch(config, args.output)
    write_json(args.output / "discovery-protocol.json", {
        "source": str(args.source), "parent": parent.id, "core": framework_source(),
        "shared_controls": search.prepared["controls_path"], "critical_before": before,
        "scope": "One existing ProjectSearch.discover with ordinary initial collection planner. "
                 "No selector/candidate/parameter search, source preparation rerun, reference copy, "
                 "manual collector selection or imported optimization answers. Preserve errors.",
    })
    try:
        discovery = search.discover()
        current = search.revisions.current()
        assert current.files == parent.files and current.bundles == parent.bundles
        assert current.contract_ref == parent.contract_ref
        summary = {"revision": current.id, "parent": parent.id,
                   "calls": len(discovery["calls"]), "groups": len(discovery["groups"]),
                   "collectors": discovery.get("collection_plan", {}).get("plan", {}).get("collectors", [])}
        write_json(args.output / "discovery-summary.json", summary)
        print(json.dumps(summary), flush=True)
    finally:
        same = {p: digest(Path(p)) == value for p, value in before.items()}
        write_json(args.output / "preservation.json", {
            "files": same, "all_unchanged": all(same.values()),
            "source_current": source.revisions.current().id, "expected_source_current": parent.id,
            "branch_current": search.revisions.current().id,
        })


if __name__ == "__main__":
    main()
