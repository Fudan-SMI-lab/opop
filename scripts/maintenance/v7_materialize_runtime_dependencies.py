"""Replace broad inherited site paths with an unchanged installed dependency closure.

Plan by default. Apply links existing immutable files on the same filesystem,
relocates Python entry-point shebangs, and copies updated RECORD files. No package
download, version resolution, model imports or source-environment modification.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def closure(roots, lookup):
    selected, extras, pending = {}, {}, list(roots)
    while pending:
        requirement = Requirement(pending.pop())
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        if requirement.url:
            raise ValueError("Direct-reference dependency needs an explicit artifact lock")
        name = canonicalize_name(requirement.name)
        distribution = lookup(name)
        if not requirement.specifier.contains(distribution.version, prereleases=True):
            raise ValueError(f"Installed version violates requirement: {requirement}")
        wanted = extras.get(name, set()) | set(requirement.extras)
        if name in selected and wanted == extras[name]:
            continue
        selected[name], extras[name] = distribution, wanted
        for raw in distribution.requires or []:
            child = Requirement(raw)
            if child.marker and not any(child.marker.evaluate({"extra": extra}) for extra in wanted | {""}):
                continue
            child.marker = None
            pending.append(str(child))
    return selected, extras


def destination_for(source: Path, source_prefix: Path, target_prefix: Path) -> Path:
    # Check lexical and resolved paths: a symlink cannot escape its source env.
    source = Path(os.path.abspath(source))
    source.relative_to(source_prefix)
    source.resolve(strict=True).relative_to(source_prefix)
    target = target_prefix / source.relative_to(source_prefix)
    target.resolve(strict=False).relative_to(target_prefix)
    return target


def relocated_script(data: bytes, source_prefix: Path, executable: str) -> bytes:
    first, separator, rest = data.partition(b"\n")
    if first.startswith(b"#!" + os.fsencode(source_prefix / "bin/python")):
        return b"#!" + os.fsencode(executable) + separator + rest
    return data


def generated_bytecode(path: Path) -> bool:
    return path.suffix == ".pyc" or "__pycache__" in path.parts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--inherited-pth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    target_prefix = Path(sys.prefix).resolve()
    assert sys.prefix != sys.base_prefix
    target_site = Path(sysconfig.get_path("purelib")).resolve()
    pth = args.inherited_pth.resolve()
    assert pth.parent == target_site
    original_pth = pth.read_bytes()
    inherited = [Path(line.strip()).resolve() for line in original_pth.decode().splitlines() if line.strip() and not line.startswith("#")]
    if not inherited or any(not p.is_dir() or p.name != "site-packages" for p in inherited):
        raise ValueError("Expected explicit inherited site-packages directories")
    roots = [f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions(path=[str(target_site)])]
    # The verifier itself invokes python -m pip after removing inherited paths.
    roots.append(f"pip=={metadata.version('pip')}")
    roots += tomllib.loads(args.project.read_text())["project"]["dependencies"]
    selected, extras = closure(roots, metadata.distribution)
    args.output.mkdir(parents=True, exist_ok=False)
    operations, packages, records, rewritten = {}, [], {}, {}
    for name, d in sorted(selected.items()):
        info = Path(d._path).resolve()
        row = {"name": name, "version": d.version, "metadata": str(info / "METADATA"), "metadata_sha256": sha(info / "METADATA"), "extras": sorted(extras[name]), "inherited": not info.is_relative_to(target_site)}
        packages.append(row)
        if not row["inherited"]:
            continue
        source_site = next((p for p in inherited if info.parent == p), None)
        if source_site is None or d.files is None:
            raise ValueError(f"No explicit inherited RECORD for {name}")
        source_prefix = source_site.parents[2]
        record_source = info / "RECORD"
        rows = [row for row in csv.reader(io.StringIO(record_source.read_text())) if not generated_bytecode(Path(row[0]))]
        for file in d.files:
            source = Path(os.path.abspath(d.locate_file(file)))
            if source == record_source or generated_bytecode(Path(file)):
                continue
            if not source.is_file():
                raise ValueError(f"Recorded file missing: {source}")
            target = destination_for(source, source_prefix, target_prefix)
            if target in operations and operations[target] != source:
                if sha(operations[target]) != sha(source):
                    raise ValueError(f"Namespace collision: {target}")
            if target.exists() and not os.path.samefile(target, source) and sha(target) != sha(source):
                raise ValueError(f"Existing target differs: {target}")
            operations[target] = source
            if source.parent == source_prefix / "bin":
                data = source.read_bytes()
                updated = relocated_script(data, source_prefix, sys.executable)
                if updated != data:
                    if target.exists():
                        raise ValueError(f"Cannot overwrite existing entry point: {target}")
                    rewritten[target] = updated
                    relative = str(file)
                    digest = base64.urlsafe_b64encode(hashlib.sha256(updated).digest()).rstrip(b"=").decode()
                    for record_row in rows:
                        if record_row[0] == relative:
                            record_row[1:] = ["sha256=" + digest, str(len(updated))]
        record_target = destination_for(record_source, source_prefix, target_prefix)
        if record_target.exists():
            raise ValueError(f"Inherited metadata target already exists: {record_target}")
        stream = io.StringIO(newline=""); csv.writer(stream).writerows(rows)
        records[record_target] = stream.getvalue().encode()
    plan = {"at": datetime.now(timezone.utc).isoformat(), "target_prefix": str(target_prefix), "inherited_pth": str(pth), "inherited_pth_sha256": hashlib.sha256(original_pth).hexdigest(), "roots": roots, "packages": packages,
            "link_files": len(operations) - len(rewritten), "relocated_scripts": [str(p) for p in rewritten], "record_copies": len(records),
            "linked_logical_bytes": sum(p.stat().st_size for t, p in operations.items() if t not in rewritten),
            "inherited_pth_files": [str(p) for t, p in operations.items() if t.suffix == ".pth"],
            "scope": "Existing versions and source bytes preserved. Link required installed distributions only; no blacklist, network, package resolution or model imports. Generated bytecode omitted, source cache untouched. RECORD and Python script shebangs copied/relocated in target only."}
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))
    if not args.apply:
        print(json.dumps({k: v for k, v in plan.items() if k not in ["roots", "packages"]}))
        return 0
    # No inherited .pth executes implicitly without a separately reviewed plan.
    if plan["inherited_pth_files"]:
        raise ValueError("Inherited .pth files require review before materialization")
    (args.output / "inherited-paths.original.pth.txt").write_bytes(original_pth)
    result = {"status": "started", "linked_files": 0}
    try:
        with (args.output / "journal.jsonl").open("x") as journal:
            for target, source in operations.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target in rewritten:
                    with target.open("xb") as f: f.write(rewritten[target])
                    target.chmod(source.stat().st_mode & 0o777)
                    kind = "relocated_script"
                elif not target.exists():
                    os.link(source.resolve(), target)
                    assert os.path.samefile(source, target)
                    kind = "hardlink"; result["linked_files"] += 1
                else:
                    kind = "existing_identical"
                journal.write(json.dumps({"source": str(source), "target": str(target), "kind": kind}) + "\n")
            for target, data in records.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f: f.write(data)
                journal.write(json.dumps({"target": str(target), "kind": "record_copy"}) + "\n")
            journal.flush(); os.fsync(journal.fileno())
        if pth.read_bytes() != original_pth:
            raise ValueError("Inherited path configuration changed during materialization")
        temporary = pth.with_name(pth.name + ".closure-tmp")
        temporary.write_text("# Dependencies materialized into this environment; no broad parent site inheritance.\n")
        temporary.replace(pth)
        env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        checked = subprocess.run([sys.executable, "-m", "pip", "check"], env=env, capture_output=True, text=True)
        (args.output / "pip-check.log").write_text(checked.stdout + checked.stderr)
        verify = "import importlib.metadata as m,json,sys; p=json.load(sys.stdin); print(json.dumps({'versions_match':all(m.version(x['name'])==x['version'] for x in p),'sys_path':sys.path}))"
        checked_versions = subprocess.run([sys.executable, "-c", verify], input=json.dumps(packages), env=env, capture_output=True, text=True, check=True)
        verification = json.loads(checked_versions.stdout)
        verification["broad_parent_sites_absent"] = all(str(p) not in verification["sys_path"] for p in inherited)
        verification["source_metadata_preserved"] = all(sha(Path(p["metadata"])) == p["metadata_sha256"] for p in packages)
        result.update(verification=verification, pip_check_returncode=checked.returncode,
                      status="isolated_metadata_valid" if checked.returncode == 0 and all(verification[k] for k in ["versions_match", "broad_parent_sites_absent", "source_metadata_preserved"]) else "isolated_validation_failed")
        return 0 if result["status"] == "isolated_metadata_valid" else 1
    finally:
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        (args.output / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))


if __name__ == "__main__":
    raise SystemExit(main())
