"""Acquire pinned public artifacts and resolve an isolated runtime without running models.

This experiment helper performs no package installation, workload execution, or
source edits. A dependency plan is an input to a later capacity decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import requests


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def fetch(spec: dict) -> dict:
    target = Path(spec["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target) != spec["sha256"]:
            raise ValueError(f"Existing artifact hash mismatch: {target}")
        return {"path": str(target), "bytes": target.stat().st_size, "reused": True}
    partial = target.with_suffix(target.suffix + ".partial")
    # An interrupted transfer remains durable; do not blindly restart it.
    with partial.open("xb") as stream:
        with requests.get(spec["url"], stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            for block in response.iter_content(1024 * 1024):
                if block:
                    stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
    if digest(partial) != spec["sha256"]:
        raise ValueError(f"Downloaded artifact hash mismatch: {partial}")
    if "bytes" in spec and partial.stat().st_size != spec["bytes"]:
        raise ValueError(f"Downloaded artifact size mismatch: {partial}")
    os.link(partial, target)
    partial.unlink()
    return {"path": str(target), "bytes": target.stat().st_size, "reused": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    record = {"started_at": datetime.now(timezone.utc).isoformat(), "artifacts": [],
              "model_execution": False, "package_installation": False}
    try:
        for spec in plan["artifacts"]:
            record["artifacts"].append(fetch(spec))
            save(args.output / "resolution-progress.json", record)
        environment = Path(plan["venv"])
        if environment.exists():
            raise ValueError("Runtime directory already exists; inspect prior state before continuing")
        subprocess.run([plan["base_python"], "-m", "venv", "--without-pip", str(environment)], check=True)
        library = environment / plan["site_packages_relative"]
        (library / "existing-runtime.pth").write_text("\n".join(plan["inherited_site_packages"]) + "\n", encoding="utf-8")
        constraints = args.output / "constraints.txt"
        constraints.write_text("\n".join(plan["constraints"]) + "\n", encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1",
               "PIP_CACHE_DIR": plan["pip_cache"], "TMPDIR": plan["temporary_directory"]}
        command = [str(environment / "bin/python"), "-m", "pip", "install", "--dry-run",
                   "--report", str(args.output / "dependency-plan.json"),
                   "--constraint", str(constraints), "--index-url", plan["index_url"],
                   "--extra-index-url", plan["extra_index_url"], plan["wheel"]]
        with (args.output / "dependency-resolution.log").open("wb") as log:
            result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        record["returncode"] = result.returncode
        record["status"] = "resolved_not_installed" if result.returncode == 0 else "dependency_resolution_failed"
        record["disk"] = subprocess.check_output(["df", "-B1", "--output=size,used,avail", str(args.output)], text=True).splitlines()
        return result.returncode
    except Exception as error:
        record["status"] = "failed"
        record["error_type"] = type(error).__name__
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        save(args.output / "resolution-result.json", record)


if __name__ == "__main__":
    sys.exit(main())
