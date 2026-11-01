"""Install an already resolved, hash-pinned wheel set into an isolated environment.

Reuses verified pip cache objects through hardlinks. Missing wheels are acquired
once by exact URL/hash. No dependency re-resolution, model execution or GPU work.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def resolve_hashes(report: dict, report_sha256: str, supplemental: dict) -> dict:
    """Validate the entire lock before creating wheel links or invoking pip."""
    if supplemental and supplemental.get("report_sha256") != report_sha256:
        raise ValueError("Supplemental artifacts refer to a different report")
    extras = {canonical(x["name"]): x for x in supplemental.get("entries", [])}
    if len(extras) != len(supplemental.get("entries", [])):
        raise ValueError("Duplicate supplemental artifact")
    resolved = {}
    for item in report["install"]:
        name = canonical(item["metadata"]["name"])
        if name in resolved:
            raise ValueError("Duplicate resolved package")
        expected = item["download_info"]["archive_info"].get("hashes", {}).get("sha256")
        extra = extras.pop(name, None)
        if extra is not None:
            if expected is not None:
                raise ValueError("Supplement must not override a report hash")
            if extra["version"] != item["metadata"]["version"] or extra["url"] != item["download_info"]["url"]:
                raise ValueError("Supplement does not match exact resolved artifact")
            expected = extra["sha256"]
            if not extra.get("path") or not extra.get("provenance"):
                raise ValueError("Supplement requires a verified local artifact and provenance")
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Resolved artifact lacks a valid SHA256: {name}")
        resolved[name] = {"sha256": expected, "supplement": extra}
    if extras:
        raise ValueError("Supplement contains unresolved artifacts")
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cache-review", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplemental-hashes", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wheels = args.output / "wheels"
    report = json.loads(args.report.read_bytes())
    cached = {canonical(x["name"]): x for x in json.loads(args.cache_review.read_bytes())["packages"]}
    env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"}
    record = {"started_at": datetime.now(timezone.utc).isoformat(), "report_sha256": digest(args.report),
              "model_execution": False, "gpu_execution": False, "packages": []}
    external = {}
    try:
        supplemental = json.loads(args.supplemental_hashes.read_bytes()) if args.supplemental_hashes else {}
        hashes = resolve_hashes(report, record["report_sha256"], supplemental)
        for item in report["install"]:
            name = canonical(item["metadata"]["name"])
            row = cached[name]
            if row.get("expected_sha256") not in (None, hashes[name]["sha256"]):
                raise ValueError("Capacity review does not match resolver report")
            if Path(row["filename"]).name != row["filename"]:
                raise ValueError("Wheel filename must be a basename")
        wheels.mkdir()
        names = [x["metadata"]["name"] for x in report["install"]]
        inspect_code = """import importlib.metadata as m,sys,json,hashlib,pathlib
assert sys.prefix != sys.base_prefix
rows=[]
for name in json.loads(sys.stdin.read()):
 try:d=m.distribution(name)
 except m.PackageNotFoundError:continue
 p=pathlib.Path(d._path)/'METADATA'
 rows.append({'name':name,'version':d.version,'metadata_path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps({'prefix':sys.prefix,'packages':rows}))
"""
        inspected = subprocess.run([args.python, "-c", inspect_code], input=json.dumps(names + ["torch", "transformers", "triton"]),
                                   text=True, capture_output=True, check=True, env=env)
        before = json.loads(inspected.stdout)
        prefix = Path(before["prefix"]).resolve()
        external = {x["metadata_path"]: x["sha256"] for x in before["packages"]
                    if not Path(x["metadata_path"]).resolve().is_relative_to(prefix)}
        (args.output / "selected-packages-before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
        missing = []
        local_lock = []
        for item in report["install"]:
            name = item["metadata"]["name"]
            row = cached[canonical(name)]
            expected = hashes[canonical(name)]["sha256"]
            extra = hashes[canonical(name)]["supplement"]
            destination = wheels / row["filename"]
            if row["cache_exists"] or extra is not None:
                source = Path(row["cache_path"] if row["cache_exists"] else extra["path"])
                if digest(source) != expected:
                    raise ValueError("Cached artifact changed")
                os.link(source, destination)
            else:
                missing.append(f"{name} @ {item['download_info']['url']} --hash=sha256:{expected}")
            local_lock.append(f"{name} @ {destination.as_uri()} --hash=sha256:{expected}")
            record["packages"].append({"name": name, "version": item["metadata"]["version"],
                                       "path": str(destination), "sha256": expected, "cached_link": row["cache_exists"],
                                       "hash_provenance": extra["provenance"] if extra else "resolver_report"})
        if missing:
            path = args.output / "missing-wheels.lock"
            path.write_text("\n".join(missing) + "\n", encoding="utf-8")
            with (args.output / "download.log").open("wb") as log:
                downloaded = subprocess.run([args.python, "-m", "pip", "download", "--no-deps", "--no-index",
                                             "--require-hashes", "--retries", "0", "--timeout", "30", "--dest", str(wheels),
                                             "-r", str(path)], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            record["download_returncode"] = downloaded.returncode
            if downloaded.returncode:
                record["status"] = "missing_wheel_download_failed_no_install"
                return downloaded.returncode
        for item in record["packages"]:
            if digest(Path(item["path"])) != item["sha256"]:
                raise ValueError("Wheel hash mismatch before installation")
        lock = args.output / "resolved-wheels.lock"
        lock.write_text("\n".join(local_lock) + "\n", encoding="utf-8")
        with (args.output / "install.log").open("wb") as log:
            installed = subprocess.run([args.python, "-m", "pip", "install", "--no-deps", "--no-index", "--require-hashes",
                                        "--report", str(args.output / "installation-report.json"), "-r", str(lock)],
                                       env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        record["install_returncode"] = installed.returncode
        if installed.returncode:
            record["status"] = "installation_failed"
            return installed.returncode
        checked = subprocess.run([args.python, "-m", "pip", "check"], env=env, text=True, capture_output=True)
        (args.output / "pip-check.log").write_text(checked.stdout + checked.stderr, encoding="utf-8")
        record["pip_check_returncode"] = checked.returncode
        inspected = subprocess.run([args.python, "-c", inspect_code], input=json.dumps(names + ["torch", "transformers", "triton"]),
                                   text=True, capture_output=True, check=True, env=env)
        after = json.loads(inspected.stdout)
        (args.output / "selected-packages-after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
        actual = {canonical(x["name"]): x["version"] for x in after["packages"]}
        record["resolved_versions_match"] = all(actual.get(canonical(x["name"])) == x["version"] for x in record["packages"])
        if not record["resolved_versions_match"]:
            raise ValueError("Installed versions differ from locked resolver plan")
        if any(not Path(p).exists() or digest(Path(p)) != sha for p, sha in external.items()):
            raise ValueError("Inherited environment metadata changed")
        record["status"] = "installed_metadata_valid" if checked.returncode == 0 else "installed_dependency_check_failed"
        return checked.returncode
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        record["external_metadata_preserved"] = {p: Path(p).exists() and digest(Path(p)) == sha for p, sha in external.items()}
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        temporary = args.output / "installation-result.json.tmp"
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(args.output / "installation-result.json")


if __name__ == "__main__":
    raise SystemExit(main())
