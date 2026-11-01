"""Resume a pinned public release asset with system curl, then resolve its runtime.

No package installation or workload execution. An interrupted prefix is retained
and checked; only a complete file matching the pinned hash is published.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

import requests


def digest(path: Path, limit: int | None = None) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = limit
        while remaining is None or remaining > 0:
            block = stream.read(min(1024 * 1024, remaining) if remaining is not None else 1024 * 1024)
            if not block:
                break
            value.update(block)
            if remaining is not None:
                remaining -= len(block)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    target = Path(plan["wheel"])
    spec = next(a for a in plan["artifacts"] if a["path"] == str(target))
    partial = target.with_suffix(target.suffix + ".partial")
    record = {"started_at": datetime.now(timezone.utc).isoformat(),
              "model_execution": False, "package_installation": False}
    try:
        if not target.exists():
            offset = partial.stat().st_size
            if not 0 < offset < spec["bytes"]:
                raise ValueError("Expected an incomplete nonempty prefix")
            prefix_hash = digest(partial)
            record.update(resume_offset=offset, prefix_sha256=prefix_hash)
            response = requests.get(plan["asset_api"] + "?download=" + str(int(datetime.now().timestamp())),
                                    headers={"Accept": "application/octet-stream"},
                                    allow_redirects=False, stream=True, timeout=(15, 30))
            location = response.headers.get("Location", "")
            record["redirect_status"] = response.status_code
            response.close()
            if record["redirect_status"] != 302 or urlparse(location).hostname != plan["asset_host"] or urlparse(location).scheme != "https":
                raise ValueError("Unexpected official asset redirect")
            command = ["/usr/bin/curl", "--config", "-", "--location", "--fail", "--silent", "--show-error",
                       "--retry", "0", "--connect-timeout", "30", "--max-time", "1800",
                       "--speed-limit", "1024", "--speed-time", "120", "--continue-at", "-",
                       "--output", str(partial), "--dump-header", str(args.output / "download-headers.private.txt"),
                       "--write-out", "%{http_code} %{size_download} %{time_total}\n"]
            completed = subprocess.run(command, input="url = " + json.dumps(location) + "\n",
                                       text=True, capture_output=True)
            (args.output / "curl-download.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
            record.update(curl_returncode=completed.returncode, partial_bytes=partial.stat().st_size,
                          prefix_preserved=digest(partial, offset) == prefix_hash)
            if not record["prefix_preserved"]:
                raise ValueError("Resume altered the previously received prefix")
            if completed.returncode:
                record["status"] = "transport_failed_prefix_retained"
                return completed.returncode
            if partial.stat().st_size != spec["bytes"] or digest(partial) != spec["sha256"]:
                raise ValueError("Complete release asset size/hash mismatch")
            with partial.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(partial, target)
            partial.unlink()
        if target.stat().st_size != spec["bytes"] or digest(target) != spec["sha256"]:
            raise ValueError("Published release asset mismatch")
        record["verified_asset_sha256"] = spec["sha256"]
        command = [sys.executable, "-B", "-u", str(Path(__file__).with_name("v7_resolve_upstream_runtime.py")),
                   "--plan", str(args.plan), "--output", str(args.output / "runtime")]
        result = subprocess.run(command, stdin=subprocess.DEVNULL)
        record.update(status="runtime_resolution_finished", resolver_returncode=result.returncode)
        return result.returncode
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        temporary = args.output / "resume-result.json.tmp"
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(args.output / "resume-result.json")


if __name__ == "__main__":
    sys.exit(main())
