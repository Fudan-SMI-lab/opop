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
    parser.add_argument("--download-environment", type=Path,
                        help="Server-only proxy environment for public asset requests; not inherited by dependency resolution.")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    target = Path(plan["wheel"])
    spec = next(a for a in plan["artifacts"] if a["path"] == str(target))
    partial = target.with_suffix(target.suffix + ".partial")
    record = {"started_at": datetime.now(timezone.utc).isoformat(),
              "model_execution": False, "package_installation": False}
    try:
        download_env = os.environ.copy()
        if args.download_environment:
            settings = json.loads(args.download_environment.read_bytes())
            allowed = {"http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "no_proxy"}
            if not settings.keys() <= allowed or not all(isinstance(v, str) for v in settings.values()):
                raise ValueError("Only explicit proxy environment keys are supported")
            download_env.update(settings)
            record["download_environment_sha256"] = digest(args.download_environment)
        if not target.exists():
            offset = partial.stat().st_size
            if not 0 < offset < spec["bytes"]:
                raise ValueError("Expected an incomplete nonempty prefix")
            prefix_hash = digest(partial)
            record.update(resume_offset=offset, prefix_sha256=prefix_hash)
            api_headers = args.output / "api-headers.private.txt"
            api_command = ["/usr/bin/curl", "--silent", "--show-error", "--fail", "--retry", "0",
                           "--connect-timeout", "15", "--max-time", "30", "--header", "Accept: application/octet-stream",
                           "--dump-header", str(api_headers), "--output", "/dev/null", "--write-out", "%{http_code}",
                           plan["asset_api"] + "?download=" + str(int(datetime.now().timestamp()))]
            api_result = subprocess.run(api_command, env=download_env, text=True, capture_output=True)
            (args.output / "api-error.private.txt").write_text(api_result.stderr, encoding="utf-8")
            record.update(api_returncode=api_result.returncode, redirect_status=api_result.stdout.strip(),
                          tls_verification="system_curl_defaults_enabled")
            if api_result.returncode or record["redirect_status"] != "302":
                raise ValueError("Official asset redirect request failed")
            locations = [line.split(":", 1)[1].strip() for line in api_headers.read_text().splitlines()
                         if line.lower().startswith("location:")]
            location = locations[-1] if locations else ""
            if urlparse(location).hostname != plan["asset_host"] or urlparse(location).scheme != "https":
                raise ValueError("Unexpected official asset redirect")
            command = ["/usr/bin/curl", "--config", "-", "--location", "--fail", "--silent", "--show-error",
                       "--retry", "0", "--connect-timeout", "30", "--max-time", "1800",
                       "--speed-limit", "1024", "--speed-time", "120", "--continue-at", "-",
                       "--output", str(partial), "--dump-header", str(args.output / "download-headers.private.txt"),
                       "--write-out", "%{http_code} %{size_download} %{time_total}\n"]
            completed = subprocess.run(command, input="url = " + json.dumps(location) + "\n",
                                       text=True, capture_output=True, env=download_env)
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
