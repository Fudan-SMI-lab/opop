"""Generate explicit child-session retrieval API; never apply or retry it."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime

CHANGES = ("src/kernel_optimizer/agents/runtime.py",
           "src/kernel_optimizer/agents/session_children_contract.md")
NEW_TEST = "tests/test_v7_session_children.py"
TESTS = ('test_opencode_port_reservation.py', 'test_g18_cross_platform.py', 'test_v6_provider_recovery.py', 'test_v6_usage.py', 'test_v6_generation_snapshot.py', 'test_v6_worker_environment.py')
READS = ("src/kernel_optimizer/project/runtime_config.py",)

OUTPUTS = (*CHANGES, NEW_TEST, "change.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}


def checkout(source, target):
    target.mkdir()
    for folder, suffixes in (("src", {".py", ".md"}), ("tests", {".py"})):
        for p in (source / folder).rglob("*"):
            if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts:
                dest = target / p.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dest)
    shutil.copyfile(source / "pyproject.toml", target / "pyproject.toml")


def validate(directory):
    for name in (*CHANGES, NEW_TEST):
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError("Empty requested output: " + name)
        if name.endswith(".py"):
            compile(data, name, "exec")
    d = json.loads((directory / "change.json").read_bytes())
    if not all(isinstance(d.get(k), str) and d[k].strip() for k in
               ("summary", "reasoning", "compatibility", "tests", "limitations", "rollback")):
        raise ValueError("change.json requires six nonempty descriptive strings")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "production", "config", "prompt", "evidence", "output", "test-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required; no retry in place")
    before = {str(p): digest(p) for root in (args.source, args.production)
              for p in (root / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    before.update({str(args.source / "tests" / n): digest(args.source / "tests" / n) for n in TESTS})
    cfg = project_agent_config(load_config(args.config, []))
    if cfg.usage.mode != "observe_only":
        raise ValueError("Declared observe-only usage configuration required")
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "session-children-development"})
    original, revision = args.output / "original", args.output / "revision"
    checkout(args.source, original)
    checkout(args.source, revision)
    frozen = inventory(original)
    if inventory(revision) != frozen:
        raise ValueError("Pre-generation isolated copies differ")
    inputs = {"current/" + n: (args.source / n).read_bytes()
              for n in dict.fromkeys((*CHANGES, *READS)) if (args.source / n).is_file()}
    inputs.update({"current/tests/" + n: (args.source / "tests" / n).read_bytes() for n in TESTS})
    inputs["evidence.json"] = args.evidence.read_bytes()
    inputs["task.json"] = json.dumps({
        "scope": "Add ONLY explicit OpencodeClient.get_session_children(self,session_id:str)->Any: ONE self._http.get(f\"/session/{session_id}/children\") URL solearg/NOkwargs; ORIGINALresponse.raise_for_status() ONCE-noargs-ignore return; ORIGINALresponse.json() ONCE-noargs; return SAME decodedobject. ALLolddefs/imports/defaults/callers/acceptedabort_checked literal. No schema/filter/recursion/caller migration/extraIO/catch/retry/policy change.",
        "allowed_outputs": OUTPUTS, "test_python": str(args.test_python),
        "fixed_checks": ["original existing six files once", "revision same six plus new tests once"],
        "prohibited_generation_execution": "No pytest/CLI/worker/model/GPU/PG/profiler/dynamic import or copies/overlays/path repairs",
        "rollback": "Remove only new get_session_children method and newcontract-test if applied; allolddefs/callers/production unchanged",
        "next": "Actual code/test review then bounded NEW ordinary real-project use if supported; no closed task or report/integration role",
    }, indent=2)
    write_json(args.output / "development-protocol.json", {
        "core": framework_source(), "source": str(args.source), "production": str(args.production),
        "critical_before": before, "isolated_before": frozen, "prompt_sha256": digest(args.prompt),
        "evidence_sha256": digest(args.evidence), "allowed_outputs": OUTPUTS, "tests": TESTS,
        "scope": "ONErealGLM STATIC generation; originalfixed6ONCE thenrevisionSAME6+newONCE600s. Newtest MUST implement ONEfreshLinuxCPUchild and ONEactualget_session_children(parent-owned) using one realHTTPXClient+MockTransport200 over complete ownedtwoitemJSONlistfixture; explicit constructorbypass/testownedclientclose. No real session/history/provider/network/modelGPU/oldframeworkAPI/extraarm/parentparseroracle. Fullimmutableinitialoutcome BEFOREsemanticassertions; completeactualrequest-methodURLrawpathquery-orderedheaders-emptybody/response200headersbytes/returnedpresence-fullordereddecodedlist-dicts-recursivetypes/actualclientis_closedbeforeafter/requestresponseidentityasobserved. FullfixtureUTF8base64hexSHA-lstat-rootdirfileinventory and correctpackage-relative sourceinventory beforeafter/moduleSHA/importroot/executableargvPIDPPID-versions. Parentimmediateproc.pidCHILDfile-FIRSTFILEownership-fullscriptlogs-exitwaitreap/parentchildpartialfinally-primaryreportcleanupseparate-allBaseException-allwaitbounded-reportfailureNONZERO. Othernewtests INPROCESSactualnewAPI+instanceownedHTTP-responsefaultdoublesONLY; get-status-json-ordercounts-fullargs-noextra kwargs-originalresponse-samedecodedidentity-empty-scalars-listdict-opaqueignoredstatusreturn/noinspection/independentpresetcausecontext-BaseException. No globalpatch-copiedalgorithm-realFSprocesslockGPUprobe. Oldmethods-includingacceptedabort_checked literalunchanged/noautomaticcallerchange. Childresource retrieval NOTremoteSchema-completeness-liveness-historyprobe-cleanup-security-RSSspeed-whole-taskgain. NewworkSERVERDATA.",
    })
    result = {"status": "started", "checks": []}
    try:
        with Runtime(cfg, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate(
                "framework-session-children-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for n, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / n).read_bytes() != raw:
                raise ValueError("Frozen delivered input changed: " + n)
        if any(digest(n) != h for n, h in before.items()):
            raise ValueError("Baseline or production changed during generation")
        if any(inventory(tree) != frozen for tree in (original, revision)):
            raise ValueError("Pre-generation isolated checkout changed")
        for n in (*CHANGES, NEW_TEST):
            dest = revision / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output / n, dest)

        def run_check(label, tree, names):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                   "TMPDIR": str(args.output / label / "tmp"),
                   "KERNEL_OPT_REFERENCE_CACHE": str(args.output / label / "references")}
            for key in ("KERNEL_OPT_ARTIFACT_CACHE", "KERNEL_OPT_TRACE_COMPRESSION",
                        "KERNEL_OPT_TRACE_SPOOL_DIR", "KERNEL_OPT_TRACE_BOUNDARY_EVIDENCE",
                        "KERNEL_OPT_RESOURCE_CLEANUP_EVIDENCE", "KERNEL_OPT_EVIDENCE_STREAM_EXPORT",
                        "KERNEL_OPT_RANK_RESULT_VALIDATION", "KERNEL_OPT_DEVICE_LEASE_TIMEOUT_S",
                        "KERNEL_OPT_RECOVERY_EVENT_SCAN", "KERNEL_OPT_WORKER_CPU_AFFINITY", "KERNEL_OPT_REFERENCE_DECODE_CACHE_BYTES", "KERNEL_OPT_SNAPSHOT_SINGLE_HOST_COPY",
                        "KERNEL_OPT_WORKER_TORCH_NUM_THREADS", "KERNEL_OPT_WORKER_ADDRESS_SPACE_BYTES",
                        "KERNEL_OPT_EXECUTION_RESOURCE_KEY", "KERNEL_OPT_STARTUP_HTTP_REUSE", "KERNEL_OPT_FENCED_JSON_SPANS", "KERNEL_OPT_FRAMEWORK_HASH_STREAM", "KERNEL_OPT_EVENT_FSYNC", "KERNEL_OPT_ARTIFACT_REF_VALIDATION", "KERNEL_OPT_WORKER_STDIN_DEVNULL"):
                env.pop(key, None)
            for key in ("TMPDIR", "KERNEL_OPT_REFERENCE_CACHE"):
                Path(env[key]).mkdir(parents=True, exist_ok=False)
            xml, log = args.output / (label + ".xml"), args.output / (label + ".log")
            argv = [str(args.test_python), "-B", "-m", "pytest", "-q", *names, "--junitxml", str(xml)]
            start = time.monotonic()
            with log.open("xb") as stream:
                try:
                    done = subprocess.run(argv, cwd=tree, env=env, stdin=subprocess.DEVNULL,
                                          stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                    code, status = done.returncode, "completed"
                except subprocess.TimeoutExpired:
                    code, status = None, "timeout"
            counts = None
            if xml.is_file():
                cases = list(ET.parse(xml).getroot().iter("testcase"))
                counts = {"tests": len(cases), **{k: sum(c.find(tag) is not None for c in cases)
                          for k, tag in (("failures", "failure"), ("errors", "error"), ("skipped", "skipped"))}}
            row = {"label": label, "argv": argv, "returncode": code, "status": status,
                   "wall_s": time.monotonic()-start, "log": str(log), "bytes": log.stat().st_size,
                   "sha256": digest(log), "junit": counts}
            result["checks"].append(row)
            write_json(args.output / "development-result.json", result)
            return row

        def passed(row):
            c = row["junit"] or {}
            return row["returncode"] == 0 and c.get("tests", 0) > 0 and all(c.get(n) == 0 for n in ("failures", "errors", "skipped"))

        original_check = run_check("original-regressions", original, ["tests/" + n for n in TESTS])
        if not passed(original_check):
            result["status"] = "baseline_failed_no_repair_no_application"
        else:
            revised = run_check("revision-regressions", revision, [*["tests/" + n for n in TESTS], NEW_TEST])
            result["status"] = "isolated_revision_validated_not_applied" if passed(revised) else "revision_failed_no_repair_no_application"
        write_json(args.output / "development-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "isolated_revision_validated_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_validation_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "development-result.json", result)
        raise
    finally:
        unchanged = {n: Path(n).is_file() and digest(n) == h for n, h in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Frozen source changed during development")


if __name__ == "__main__":
    raise SystemExit(main())




