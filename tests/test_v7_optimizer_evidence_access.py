"""Same-optimizer lossless on-demand evidence access (opt-in, default off).

CPU tests at the public delivery/query/snapshot boundaries. Providers are
CONTROLLED DOUBLES (labelled below): a fake client/session stands in for the
real provider API exactly as the other v6/v7 project tests do; no model,
provider, GPU, worker or workload is executed here. The large-data test is a
data/byte-accounting test of delivered input bytes, not a token, speed or
workload-optimization benchmark, and nothing here asserts a better optimizer
decision.
"""
import copy
import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_optimizer.config import AppConfig, load_config
from kernel_optimizer.project import evidence_access
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project import generation_snapshot
from kernel_optimizer.project.evidence_view import role_inputs
from kernel_optimizer.store.run_store import RunStore

CODE = "def build(context):\n    return {'call-a': context['references']['call-a']}\n"
SELECTION = {"scope": "joint", "groups": ["g0"], "affected_calls": ["call-a"],
             "rationale": "joint boundary", "hypothesis": "one boundary"}
PROPOSAL = {"implementation": "composite", "replacement_calls": ["call-a"],
            "rationale": "joint boundary", "setup_work": "none", "quality_risks": [],
            "parameter_space": {}}
OBSERVATION_NAME = "execution_timeline"
OBSERVATION_INPUT = "observations/current-execution_timeline-0123abcd.json"
MOVED = ("groups.json", "calls.json", "call-resources.json", "communication-ownership.json",
         OBSERVATION_INPUT)
OPTIMIZER_OUTPUTS = {"selection.json": json.dumps(SELECTION), "candidate.py": CODE,
                     "proposal.json": json.dumps(PROPOSAL)}


def indexed_config(**extra):
    overrides = ["project_defaults.optimizer_evidence_access=true"] + [
        f"{key}={value}" for key, value in extra.items()]
    return load_config(overrides=overrides)


def timeline_observation():
    return {"status": "observed", "provenance": {"revision": "parent"},
            "ranks": [{"rank": 0, "communication": {"collectives": [1]},
                       "gradient_readiness": {"buckets": [1]},
                       "kernels": [{"name": "ncclAllReduce", "duration": 1}],
                       "devices": {"0": {"kernel_count": 4, "kernel_active_union_us": 12,
                                         "communication_intervals_us": [[1, 2]],
                                         "compute_overlap_us": 1}},
                       "clock": {"status": "observed"}}]}


def make_evidence(*, duplicates=False):
    groups = [
        {"id": "g-conv", "calls": ["call-conv", "call-relu"], "semantics": "conv2d+relu",
         "kind": "functional", "invocations": 34, "diagnostic_cuda_us": 512.5,
         "ranks": [0, 1], "targets": ["torch.conv2d", "torch.relu"], "phases": ["run"],
         "lineage": ["g-older"]},
        {"id": "g-empty", "calls": ["call-empty"], "semantics": "empty", "kind": "functional",
         "invocations": 0, "diagnostic_cuda_us": 0.0, "ranks": [], "targets": [],
         "phases": [], "lineage": []},
        {"id": "g-null", "calls": ["call-null-attrs"], "semantics": None, "kind": "module",
         "invocations": 2, "diagnostic_cuda_us": 7.25, "ranks": [1], "targets": ["net.fc"],
         "phases": ["run"], "lineage": None},
    ]
    calls = [
        {"id": "call-conv", "phase": "run", "kind": "functional", "target": "torch.conv2d",
         "parents": [], "semantics": "conv2d", "signatures": [{"args": ["Tensor", "int"]}],
         "attributes": {"kernel_size": [3, 3]}, "ranks": [0, 1], "count": 30},
        {"id": "call-relu", "phase": "run", "kind": "functional", "target": "torch.relu",
         "parents": ["call-conv"], "semantics": "relu", "signatures": [],
         "attributes": None, "ranks": [0], "count": 30},
        {"id": "call-empty", "phase": "run", "kind": "functional", "target": "torch.empty",
         "parents": [], "semantics": "empty", "signatures": [], "attributes": {},
         "ranks": [0], "count": 0},
        {"id": "call-null-attrs", "phase": "run", "kind": "module", "target": "net.fc",
         "parents": [], "semantics": None, "signatures": [{"args": ["Tensor"]}],
         "attributes": None, "ranks": [1], "count": 2},
        {"id": "call-alias-a", "phase": "run", "kind": "functional", "target": "torch.matmul",
         "parents": [], "semantics": "matmul", "signatures": [], "attributes": {"n": 1},
         "ranks": [0], "count": 1},
        {"id": "call-alias-b", "phase": "run", "kind": "functional", "target": "torch.matmul",
         "parents": [], "semantics": "matmul", "signatures": [], "attributes": {"n": 2},
         "ranks": [1], "count": 2},
    ]
    if duplicates:
        calls[4] = dict(calls[4], id="call-dup")
        calls[5] = dict(calls[5], id="call-dup")
        calls.append(dict(calls[4], target="torch.bmm", id="call-alias-a"))
    call_resources = {
        "call-conv": {"0": {"cuda_us": 12.5, "registers": 40}, "1": None},
        "call-relu": {"0": {"cuda_us": 0.0}},
        "call-empty": {},
        "call-null-attrs": None,
    }
    ownership = {"revision": "parent", "plan": "plan-1", "registry": "registry-1",
                 "buckets": [{"collector": "torch", "rank": 0, "module": "ddp",
                              "bucket_index": 0, "parameters": ["net.fc.weight"],
                              "calls": ["call-null-attrs"], "groups": ["g-null"],
                              "timed_collective_identity": "unknown",
                              "basis": "Observed parameter ownership"}],
                 "interpretation": "Navigation only, never per-group attribution"}
    return groups, calls, call_resources, ownership


def make_inputs(*, duplicates=False, observation=None):
    groups, calls, call_resources, ownership = make_evidence(duplicates=duplicates)
    observation = observation if observation is not None else timeline_observation()
    observation_raw = json.dumps(observation, indent=2)
    index = {OBSERVATION_NAME: {
        "status": observation.get("status"), "input": OBSERVATION_INPUT,
        "sha256": hashlib.sha256(observation_raw.encode()).hexdigest(),
        "bytes": len(observation_raw.encode()),
        "access": "Full unfiltered collector output in the referenced input"}}
    return {
        "request.json": json.dumps({"frozen": True, "quality": {"atol": 0}}, indent=2),
        "project.json": json.dumps({"current_revision": "parent"}, indent=2),
        "selection.schema.json": "{}", "proposal.schema.json": "{}",
        "parameter-space.schema.json": "{}",
        "search.json": json.dumps({"allowed_scopes": ["group", "joint"],
                                   "eligible_groups": [g["id"] for g in groups],
                                   "installed_bundles": []}, indent=2),
        "index.json": json.dumps({"families": [], "interpretation": "Navigation index only"},
                                 indent=2),
        "resources.json": json.dumps({"communication": {"ranks": [{"rank": 0}]},
                                      "coverage": [{"complete": True}],
                                      "extra_collectors": index,
                                      "ownership_input": "communication-ownership.json"}, indent=2),
        "groups.json": json.dumps(groups, indent=2),
        "calls.json": json.dumps(calls, indent=2),
        "call-resources.json": json.dumps(call_resources, indent=2),
        "communication-ownership.json": json.dumps(ownership, indent=2),
        "adapter.py": "# original adapter",
        "source/train.py": "print('frozen source')",
        "previous-candidate/manifest.json": json.dumps({"bundle": "old"}, indent=2),
        OBSERVATION_INPUT: observation_raw,
    }


def delivery(tmp_path, *, duplicates=False, inputs=None):
    """One indexed delivery in its own store (unit level, no provider double)."""
    store = RunStore.create(tmp_path, "runstore", {})
    inputs = inputs if inputs is not None else make_inputs(duplicates=duplicates)
    result, instruction = evidence_access.apply_indexed_delivery(store, inputs,
                                                                 "Read the inputs.")
    capability = json.loads(result[evidence_access.CATALOG_INPUT])
    return SimpleNamespace(store=store, inputs=inputs, result=result, instruction=instruction,
                           capability=capability, command=capability["command"], tmp=tmp_path)


def command_for(command, catalog, digest):
    """The advertised bootstrap/interpreter with a substituted catalog pin."""
    return [command[0], command[1], command[2], "--catalog", str(catalog),
            "--catalog-sha256", digest]


def run_cli(command, *args, timeout=180):
    actual = subprocess.run([*command, *args], capture_output=True, text=True, timeout=timeout)
    assert actual.stderr == "", actual.stderr
    return actual.returncode, json.loads(actual.stdout)


def query_all(command, dataset, page_size=3):
    """Follow explicit next_offset pages until the catalogued end."""
    rows, offset = [], 0
    while True:
        code, page = run_cli(command, "--dataset", dataset, "--offset", str(offset),
                             "--page-size", str(page_size))
        assert code == 0, page
        rows.extend(page["rows"])
        assert page["page"]["returned"] == len(page["rows"])
        if not page["page"]["has_next"]:
            assert page["page"]["next_offset"] is None
            return rows, page
        assert page["page"]["next_offset"] == offset + page_size
        offset = page["page"]["next_offset"]


# -- configuration ----------------------------------------------------------


def test_flag_defaults_false_and_changes_no_other_configuration():
    assert AppConfig().project_defaults.optimizer_evidence_access is False
    assert indexed_config().project_defaults.optimizer_evidence_access is True
    on = indexed_config().model_dump()
    on["project_defaults"]["optimizer_evidence_access"] = False
    assert on == AppConfig().model_dump()


# -- delivery through the real generation boundary -------------------------


class ControlledClient:
    """CONTROLLED PROVIDER DOUBLE: records prompts, writes the declared outputs."""

    def __init__(self, outputs):
        self.outputs, self.prompts, self.directories = outputs, [], []

    def create_session(self, directory, title):
        return "controlled-" + hashlib.sha256(str(directory).encode()).hexdigest()[:8]

    def prompt(self, session, prompt, *, directory, **kwargs):
        self.prompts.append(prompt)
        self.directories.append(Path(directory))
        for name, payload in self.outputs.items():
            (Path(directory) / name).write_text(payload, encoding="utf-8")
        return SimpleNamespace(error=None, message_id="m%d" % len(self.prompts))

    def collect_usage(self, session, directory):
        return {}


def generate(tmp_path, config, role="optimizer", inputs=None):
    store = RunStore.create(tmp_path, "runstore", {})
    client = ControlledClient(OPTIMIZER_OUTPUTS)
    agents = ProjectAgents(SimpleNamespace(cfg=config, client=client), store)
    instructions = "Write the three files."
    sandbox, receipt = agents.generate(role, inputs if inputs is not None else make_inputs(),
                                       instructions, tuple(OPTIMIZER_OUTPUTS))
    return SimpleNamespace(store=store, client=client, sandbox=Path(sandbox), receipt=receipt,
                           instructions=instructions, config=config)


def test_default_off_delivery_is_byte_identical_and_prompt_unchanged(tmp_path):
    run = generate(tmp_path, AppConfig())
    live = run.sandbox / "inputs"
    delivered = {path.relative_to(live).as_posix(): path.read_bytes()
                 for path in sorted(live.rglob("*")) if path.is_file()}
    original = make_inputs()
    assert "evidence-access-catalog.json" not in delivered
    assert "optimizer-evidence-access-contract.md" not in delivered
    for name, content in original.items():
        assert delivered[name] == content.encode(), name
    assert set(delivered) == set(original) | {"worker-environment.json", "binding-contract.md",
                                              "candidate-resource-contract.md"}
    prompt = run.client.prompts[0]
    assert prompt.startswith("Work on the supplied project artifacts.")
    assert run.instructions in prompt and "evidence-access" not in prompt
    assert "PROJECT_EVIDENCE_ACCESS_DELIVERY" not in [e.type for e in run.store.iter_events()]


def test_other_roles_are_untouched_even_when_the_flag_is_on(tmp_path):
    run = generate(tmp_path / "candidate", indexed_config(), role="candidate")
    live = run.sandbox / "inputs"
    original = make_inputs()
    for name, content in original.items():
        assert (live / name).read_bytes() == content.encode(), name
    assert not (live / "evidence-access-catalog.json").exists()
    assert "evidence-access" not in run.client.prompts[0]
    assert "PROJECT_EVIDENCE_ACCESS_DELIVERY" not in [e.type for e in run.store.iter_events()]


def test_opt_in_optimizer_receives_catalog_contract_and_all_eligible_groups(tmp_path):
    original = make_inputs()
    frozen = copy.deepcopy(original)
    run = generate(tmp_path, indexed_config())
    assert original == frozen  # the caller's input mapping is never mutated
    live = run.sandbox / "inputs"
    for name in MOVED:
        assert not (live / name).exists(), name
    catalog = json.loads((live / "evidence-access-catalog.json").read_text())
    assert (live / "optimizer-evidence-access-contract.md").read_text() == \
        evidence_access.contract_text()
    assert sorted(catalog["replaced_inputs"]) == sorted(MOVED)
    # Everything the optimizer still needs live stays byte-identical.
    for name in ("request.json", "search.json", "index.json", "adapter.py", "source/train.py",
                 "previous-candidate/manifest.json", "selection.schema.json"):
        assert (live / name).read_bytes() == original[name].encode(), name
    # Every eligible group remains selectable from the unchanged live search input.
    search = json.loads((live / "search.json").read_text())
    assert search["eligible_groups"] == [g["id"] for g in json.loads(original["groups.json"])]
    # The complete overview index is preserved unchanged.
    assert (live / "index.json").read_bytes() == original["index.json"].encode()
    # One pinned advertised command, one delivery event.
    assert catalog["command"][-2:] == ["--catalog-sha256", catalog["catalog_sha256"]]
    events = [e for e in run.store.iter_events() if e.type == "PROJECT_EVIDENCE_ACCESS_DELIVERY"]
    assert len(events) == 1 and events[0].payload["replaced_inputs"] == catalog["replaced_inputs"]
    # The prompt gains exactly one appended instruction paragraph.
    off = generate(tmp_path / "off", AppConfig())
    marker = " Read inputs/worker-environment.json"
    base, note = off.client.prompts[0].split(marker, 1)
    assert run.client.prompts[0] == base + evidence_access.AUTHORING_INSTRUCTION + marker + note
    assert "evidence-access-catalog.json" in run.client.prompts[0]


def test_resources_index_is_preserved_and_redirected_but_never_reshaped(tmp_path):
    done = delivery(tmp_path)
    resources = json.loads(done.result["resources.json"])
    original = json.loads(done.inputs["resources.json"])
    entry = resources["extra_collectors"][OBSERVATION_NAME]
    # sha/bytes describe the retained exact dataset bytes and stay truthful.
    assert entry["sha256"] == original["extra_collectors"][OBSERVATION_NAME]["sha256"]
    assert entry["bytes"] == original["extra_collectors"][OBSERVATION_NAME]["bytes"]
    assert entry["input"] == OBSERVATION_INPUT
    assert "evidence-access-catalog.json" in entry["access"]
    assert resources["coverage"] == original["coverage"]
    assert resources["evidence_access"]["replaced_inputs"] == sorted(MOVED)
    # The catalog carries counts and hashes only, never evidence payloads.
    catalog_text = done.result[evidence_access.CATALOG_INPUT]
    assert "torch.conv2d" not in catalog_text and "net.fc.weight" not in catalog_text
    assert set(json.loads(catalog_text)["datasets"][0]) >= {
        "dataset", "original_input", "sha256", "bytes", "shape", "rows", "query"}


def test_catalog_hashes_and_counts_match_the_delivered_bytes(tmp_path):
    done = delivery(tmp_path)
    by_name = {entry["dataset"]: entry for entry in done.capability["datasets"]}
    for name in MOVED:
        raw = done.inputs[name].encode()
        assert by_name[name]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert by_name[name]["bytes"] == len(raw)
        assert by_name[name]["original_input"] == "inputs/" + name
    groups = json.loads(done.inputs["groups.json"])
    assert by_name["groups.json"]["rows"] == len(groups)
    assert by_name["groups.json"]["shape"] == "array"
    assert by_name["call-resources.json"]["shape"] == "object"
    assert by_name["groups.json"]["query"]["id_query"] == {"mode": "field", "field": "id"}
    assert by_name["call-resources.json"]["query"]["id_query"] == {"mode": "key"}
    assert by_name["communication-ownership.json"]["query"]["id_query"] is None
    # Identical deliveries are idempotent: the same pinned catalog bytes.
    again, _ = evidence_access.apply_indexed_delivery(done.store, done.inputs,
                                                      "Read the inputs.")
    assert json.loads(again[evidence_access.CATALOG_INPUT])["catalog_sha256"] == \
        done.capability["catalog_sha256"]


def test_indexed_delivery_applies_after_the_raw_view_and_keeps_its_exclusions(tmp_path):
    inputs = make_inputs()
    ablated, _ = role_inputs(load_config(overrides=["project_defaults.communication_evidence=raw"]),
                             "optimizer", inputs, None)
    store = RunStore.create(tmp_path, "rawstore", {})
    result, _ = evidence_access.apply_indexed_delivery(store, ablated, "Read the inputs.")
    assert "communication-ownership.json" not in result
    catalog = json.loads(result[evidence_access.CATALOG_INPUT])
    assert "communication-ownership.json" not in catalog["replaced_inputs"]
    resources = json.loads(result["resources.json"])
    assert "communication" not in resources
    # The indexed observation bytes are exactly the raw-view-ablated bytes.
    code, page = run_cli(catalog["command"], "--dataset", OBSERVATION_INPUT, "--page-size", "5")
    assert code == 0
    rank_row = next(row for row in page["rows"] if row["key"] == "ranks")
    assert rank_row["value"][0]["kernels"][0]["name"] == "ncclAllReduce"
    assert "communication" not in rank_row["value"][0]
    assert "gradient_readiness" not in rank_row["value"][0]
    entry = next(e for e in catalog["datasets"] if e["dataset"] == OBSERVATION_INPUT)
    assert json.loads(store.get_artifact(entry["artifact_ref"]))["ranks"][0] == rank_row["value"][0]


def test_allowlist_shape_mismatch_fails_loudly(tmp_path):
    inputs = make_inputs()
    inputs["groups.json"] = json.dumps({"not": "an array"})
    with pytest.raises(ValueError, match="groups.json"):
        evidence_access.apply_indexed_delivery(RunStore.create(tmp_path, "runstore", {}),
                                               inputs, "Read the inputs.")


# -- the public CLI ---------------------------------------------------------


def test_cli_catalog_listing_reports_provenance(tmp_path):
    done = delivery(tmp_path)
    code, listing = run_cli(done.command)
    assert code == 0
    assert listing["kind"] == "optimizer_evidence_access_catalog"
    assert listing["catalog_sha256"] == done.capability["catalog_sha256"]
    assert sorted(listing["replaced_inputs"]) == sorted(MOVED)
    assert "search.json" in listing["live_inputs_unchanged"]
    by_name = {entry["dataset"]: entry for entry in listing["datasets"]}
    assert by_name["calls.json"]["rows"] == len(json.loads(done.inputs["calls.json"]))


def test_cli_pages_reconstruct_every_original_row_in_order(tmp_path):
    done = delivery(tmp_path)
    groups = json.loads(done.inputs["groups.json"])
    rows, last = query_all(done.command, "groups.json", page_size=3)
    assert [row["value"] for row in rows] == groups
    assert [row["index"] for row in rows] == list(range(len(groups)))
    assert [row["json_pointer"] for row in rows] == [f"/{i}" for i in range(len(groups))]
    assert last["page"]["total"] == len(groups) and last["page"]["returned"] <= 3
    assert last["source"]["dataset_sha256"] == hashlib.sha256(
        done.inputs["groups.json"].encode()).hexdigest()
    assert last["source"]["dataset_bytes"] == len(done.inputs["groups.json"].encode())
    assert last["source"]["original_input"] == "inputs/groups.json"
    # Object datasets enumerate sorted keys deterministically.
    resources = json.loads(done.inputs["call-resources.json"])
    rows, _ = query_all(done.command, "call-resources.json", page_size=2)
    assert [row["key"] for row in rows] == sorted(resources)
    assert {row["key"]: row["value"] for row in rows} == resources
    # An offset exactly at the end is a valid empty page, distinct from failure.
    code, page = run_cli(done.command, "--dataset", "groups.json",
                         "--offset", str(len(groups)), "--page-size", "3")
    assert code == 0 and page["rows"] == [] and page["page"]["total"] == len(groups)


def test_cli_exact_id_and_pointer_retrieval_match_complete_source_values(tmp_path):
    done = delivery(tmp_path)
    groups = json.loads(done.inputs["groups.json"])
    calls = json.loads(done.inputs["calls.json"])
    code, hit = run_cli(done.command, "--dataset", "groups.json", "--id", "g-conv")
    assert code == 0 and hit["found"] is True and hit["value"] == groups[0]
    assert hit["json_pointer"] == "/0" and hit["index"] == 0
    assert hit["source"]["dataset_sha256"] == hashlib.sha256(
        done.inputs["groups.json"].encode()).hexdigest()
    code, hit = run_cli(done.command, "--dataset", "calls.json", "--id", "call-null-attrs")
    assert code == 0 and hit["value"] == calls[3] and hit["value"]["attributes"] is None
    # Distinct ids that alias the same target stay distinct exact rows.
    code, a = run_cli(done.command, "--dataset", "calls.json", "--id", "call-alias-a")
    assert code == 0 and a["value"]["attributes"] == {"n": 1}
    code, b = run_cli(done.command, "--dataset", "calls.json", "--id", "call-alias-b")
    assert code == 0 and b["value"]["attributes"] == {"n": 2}
    # Object dataset: exact key retrieval.
    code, hit = run_cli(done.command, "--dataset", "call-resources.json", "--id", "call-conv")
    assert code == 0 and hit["value"] == {"0": {"cuda_us": 12.5, "registers": 40}, "1": None}
    # Pointers return exact subtrees; the empty pointer is the whole document.
    code, whole = run_cli(done.command, "--dataset", "groups.json", "--pointer", "")
    assert code == 0 and whole["value"] == groups and whole["resolved_pointer"] == ""
    code, scalar = run_cli(done.command, "--dataset", "calls.json", "--pointer", "/0/target")
    assert code == 0 and scalar["value"] == "torch.conv2d"
    code, bucket = run_cli(done.command, "--dataset", "communication-ownership.json",
                           "--pointer", "/buckets/0/module")
    assert code == 0 and bucket["value"] == "ddp"
    code, null_field = run_cli(done.command, "--dataset", "calls.json",
                               "--pointer", "/1/attributes")
    assert code == 0 and null_field["found"] is True and null_field["value"] is None


def test_cli_keeps_null_absent_and_empty_distinguishable(tmp_path):
    done = delivery(tmp_path)
    # An absent field is an explicit error, never folded into null.
    code, absent = run_cli(done.command, "--dataset", "calls.json",
                           "--pointer", "/1/no-such-field")
    assert code == 1 and absent["error"] == "pointer_not_found"
    code, empty = run_cli(done.command, "--dataset", "calls.json", "--pointer", "/2/attributes")
    assert code == 0 and empty["value"] == {}
    code, null_rank = run_cli(done.command, "--dataset", "call-resources.json",
                              "--pointer", "/call-conv/1")
    assert code == 0 and null_rank["value"] is None
    # A stored null value and an absent identity are different facts.
    code, null_hit = run_cli(done.command, "--dataset", "call-resources.json",
                             "--id", "call-null-attrs")
    assert code == 0 and null_hit["found"] is True and null_hit["value"] is None
    code, unknown = run_cli(done.command, "--dataset", "call-resources.json",
                            "--id", "call-ghost")
    assert code == 1 and unknown["error"] == "unknown_id" and "call-ghost" in unknown["detail"]


def test_cli_unknown_and_ambiguous_ids_fail_explicitly(tmp_path):
    done = delivery(tmp_path / "dup", duplicates=True)
    code, ambiguous = run_cli(done.command, "--dataset", "calls.json", "--id", "call-dup")
    assert code == 1 and ambiguous["error"] == "ambiguous_id"
    assert "/4" in ambiguous["detail"] and "/5" in ambiguous["detail"]
    assert "torch.matmul" not in ambiguous["detail"]  # rows are never echoed in errors
    code, unknown = run_cli(done.command, "--dataset", "groups.json", "--id", "ghost")
    assert code == 1 and unknown["error"] == "unknown_id"


def test_cli_invalid_pointers_are_refused_without_interpretation(tmp_path):
    done = delivery(tmp_path)
    for pointer in ("buckets/0", "groups(0)", "*", "-1", "/buckets/999", "/ghost"):
        code, error = run_cli(done.command, "--dataset", "communication-ownership.json",
                              "--pointer", pointer)
        assert code == 1, pointer
        assert error["error"] in {"invalid_pointer", "pointer_not_found"}, pointer
    code, conflict = run_cli(done.command, "--dataset", "groups.json", "--id", "g-conv",
                             "--pointer", "/0")
    assert code == 1 and conflict["error"] == "conflicting_selectors"
    code, unsupported = run_cli(done.command, "--dataset", "communication-ownership.json",
                                "--id", "g-conv")
    assert code == 1 and unsupported["error"] == "unsupported_query"


def test_cli_invalid_cursors_and_page_sizes_fail_explicitly(tmp_path):
    done = delivery(tmp_path)
    total = len(json.loads(done.inputs["groups.json"]))
    for args in (["--offset", "-1"], ["--offset", str(total + 1)], ["--page-size", "0"],
                 ["--page-size", "201"], ["--page-size", "999999"]):
        code, error = run_cli(done.command, "--dataset", "groups.json", *args)
        assert code == 1 and error["error"] in {"invalid_cursor", "invalid_page_size"}, args
    code, mixed = run_cli(done.command, "--dataset", "groups.json", "--id", "g-conv",
                          "--offset", "4")
    assert code == 1 and mixed["error"] == "page_arguments_require_page_query"
    code, bare = run_cli(done.command, "--id", "g-conv")
    assert code == 1 and bare["error"] == "dataset_required"


def test_cli_full_export_is_byte_identical_and_an_independent_file(tmp_path):
    done = delivery(tmp_path)
    out = tmp_path / "exports" / "groups.json"
    out.parent.mkdir()
    code, exported = run_cli(done.command, "--dataset", "groups.json", "--export", str(out))
    assert code == 0 and exported["sha256"] == hashlib.sha256(
        done.inputs["groups.json"].encode()).hexdigest()
    assert out.read_bytes() == done.inputs["groups.json"].encode()
    blob = done.store.artifacts_dir / exported["sha256"]
    assert out.stat().st_ino != blob.stat().st_ino           # independent inode
    assert out.stat().st_nlink == 1                           # never a mutable hardlink
    assert blob.read_bytes() == done.inputs["groups.json"].encode()  # CAS untouched
    code, exists = run_cli(done.command, "--dataset", "groups.json", "--export", str(out))
    assert code == 1 and exists["error"] == "export_destination_exists"
    code, inside = run_cli(done.command, "--dataset", "groups.json", "--export",
                           str(done.store.artifacts_dir / "new-blob"))
    assert code == 1 and inside["error"] == "export_destination_inside_store"
    code, orphan = run_cli(done.command, "--dataset", "groups.json", "--export",
                           str(tmp_path / "missing-dir" / "x.json"))
    assert code == 1 and orphan["error"] == "export_destination_parent_missing"


def test_cli_rejects_changed_catalogs_and_tampered_artifacts(tmp_path):
    done = delivery(tmp_path)
    pinned = Path(done.capability["catalog_path"])
    digest = done.capability["catalog_sha256"]
    # An edited catalog never satisfies the pinned digest.
    tampered = pinned.with_name("tampered.json")
    changed = json.loads(pinned.read_text())
    changed["datasets"][0]["bytes"] += 1
    tampered.write_text(json.dumps(changed, indent=2))
    code, error = run_cli(command_for(done.command, tampered, digest))
    assert code == 1 and error["error"] == "catalog_hash_mismatch"
    code, error = run_cli(command_for(done.command, pinned, "0" * 64))
    assert code == 1 and error["error"] == "catalog_hash_mismatch"
    code, error = run_cli(command_for(done.command, pinned, "zz"))
    assert code == 1 and error["error"] == "invalid_catalog_hash"
    # A catalog stored outside the run it indexes is refused outright.
    outside = tmp_path / "outside-catalog.json"
    outside.write_bytes(pinned.read_bytes())
    code, error = run_cli(command_for(done.command, outside, digest))
    assert code == 1 and error["error"] == "catalog_location_mismatch"
    # A tampered dataset blob is caught by content hash before any evidence returns.
    entry = next(e for e in done.capability["datasets"] if e["dataset"] == "groups.json")
    blob = done.store.artifacts_dir / entry["sha256"]
    original_bytes = blob.read_bytes()
    blob.write_bytes(b'{"tampered": true}')
    code, error = run_cli(done.command, "--dataset", "groups.json", "--page-size", "2")
    assert code == 1 and error["error"] == "dataset_hash_mismatch"
    assert entry["sha256"][:16] in error["detail"]
    blob.write_bytes(original_bytes)
    code, page = run_cli(done.command, "--dataset", "groups.json", "--page-size", "2")
    assert code == 0 and page["page"]["total"] == 3


def test_cli_refuses_non_delivered_datasets_and_traversal_names(tmp_path):
    done = delivery(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    for name in ("request.json", "search.json", "source/train.py", "index.json",
                 "previous-candidate/manifest.json",
                 "../artifacts/" + done.capability["datasets"][0]["sha256"],
                 "../../etc/passwd", str(secret), "observations/current-ghost.json"):
        code, error = run_cli(done.command, "--dataset", name)
        assert code == 1, name
        assert error["error"] == "unknown_dataset", name
        # The named identity is echoed for context, but no file content ever is,
        # and only catalog datasets are ever offered as available.
        assert "private" not in error["detail"], name
        for offered in ("groups.json", "calls.json", "call-resources.json",
                        "communication-ownership.json"):
            assert offered in error["detail"], name
    # A self-made catalog outside the delivered run's store cannot redirect the
    # command at arbitrary caller files.
    forged_root = tmp_path / "forged"
    forged_root.mkdir()
    forged = forged_root / "forged.json"
    forged.write_text(json.dumps({"schema": evidence_access.CATALOG_SCHEMA,
                                  "store": str(forged_root), "datasets": [],
                                  "replaced_inputs": [], "live_inputs_unchanged": [],
                                  "page_size": {"default": 20, "max": 200}, "policy": "forged"}))
    code, error = run_cli(command_for(done.command, forged,
                                      hashlib.sha256(forged.read_bytes()).hexdigest()))
    assert code == 1 and error["error"] == "catalog_location_mismatch"


def test_queries_never_launch_workers_or_mutate_evidence(tmp_path, monkeypatch):
    done = delivery(tmp_path)

    def poisoned(*args, **kwargs):
        raise AssertionError("evidence access must never launch workers or subprocesses")

    monkeypatch.setattr("kernel_optimizer.runtime.execution.LocalExecutor", poisoned)
    monkeypatch.setattr(subprocess, "run", poisoned)
    monkeypatch.setattr(subprocess, "Popen", poisoned)
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(done.store.artifacts_dir.iterdir()) if path.is_file()}
    pinned = Path(done.capability["catalog_path"])
    pinned_digest = hashlib.sha256(pinned.read_bytes()).hexdigest()
    out = tmp_path / "export.json"
    page = evidence_access.query(pinned, pinned_digest, dataset="groups.json",
                                 offset=0, page_size=2)
    hit = evidence_access.query(pinned, pinned_digest, dataset="calls.json", ident="call-conv")
    pointed = evidence_access.query(pinned, pinned_digest, dataset="groups.json",
                                    pointer="/0/targets")
    evidence_access.query(pinned, pinned_digest, dataset="groups.json", export=out)
    assert page["page"]["returned"] == 2
    assert hit["value"]["id"] == "call-conv"
    assert pointed["value"] == ["torch.conv2d", "torch.relu"]
    assert out.read_bytes() == done.inputs["groups.json"].encode()
    after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(done.store.artifacts_dir.iterdir()) if path.is_file()}
    assert before == after  # nothing was mutated; hashes are integrity evidence
    assert [e.type for e in done.store.iter_events()].count(
        "PROJECT_EVIDENCE_ACCESS_DELIVERY") == 1


def test_cli_binds_the_controller_checkout_from_a_foreign_cwd(tmp_path):
    done = delivery(tmp_path)
    foreign = tmp_path / "old checkout"
    package = foreign / "kernel_optimizer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n",
                                         encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(foreign), "PYTHONNOUSERSITE": "1"}
    actual = subprocess.run([*done.command, "--dataset", "groups.json", "--page-size", "2"],
                            cwd=foreign, env=env, capture_output=True, text=True, timeout=180)
    assert actual.returncode == 0, actual.stderr
    page = json.loads(actual.stdout)
    assert page["rows"][0]["value"]["id"] == "g-conv"
    helped = subprocess.run([*done.command, "--help"], cwd=foreign, env=env,
                            capture_output=True, text=True, timeout=180)
    assert helped.returncode == 0 and "--catalog-sha256" in helped.stdout


# -- byte accounting on large representative nested data --------------------


def test_large_nested_evidence_lowers_initial_live_bytes_with_complete_access(tmp_path):
    groups, calls, resources = [], [], {}
    for i in range(220):
        groups.append({"id": f"g-{i:04d}", "calls": [f"call-{i:04d}-{j}" for j in range(6)],
                       "semantics": f"op-family-{i % 7}", "kind": "functional",
                       "invocations": i, "diagnostic_cuda_us": float(i * 3.25),
                       "ranks": [0, 1], "targets": [f"torch.op{i % 7}"], "phases": ["run", "step"],
                       "lineage": [f"g-old-{k}" for k in range(5)],
                       "nested": {"window": [round(i * 1.5 + k, 3) for k in range(24)],
                                  "tree": {"a": {"b": {"c": [list(range(12))] * 3}}},
                                  "labels": [f"l{j}" for j in range(8)]}})
        for j in range(6):
            call_id = f"call-{i:04d}-{j}"
            calls.append({"id": call_id, "phase": "run", "kind": "functional",
                          "target": f"torch.op{i % 7}",
                          "parents": [] if j == 0 else [f"call-{i:04d}-{j - 1}"],
                          "semantics": f"op{i % 7}",
                          "signatures": [{"args": ["Tensor", "int", "float"]}],
                          "attributes": {"tile": [16 * (j + 1), 16 * (j + 2)]},
                          "ranks": [0, 1], "count": i + j})
            resources[call_id] = {"0": {"cuda_us": i + j, "registers": 32 + j},
                                  "1": {"cuda_us": i + j + 1, "registers": 33 + j}}
    ownership = {"revision": "parent", "buckets": [
        {"collector": "torch", "rank": 0, "module": f"net.layer{i}", "bucket_index": i,
         "parameters": [f"net.layer{i}.weight", f"net.layer{i}.bias"],
         "calls": groups[i]["calls"], "groups": [groups[i]["id"]],
         "timed_collective_identity": "unknown", "basis": "Observed parameter ownership"}
        for i in range(220)], "interpretation": "Navigation only"}
    observation = {"status": "observed",
                   "ranks": [{"rank": r,
                              "events": [{"t": i * 0.25, "name": f"ev{i}",
                                          "fields": list(range(8))} for i in range(400)],
                              "clock": {"status": "observed"}} for r in (0, 1)]}
    inputs = make_inputs(observation=observation)
    inputs["groups.json"] = json.dumps(groups, indent=2)
    inputs["calls.json"] = json.dumps(calls, indent=2)
    inputs["call-resources.json"] = json.dumps(resources, indent=2)
    inputs["communication-ownership.json"] = json.dumps(ownership, indent=2)
    original_bytes = sum(len(value.encode()) for value in inputs.values())
    done = delivery(tmp_path, inputs=inputs)
    live_bytes = sum(len(value.encode()) for value in done.result.values())
    # Data/byte accounting only: this is not a token, speed or workload claim.
    assert live_bytes < original_bytes // 10, (live_bytes, original_bytes)
    moved_bytes = sum(len(inputs[name].encode()) for name in MOVED)
    assert moved_bytes > 500_000 and live_bytes < moved_bytes // 20, (live_bytes, moved_bytes)
    # Complete accessible content: pages reconstruct everything, export is exact.
    rows, last = query_all(done.command, "groups.json", page_size=200)
    assert [row["value"] for row in rows] == groups and last["page"]["total"] == 220
    out = tmp_path / "full-calls.json"
    code, exported = run_cli(done.command, "--dataset", "calls.json", "--export", str(out))
    assert code == 0 and out.read_bytes() == inputs["calls.json"].encode()
    code, hit = run_cli(done.command, "--dataset", "groups.json", "--id", "g-0150")
    assert code == 0 and hit["value"] == groups[150]
    assert hit["value"]["nested"]["tree"]["a"]["b"]["c"][0] == list(range(12))
    code, bucket = run_cli(done.command, "--dataset", "communication-ownership.json",
                           "--pointer", "/buckets/150/groups/0")
    assert code == 0 and bucket["value"] == "g-0150"


# -- snapshots and replay ----------------------------------------------------


def test_new_snapshot_retains_dependencies_and_exact_queries_after_live_changes(tmp_path):
    run = generate(tmp_path, indexed_config())
    original_catalog = (run.sandbox / "inputs" / "evidence-access-catalog.json").read_bytes()
    snapshot = Path(run.receipt["generation_snapshots"][0])
    saved, prompt, files = generation_snapshot.load(snapshot)
    # The complete dependency inventory is recorded explicitly.
    inventory = saved["evidence_access"]
    assert inventory["catalog_sha256"] == json.loads(original_catalog)["catalog_sha256"]
    assert sorted(inventory["datasets"]) == sorted(MOVED)
    for name, entry in inventory["datasets"].items():
        blob = run.store.artifacts_dir / entry["sha256"]
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == entry["sha256"]
        assert entry["bytes"] == len(run.store.get_artifact(entry["artifact_ref"]))
    assert files["inputs/evidence-access-catalog.json"] == original_catalog
    assert "inputs/groups.json" not in files
    # Exact query results before any live change.
    command = json.loads(original_catalog)["command"]
    code, before = run_cli(command, "--dataset", "groups.json", "--id", "g-conv")
    assert code == 0 and before["value"]["calls"] == ["call-conv", "call-relu"]
    # Live inputs and current data change: the agent edits its sandbox copy and
    # a LATER delivery of different groups content appears in the same run.
    (run.sandbox / "inputs" / "evidence-access-catalog.json").write_text("{}")
    newer = make_inputs()
    newer["groups.json"] = json.dumps([{"id": "g-new", "calls": ["call-new"]}])
    later_result, _ = evidence_access.apply_indexed_delivery(run.store, newer,
                                                             "Read the inputs.")
    later_catalog = json.loads(later_result[evidence_access.CATALOG_INPUT])
    # Replay preparation loads the CAPTURED catalog and datasets, never current ones.
    _, prompt_again, files_again = generation_snapshot.load(snapshot)
    assert files_again["inputs/evidence-access-catalog.json"] == original_catalog
    assert prompt_again == prompt and "evidence-access-catalog.json" in prompt
    code, after = run_cli(command, "--dataset", "groups.json", "--id", "g-conv")
    assert after == before
    code, new_hit = run_cli(later_catalog["command"], "--dataset", "groups.json",
                            "--id", "g-new")
    assert code == 0 and new_hit["found"] is True  # the later delivery is separately queryable
    code, gone = run_cli(later_catalog["command"], "--dataset", "groups.json", "--id", "g-conv")
    assert code == 1 and gone["error"] == "unknown_id"
    # The pinned catalog bytes themselves never changed.
    pinned = Path(json.loads(original_catalog)["catalog_path"])
    assert hashlib.sha256(pinned.read_bytes()).hexdigest() == inventory["catalog_sha256"]


def test_replay_uses_the_captured_inputs_with_a_fresh_session(tmp_path):
    run = generate(tmp_path, indexed_config())
    snapshot = Path(run.receipt["generation_snapshots"][0])
    original_prompt = run.client.prompts[0]
    replay_client = ControlledClient(OPTIMIZER_OUTPUTS)
    agents = ProjectAgents(SimpleNamespace(cfg=run.config, client=replay_client), run.store)
    replay_sandbox, replayed = agents.replay_snapshot(snapshot)
    assert replayed["role"] == "optimizer" and replayed["sandbox"] == str(replay_sandbox)
    assert replay_client.prompts[0] == original_prompt
    live = Path(replay_sandbox) / "inputs"
    assert not (live / "groups.json").exists()
    catalog_bytes = (live / "evidence-access-catalog.json").read_bytes()
    assert catalog_bytes == (run.sandbox / "inputs" / "evidence-access-catalog.json").read_bytes()
    command = json.loads(catalog_bytes)["command"]
    code, hit = run_cli(command, "--dataset", "calls.json", "--id", "call-conv")
    assert code == 0 and hit["value"]["target"] == "torch.conv2d"
    assert [e.type for e in run.store.iter_events()].count("PROJECT_GENERATION_REPLAY") == 1


def test_snapshot_refuses_masqueraded_missing_and_tampered_dependencies(tmp_path):
    from kernel_optimizer.agents.sandbox import SandboxFactory
    store = RunStore.create(tmp_path, "runstore", {})
    inputs = make_inputs()
    result, instruction = evidence_access.apply_indexed_delivery(store, inputs,
                                                                 "Read the inputs.")
    factory = SandboxFactory(store.run_dir / "sandboxes")
    config = AppConfig()

    def fresh_snapshot(box):
        return generation_snapshot.capture(store, box.root, role="optimizer", session="s",
                                           prompt=instruction, outputs=("selection.json",),
                                           config=config, fresh=True)

    def fresh_sandbox(tag):
        box = factory.create("optimizer-" + tag)
        for name, value in result.items():
            box.write_input("inputs/" + name, value)
        box.write_input("selection.json", json.dumps(SELECTION))
        return box

    snapshot = fresh_snapshot(fresh_sandbox("x"))
    saved, _, files = generation_snapshot.load(snapshot)
    assert sorted(saved["evidence_access"]["datasets"]) == sorted(MOVED)
    # A live indexed dataset next to the catalog is a refused masquerade.
    masquerade = fresh_sandbox("masquerade")
    masquerade.write_input("inputs/groups.json", inputs["groups.json"])
    with pytest.raises(ValueError, match="masquerade"):
        fresh_snapshot(masquerade)
    # A missing backing blob invalidates the snapshot.
    entry = saved["evidence_access"]["datasets"]["groups.json"]
    blob = store.artifacts_dir / entry["sha256"]
    keep = blob.read_bytes()
    blob.unlink()
    with pytest.raises(ValueError, match="missing"):
        generation_snapshot.load(snapshot)
    blob.write_bytes(keep)
    saved, _, _ = generation_snapshot.load(snapshot)
    # A tampered inventory disagrees with the pinned catalog.
    saved["evidence_access"]["datasets"]["groups.json"]["sha256"] = "0" * 64
    tampered_manifest = tmp_path / "tampered-snapshot.json"
    tampered_manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        generation_snapshot.load(tampered_manifest)


def test_old_snapshots_without_a_catalog_stay_supported_unchanged(tmp_path):
    from kernel_optimizer.agents.sandbox import SandboxFactory
    store = RunStore.create(tmp_path, "runstore", {})
    sb = SandboxFactory(store.run_dir / "sandboxes").create("selection")
    sb.write_input("inputs/groups.json", json.dumps([{"id": "g0"}]))
    sb.write_input("selection.json", json.dumps(SELECTION))
    snapshot = generation_snapshot.capture(store, sb.root, role="selection", session="s",
                                           prompt="Read the inputs.", outputs=("selection.json",),
                                           config=AppConfig(), fresh=True)
    saved, prompt, files = generation_snapshot.load(snapshot)
    assert "evidence_access" not in saved
    assert prompt == "Read the inputs."
    assert json.loads(files["inputs/groups.json"]) == [{"id": "g0"}]
    assert set(saved) == {"schema_version", "id", "role", "session", "store", "sandbox",
                          "fresh_session", "prompt_ref", "outputs", "files", "model", "agent",
                          "tool_model_settings", "framework_source", "history_ref",
                          "history_status", "scope"}
    # The one-explicit-treatment path is untouched.
    prompt, edited = generation_snapshot.edit_one(prompt, files, {
        "path": "inputs/groups.json", "old": "g0", "new": "g1"})
    assert json.loads(edited["inputs/groups.json"]) == [{"id": "g1"}]


def test_catalog_is_a_retained_compressible_snapshot_artifact(tmp_path):
    from kernel_optimizer.store.materialization import encode_blob, read_blob
    run = generate(tmp_path, indexed_config())
    snapshot = Path(run.receipt["generation_snapshots"][0])
    saved, _, files = generation_snapshot.load(snapshot)
    capability = json.loads(files["inputs/" + evidence_access.CATALOG_INPUT])
    inventory = saved["evidence_access"]
    pinned = Path(capability["catalog_path"])
    assert pinned.parent == run.store.artifacts_dir
    assert inventory["catalog_ref"] == "sha256:" + inventory["catalog_sha256"]
    assert read_blob(pinned) == run.store.get_artifact(inventory["catalog_ref"])
    # There is no separate directory-file dependency to keep alive for replay.
    assert not (run.store.run_dir / "evidence-access").exists()
    raw = read_blob(pinned)
    compressed = encode_blob(raw)
    assert compressed != raw
    temporary = pinned.with_name("catalog-compression.tmp")
    temporary.write_bytes(compressed)
    temporary.replace(pinned)  # split immutable aliases, never mutate a shared inode
    _, _, replay_files = generation_snapshot.load(snapshot)
    assert replay_files == files
    code, hit = run_cli(capability["command"], "--dataset", "groups.json", "--id", "g-conv")
    assert code == 0 and hit["value"] == json.loads(make_inputs()["groups.json"])[0]


@pytest.mark.parametrize("mutation", ["section_missing", "section_empty", "dataset_missing", "dataset_extra"])
def test_snapshot_refuses_incomplete_dependency_inventory(tmp_path, mutation):
    run = generate(tmp_path, indexed_config())
    snapshot = Path(run.receipt["generation_snapshots"][0])
    saved = json.loads(snapshot.read_bytes())
    if mutation == "section_missing":
        del saved["evidence_access"]
    elif mutation == "section_empty":
        saved["evidence_access"] = {}
    elif mutation == "dataset_missing":
        del saved["evidence_access"]["datasets"]["groups.json"]
    else:
        saved["evidence_access"]["datasets"]["unexpected.json"] = {}
    changed = tmp_path / "changed-snapshot.json"
    changed.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="inventory disagrees"):
        generation_snapshot.load(changed)


def test_compressed_dataset_exports_original_bytes_and_never_overwrites(tmp_path):
    from kernel_optimizer.store.materialization import encode_blob
    done = delivery(tmp_path)
    raw = done.inputs["groups.json"].encode()
    sha = hashlib.sha256(raw).hexdigest()
    blob = done.store.artifacts_dir / sha
    temporary = blob.with_name("compress.tmp")
    temporary.write_bytes(encode_blob(raw))
    assert temporary.read_bytes() != raw
    temporary.replace(blob)
    out = tmp_path / "decoded.json"
    code, result = run_cli(done.command, "--dataset", "groups.json", "--export", str(out))
    assert code == 0 and result["sha256"] == sha
    assert out.read_bytes() == raw and out.stat().st_nlink == 1
    assert out.stat().st_ino != blob.stat().st_ino
    out.write_bytes(b"owned existing content")
    code, refused = run_cli(done.command, "--dataset", "groups.json", "--export", str(out))
    assert code == 1 and refused["error"] == "export_destination_exists"
    assert out.read_bytes() == b"owned existing content"
    code, refused = run_cli(done.command, "--dataset", "groups.json", "--export",
                            str(done.store.run_dir / "not-an-artifact.json"))
    assert code == 1 and refused["error"] == "export_destination_inside_store"


def test_export_exclusive_create_handles_a_destination_race(tmp_path, monkeypatch):
    done = delivery(tmp_path)
    dest = tmp_path / "racing.json"
    original = Path.open

    def racing_open(path, mode="r", *args, **kwargs):
        if path == dest and mode == "xb":
            with original(path, "wb") as stream:
                stream.write(b"concurrent owner")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_open)
    with pytest.raises(evidence_access.EvidenceAccessError, match="export_destination_exists"):
        evidence_access.query(done.capability["catalog_path"], done.capability["catalog_sha256"],
                              dataset="groups.json", export=dest)
    assert dest.read_bytes() == b"concurrent owner"


@pytest.mark.parametrize("mutation", ["digest_path", "wrong_ref", "duplicate", "unlisted", "traversal"])
def test_catalog_rejects_malformed_dependency_identity(tmp_path, mutation):
    done = delivery(tmp_path)
    catalog = json.loads(done.store.get_artifact(done.capability["catalog_ref"]))
    entry = catalog["datasets"][0]
    if mutation == "digest_path":
        entry["sha256"] = "../../private"
    elif mutation == "wrong_ref":
        entry["artifact_ref"] = "sha256:" + "0" * 64
    elif mutation == "duplicate":
        catalog["datasets"].append(copy.deepcopy(entry))
    elif mutation == "unlisted":
        catalog["replaced_inputs"].pop()
    else:
        entry["dataset"] = "observations/../private.json"
    raw = json.dumps(catalog).encode()
    ref = done.store.put_artifact(raw)
    sha = ref.removeprefix("sha256:")
    command = command_for(done.command, done.store.artifacts_dir / sha, sha)
    code, error = run_cli(command, "--dataset", "groups.json")
    assert code == 1 and error["error"] == "catalog_schema_unknown"


# -- the real joint trial boundary ------------------------------------------


def joint_search(tmp_path, config):
    from kernel_optimizer.models.contract_common import FileRef
    from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
    from kernel_optimizer.models.project import (
        CallSite, ExecutionPlan, GroupRegistry, GroupSpec, ProjectContract, ProjectRevision,
    )
    from kernel_optimizer.project.request import ProjectRequest
    from kernel_optimizer.project.search import ProjectSearch
    adapter = b"# original adapter"
    store = RunStore.create(tmp_path, "runstore", {})
    adapter_ref = store.put_artifact(adapter, "opop_adapter.py")
    parent = ProjectRevision(id="parent", parent_id=None, anchor_id="anchor",
                             contract_ref="contract-1", plan_ref="plan-1",
                             registry_ref="registry-1",
                             files=(FileRef(path="opop_adapter.py", content_ref=adapter_ref,
                                            sha256=hashlib.sha256(adapter).hexdigest()),))
    contract = ProjectContract(id="contract-1", goal="train",
        objective=ObjectiveSpec(name="latency_ms", unit="ms", direction="minimize",
            required_metrics=(RequiredMetric(name="latency_ms", unit="ms"),),
            aggregation=AggregationSpec(kind="sum")),
        workload={"batch": 1}, quality={"atol": 0}, completion="run", invariants=("inv-1",),
        state_protocol="run", world_size=1)
    registry = GroupRegistry(id="registry-1", plan_id="plan-1",
                             groups=(GroupSpec(id="g0", calls=("call-a",), semantics="add"),))
    plan = ExecutionPlan(id="plan-1",
                         calls=(CallSite(id="call-a", phase="run", kind="functional",
                                         target="torch.add"),))
    models = {ProjectContract: contract, GroupRegistry: registry, ExecutionPlan: plan}

    class Revisions:
        def current(self):
            return parent

        def load(self, ref, model):
            return models[model]

        def bundle(self, ident):
            raise AssertionError(f"no installed bundle expected, got {ident}")

    search = ProjectSearch.__new__(ProjectSearch)
    search.config, search.output, search.store, search.revisions = config, tmp_path, store, Revisions()
    search.request = ProjectRequest(source_root=tmp_path, entry="train.py", files=["train.py"],
        goal="train", objective={"name": "latency_ms", "direction": "minimize"},
        workload={"batch": 1}, quality={"atol": 0, "rtol": 0}, devices=["0"],
        lease_dir=tmp_path / "leases")
    search.prepared = {"revision": "parent", "evaluation": {"ranks": [
        {"rank": 0, "result": {"metrics": {"latency_ms": 12.0}}}]}}
    (tmp_path / "request.json").write_text(search.request.model_dump_json(indent=2),
                                           encoding="utf-8")
    (tmp_path / "discovery.json").write_text(json.dumps({
        "revision": "parent", "plan": "plan-1", "registry": "registry-1",
        "groups": [{"id": "g0", "calls": ["call-a"], "semantics": "add", "kind": "functional",
                    "invocations": 2, "diagnostic_cuda_us": 5, "ranks": [0],
                    "targets": ["torch.add"], "phases": ["run"]}],
        "calls": [{"id": "call-a", "phase": "run", "kind": "functional", "target": "torch.add",
                   "parents": [], "semantics": "add", "signatures": [], "attributes": {},
                   "ranks": [0], "count": 2}],
        "coverage": [], "communication": {}, "call_resources": {"call-a": {"0": {"cuda_us": 4}}},
        "unknown_dependencies": []}), encoding="utf-8")
    return search


def test_joint_trial_delivers_the_indexed_catalog_to_the_same_optimizer(tmp_path, monkeypatch):
    from kernel_optimizer.project import joint_optimizer
    config = indexed_config(**{"project_defaults.optimization_mode": "joint"})
    search = joint_search(tmp_path, config)
    search._evaluate_generated = lambda bundle, metadata, discovery: {
        "trial": metadata["trial"], "status": "captured"}
    client = ControlledClient(OPTIMIZER_OUTPUTS)  # CONTROLLED PROVIDER DOUBLE
    monkeypatch.setattr(joint_optimizer, "Runtime",
                        lambda *a, **k: nullcontext(SimpleNamespace(cfg=config, client=client)))
    result = search.trial()
    assert result["status"] == "captured"
    assert len(client.prompts) == 1 and len(client.directories) == 1
    live = client.directories[0] / "inputs"
    # The real trial_inputs names were indexed, not delivered live.
    for name in ("groups.json", "calls.json", "call-resources.json",
                 "communication-ownership.json"):
        assert not (live / name).exists(), name
    catalog = json.loads((live / "evidence-access-catalog.json").read_text())
    assert sorted(catalog["replaced_inputs"]) == ["call-resources.json", "calls.json",
                                                  "communication-ownership.json", "groups.json"]
    # The same session still receives the ordinary check capability, the live
    # search policy with every eligible group, and the appended instruction.
    assert json.loads((live / "optimizer-check.json").read_text())["command"][-2:] == \
        ["--candidate", "."]
    search_json = json.loads((live / "search.json").read_text())
    assert search_json["eligible_groups"] == ["g0"] and search_json["optimization_mode"] == "joint"
    assert evidence_access.AUTHORING_INSTRUCTION.strip() in client.prompts[0]
    # The indexed discovery evidence is exactly queryable through the pinned command.
    code, hit = run_cli(catalog["command"], "--dataset", "call-resources.json", "--id", "call-a")
    assert code == 0 and hit["value"] == {"0": {"cuda_us": 4}}
    code, group = run_cli(catalog["command"], "--dataset", "groups.json", "--id", "g0")
    assert code == 0 and group["value"]["calls"] == ["call-a"]
    # The real session's generation snapshot recorded the dependency inventory.
    finished = [e for e in search.store.iter_events() if e.type == "PROJECT_AGENT_FINISHED"]
    saved = json.loads(Path(finished[0].payload["generation_snapshots"][0]).read_text())
    assert sorted(saved["evidence_access"]["datasets"]) == sorted(catalog["replaced_inputs"])
