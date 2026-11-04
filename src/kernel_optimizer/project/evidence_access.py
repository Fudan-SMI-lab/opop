"""Same-optimizer lossless on-demand access to complete indexed evidence.

One ordinary joint ``optimizer`` session normally receives every complete
evidence document as a live sandbox input (a real native run delivered ~100 MB
across 26 files to one optimizer). The session already has an overview index
and ordinary tools, but inspecting one group or call still means reading a
large flat JSON or writing an ad hoc extraction script. This opt-in capability
(``project_defaults.optimizer_evidence_access``) moves ONLY the explicit
allowlist of complete read-only JSON evidence datasets out of live delivery
and into the run's existing content-addressed store, then hands the SAME
session a small explicit catalog and a public read-only CPU command that
returns exact stored evidence on demand: deterministic pages, exact
group/call IDs and exact JSON pointers, plus full-byte export.

Lossless and additive by construction: the backing artifacts keep the exact
delivered bytes (same SHA/size), the catalog lists exactly which input names
were replaced, nothing is pruned, ranked, pre-selected or summarized, and no
dataset is masqueraded as a small pointer with the old schema. The frozen
request, source, adapter, schemas, search policy/eligible IDs/installed
bundles, check/diagnostic capabilities, selection/candidate outputs, previous
failure feedback, contracts, the complete overview/index inputs and every
quality/timing/precision/coverage/acceptance rule are untouched ordinary
inputs, and every eligible group stays selectable. Queries are evidence
access only: they never execute workload code, launch workers, import
workload modules, mutate evidence, or turn a query into acceptance, and they
resolve only the datasets explicitly delivered with the pinned catalog --
never an arbitrary content-addressed object, caller path or expression.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

CATALOG_SCHEMA = "optimizer-evidence-access-catalog.v1"
CAPABILITY_SCHEMA = "optimizer-evidence-access-capability.v1"
CATALOG_INPUT = "evidence-access-catalog.json"
CONTRACT_INPUT = "optimizer-evidence-access-contract.md"
CONTRACT_NAME = "optimizer_evidence_access_contract.md"
CATALOG_DIR = "evidence-access"
DELIVERY_EVENT = "PROJECT_EVIDENCE_ACCESS_DELIVERY"
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 200
_SNAPSHOT_NOTE = (
    "Complete external evidence dependency inventory of the indexed delivery: every "
    "catalog dataset's full immutable bytes are retained in this run's content-addressed "
    "store and verified by hash at capture and at load. Queries resolve only these "
    "captured datasets, never current discovery, latest-feedback or a live sandbox file. "
    "Hashes are integrity evidence, not filesystem isolation or proof that no transient "
    "mutation occurred.")

# The explicit allowlist. A dataset's query name IS its original input name,
# so the catalog can never name anything that was not actually delivered.
# ``shape`` is enforced at delivery (a mismatch is a loud error, never a
# silently reinterpreted dataset); ``id_mode`` selects exact-ID retrieval.
_EXACT_DATASETS = {
    "groups.json": {"shape": "array", "id_mode": "field", "id_field": "id"},
    "calls.json": {"shape": "array", "id_mode": "field", "id_field": "id"},
    "call-resources.json": {"shape": "object", "id_mode": "key", "id_field": None},
    "communication-ownership.json": {"shape": "object", "id_mode": None, "id_field": None},
    "observations.json": {"shape": None, "id_mode": None, "id_field": None},
}
_DATASET_PREFIXES = ("observations/",)

AUTHORING_INSTRUCTION = """

This session additionally delivers its large complete evidence datasets
through a pinned read-only catalog instead of live input files. Read
inputs/evidence-access-catalog.json and inputs/optimizer-evidence-access-contract.md.
The catalog names exactly which input names were replaced (the complete
groups, calls, per-call resources, communication ownership and full
observation datasets), their content hashes, sizes, shapes and row counts,
and the exact public command -- with the pinned catalog hash -- that returns
evidence: dataset pages, exact group/call IDs and exact JSON pointers, plus
full-byte export to a file. Nothing was pruned, ranked, pre-selected or
summarized, and no pointer file imitates the old schema: query the catalog
instead of reading or copying whole datasets. The complete overview/index
inputs and the frozen request, search policy, eligible groups, schemas,
source, feedback and contracts remain ordinary unchanged inputs, every
eligible group remains selectable, and query results are exact stored
evidence only -- never summaries, model judgments, workload runs or
acceptance. Absent, null, empty and unmatched values stay distinguishable,
and unknown or ambiguous identities fail explicitly.
"""


class EvidenceAccessError(RuntimeError):
    """A refused query, reported with identity/hash/cursor context only.

    The error payload never echoes evidence rows or private configuration;
    hashes are truncated to a stable prefix for readable context.
    """

    def __init__(self, code: str, detail: str):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def contract_text() -> str:
    return Path(__file__).with_name(CONTRACT_NAME).read_text(encoding="utf-8")


def _short(digest: str) -> str:
    return digest[:16] + "..."


def _raw_bytes(content) -> bytes:
    return content.encode("utf-8") if isinstance(content, str) else bytes(content)


def _dataset_spec(name: str):
    if not isinstance(name, str) or "\\" in name or any(
            p in {"", ".", ".."} for p in name.split("/")):
        return None
    if name in _EXACT_DATASETS:
        return dict(_EXACT_DATASETS[name])
    if name.startswith(_DATASET_PREFIXES) and name.endswith(".json"):
        return {"shape": None, "id_mode": None, "id_field": None}
    return None


def _shape_of(parsed) -> str:
    if isinstance(parsed, list):
        return "array"
    if isinstance(parsed, dict):
        return "object"
    return "value"


def _query_modes(shape: str, spec: dict) -> dict:
    modes = ["page", "pointer", "export"] if shape in {"array", "object"} else ["pointer", "export"]
    id_query = None
    if spec["id_mode"] == "field" and shape == "array":
        id_query = {"mode": "field", "field": spec["id_field"]}
    elif spec["id_mode"] == "key" and shape == "object":
        id_query = {"mode": "key"}
    return {"modes": modes, "id_query": id_query}


# -- delivery ---------------------------------------------------------------


def _catalog_datasets(store, inputs):
    """Store every allowlisted dataset; describe it without copying rows out."""
    datasets, moved = [], []
    for name in sorted(inputs):
        spec = _dataset_spec(name)
        if spec is None:
            continue
        raw = _raw_bytes(inputs[name])
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"evidence access dataset {name!r} is not valid JSON: {exc}") from exc
        shape = _shape_of(parsed)
        if spec["shape"] is not None and shape != spec["shape"]:
            raise ValueError(f"evidence access dataset {name!r} has shape {shape!r}; "
                             f"the allowlist requires {spec['shape']!r}")
        ref = store.put_artifact(raw, name=f"{CATALOG_DIR}/{name}")
        entry = {"dataset": name, "original_input": "inputs/" + name, "artifact_ref": ref,
                 "sha256": ref.removeprefix("sha256:"), "bytes": len(raw), "shape": shape,
                 "rows": len(parsed) if shape in {"array", "object"} else None,
                 "query": _query_modes(shape, spec),
                 "content": "Complete exact delivered bytes; read-only"}
        datasets.append(entry)
        moved.append(name)
    return datasets, moved


def _bootstrap() -> str:
    # Bind the advertised command to the controller's imported source tree,
    # exactly as the other authoring commands do, so an inherited foreign
    # PYTHONPATH cannot resolve a different framework checkout.
    source_root = str(Path(__file__).resolve().parents[2])
    return ("import runpy, sys; "
            f"sys.path.insert(0, {source_root!r}); "
            f"runpy.run_module({__name__!r}, run_name='__main__')")


def _redirect_index_pointers(inputs: dict, moved: list[str]) -> None:
    """Keep resources.json's complete index; point moved entries at the catalog."""
    raw = inputs.get("resources.json")
    if raw is None:
        return
    value = json.loads(_raw_bytes(raw))

    def walk(node):
        if isinstance(node, dict):
            path = node.get("input")
            if isinstance(path, str) and path in moved:
                node["access"] = ("Indexed complete evidence: query dataset " + path +
                                  " through inputs/evidence-access-catalog.json; the original "
                                  "bytes are retained content-addressed with these unchanged "
                                  "sha256/bytes values")
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    value["evidence_access"] = {
        "catalog_input": CATALOG_INPUT,
        "replaced_inputs": sorted(moved),
        "note": "These input names are no longer live sandbox files. Their complete exact "
                "bytes are queryable through the pinned evidence-access catalog; the index "
                "rows above are preserved with their original hashes and sizes."}
    inputs["resources.json"] = json.dumps(value, indent=2)


def apply_indexed_delivery(store, inputs, instructions):
    """Replace allowlisted live datasets with a pinned catalog + contract.

    Applied only to a fresh ordinary ``optimizer`` delivery, after the
    structured/raw evidence view, so exactly the surviving complete datasets
    are indexed. With no allowlisted input present nothing changes.
    """
    datasets, moved = _catalog_datasets(store, inputs)
    if not datasets:
        return inputs, instructions
    replaced = [entry["dataset"] for entry in datasets]
    payload = {"schema": CATALOG_SCHEMA, "role": "optimizer",
               "store": str(store.run_dir.resolve()),
               "datasets": datasets, "replaced_inputs": replaced,
               "live_inputs_unchanged": sorted(set(inputs) - set(moved)),
               "page_size": {"default": DEFAULT_PAGE_SIZE, "max": MAX_PAGE_SIZE},
               "policy": "Read-only exact evidence access for this optimizer session. The "
                         "catalog refers only to the datasets explicitly delivered with it; "
                         "queries never execute workload code, launch workers, mutate "
                         "evidence, or alter selection/proposal/acceptance rules. Paging "
                         "shapes output only and never caps evidence or model calls. Absent, "
                         "null, empty and unmatched values stay distinguishable; unknown or "
                         "ambiguous identities fail explicitly; returned values are exact "
                         "data, never summaries."}
    raw_payload = json.dumps(payload, indent=2).encode("utf-8")
    digest = hashlib.sha256(raw_payload).hexdigest()
    # The catalog is itself a retained dependency, not an extra mutable file.
    catalog_ref = store.put_artifact(raw_payload)
    from kernel_optimizer.store.materialization import read_blob
    pinned = store.artifacts_dir / digest
    if catalog_ref != "sha256:" + digest or read_blob(pinned) != raw_payload:
        raise ValueError("evidence access catalog changed")
    command = [sys.executable, "-c", _bootstrap(), "--catalog", str(pinned.resolve()),
               "--catalog-sha256", digest]
    capability = {"schema": CAPABILITY_SCHEMA, "command": command,
                  "parameters": ("--dataset NAME [--id ID | --pointer POINTER | "
                                 "--offset N --page-size N | --export PATH]; omit --dataset "
                                 "to list the catalog. All arguments are exact values, "
                                 "never expressions."),
                  "catalog_sha256": digest, "catalog_ref": catalog_ref,
                  "catalog_path": str(pinned.resolve()),
                  "datasets": datasets, "replaced_inputs": replaced,
                  "live_inputs_unchanged": sorted(set(inputs) - set(moved)),
                  "page_size": payload["page_size"], "policy": payload["policy"]}
    result = {name: value for name, value in inputs.items() if name not in set(moved)}
    result[CATALOG_INPUT] = json.dumps(capability, indent=2)
    result[CONTRACT_INPUT] = contract_text()
    _redirect_index_pointers(result, moved)
    store.append(DELIVERY_EVENT, {"catalog": str(pinned), "catalog_sha256": digest,
                                  "replaced_inputs": replaced,
                                  "datasets": [{key: entry[key] for key in
                                                ("dataset", "sha256", "bytes", "rows", "shape")}
                                               for entry in datasets],
                                  "live_bytes_replaced": sum(entry["bytes"] for entry in datasets)})
    return result, instructions + AUTHORING_INSTRUCTION


# -- snapshot inventory -------------------------------------------------------


def _verify_blob(store, entry: dict) -> None:
    from kernel_optimizer.store.materialization import read_blob
    digest = entry["sha256"]
    blob = store.artifacts_dir / digest
    if not blob.is_file():
        raise ValueError(f"indexed dataset {entry['dataset']!r} blob {_short(digest)} is missing "
                         f"from {store.artifacts_dir}")
    try:
        raw = read_blob(blob)
    except ValueError as exc:
        raise ValueError(f"indexed dataset {entry['dataset']!r} failed content verification: {exc}") from exc
    if len(raw) != entry["bytes"]:
        raise ValueError(f"indexed dataset {entry['dataset']!r} size {len(raw)} differs from "
                         f"the catalogued {entry['bytes']}")


def snapshot_inventory(store, files: dict) -> dict:
    """Record and verify every external dataset the delivered catalog depends on."""
    name = "inputs/" + CATALOG_INPUT
    if name not in files:
        return {}
    capability = json.loads(store.get_artifact(files[name]["ref"]))
    return _inventory_for_capability(store, capability, files)


def _inventory_for_capability(store, capability: dict, files: dict) -> dict:
    name = "inputs/" + CATALOG_INPUT
    if (not isinstance(capability, dict) or capability.get("schema") != CAPABILITY_SCHEMA
            or not {"catalog_path", "catalog_sha256", "catalog_ref", "datasets",
                    "replaced_inputs", "command"} <= set(capability)):
        raise ValueError(f"{name} is not an evidence access capability document")
    digest = capability["catalog_sha256"]
    if capability["catalog_ref"] != "sha256:" + digest:
        raise ValueError("evidence access catalog reference disagrees with its hash")
    pinned = Path(capability["catalog_path"])
    try:
        catalog = _load_catalog(pinned, digest)
    except EvidenceAccessError as exc:
        raise ValueError(f"evidence access catalog verification failed: {exc}") from exc
    if Path(store.run_dir).resolve() != Path(catalog["store"]).resolve():
        raise ValueError("evidence access catalog refers to another run's store")
    if (capability["datasets"] != catalog["datasets"]
            or capability["replaced_inputs"] != catalog["replaced_inputs"]
            or capability["command"][-4:] != ["--catalog", str(pinned), "--catalog-sha256", digest]):
        raise ValueError("evidence access capability disagrees with its pinned catalog")
    datasets = {}
    for entry in catalog["datasets"]:
        if "inputs/" + entry["dataset"] in files:
            raise ValueError(f"indexed dataset {entry['dataset']!r} was also delivered as a "
                             "live input; a catalog entry must not masquerade as the old file")
        _verify_blob(store, entry)
        datasets[entry["dataset"]] = {"artifact_ref": entry["artifact_ref"],
                                      "sha256": entry["sha256"], "bytes": entry["bytes"]}
    if set(datasets) != set(catalog["replaced_inputs"]):
        raise ValueError("evidence access catalog inventory is inconsistent")
    return {"catalog_sha256": digest, "catalog_ref": capability["catalog_ref"],
            "catalog_path": str(pinned), "catalog_input": name,
            "datasets": datasets, "note": _SNAPSHOT_NOTE}


def verify_snapshot_evidence(store, section: dict, files: dict) -> None:
    """Load-side re-verification of the captured evidence dependency inventory."""
    name = "inputs/" + CATALOG_INPUT
    if name not in files:
        raise ValueError(f"generation snapshot lost its evidence access catalog input {name}")
    capability = json.loads(files[name])
    expected = _inventory_for_capability(store, capability, files)
    if not isinstance(section, dict) or any(section.get(k) != v for k, v in expected.items()):
        raise ValueError("generation snapshot inventory disagrees with complete captured dependencies")


# -- query -------------------------------------------------------------------


_CATALOG_KEYS = ("schema", "store", "datasets", "replaced_inputs", "live_inputs_unchanged",
                 "page_size", "policy")
_DATASET_KEYS = ("dataset", "original_input", "artifact_ref", "sha256", "bytes", "shape",
                 "rows", "query")


def _validate_catalog(catalog, digest: str) -> dict:
    """Structural validation so a forged file fails explicitly, not with a crash."""
    if not isinstance(catalog, dict) or catalog.get("schema") != CATALOG_SCHEMA:
        raise EvidenceAccessError("catalog_schema_unknown", "the pinned catalog has an unknown schema")
    if any(key not in catalog for key in _CATALOG_KEYS) or not isinstance(catalog["store"], str):
        raise EvidenceAccessError("catalog_schema_unknown", "the pinned catalog is incomplete")
    if not isinstance(catalog["datasets"], list):
        raise EvidenceAccessError("catalog_schema_unknown", "the catalog dataset list is invalid")
    names = []
    for entry in catalog["datasets"]:
        if not isinstance(entry, dict) or any(key not in entry for key in _DATASET_KEYS):
            raise EvidenceAccessError("catalog_schema_unknown",
                                      f"a dataset entry of catalog {_short(digest)} is invalid")
        name, sha = entry["dataset"], entry["sha256"]
        spec = _dataset_spec(name)
        if (spec is None or name in names or not _is_digest(sha)
                or entry["artifact_ref"] != "sha256:" + sha
                or entry["original_input"] != "inputs/" + name
                or type(entry["bytes"]) is not int or entry["bytes"] < 0
                or entry["shape"] not in ("array", "object", "value")
                or (spec["shape"] is not None and spec["shape"] != entry["shape"])
                or entry["query"] != _query_modes(entry["shape"], spec)
                or (entry["shape"] == "value" and entry["rows"] is not None)
                or (entry["shape"] != "value" and (type(entry["rows"]) is not int or entry["rows"] < 0))):
            raise EvidenceAccessError("catalog_schema_unknown", "invalid dataset identity, shape or query metadata")
        names.append(name)
    if catalog["replaced_inputs"] != names:
        raise EvidenceAccessError("catalog_schema_unknown", "dataset inventory is incomplete or ambiguous")
    return catalog


def _is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _load_catalog(path: Path, pinned_digest: str) -> dict:
    if not _is_digest(pinned_digest):
        raise EvidenceAccessError("invalid_catalog_hash",
                                  "the pinned catalog hash must be a 64-character sha256 hex digest")
    try:
        from kernel_optimizer.store.materialization import decode_blob
        raw = decode_blob(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise EvidenceAccessError("catalog_unreadable",
                                  f"catalog {path} could not be read: {type(exc).__name__}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if digest != pinned_digest:
        raise EvidenceAccessError("catalog_hash_mismatch",
                                  f"catalog {path} hashes to {_short(digest)} but the invocation "
                                  f"pins {_short(pinned_digest)}; use the exact advertised command "
                                  "or start a new optimizer delivery for the current catalog")
    try:
        catalog = json.loads(raw)
    except ValueError as exc:
        raise EvidenceAccessError("catalog_schema_unknown",
                                  f"the pinned catalog is not valid JSON: {exc}") from exc
    _validate_catalog(catalog, digest)
    if Path(path).resolve() != (Path(catalog["store"]) / "artifacts" / digest).resolve():
        raise EvidenceAccessError("catalog_location_mismatch",
                                  "the catalog does not live in the run store it indexes; refusing "
                                  "to resolve datasets through a relocated catalog")
    return catalog


def _dataset_entry(catalog: dict, name: str) -> dict:
    for entry in catalog["datasets"]:
        if entry["dataset"] == name:
            return entry
    raise EvidenceAccessError("unknown_dataset",
                              f"dataset {name!r} is not delivered by this catalog; available "
                              f"datasets: {sorted(entry['dataset'] for entry in catalog['datasets'])}")


def _read_dataset(catalog: dict, entry: dict) -> bytes:
    from kernel_optimizer.store.materialization import read_blob
    blob = Path(catalog["store"]) / "artifacts" / entry["sha256"]
    if not blob.is_file():
        raise EvidenceAccessError("dataset_blob_missing",
                                  f"dataset {entry['dataset']!r} blob {_short(entry['sha256'])} "
                                  f"is missing from the pinned store")
    try:
        raw = read_blob(blob)
    except ValueError as exc:
        raise EvidenceAccessError("dataset_hash_mismatch",
                                  f"dataset {entry['dataset']!r} blob {_short(entry['sha256'])} "
                                  f"failed content verification: {exc}") from exc
    if len(raw) != entry["bytes"]:
        raise EvidenceAccessError("dataset_hash_mismatch",
                                  f"dataset {entry['dataset']!r} decoded to {len(raw)} bytes but "
                                  f"the catalog records {entry['bytes']}")
    return raw


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _check_page_args(entry: dict, offset: int, page_size: int, selecting: bool) -> None:
    if selecting and (offset != 0 or page_size != DEFAULT_PAGE_SIZE):
        raise EvidenceAccessError("page_arguments_require_page_query",
                                  "--offset/--page-size shape pages only; remove them for "
                                  "exact-ID, pointer or export queries")
    if page_size < 1 or page_size > MAX_PAGE_SIZE:
        raise EvidenceAccessError("invalid_page_size",
                                  f"page size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}; "
                                  "paging shapes output and never caps evidence or model calls")


def _page(catalog: dict, entry: dict, parsed, offset: int, page_size: int) -> dict:
    shape = entry["shape"]
    if shape not in {"array", "object"}:
        raise EvidenceAccessError("unsupported_query",
                                  f"dataset {entry['dataset']!r} has no enumerable rows; supported: "
                                  f"{entry['query']['modes']}")
    if shape == "array":
        total = len(parsed)
        if offset < 0 or offset > total:
            raise EvidenceAccessError("invalid_cursor",
                                      f"offset {offset} is outside the dataset's 0..{total} rows")
        rows = [{"index": offset + i, "json_pointer": f"/{offset + i}",
                 **({"id": row.get(entry["query"]["id_query"]["field"])}
                    if entry["query"]["id_query"] and isinstance(row, dict) else {}),
                 "value": row}
                for i, row in enumerate(parsed[offset:offset + page_size])]
        order = "stored array order (exactly the delivered byte order)"
    else:
        keys = sorted(parsed)
        total = len(keys)
        if offset < 0 or offset > total:
            raise EvidenceAccessError("invalid_cursor",
                                      f"offset {offset} is outside the dataset's 0..{total} keys")
        rows = [{"index": offset + i, "key": key, "json_pointer": "/" + _escape(key),
                 "value": parsed[key]}
                for i, key in enumerate(keys[offset:offset + page_size])]
        order = "object keys in sorted order"
    return {"kind": "optimizer_evidence_access_page", "dataset": entry["dataset"],
            "source": _source(catalog, entry),
            "page": {"offset": offset, "page_size": page_size, "returned": len(rows),
                     "total": total, "has_next": offset + page_size < total,
                     "next_offset": offset + page_size if offset + page_size < total else None},
            "order": order, "rows": rows,
            "interpretation": "Exact stored rows (complete values, no field pruning and no "
                              "silent truncation); the page window shapes this response only "
                              "and never caps evidence or model calls."}


def _source(catalog: dict, entry: dict) -> dict:
    return {"catalog_sha256": catalog["_pinned_sha256"],
            "dataset_sha256": entry["sha256"], "dataset_bytes": entry["bytes"],
            "artifact_ref": entry["artifact_ref"], "original_input": entry["original_input"],
            "store": catalog["store"]}


def _by_id(catalog: dict, entry: dict, parsed, ident: str) -> dict:
    id_query = entry["query"].get("id_query")
    if id_query is None:
        raise EvidenceAccessError("unsupported_query",
                                  f"dataset {entry['dataset']!r} does not support exact-ID "
                                  f"retrieval; supported: {entry['query']['modes']}")
    if id_query["mode"] == "key":
        if ident not in parsed:
            raise EvidenceAccessError("unknown_id",
                                      f"id {ident!r} is not a key of dataset {entry['dataset']!r}")
        return {"kind": "optimizer_evidence_access_id", "dataset": entry["dataset"],
                "id": ident, "found": True, "key": ident,
                "json_pointer": "/" + _escape(ident), "value": parsed[ident],
                "source": _source(catalog, entry),
                "interpretation": "Exact stored value; null means the stored value is null, "
                                  "not that it is absent."}
    field = id_query["field"]
    matches = [i for i, row in enumerate(parsed)
               if isinstance(row, dict) and field in row and row[field] == ident]
    if not matches:
        raise EvidenceAccessError("unknown_id",
                                  f"id {ident!r} matches no {field!r} field in dataset "
                                  f"{entry['dataset']!r}")
    if len(matches) > 1:
        raise EvidenceAccessError("ambiguous_id",
                                  f"id {ident!r} matches {len(matches)} rows of dataset "
                                  f"{entry['dataset']!r} at pointers "
                                  f"{['/' + str(i) for i in matches]}; identity must be unique")
    index = matches[0]
    return {"kind": "optimizer_evidence_access_id", "dataset": entry["dataset"],
            "id": ident, "found": True, "index": index,
            "json_pointer": f"/{index}", "value": parsed[index],
            "source": _source(catalog, entry),
            "interpretation": "Exact stored row including its relations and effect-boundary "
                              "fields; relevance is never estimated."}


def _by_pointer(catalog: dict, entry: dict, parsed, pointer: str) -> dict:
    if pointer and not pointer.startswith("/"):
        raise EvidenceAccessError("invalid_pointer",
                                  "a JSON pointer must be empty or start with '/' and use only "
                                  "literal tokens with ~0/~1 escapes; expressions are not accepted")
    for position, char in enumerate(pointer):
        if char == "~" and pointer[position + 1:position + 2] not in {"0", "1"}:
            raise EvidenceAccessError("invalid_pointer",
                                      "only ~0 and ~1 escapes are defined; give the literal key "
                                      "with ~ and / escaped")
    node, walked = parsed, ""
    tokens = pointer[1:].split("/") if pointer else []
    for position, token in enumerate(tokens):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            if not key or any(c not in "0123456789" for c in key) or (len(key) > 1 and key[0] == "0"):
                raise EvidenceAccessError("invalid_pointer",
                                          f"token {key!r} is not a valid array index at depth "
                                          f"{position}")
            index = int(key)
            if index >= len(node):
                raise EvidenceAccessError("pointer_not_found",
                                          f"array index {index} is absent at depth {position} of "
                                          f"pointer {pointer!r}")
            node = node[index]
        elif isinstance(node, dict):
            if key not in node:
                raise EvidenceAccessError("pointer_not_found",
                                          f"key {key!r} is absent at depth {position} of pointer "
                                          f"{pointer!r}; an absent key stays absent, never null")
            node = node[key]
        else:
            raise EvidenceAccessError("pointer_not_found",
                                      f"pointer {pointer!r} descends through the scalar at depth "
                                      f"{position}; no deeper tokens exist")
        walked += "/" + token
    return {"kind": "optimizer_evidence_access_pointer", "dataset": entry["dataset"],
            "pointer": pointer, "resolved_pointer": walked, "found": True, "value": node,
            "source": _source(catalog, entry),
            "interpretation": "Exact stored value at the pointer; null means the stored value "
                              "is null, and an absent token is an explicit error."}


def _export(catalog: dict, entry: dict, raw: bytes, destination) -> dict:
    dest = Path(destination)
    if dest.exists():
        raise EvidenceAccessError("export_destination_exists",
                                  f"refusing to overwrite {dest}; choose a new file name")
    parent = dest.parent
    if not parent.is_dir():
        raise EvidenceAccessError("export_destination_parent_missing",
                                  f"directory {parent} does not exist")
    artifacts = Path(catalog["store"]).resolve()
    resolved = dest.resolve()
    if resolved == artifacts or artifacts in resolved.parents:
        raise EvidenceAccessError("export_destination_inside_store",
                                  "refusing to export into the content-addressed store; exports "
                                  "are independent files outside the store")
    # Write the VERIFIED decoded bytes, not the possibly compressed CAS file.
    # Exclusive creation also refuses a destination created after exists().
    try:
        with dest.open("xb") as stream:
            stream.write(raw)
    except FileExistsError as exc:
        raise EvidenceAccessError("export_destination_exists", "refusing to overwrite the destination") from exc
    except OSError as exc:
        raise EvidenceAccessError("export_write_failed", f"export failed: {type(exc).__name__}") from exc
    method = "exclusive_copy"
    written = dest.read_bytes()
    if hashlib.sha256(written).hexdigest() != entry["sha256"]:
        raise EvidenceAccessError("export_hash_mismatch",
                                  f"exported bytes of {dest} do not match dataset "
                                  f"{entry['dataset']!r} ({_short(entry['sha256'])})")
    return {"kind": "optimizer_evidence_access_export", "dataset": entry["dataset"],
            "path": str(dest), "sha256": entry["sha256"], "bytes": len(written),
            "materialization": method, "source": _source(catalog, entry),
            "interpretation": "Full exact dataset bytes as an independent copy (copy or reflink "
                              "with its own inode), never a mutable hardlink to the CAS blob."}


def query(catalog_path, catalog_sha256: str, *, dataset=None, ident=None, pointer=None,
          offset=0, page_size=DEFAULT_PAGE_SIZE, export=None) -> dict:
    """One read-only query against the pinned catalog. Raises EvidenceAccessError."""
    catalog = _load_catalog(Path(catalog_path), catalog_sha256)
    catalog["_pinned_sha256"] = catalog_sha256
    if dataset is None:
        if ident is not None or pointer is not None or export is not None:
            raise EvidenceAccessError("dataset_required",
                                      "name a --dataset from the catalog for id/pointer/page/"
                                      "export queries")
        if offset != 0 or page_size != DEFAULT_PAGE_SIZE:
            raise EvidenceAccessError("dataset_required",
                                      "--offset/--page-size need a --dataset page query")
        return {"kind": "optimizer_evidence_access_catalog", "schema": CATALOG_SCHEMA,
                "catalog_sha256": catalog_sha256, "store": catalog["store"],
                "datasets": catalog["datasets"], "replaced_inputs": catalog["replaced_inputs"],
                "live_inputs_unchanged": catalog["live_inputs_unchanged"],
                "page_size": catalog["page_size"],
                "usage": "--dataset NAME [--id ID | --pointer POINTER | --offset N "
                         "--page-size N | --export PATH]",
                "policy": catalog["policy"]}
    entry = _dataset_entry(catalog, dataset)
    selectors = [ident is not None, pointer is not None, export is not None]
    if sum(selectors) > 1:
        raise EvidenceAccessError("conflicting_selectors",
                                  "use exactly one of --id, --pointer or --export")
    _check_page_args(entry, offset, page_size, selecting=any(selectors))
    raw = _read_dataset(catalog, entry)
    if export is not None:
        return _export(catalog, entry, raw, export)
    parsed = json.loads(raw)
    if ident is not None:
        return _by_id(catalog, entry, parsed, ident)
    if pointer is not None:
        return _by_pointer(catalog, entry, parsed, pointer)
    return _page(catalog, entry, parsed, offset, page_size)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only exact evidence access over a pinned optimizer evidence catalog.")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--id")
    parser.add_argument("--pointer")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args(argv)
    try:
        result = query(args.catalog, args.catalog_sha256, dataset=args.dataset, ident=args.id,
                       pointer=args.pointer, offset=args.offset, page_size=args.page_size,
                       export=args.export)
    except EvidenceAccessError as exc:
        print(json.dumps({"kind": "optimizer_evidence_access_error", "error": exc.code,
                          "detail": exc.detail}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
