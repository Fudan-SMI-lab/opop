"""Lossless full-tensor references with optional shared immutable storage.

Only serialization changes. Legacy references remain readable, and the evaluator
receives the same complete Python tree and tensors before its original comparison.
"""
from __future__ import annotations
import io
import os
from pathlib import Path

FORMAT = "opop.tensor-reference.v1"


def save_reference(value, path):
    import torch
    from kernel_optimizer.store.materialization import store_blob, link_immutable_blob
    path = Path(path)
    cache = os.environ.get("KERNEL_OPT_REFERENCE_CACHE")
    def supported(item):
        if isinstance(item, torch.Tensor):return True
        if type(item) is dict:return all(supported(k) and supported(v) for k, v in item.items())
        if type(item) in (tuple, list):return all(supported(v) for v in item)
        return item is None or type(item) in (str, int, float, bool, bytes)
    if not cache or not supported(value):
        # Preserve legacy serialization for uncommon container subclasses.
        torch.save(value, path)
        return
    objects = path.parent / "tensor-objects"
    objects.mkdir(exist_ok=True)
    def encode(item):
        if isinstance(item, torch.Tensor):
            stream = io.BytesIO()
            torch.save(item, stream)
            blob = store_blob(Path(cache), stream.getvalue(), compress=True)
            destination = objects / blob.name
            if not destination.exists():
                link_immutable_blob(blob, destination)
            return ("tensor", blob.name)
        if isinstance(item, dict):
            return ("dict", [(encode(k), encode(v)) for k, v in item.items()])
        if isinstance(item, list):
            return ("list", [encode(v) for v in item])
        if isinstance(item, tuple):
            return ("tuple", [encode(v) for v in item])
        if item is None or isinstance(item, (str, int, float, bool, bytes)):
            return ("scalar", item)
        raise TypeError(f"unsupported reference tree value: {type(item).__name__}")
    payload = {"format": FORMAT, "tree": encode(value)}
    temporary = path.with_name(path.name + ".writing")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_reference(path):
    import torch
    from kernel_optimizer.store.materialization import read_blob
    path = Path(path)
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("format") != FORMAT or set(value) != {"format", "tree"}:
        return value
    def decode(node):
        kind, data = node
        if kind == "tensor":
            if len(data) != 64 or any(c not in "0123456789abcdef" for c in data):
                raise ValueError("invalid tensor reference")
            raw = read_blob(path.parent / "tensor-objects" / data)
            return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if kind == "dict":return {decode(k): decode(v) for k, v in data}
        if kind == "list":return [decode(v) for v in data]
        if kind == "tuple":return tuple(decode(v) for v in data)
        if kind == "scalar":return data
        raise ValueError(f"unknown reference node kind: {kind}")
    return decode(value["tree"])
