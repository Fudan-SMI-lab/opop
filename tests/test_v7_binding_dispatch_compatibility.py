"""Coverage of generic dispatch identities beyond the Agent's aten fixtures."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import tensor_description


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_custom_operator_identity_live_inputs_and_diagnostic_labels(tmp_path, backend):
    library = torch.library.Library("binding_revision_test", "DEF")
    library.define("offset(Tensor value) -> Tensor")
    library.impl("offset", lambda value: value + 1, "CPU")
    operator = torch.ops.binding_revision_test.offset.default

    class Model(torch.nn.Module):
        def forward(self, value):
            return operator(value)

    model = Model()
    state = {"x": torch.tensor([1, 2], dtype=torch.int64)}
    adapter = SimpleNamespace(models=lambda state: {"model": model},
                              run=lambda state: model(state["x"]))
    site = {"id": "custom", "kind": "functional", "target": str(operator), "phase": "run",
            "site_parent": hashlib.sha256(b"model|run").hexdigest()[:24],
            "signatures": [{"args": tensor_description((state["x"],)), "kwargs": {}}]}
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def build(c):\n return {'custom': lambda x: c['references']['custom'](x) + 4}\n")
    binding = BindingSession(adapter, state, [site], backend=backend, bundle_id="custom-test")
    try:
        binding.install(candidate, {})
        binding.diagnostic = True
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            assert torch.equal(binding.invoke(), torch.tensor([6, 7]))
            state["x"].add_(10)
            assert torch.equal(binding.invoke(), torch.tensor([16, 17]))
        labels = [json.loads(bytes.fromhex(e.name.split("::", 1)[1]))
                  for e in profile.events() if e.name.startswith("opop_candidate::")]
        assert labels == [{"bundle": "custom-test", "call": "custom", "phase": "run"}] * 2
        assert dict(binding.counts) == {"custom": 2}
        assert dict(binding.reference_calls) == {"custom": 2}
    finally:
        binding.close()
    assert torch.equal(adapter.run(state), torch.tensor([12, 13]))


def test_parented_site_precedes_unscoped_and_falls_through_on_signature(tmp_path):
    model = torch.nn.ReLU()
    state = {"x": torch.tensor([-1, 2])}
    adapter = SimpleNamespace(models=lambda state: {"model": model},
                              run=lambda state: model(state["x"]))
    signature = lambda x: {"args": tensor_description((x,)), "kwargs": {}}
    sites = [
        {"id": "global", "kind": "functional", "target": "aten.relu.default", "phase": "run",
         "site_parent": None, "signatures": [signature(state["x"]), signature(torch.ones(3, dtype=torch.int64))]},
        {"id": "local", "kind": "functional", "target": "aten.relu.default", "phase": "run",
         "site_parent": hashlib.sha256(b"model|run").hexdigest()[:24], "signatures": [signature(state["x"])]},
    ]
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def build(c):\n return {k: (lambda x, ref=c['references'][k], d=d: ref(x)+d) for k,d in [('global',9),('local',4)]}\n")
    binding = BindingSession(adapter, state, sites)
    try:
        binding.install(candidate, {})
        assert torch.equal(binding.invoke(), torch.tensor([4, 6]))
        state["x"] = torch.tensor([-2, 3, 4])
        assert torch.equal(binding.invoke(), torch.tensor([9, 12, 13]))
        assert dict(binding.counts) == {"local": 1, "global": 1}
    finally:
        binding.close()
