"""The execution receipt accepts both Python provenance shapes, never bad identity."""
import copy
from pathlib import Path
import sys

import pytest

from scripts.experiments.v7_validate_project_import_live import MODULES, check_execution, digest


@pytest.fixture
def receipt(tmp_path):
    modules = {}
    for module in MODULES:
        path = tmp_path / "src" / Path(*module.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# isolated module identity\n")
        modules[module] = {"path": str(path.resolve()), "sha256": digest(path)}
    core = {"sha256": "declared-core", "files": 178}
    value = {"status": "passed", "python": sys.executable, "framework_source": core,
             "modules": modules, "checks": [{"name": "actual-call", "passed": True}],
             "limitations": ["CPU only"]}
    return tmp_path, core, value


@pytest.mark.parametrize("descriptor", [False, True])
def test_executable_and_descriptor_have_same_strict_identity(receipt, descriptor):
    root, core, value = receipt
    if descriptor:
        value["python"] = {"executable": sys.executable, "version": "recorded", "prefix": "recorded"}
    before = copy.deepcopy(value)
    assert check_execution(value, root, core)
    assert value == before


@pytest.mark.parametrize("field,bad", [
    ("python", "/wrong/python"), ("python", {"executable": "/wrong/python"}),
    ("python", {"version": "same-version-is-insufficient"}), ("python", []),
    ("framework_source", {"sha256": "other-core", "files": 178}),
    ("status", "failed"), ("checks", []), ("checks", [{"passed": False}]),
    ("checks", [{"passed": 1}]), ("checks", "passed"), ("modules", []),
    ("limitations", None),
])
def test_bad_execution_or_identity_is_rejected(receipt, field, bad):
    root, core, value = receipt
    value[field] = bad
    assert not check_execution(value, root, core)


@pytest.mark.parametrize("field", ["path", "sha256"])
def test_each_module_identity_is_required(receipt, field):
    root, core, value = receipt
    value["modules"][MODULES[-1]][field] = "wrong"
    assert not check_execution(value, root, core)
