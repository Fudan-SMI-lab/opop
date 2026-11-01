import importlib.util
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "materialize", ROOT / "scripts/maintenance/v7_materialize_runtime_dependencies.py"
)
materialize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(materialize)


class ClosureTests(unittest.TestCase):
    def test_extras_transitive_and_unrelated_excluded(self):
        distributions = {
            "a": SimpleNamespace(version="1", requires=["b[feature]>=2", 'unused; python_version < "3"']),
            "b": SimpleNamespace(version="2", requires=['c; extra == "feature"']),
            "c": SimpleNamespace(version="1", requires=[]),
            "unrelated": SimpleNamespace(version="1", requires=["broken"]),
        }
        selected, extras = materialize.closure(["a==1"], distributions.__getitem__)
        self.assertEqual(set(selected), {"a", "b", "c"})
        self.assertEqual(extras["b"], {"feature"})

    def test_conflict_not_hidden_by_visited(self):
        distributions = {
            "a": SimpleNamespace(version="1", requires=["b<2", "b>=2"]),
            "b": SimpleNamespace(version="2", requires=[]),
        }
        with self.assertRaisesRegex(ValueError, "violates"):
            materialize.closure(["a"], distributions.__getitem__)

    def test_cycle_and_later_extra(self):
        distributions = {
            "a": SimpleNamespace(version="1", requires=["b[feature]"]),
            "b": SimpleNamespace(version="1", requires=["a", 'c; extra == "feature"']),
            "c": SimpleNamespace(version="1", requires=[]),
        }
        selected, _ = materialize.closure(["a", "b"], distributions.__getitem__)
        self.assertEqual(set(selected), {"a", "b", "c"})

    def test_target_mapping_and_escape(self):
        scratch = ROOT / ".scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            root = Path(temporary).resolve()
            source = root / "old"
            target = root / "new"
            source.mkdir()
            target.mkdir()
            file = source / "x"
            file.write_text("unchanged")
            self.assertEqual(materialize.destination_for(file, source, target), target / "x")
            outside = root / "outside"
            outside.write_text("x")
            with self.assertRaises(ValueError):
                materialize.destination_for(outside, source, target)

    def test_script_relocation_preserves_body(self):
        source = PurePosixPath("/env/old")
        data = b"#!/env/old/bin/python3.12\nimport example\n"
        self.assertEqual(
            materialize.relocated_script(data, source, "/env/new/bin/python"),
            b"#!/env/new/bin/python\nimport example\n",
        )
        binary = b"\x7fELFbody"
        self.assertEqual(materialize.relocated_script(binary, source, "/env/new/bin/python"), binary)

    def test_generated_bytecode_only_excluded(self):
        self.assertTrue(materialize.generated_bytecode(Path("namespace/__pycache__/__init__.cpython-312.pyc")))
        self.assertFalse(materialize.generated_bytecode(Path("namespace/__init__.py")))


if __name__ == "__main__":
    unittest.main()
