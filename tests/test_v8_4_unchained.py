"""Unit tests for KernelCompass v8.4 opt-in unchained optimizer configuration."""
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project import optimizer_diagnostics
from kernel_optimizer.project.prompt_versions import load_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v8_3_default_profile_unchanged():
    cfg = load_config(REPO_ROOT / "configs" / "v8_project.yaml")
    assert cfg.project_defaults.allow_exploratory_microbench is False
    assert cfg.project_defaults.prompt_versions["optimizer"] == "v8_joint"
    prompt = load_prompt(cfg, "optimizer")
    assert "Never run ad hoc GPU benchmarks directly in the shell" in prompt
    contract = optimizer_diagnostics.contract_text(allow_exploratory_microbench=False)
    assert "Do not run ad hoc GPU profiling in the shell" in contract


def test_v8_4_unchained_profile_loads_cleanly():
    cfg = load_config(REPO_ROOT / "configs" / "v8_4_unchained.yaml")
    assert cfg.project_defaults.allow_exploratory_microbench is True
    assert cfg.project_defaults.decoupled_profiling is True
    assert cfg.project_defaults.optimizer_diagnostics is True
    assert cfg.project_defaults.optimizer_diagnostics_budget == 3
    assert cfg.project_defaults.prompt_versions["optimizer"] == "v8_4_joint"
    prompt = load_prompt(cfg, "optimizer")
    assert "/tmp/kc_microbench/<trial_id>" in prompt
    assert "CUDA Stream-Safety Discipline" in prompt
    assert "Minimal Information-Flow & Algebraic Lower Bound" in prompt
    assert "Never run ad hoc GPU benchmarks directly in the shell" not in prompt
    contract = optimizer_diagnostics.contract_text(allow_exploratory_microbench=True)
    assert "/tmp/kc_microbench/" in contract
    assert "Do not run ad hoc GPU profiling in the shell" not in contract
