"""User-supplied project, workload and goal; no predefined operator groups."""
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from kernel_optimizer.models.contract_common import Name
from kernel_optimizer.project.execution_policy import ExecutionPolicyContract
from kernel_optimizer.project.metric_diagnostics import DiagnosticMetric
from kernel_optimizer.runtime.distributed_contract import DESCRIPTION as PROCESS_GROUP_DESCRIPTION

EXECUTION_POLICY_DESCRIPTION = (
    "Opt-in frozen execution policy contract for the four public PyTorch algorithm-policy "
    "booleans. Declared by ordinary intake (or a direct request) from the source, command and "
    "goal BEFORE any authoring; None (the default) keeps the exact previous request structure, "
    "bytes and behaviour.")


class ProjectUnderstanding(BaseModel):
    """Agent output types are checked before leaving the existing repair loop."""
    goal: Name
    entrypoint: Name
    completion: Name
    state_protocol: Name
    invariants: list[Name] = Field(min_length=1)
    objective: dict[str, Any]
    workload: dict[str, Any]
    quality: dict[str, Any]
    missing_information: list[Name]
    assumptions: list[Name]

    @model_validator(mode="before")
    @classmethod
    def cannot_redefine_execution_policy(cls, values):
        # The execution-policy contract is frozen in the request before any
        # authoring; an evaluator's understanding may never rewrite it, and a
        # stray key is rejected instead of silently ignored.
        if isinstance(values, dict) and "execution_policy" in values:
            raise ValueError("understanding cannot redefine the frozen execution_policy; "
                             "it is fixed in the request before authoring")
        return values


class ProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["project-request.v1"] = "project-request.v1"
    source_root: Path
    entry: str
    files: list[str]
    goal: str
    objective: dict[str, Any]
    workload: dict[str, Any]
    quality: dict[str, Any]
    assets: dict[str, str] = Field(default_factory=dict)
    devices: list[str]
    distributed_backend: str | None = Field(default=None, description=PROCESS_GROUP_DESCRIPTION)
    communication: Literal["auto", "off", "required"] = "auto"
    required_observations: list[str] = Field(default_factory=list)
    diagnostic_metrics: dict[str, DiagnosticMetric] = Field(default_factory=dict)
    tools: dict[str, str] = Field(default_factory=dict)
    profiling: dict[str, Any] = Field(default_factory=dict)
    binding_backend: Literal["legacy", "scoped"] = "legacy"
    measurement_lifetime: Literal["legacy", "invocation"] = "legacy"
    execution_policy: ExecutionPolicyContract | None = Field(default=None, description=EXECUTION_POLICY_DESCRIPTION)
    warmup: int = Field(default=2, ge=0)
    repeats: int = Field(default=5, ge=3)
    continuous_steps: int = Field(default=2, ge=2)
    worker_timeout_s: float | None = 600.0
    lease_dir: Path
    notes: list[str] = Field(default_factory=list)

    def portable(self) -> dict:
        # Preserve the portable form of existing requests when this opt-in
        # sampling interface is unused; a request without an execution-policy
        # contract keeps the exact previous byte structure and hash.
        exclude = set() if self.diagnostic_metrics else {"diagnostic_metrics"}
        if self.execution_policy is None:
            exclude.add("execution_policy")
        return self.model_dump(mode="json", exclude=exclude)
