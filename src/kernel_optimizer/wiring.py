"""Composition root: config -> concrete instances -> Orchestrator wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal, assert_never

from pydantic import TypeAdapter

if TYPE_CHECKING:
    from kernel_optimizer.agents.task_rewriter import TaskRewriterAgent

from kernel_optimizer.agents.modules import (
    BottleneckAnalystAgent,
    CandidateGeneratorAgent,
    NoveltyGeneratorAgent,
    ParameterizerAgent,
    RepairAgent,
    StructureRewriterAgent,
)
from kernel_optimizer.agents.runtime import OpencodeClient, OpencodeServer
from kernel_optimizer.agents.sandbox import PermissionAutoResponder, SandboxFactory
from kernel_optimizer.agents.self_test_context import self_test_context_factory
from kernel_optimizer.config import AppConfig
from kernel_optimizer.control.convergence import ConvergencePolicy
from kernel_optimizer.control.families import FamilyManager
from kernel_optimizer.control.orchestrator import Orchestrator, Wiring
from kernel_optimizer.evaluation.benchmark import Benchmarker
from kernel_optimizer.evaluation.correctness import CorrectnessEvaluator
from kernel_optimizer.evaluation.profilerx import LightProfiler
from kernel_optimizer.gpu.worker_client import WslGpuWorker
from kernel_optimizer.models.core import TaskSpec
from kernel_optimizer.paramspace.validation import SpaceValidator
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.store.usage import UsageLedger
from kernel_optimizer.tasks.kernelbench import KernelBenchAdapter
from kernel_optimizer.tuning.stats import TuningStatsAnalyzer


# Stable message for the aggregate raised when a failed Runtime.__enter__ ALSO fails to
# unwind resources this entry acquired. The setup exception is always the group's FIRST
# member; cleanup failures follow in the order their cleanups were attempted.
_FAILED_ENTRY_GROUP_MESSAGE = (
    "Runtime.__enter__ failed and unwinding the resources this entry acquired also failed")


class Runtime:
    """Owns the opencode server + client lifecycle around an orchestrated run."""

    def __init__(self, cfg: AppConfig, log_dir: Path | None = None):
        self.cfg = cfg
        self.usage_ledger = (UsageLedger(cfg.usage.path or (log_dir or cfg.run.runs_dir) / "session-usage.sqlite")
                             if cfg.usage.mode == "observe_only" else None)
        log_path = (log_dir / "opencode-server.log") if log_dir else None
        self.server = OpencodeServer(cfg.opencode, log_path=log_path)
        self.client: OpencodeClient | None = None
        self.responder: PermissionAutoResponder | None = None

    def __enter__(self) -> "Runtime":
        # Ownership records are LOCAL on purpose: `self.client`/`self.responder` may still
        # hold a previous invocation's objects, and a failed entry must unwind only what
        # THIS call acquired. Records are checked by identity (`is not None`), never by
        # truthiness -- a falsy object a constructor DID return is still owned, while a
        # constructor that raised (returned no object) keeps its own partial state.
        server_started = False
        client_obj: OpencodeClient | None = None
        responder_obj: PermissionAutoResponder | None = None
        try:
            base_url = self.server.start()
            server_started = True
            client_obj = OpencodeClient(
                base_url,
                timeout_s=self.cfg.opencode.request_timeout_s,
                memory_abort_frac=self.cfg.opencode.memory_abort_frac,
                resource_poll_s=self.cfg.opencode.resource_poll_s,
                idle_abort_frac=self.cfg.opencode.idle_abort_frac,
                usage_ledger=self.usage_ledger,
            )
            self.client = client_obj
            if self.cfg.opencode.permission_mode == "sse_auto_approve":
                responder_obj = PermissionAutoResponder(base_url)
                self.responder = responder_obj
                responder_obj.start()
            return self
        except BaseException as setup_exc:
            cleanup_errors = self._unwind_failed_entry(
                server_started=server_started, client=client_obj, responder=responder_obj)
            if cleanup_errors:
                # BaseExceptionGroup downcasts itself to ExceptionGroup when every member
                # is an Exception; that ordinary behaviour is expected, not worked around.
                raise BaseExceptionGroup(_FAILED_ENTRY_GROUP_MESSAGE,
                                         [setup_exc, *cleanup_errors])
            raise

    def _unwind_failed_entry(self, *, server_started: bool, client: OpencodeClient | None,
                             responder: PermissionAutoResponder | None) -> list[BaseException]:
        """One reverse-order unwind attempt for what THIS `__enter__` call acquired.

        Ownership comes only from the caller's local acquisition records, never from
        `self.client`/`self.responder` and never from truthiness. A `server.start` that
        did not return leaves `server_started` False, so a pre-return server failure is
        never stopped here -- that ownership boundary has not been crossed and whatever
        the server allocated before returning stays the server's own responsibility.
        Every eligible cleanup is attempted exactly once, in reverse setup order, and
        each failure is returned in attempt order so the caller can aggregate it behind
        the setup error. Existing resource methods are the only thing called.
        """
        errors: list[BaseException] = []
        if responder is not None:
            try:
                responder.stop()
            except BaseException as exc:  # noqa: BLE001 -- aggregated by the caller
                errors.append(exc)
        if client is not None:
            try:
                client.close()
            except BaseException as exc:  # noqa: BLE001 -- aggregated by the caller
                errors.append(exc)
        if server_started:
            try:
                self.server.stop()
            except BaseException as exc:  # noqa: BLE001 -- aggregated by the caller
                errors.append(exc)
        return errors

    def __exit__(self, *exc) -> None:
        if self.responder:
            self.responder.stop()
        if self.client:
            self.client.close()
        self.server.stop()
        if self.usage_ledger is not None:
            try:
                self.usage_ledger.path.with_suffix(".json").write_text(
                    json.dumps(self.usage_ledger.summary(), indent=2), encoding="utf-8")
            except OSError:
                pass


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Merge `overlay` into `base` recursively, in place.

    A top-level `dict.update` would make `sandbox_extra_config` unable to express "add one
    key inside the provider block": setting e.g.
    `provider.zhipuai.models.glm-5.3.limit` would REPLACE the whole `provider` tree read
    from `sandbox_config_path`, dropping the apiKey and baseURL with it. The agent call then
    fails in seconds with an unparseable answer rather than a missing-provider error, which
    reads like a model failure -- observed while probing the output-token ceiling.
    """
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _sandbox_extra_config(cfg: AppConfig) -> dict:
    """Config merged into each sandbox's `opencode.json` (see SandboxFactory's docstring).

    `sandbox_config_path` is read from disk so an experiment config never has to inline a
    provider block containing an API key; `sandbox_extra_config` is merged on top for small
    inline overrides. A missing or unreadable file is fatal rather than silent: running a
    whole experiment whose every agent call fails `ProviderModelNotFound` is worse than
    refusing to start.
    """
    extra: dict = {}
    path = cfg.opencode.sandbox_config_path
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
        # The repo's own opencode configs are .jsonc with // comments.
        stripped = "\n".join(ln for ln in text.splitlines()
                             if not ln.lstrip().startswith("//"))
        loaded = json.loads(stripped)
        # Only the provider block is wanted; copying `permission` or `plugin` from a
        # project config into a sandbox would change unrelated behaviour.
        if "provider" in loaded:
            extra["provider"] = loaded["provider"]
    _deep_merge(extra, cfg.opencode.sandbox_extra_config)
    return extra


def build_gpu_stack(cfg: AppConfig, store: RunStore):
    worker = WslGpuWorker(cfg.wsl, cfg.gpu.concurrency, jobs_dir=store.run_dir / "jobs")
    evaluator = CorrectnessEvaluator(worker, cfg.evaluation, cfg.gpu.concurrency,
                                     seed=cfg.run.seed)
    benchmarker = Benchmarker(worker, evaluator, cfg.evaluation)
    profiler = LightProfiler()
    return worker, evaluator, benchmarker, profiler


def build_orchestrator(cfg: AppConfig, store: RunStore, task: TaskSpec,
                       runtime: Runtime) -> Orchestrator:
    assert runtime.client is not None
    _, evaluator, benchmarker, profiler = build_gpu_stack(cfg, store)
    validator = SpaceValidator(evaluator, cfg.device, cfg.evaluation, seed=cfg.run.seed)
    stats_analyzer = TuningStatsAnalyzer(cfg.device)
    families = FamilyManager(
        max_families_active=cfg.budgets.max_families_active,
        max_families_total=cfg.budgets.max_families_total,
        max_families_total_hard=cfg.budgets.max_families_total_hard,
        # S2d(c). Requires the ledger itself: reserving a round for a reconciled family is
        # meaningless when nothing is reconciled, and switching the search order on for a run that
        # cannot use it would change the order for no reason at all.
        reserve_round_for_reconciled=(cfg.v3.diagnosis.reserve_round_for_reconciled
                                      and cfg.v3.diagnosis.expectation_ledger),
    )
    convergence = ConvergencePolicy(cfg.budgets)
    sandboxes = SandboxFactory(store.run_dir / "sandboxes",
                               extra_config=_sandbox_extra_config(cfg))

    def agent(cls, name: str):
        module_cfg = cfg.agents.module(name)
        return cls(runtime.client, sandboxes, store, module_cfg,
                   agent_name=cfg.opencode.agent,
                   self_test_context=self_test_context_factory(task, evaluator))

    deps = Wiring(
        evaluator=evaluator,
        benchmarker=benchmarker,
        profiler=profiler,
        validator=validator,
        stats_analyzer=stats_analyzer,
        families=families,
        convergence=convergence,
        generator=agent(CandidateGeneratorAgent, "generator"),
        parameterizer=agent(ParameterizerAgent, "parameterizer"),
        analyst=agent(BottleneckAnalystAgent, "analyst"),
        rewriter=agent(StructureRewriterAgent, "rewriter"),
        novelty=agent(NoveltyGeneratorAgent, "novelty"),
        repair=agent(RepairAgent, "repair"),
    )
    return Orchestrator(deps, cfg, store, task)


def load_task(cfg: AppConfig, level: int, problem_id: int) -> TaskSpec:
    adapter = KernelBenchAdapter(Path(cfg.kernelbench_root))
    return adapter.load(level, problem_id)


def build_eval_builder(cfg: AppConfig, store: RunStore, runtime: Runtime):
    from kernel_optimizer.agents.eval_builder import EvalBuilderAgent

    assert runtime.client is not None
    return EvalBuilderAgent(
        runtime.client,
        SandboxFactory(store.run_dir / "sandboxes", extra_config=_sandbox_extra_config(cfg)),
        store, cfg.agents.module("eval_builder"), agent_name=cfg.opencode.agent,
    )


ExecutionProfile = Literal["existing_generic", "c2_direct_compat", "model_operator"]


def build_task_rewriter(cfg: AppConfig, store: RunStore, runtime: Runtime, *,
                        execution_profile: ExecutionProfile = "existing_generic") -> TaskRewriterAgent:
    from kernel_optimizer.agents.c2_direct_compat import C2DirectTaskRewriterAgent
    from kernel_optimizer.agents.model_operator_rewriter import ModelOperatorRewriterAgent
    from kernel_optimizer.agents.task_rewriter import TaskRewriterAgent

    profile = TypeAdapter(ExecutionProfile).validate_python(execution_profile)
    match profile:
        case "existing_generic":
            agent_class = TaskRewriterAgent
        case "c2_direct_compat":
            agent_class = C2DirectTaskRewriterAgent
        case "model_operator":
            agent_class = ModelOperatorRewriterAgent
        case unreachable:
            assert_never(unreachable)
    assert runtime.client is not None
    return agent_class(
        runtime.client,
        SandboxFactory(store.run_dir / "sandboxes", extra_config=_sandbox_extra_config(cfg)),
        store, cfg.agents.module("rewriter"), agent_name=cfg.opencode.agent,
    )
