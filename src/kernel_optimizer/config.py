"""Config loading: YAML -> pydantic AppConfig, with dotted CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from kernel_optimizer.models.core import DeviceLimits


class StrictConfig(BaseModel):
    """Base for every config block: an unknown key is an ERROR, not a silent drop.

    Pydantic's DEFAULT is to ignore unknown keys, and for a config loaded by `load_config` --
    which reads ONE file with no base layer, so an omitted key falls back to a field default --
    that default turns every typo into a silent revert to the default behaviour. The failure is
    not hypothetical and not cosmetic:

      * A `v3:` block is the FIRST thing any experiment sets and no config had ever carried one,
        so the YAML->pydantic path for those switches was entirely unexercised. Measured before
        this change: `v3.diagnosis.modes: vector` (plural) and `expectation_ledgers: true`
        validated cleanly and left `mode="label"` / `expectation_ledger=False`. A treatment arm
        written with either typo would have been a SECOND CONTROL ARM, the two runs would have
        agreed, and the conclusion drawn from 24 h of GPU time would have been "the vector shape
        changes nothing" -- the diagnosis inverted, the same shape as scoring an fp16 kernel
        against a tf32 ceiling and reading 107.8% of peak as "saturated, stop optimising".
      * The same family already cost this project a schema: `ResourceExpectation.expected_pct`
        validated and vanished, so an agent reasoned from a magnitude nothing ever checked. That
        one was closed with `extra="forbid"`; this is the same fix at the config layer.
      * `_apply_override` builds its path with `setdefault`, so `--set v3.diagnosis.modes=vector`
        creates the key rather than failing. Forbidding at the MODEL layer closes the YAML path
        and the CLI path together, instead of validating a key list in two places.

    Verified at the time of the change: all 10 files in `configs/` validate with no dropped key,
    so this rejects only what was already being ignored.
    """

    model_config = ConfigDict(extra="forbid")


class RunConfig(StrictConfig):
    runs_dir: Path = Path("runs")
    seed: int = 0
    # v4.1 seed pairing: when set, seed candidates are READ from this directory (sorted
    # *.py) instead of generated, so paired arms share the exact same candidate set and
    # end-to-end differences attribute per-candidate (step-4's zero-shared-candidate
    # lesson). None = generate as before.
    seed_candidates_dir: Path | None = None


class OpencodeConfig(StrictConfig):
    server_url: str | None = None  # null => harness launches `opencode serve`
    launch_cwd: Path = Path("D:/Pyhon_projects/opop")
    host: str = "127.0.0.1"
    port: int = 4096
    # How many ports to try before giving up when the server loses a race for one.
    #
    # Reserving a port cannot close the race: the reservation MUST be released before spawning,
    # because the server binds the port itself, so the window between the release and that bind
    # stays open for however long `opencode` takes to start -- seconds. Two orchestrators launched
    # together both land inside it, which is measured, twice: on box 4 arm 2 took 4096 and arm 3
    # exited with a bare `ServeError`.
    #
    # 3 rather than 1 because a collision is transient, and rather than a large number because
    # attempt 2 onward asks for an EPHEMERAL port -- if two ephemeral picks in a row also collide,
    # something other than a race is wrong and more attempts would only delay the report. Set to 1
    # to restore the old fail-fast behaviour.
    port_attempts: int = 3
    agent: str = "build"
    # 60 min. Measured over all 997 agent-call attempts on the C2/KernelBench record
    # (scripts/probe_agent_timeouts.py):
    #
    #   successful calls: n=982, p50 114s, p90 252s, p99 534s, MAX 1167s
    #   calls exceeding 1200s: 0.  Calls exceeding 1800s: 0.
    #   ReadTimeout: 15 calls hung (18 hangs -- three hung twice), 14 of the 15 FINISHED on
    #   a retry, the retries taking 0.4/1.1/2.1/2.2/2.8/3.3/3.9/4.2/4.2/4.3/4.7/5.1/13.4/19.4 min.
    #
    # On THAT population a timed-out call is hung rather than slow, and 1500s was the right price for
    # noticing it. The C3 model-operator population behaves differently and the same number was wrong
    # there in both directions:
    #
    #   * the slowest SUCCESSFUL C3 call took 1447.6s -- 52s of headroom -- and it is the call that
    #     produced the published ttft champion. At 1200s the published result would not exist.
    #   * on the composite MLP site, FOUR consecutive draws hit 1500s. One was reconstructed from its
    #     sandbox: 811s of reasoning before the first file, `valid=True` (device proof and numerics
    #     both passing) at t+1359s, final file at t+1502s -- two seconds past the cap. The work was
    #     finished; only the transport was cut. Since a ReadTimeout costs the full ceiling and returns
    #     NOTHING, those four draws spent 100 minutes producing no candidate.
    #
    # The difference is the task, not the model: a C3 site can be an entire MLP block (3 GEMMs plus
    # activation plus an elementwise multiply, 36 instances), and the brief scales with it. A ceiling
    # calibrated on the smallest site silently caps how large a site may be searched at all.
    #
    # The cost of a genuine hang rises with this value, which is acceptable because `idle_abort_frac`
    # below is the instrument that catches silence: a hung call is aborted at 50% of this ceiling
    # (30 min) on producing nothing, while a call that keeps writing files is left to finish.
    # Model-agnostic: this is the transport read timeout, not a token or effort setting.
    # None disables the request deadline and its derived idle deadline. The legacy
    # default stays unchanged; v6 development explicitly opts into no deadline.
    request_timeout_s: float | None = 3600.0
    # An in-flight agent call is aborted when the CONTAINER's memory reaches this fraction of
    # its cgroup limit. This deliberately replaced a total wall-clock deadline on a call, which
    # was the wrong instrument: an agent legitimately runs long because it compiles kernels and
    # benchmarks them, and cutting it at a deadline destroys that work. Measured twice -- the
    # 4057s call had already written `rw_1.py` 8 minutes before it returned, and an earlier
    # 1500s ceiling discarded a finished rewrite. Duration is not the failure.
    #
    # The real failure is an agent SUBPROCESS taking the machine down: one agent-written sweep
    # produced a 272,341-line PTX, ptxas reached 111 GiB resident, the container hit its memory
    # cgroup limit (125.5 GB against a 124.5 GB memory.high, 16.0M throttle events) and the
    # orchestrator itself was throttled into D-state -- 3 GB from a hard OOM where the kernel
    # chooses the victim instead of us. That is a resource condition and it is observable, so
    # that is what is bounded. A long call using nothing is left entirely alone.
    #
    # 0.0 disables the check. Ignored where there is no readable cgroup limit (Windows, macOS),
    # since a bound that cannot be measured must not be approximated.
    memory_abort_frac: float = 0.92
    resource_poll_s: float = 20.0
    # G20. How long a call may produce NOTHING before it counts as hung, as a FRACTION of
    # `request_timeout_s` above -- never an absolute interval. Deriving it keeps the two from
    # drifting: raising the transport ceiling automatically raises how long silence is tolerated,
    # and shortening it shortens this too. A hardcoded '20 minutes' would turn vacuous or
    # trigger-happy the moment the ceiling changed.
    #
    # Why it exists: measured across 9 rewriter calls, the median is 18.9 min and 33% ran into
    # the ceiling. Duration alone must never end a call (an agent compiling and benchmarking is
    # working), but SILENCE should -- waiting out the full ceiling on a call that has stopped
    # producing costs a sample that could have been another measurement.
    #
    # 0.0 disables the check. The productivity signal is the agent sandbox's file tree, so this
    # is inert for a call given no directory.
    idle_abort_frac: float = 0.5
    permission_mode: str = "sandbox_config"  # or "sse_auto_approve"
    startup_timeout_s: float = 60.0
    # Merged into every agent sandbox's opencode.json. That file makes the sandbox a
    # project root, which stops opencode's upward config search — so a provider declared
    # only in an ancestor directory cannot be resolved from inside a sandbox. Providers in
    # the user's GLOBAL config still work (it is always loaded), which is why openai has
    # never needed this and a repo-local provider does. Point it at a file with
    # `sandbox_config_path` instead of inlining secrets in the experiment config.
    sandbox_extra_config: dict = Field(default_factory=dict)
    sandbox_config_path: Path | None = None
    # Environment variables for the `opencode serve` process. Some opencode settings have
    # NO config-file route and are read only from the environment; the one we need is
    # OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX, which sets the per-turn output-token ceiling.
    # The binary computes it as `Math.min(model.limit.output, ENV ?? 32000)`, so the env var
    # is a hard CEILING that config can only lower: raising a model's `limit.output` alone
    # cannot get past the 32000 default (measured, scripts/probe_glm_limit_output.py). A
    # reasoning-heavy model that needs more than 32000 output+reasoning tokens per turn is
    # truncated mid-thought without it.
    server_env: dict[str, str] = Field(default_factory=dict)
    # Withhold the CUDA/Triton/profiler-only variables of OUR process from the `opencode serve`
    # subprocess (the exact set is `agents.runtime._CUDA_ONLY_ENV`). opencode is a Node server
    # that never touches CUDA, so none of them do anything for it -- but inheriting them makes
    # it present itself as a second CUDA client of the device, caches and profiler-injection
    # path this process is using. In the C3 fast probes every `prove()` that ran WITHOUT such a
    # subprocess recovered its CUDA activity names (4/4) and both that ran WITH one came back
    # with `cuda_names=[]` (2/2) while the kernel demonstrably compiled, launched and computed
    # correctly. That is a 6/6 correlation, NOT a demonstrated mechanism.
    #
    # Hence opt-in and default False: C2's published runs inherited the full environment, and a
    # shared default would silently change the launch environment of every existing arm. The GPU
    # worker is unaffected either way -- it builds its own environment in
    # `gpu/worker_client.py`, so CUDA_VISIBLE_DEVICES still reaches the process that uses it.
    # `server_env` above is layered AFTER the strip, so an explicit setting still wins.
    strip_cuda_env_from_server: bool = False


class AgentModuleConfig(StrictConfig):
    model: str | None = None  # None => agents.default_model
    max_retries: int = 2
    # NOT CONSUMED ANYWHERE (verified: nothing reads `AgentModuleConfig.timeout_s`). The single
    # effective ceiling is OpencodeConfig.request_timeout_s, which sets the httpx client timeout
    # in wiring.py. Kept in step with it so a reader who sets this per-module does not end up
    # with a value that silently contradicts the real one -- but setting it changes nothing.
    timeout_s: float = 3600.0
    n_candidates: int = 4  # generator / rewriter / novelty batch size
    # Transport (ReadTimeout / connection) failures retried on a FRESH session. Capped
    # separately from max_retries because a hung endpoint costs a full request_timeout_s
    # per attempt with no diagnostic value, whereas a schema-invalid response costs
    # seconds and the feedback usually fixes it. Default 2 preserves the previous total
    # retry budget exactly (max_retries=2 => 3 attempts), so the win here comes from the
    # fresh session, not from cutting attempts: the L3:43 repair that burned 0.99h timed
    # out twice while queued behind its own aborted turn on one session.
    max_transport_retries: int = 2


class AgentsConfig(StrictConfig):
    default_model: str = "openai/gpt-5.6-sol"
    generator: AgentModuleConfig = AgentModuleConfig()
    parameterizer: AgentModuleConfig = AgentModuleConfig()
    analyst: AgentModuleConfig = AgentModuleConfig(max_retries=1)
    rewriter: AgentModuleConfig = AgentModuleConfig(n_candidates=2)
    novelty: AgentModuleConfig = AgentModuleConfig(n_candidates=2)
    repair: AgentModuleConfig = AgentModuleConfig()
    eval_builder: AgentModuleConfig = AgentModuleConfig()

    def module(self, name: str) -> AgentModuleConfig:
        cfg: AgentModuleConfig = getattr(self, name)
        if cfg.model is None:
            cfg = cfg.model_copy(update={"model": self.default_model})
        return cfg


class BudgetConfig(StrictConfig):
    trials_per_space: int = 40
    # 5, was 3. At 3 the round cap fired BEFORE the convergence test it exists to defer to:
    # across 18 L3 runs, 16 families froze on `budget_exhausted` and 3 of them were still
    # gaining >=2% on that final round -- and those 3 gains (47.7%, 44.5%, 11.5%) are the
    # largest single-round improvements in the project. Their trajectories were accelerating
    # (18.6 -> 15.4 -> 8.1), not plateauing. Meanwhile the wall clock was NOT the constraint:
    # both runs froze their best families at ~6.3 h of a 12 h budget, leaving ~45% unused.
    #
    # `no_improve_rounds` + `min_improvement_pct` already stop a family that has stopped
    # improving, so raising this cap hands the stopping decision back to the mechanism designed
    # for it, with `wall_clock_hours` as the hard backstop. Measured cost of one round: 38.9 min
    # median / 46.3 min mean, so +2 rounds is +2.6 h median for the 2 concurrently-active
    # families (max_families_active=2) and +5.2 h in the pessimistic all-4 case.
    #
    # Why not a progress-conditional cap instead: `min_improvement_pct` is RELATIVE, so a 9.43 ms
    # family must find 0.19 ms to qualify while an 18.6 ms family needs 0.37 ms. A conditional
    # cap therefore penalises the fastest families -- exactly the ones most likely to produce the
    # run's best result -- so it would cut off the families we most want to continue.
    rewrite_rounds_per_family: int = 5
    no_improve_rounds: int = 2
    min_improvement_pct: float = 2.0
    # 6, was 3. At 3 Loop D was unreachable: `max_seed_candidates: 4` produces 4 seed
    # families, so the novelty gate's `>= max_families_total` was true before the first
    # check. Across all 19 runs `origin:novelty` is 0 and `module=novelty` agent calls are 0
    # -- one of the paper's four loops had no evidence at all. 6 leaves room for 2 novel
    # families on top of 4 seeds, and matches `max_families_total_hard` so the two caps agree.
    #
    # Verified before raising it (configs/smoke_l1_novelty.yaml, run-l1-19-20260906-183211):
    # the NoveltyGeneratorAgent path works end to end -- prompt, schema, sandbox seeding,
    # similarity gate, registration, parameterization, tuning. Raising this without that
    # smoke would have risked discovering a broken code path hours into an L3 run.
    max_families_total: int = 6
    # 3, was 2. Raised together with enabling Loop D (novelty). `active_families()` ranks
    # families with `rewrite_rounds_used == 0` FIRST -- deliberately, so a branch is never
    # dropped before it has shown its headroom -- which means a newly injected novelty
    # family jumps the queue ahead of the incumbents. At 2 slots it would displace the two
    # families currently holding the best latencies, and those are the ones most likely to
    # produce the run's winner (on run-l3-43-20260906-091019 all four families were still
    # improving >=2% when the budget froze them). A third slot lets a novel family be tried
    # without evicting both leaders in the same round.
    #
    # It does NOT make the run longer, which is worth stating because the opposite is the
    # intuitive guess. Rewrite rounds are SERIAL (`_rewrite_round` iterates
    # `active_families()` and each `_do_rewrite` blocks on the GPU), and the total available
    # is `max_seed_candidates * rewrite_rounds_per_family` = 20 either way. At a 38.8 min
    # median per round a 12 h budget affords ~18 of them, so WALL CLOCK is the binding
    # constraint in both settings -- run-l3-21-20260905-195615 already overshot at 12.82 h
    # with active=2. What this changes is the DISTRIBUTION: more families reach a first
    # round before the clock stops, each getting fewer rounds. That is the intended trade
    # for giving Loop D somewhere to land.
    max_families_active: int = 3
    max_families_total_hard: int = 6  # absolute cap once dead families stop counting
    max_seed_candidates: int = 4
    repair_attempts: int = 2
    wall_clock_hours: float = 12.0
    # Improvement K: lightweight parameter-space expansion when a knob is at the
    # tried-range boundary and still improving with idle resources. 0 = disabled.
    space_expansions_per_candidate: int = 0
    space_expansion_idle_frac: float = 0.8  # resource must be < this frac of limit
    # P4: among the knobs already cleared for widening, prefer those whose boundary value
    # is not already failing. A value added beyond a FAILING edge fails 43% of the time
    # (16/37 across 19 runs) vs 15% (13/84) beyond a healthy one, and a failed trial
    # returns no latency, so those trials buy nothing.
    #
    # This is a PREFERENCE, not a filter, and the difference is measured
    # (scripts/audit_expansion_failure_veto.py): as a filter it would empty the request
    # list on 8 of 177 expansions, and an empty list cancels the expansion outright --
    # losing the fresh tuning budget as well as the widening. Two of those 8 are their
    # run's best candidate (cand-0d0dcd49, and cand-60fdcae9 = the 8.06 ms L3:43 winner).
    # As a preference it avoids 131 of 155 failing-edge aims (every one with a healthy
    # alternative in the same expansion) and leaves the other 24 exactly as today.
    # 1.0 = disabled.
    max_edge_failure_frac: float = 0.30
    # Improvement B1: how many upcoming candidates' parameterizer calls to run on a
    # background thread while the current candidate holds the GPU. 0 = disabled
    # (fully synchronous, the pre-B1 behaviour). Only parameterization is prefetched;
    # analyst/rewriter depend on tuning results and stay strictly ordered.
    prefetch_parameterization: int = 1


class EvalConfig(StrictConfig):
    correctness_trials: int = 5
    perf_trials: int = 100
    quick_correctness_trials: int = 3
    quick_perf_trials: int = 20
    timing_method: str = "cuda_event"
    precision: str = "fp32"
    atol: float = 1e-2
    rtol: float = 1e-2
    eval_timeout_s: float = 600.0
    build_timeout_s: float = 1200.0
    # A batch prescreen's OWN deadline, `base + per_config * n`, clamped by build_timeout_s.
    # Deliberately much shorter than build_timeout_s, and safe to be: a prescreen timeout
    # caches nothing, so every unanswered configuration still receives a real trial with the
    # full build_timeout_s. See `prescreen_timeout_s` in evaluation/correctness.py for the
    # measurements (the name in this comment used to be `Evaluator._prescreen_timeout_s`, a
    # method that does not exist -- the function is module-level so the orchestrator's event and
    # the worker's deadline read the same number).
    prescreen_base_timeout_s: float = 30.0
    prescreen_per_config_timeout_s: float = 3.0
    # The FLOOR under a SINGLE-configuration screen's deadline (`screen_timeout_s`). Not a
    # second knob for the batch: `prescreen_timeout_s(cfg, 1)` is 33 s, which sits BELOW the
    # measured p90 of a single screen (26.5-28.5 s across three boxes, p99 38.7-105.0 s), so
    # without a floor the one-config case would start refusing screens that were about to
    # answer. 120 s answers 99.0/99.6/99.7% of the screens that would have answered, against a
    # `build_timeout_s` deadline that is 11x the measured p99 and cost box 1 ~2.1 h of a 12 h
    # budget. Raising this cannot discard a candidate -- a screen that times out caches nothing,
    # `cached_shared_verdict` returns None, and the configuration gets its full real trial.
    screen_floor_timeout_s: float = 120.0
    # The plausibility flag's threshold is DERIVED per task per box (see
    # `evaluation/plausibility.py`), not configured. This key remains only as an explicit
    # override for a caller that deliberately wants a fixed multiplier -- a revert check, a
    # targeted probe -- and it is no longer applied by default: a run whose bound cannot be
    # derived records `plausibility_checked: False` rather than comparing against a constant.
    #
    # `suspicious_speedup: 2.0` USED TO LIVE HERE AND IS GONE. It had no consumer anywhere in the
    # codebase -- a threshold that was read by nothing while appearing in every config file, which
    # is worse than absent: a reader budgeting for it would have believed a 2x screen was running.
    excessive_speedup: float | None = None
    # Improvement A: correctness judging mode.
    #   strict              -> KernelBench eval_kernel_against_ref (allclose 1e-4 for fp32)
    #   dual_witness_relaxed-> compare against the reference at BOTH tf32 and ieee fp32,
    #                          accept if EITHER matches under a relative-error slack gate.
    correctness_mode: str = "strict"
    relaxed_elem_tol: float = 0.01   # per-element relative error threshold
    relaxed_pass_frac: float = 0.99  # fraction of elements that must be within tol
    cosine_min: float = 0.99985      # second criterion: flattened cosine similarity
    # Second acceptance path, following torch._dynamo.utils.same(): compute an fp64
    # GOLDEN reference and accept when the candidate's RMSE against it is no more than
    # `fp64_rel_multiplier` x the REFERENCE's own RMSE against it. The absolute gate
    # above is unreachable on tasks whose own two-precision spread exceeds it -- all
    # three L3 tasks measure floors of 0.9554/0.9767/0.9778 against a 0.99 requirement --
    # and this measures the floor against TRUTH instead of comparing two imprecise
    # results. Both PyTorch (multiplier 2.0, or 3.0 for fp16/bf16 results) and
    # KernelBench (a 100x looser tolerance for a declared low-precision kernel) give a
    # low-precision candidate more slack than an fp32 one; we applied one tolerance to
    # every candidate. Does NOT replace the existing gate -- it is an additional way to
    # pass, so nothing previously accepted becomes rejected.
    fp64_relative_gate: bool = False
    fp64_rel_multiplier: float = 2.0       # torch uses 2.0 for fp32-class results
    fp64_rel_multiplier_lowp: float = 3.0  # ... and 3.0 for fp16/bf16 (avoids false alarms)


class GpuConcurrencyConfig(StrictConfig):
    enabled: bool = True
    max_shared_jobs: int = 2  # correctness/compile/static-check only; timing is exclusive
    vram_budget_frac: float = 0.45
    timing_cooldown_s: float = 2.0


class WslConfig(StrictConfig):
    distro: str = "Ubuntu"
    # MUST be on ext4, never under /mnt/* (a 9p mount of a Windows drive). Small-file
    # reads on 9p cost ~100x more than on ext4, and `import torch` reads thousands of
    # them: measured 26.8s vs 2.4s of per-worker startup (3x alternating, including a
    # real triton compile+launch). Every eval is a one-shot process, so with ~1000 jobs
    # per L3 run this alone was 6.7h of the 11.7h wall clock.
    # Built by scripts/setup_wsl_venv.sh (lean: torch/triton/numpy/pydantic/einops).
    venv: str = "~/kernel-opt-venv"
    # Read-only, a handful of files per job -> 9p is fine and keeps it Windows-visible.
    kernelbench_src: str = "/mnt/d/Pyhon_projects/opop/KernelBench/src"
    # Extra site dir for deps missing from the venv (pip --target), optional.
    extra_pythonpath: str = ""
    # Also ext4: the triton cache is read on every compile, same 9p penalty.
    triton_cache_dir: str = "~/.triton-cache-kopt"


class GpuConfig(StrictConfig):
    concurrency: GpuConcurrencyConfig = GpuConcurrencyConfig()
    # P1: refuse configurations whose compiled shared-memory requirement exceeds the device's
    # per-block opt-in limit, before paying for a launch. On L3:43 this class was 180 of 1004
    # trials -- 18% of the budget, 0.93 h. On by default because the screen only ever acts on
    # the compiler's own figure against the device's own limit, and returns "no opinion" for
    # every other outcome. Set false to restore the pre-screen behaviour for a comparison.
    compile_screen_enabled: bool = True


class V3SearchConfig(StrictConfig):
    """S1 / S1b: what the tuner is allowed to change about the SPACE it samples from.

    Both default OFF. Every stage of v3 needs its own control run -- the same task, the same
    budget, the switch flipped -- and a stage that cannot be turned off cannot be measured. That
    is not a style preference: S1 and S2 both change what the tuner and the agent see, so a run
    from before a stage landed is not comparable to one from after it, and the only honest
    comparison is two runs that differ in one switch.
    """

    # S1: express a compile-time-known infeasibility as a SHRUNKEN DOMAIN rather than sampling a
    # dead point and rejecting it. Measured waste it targets: 180 of 1004 trials (18%) on L3:43
    # were configurations that could not run and were knowable as such before any launch.
    #
    # The shrink must be driven by the existing compile-time truth (`_shared_memory_ok`), never by
    # a new hand-written formula. Agent-written shared-memory constraints were measured at a median
    # of 32% of the true limit, and L3:43's was true for all 36 configurations it saw -- it never
    # rejected anything. Truth comes from the compiler, not from an expression.
    declare_infeasible_out_of_space: bool = False

    # S1b: down-weight a categorical VALUE whose failures no partner can explain. The criterion
    # and every constant in it are measured; `tuning/deweight.py` carries the full derivation.
    # In short: evidence pooled on (candidate_id, knob, value) across that candidate's spaces --
    # never across candidates, never across runs -- fires at 7 failures with zero passes, retracts
    # permanently on the first pass, and down-weights to 1/4 rather than removing.
    #
    # Two earlier versions of this criterion were refused by measurement, and both are worth
    # keeping in view because they were each argued to be the safe one:
    #
    #   "retire a value after N total failures" -- at N=6 it retired 13 values on one box of which
    #   5 later succeeded (38.5%), PJ_BC=64 among them, which really passed 102 of 176 times.
    #   Failure is almost always CONDITIONAL while retirement is unconditional.
    #
    #   "unconditional + median-M sample sufficiency + a live control" -- my own replacement, and
    #   prospective replay measured it at 67.5% value-level mis-kill against the blacklist's 2.3%.
    #   median-M is adaptive, so early in a space it is tiny and fires before the evidence exists.
    #
    # What survived: the count floor was doing the work all along, and the pooling SCOPE decides
    # whether the evidence means anything. Pooling across a whole run pools across CANDIDATES,
    # which mixes evidence about different source code -- the root cause is the candidate's own
    # uncompensated `dot` -- and its apparent 249-trial saving rests on 4 rules, whose 0 mis-kills
    # carry a 95% upper bound of 52.7%. Per-candidate saves 206 from 33 rules, bound 8.7%, and is
    # the only scope whose floor is stable under leave-one-out ([7,7,7,7,7] against [7,7,7,6,7] and
    # [5,7,7,7,7]).
    deweight_unconditional_failures: bool = False


class V3DiagnosisConfig(StrictConfig):
    """S2 / S2b / S2d: what the agent is told about resources, and in what shape."""

    # S2: `label` is v2's behaviour -- one `kind` string per candidate, which measured 19 of 20
    # reports on L3:21 carrying the same label. `vector` emits one independent record per
    # dimension, and when several are binding it says so instead of choosing between them.
    #
    # The vector is written to events.jsonl either way, because recording costs nothing and is not
    # what carries risk. This switch decides only what reaches the PROMPT -- which is the thing
    # with an external counter-example (few-shot optimisation exemplars measurably LOWERED fast_1,
    # 10% to 6% on KernelBench L1), so it is the thing that needs a control run.
    mode: Literal["label", "vector"] = "label"

    # S2d: the agent states, per dimension, which way it expects a rewrite to move the resource
    # ("up"/"down"/"unchanged"/"unknown"), and afterwards the harness reconciles that against what
    # was measured AND against whether the movement bought any latency.
    #
    # The direction is never a number: change rates are task-specific and, measured three ways, not
    # derivable in advance -- no closed form for shared memory (0 of 96 exact), the map is not
    # separable (0 of 10 one-step deltas agreed), and even the SIGN is unreliable (13 non-monotone
    # slices, BK 16->32 dropping 58 registers and 32->64 adding 87). So the agent is asked only for
    # a direction, and accuracy comes from being held to account afterwards rather than from us
    # computing the rate for it.
    #
    # An expectation may never enter ranking, allocation, or acceptance. It has exactly two
    # outlets: the ledger, and the next round's prompt.
    expectation_ledger: bool = False

    # S2d(c) only becomes TESTABLE with this on. Rule 1 of `active_families` is unconditional
    # ("every family that has never had a rewrite round goes first"), and measured across every run
    # this project has made -- 9 of 9 families in finished runs plus both paired arms -- each family
    # received exactly ONE round, so `ledger_entries` was `[]` on every rewriter call ever made, in
    # both arms, regardless of `expectation_ledger`. The two arms were therefore IDENTICAL with
    # respect to S2d(c) and their latency difference is not evidence about it.
    #
    # With this on, ONE of the `max_families_active` slots may go to an already-reconciled family,
    # provided an unproven family still gets a slot in the same round. Off by default and
    # deliberately so: it changes the ORDER families are rewritten in, so a run with it on is not
    # comparable with the finished runs or either paired arm. It is an experiment arm, not a fix.
    reserve_round_for_reconciled: bool = False

    # S2b: the access-pattern coordinate (instruction-roofline "walls"), derived statically from
    # tile/stride configuration -- no counters, no run. Off until its positive control passes: at
    # least one hand-built kernel must land ON the 1/32 wall, or the derivation is just returning
    # good news. A probe with no failing control has already cost us five negative "results".
    access_pattern_walls: bool = False


class V3WallAttributionConfig(StrictConfig):
    """2e: attribute a shared-memory refusal to a single knob, by ablation at the optimum.

    The conclusion this produces already EXISTS as a field the analyst agent fills unchecked
    (`BottleneckReport.parameter_limits`, with `param` / `blocked_by` / `predicted_gain_pct`).
    Measured on box 2's two L3:43 runs: of 53 such claims across the six candidates that actually
    have a wall, the harness confirms 8 -- with the wrong resource named, walls claimed on knobs
    that have none, and `predicted_gain_pct` inverted in sign (+1.0% claimed where the measured tail
    is -41.1%). So this is not a new capability layered onto a working one; it replaces a guess.
    """

    # Find walls, probe them, journal `RESOURCE_WALL_ATTRIBUTED`. Nothing reads the result while
    # `in_prompt` is off, so this alone cannot change a decision, a ranking or a prompt.
    #
    # It is NOT free, which is why it is a switch rather than unconditional: the probes cost GPU
    # time and a run that spends it is not byte-comparable with one that does not. Measured though,
    # and small -- 18 variants in ONE worker process took 8.8 s on box 2, a marginal 0.49 s each,
    # because `make_compile_probe_job`'s `extra_kernel_src_paths` pays the process start once. At
    # three probed walls per candidate that is ~1.5 s against a 12 h clock. `probe_total_s` is
    # journalled so it can be subtracted rather than assumed.
    enabled: bool = False

    # Diagnostic depth, NOT a search-space restriction: nothing here removes, shrinks or reorders a
    # domain, and the tuner samples exactly what it sampled before. Same shape of cap as an
    # independent screen timeout, which was already established as a cost bound rather than a space
    # bound. Walls beyond the cap are counted in the event, so the number is never silently lost.
    max_probes_per_candidate: int = 8

    # How many of the candidate's fastest MEASURED configurations each ablation starts from.
    #
    # 1 by default, which reproduces the single-origin behaviour exactly -- probes cost GPU time, so
    # the default must leave a run comparable with the finished ones. 3 is the value to set for an
    # experiment.
    #
    # WHAT K>1 BUYS, and why it is not cosmetic. At K=1 two different facts produced byte-identical
    # records: "this wall holds only at that one point" and "this wall holds across the whole
    # high-performance region". The first may be a joint effect that a re-evaluation dissolves --
    # this project's re-evaluation gap is +-2-4% with an UNSTABLE SIGN, so the 2nd and 3rd fastest
    # configurations are not meaningfully worse than the 1st -- while the second is a rewrite brief.
    # The verdict becomes a count ("at 2 of the 3 fastest points"), and a wall that holds away from
    # theta* is no longer discarded because the single fastest point happened to fit.
    #
    # MEASURED points, deliberately not extrapolated ones. Choosing origins by "where the slope
    # predicts a win" and then using the probe to support that slope would be circular, and slope
    # extrapolation is exactly what has not been established here: the strongest saturation signal
    # the literature recommends read Spearman -0.11..+0.24 against remaining gain, below the
    # 0.43/0.52 incumbents.
    #
    # Cost is bounded by the batch, not by K: `_probe_walls` materializes every (wall, origin) pair
    # and screens them in ONE worker process, where the marginal cost was measured at 0.49 s
    # (18 variants in 8.8 s, against 16.7 s for a probe in its own process). K=3 with three walls is
    # ~4.5 s per candidate against a 12 h clock, and `probe_total_s` is journalled so it can be
    # subtracted rather than assumed.
    probe_top_k: int = 1

    # Repeat each ablation from the space's DEFAULT configuration as well as from the optimum.
    # ON by default, and the reason is measured: from the optimum 6 of 6 walls attribute to a single
    # knob, but from the default only 1 of 6 does. At the default every dimension sits at its
    # smallest, so enlarging one knob still fits; at the optimum the others are already large. The
    # wall's position therefore DEPENDS on the other knobs, and without this field a reader cannot
    # tell an intrinsic knob limit from a joint effect at one point. Doubling the probe count is
    # affordable exactly because the probes batch.
    probe_second_origin: bool = True

    # Put the attributed walls into the analyst/rewriter prompt. OFF, and it must stay off for any
    # run that is to be compared with an existing one: it changes what the agent sees. Every
    # sentence it emits is conditional on the optimum (see `wall_attribution.for_prompt`) because an
    # unconditional "BLOCK_M is capped by shared memory" would send the rewriter after a wall that
    # is not there at the point it rewrites from.
    in_prompt: bool = False


class V3SoftWallConfig(StrictConfig):
    """Item 2: the register-spill SOFT wall -- a knob whose range is clipped without being refused.

    The hard shared-memory wall is a REFUSAL: the configuration cannot launch and the screen records
    `infeasible_shared_memory`, which is `find_walls`' entire input. Spilling refuses nothing -- the
    configuration runs and is merely clipped, with live values pushed to local memory (~2 orders of
    magnitude slower than a register). There is no refused parameter set to read, so this needs a
    second criterion function rather than an argument on the first.

    WHY `n_spills` AND NOT `occupancy`. Both cleared the independence threshold (largest |rho| 0.497).
    A second, stricter test separated them over 2788 trials / 56 candidates on two card types: does the
    advice point where the measured optimum IS? `n_spills` winners sit at the BOTTOM of their own spill
    range on 56 of 56 candidates (median position 0.00), so "reduce spilling" never conflicts with the
    optimum. `occupancy` is PEAKED on 37 of 56 with the winner at a median position 0.33 and only 2 of
    56 at the top, so "raise occupancy" points AWAY from the measured optimum. Occupancy must not be
    re-proposed; its `limiter` field is used here only as the EXPLANATION of a spill wall.
    """

    # Find spill walls and journal `RESOURCE_SOFT_WALL`. Costs ZERO GPU -- `n_spills` is already in
    # every trial's profile, so unlike the hard wall there is no probe to pay for.
    #
    # Still a switch, for one reason only: it adds an event and (with `in_prompt`) changes what the
    # agent sees. It cannot change the tuning loop -- no configuration is refused, no sampling moves,
    # no trial budget changes, and Optuna receives exactly the states it received before. That is the
    # structural difference from S7, and it is why this needs no paired control arm.
    enabled: bool = False

    # Put the spill walls into the analyst/rewriter prompt. OFF, and must stay off for any run being
    # compared with an existing one. The text states in its first line that there was NO independent
    # probe confirmation -- the hard wall's attribution is re-checked by a second question to the
    # compiler (6 of 6 from the optimum); a soft wall is one observation of an already-measured field,
    # and no cheap probe exists because "would this spill" is not a yes/no the compiler answers apart
    # from compiling.
    in_prompt: bool = False

    # How many walls the prompt may carry. Measured tail gains span +1.5% to +81.7% (median +17.8%),
    # and the list is sorted by slope, so the cap keeps the lowest-value rows out of a prompt rather
    # than truncating arbitrarily. Not a cap on what is JOURNALLED: the event carries every wall, so
    # the cap can never hide a finding from the log.
    max_rows_in_prompt: int = 3


class V3OrderedCategoricalsConfig(StrictConfig):
    """S8 / item 3.1: tell TPE which knobs have an ORDER, and how far apart their values are.

    Without it, `suggest_categorical` makes `BLOCK_N in {16, 32, 64, 128}` four unrelated labels:
    learning that 64 is good changes the probability of drawing 128 by nothing. Measured consequence
    on the real corpus -- the highest value of a knob that has a wall was sampled at a mean normalised
    position of 0.52, i.e. the tuner RAN INTO the wall rather than walking toward it.

    The premise is measured rather than assumed, which is what separates this from the other
    candidate changes: mean |latency gap between ADJACENT values| over mean |gap between DISTANT
    values| has p50 = 0.735 < 1 on the real trials.
    """

    # OFF, and for the standard reason: it changes what the sampler draws, so a run with it on is not
    # comparable with the finished ones. At False the old code path is taken literally --
    # `distance_funcs` is never called and TPESampler gets the `categorical_distance_func=None` it
    # already got.
    #
    # THREE THINGS WERE MEASURED BEFORE THIS WAS WRITTEN
    # (`scripts/probes/is_categorical_distance_func_functional.py`, optuna 4.9.0, 8-rung ladder,
    #  +-16% noise matching this project's own per-trial sigma, 120 trials x 12 seeds):
    #   1. the underlying optuna argument is DEPRECATED in 4.9.0 (removal scheduled for 5.0.0) but
    #      still functional -- worth measuring, because an argument accepted and silently ignored
    #      would have produced a "treatment" arm byte-identical to the control;
    #   2. its CONTENT is read: the same kernel with a SCRAMBLED rung order loses 34.1 of 120
    #      near-optimum draws, 12 of 12 seeds. That scrambled arm is the control, NOT plain TPE: a
    #      CONSTANT distance function does not reproduce plain either (-22/600), because plain builds
    #      a count-based categorical distribution while distance mode builds a kernel over distances;
    #   3. against today's sampler it wins +4.5 near-best draws and 12.1% lower mean cost, 12 of 12
    #      seeds -- on a SYNTHETIC monotone landscape, which licenses implementing this and does NOT
    #      license claiming a speedup on the real 6-12-knob spaces.
    #
    # Version exposure, recorded rather than assumed: optuna removes the argument in 5.0.0.
    # `pyproject.toml` pins `optuna~=4.9`, which admits 4.x only, so 5.0.0 cannot arrive through a
    # resolve. If it ever does, the sampler raises on an unknown kwarg -- loudly, which is the right
    # failure -- rather than silently dropping the ordering.
    enabled: bool = False


class V3SlopeGuideConfig(StrictConfig):
    """S7 / item 3.2: recompute the walls DURING tuning and enqueue points toward the walled knob.

    THE STRUCTURAL PROBLEM IT ADDRESSES. 2e runs after tuning ends, so its slope reaches only the
    prompt. On the three-arm run all 80 trials were spent before a wall was found, and only 25% of
    families ever received wall text. S7 recomputes the SAME pure functions
    (`TuningStatsAnalyzer.analyze` + the wall finders, no GPU) every `recompute_every` finished trials
    and enqueues "the walled knob takes an undrawn value toward the wall, everything else at the current
    optimum".

    IT ONLY ADDS POINTS. No value is removed, no domain narrowed, no constraint added, and
    `trials_per_space` is unchanged: an enqueued trial is consumed by the same `ask()` and counts against
    the same budget. What changes is WHICH points get drawn inside that budget -- which is exactly why
    this needs a paired control arm, unlike item 2.

    THE FEASIBILITY MEASUREMENT, both directions, from `scripts/probes/s7_feasibility_replay.py`
    (prefixes of each candidate's real trial ORDER, the shipping finders on each prefix, per-choice
    medians rebuilt from the prefix so the replay cannot see what the sampler could not):
      FOR      a wall is available by the halfway point on 25 of 34 candidates (74%), median earliest
               prefix 0.38 -- there IS budget left to act on it.
      AGAINST  the knob walled early is still walled at the end on only 18 of 34 (53%): 12 vanish and
               4 move to a different knob.
    Both from the SOFT criterion; the hard one is unanswerable on this host (0 of 151 candidates carry a
    single `infeasible_shared_memory` record, because the local corpus predates the screen), so the
    earlier "wall by halfway with 40 trials left" figure stands unverified and the 12h pair re-measures
    it.

    THE OPEN PREMISE, unresolved and not resolvable by this module: that slope is a good allocation prior
    at all. Against remaining tuning gain, boundary saturation read Spearman -0.11..+0.24 (below the
    0.43/0.52 incumbents), and slope vs coverage is rho = -0.431 with 14 of 24 under-covered parameters
    already walled -- the naive "sample what has not been sampled" finds most walls without any slope.
    S7 may spend budget on high-slope-but-low-absolute-gain dimensions and come out SLOWER.

    THE PREDICTIONS, DECLARED BEFORE THE RUN so the outcome cannot be read either way afterwards:
      P1  `RESOURCE_WALL_ATTRIBUTED`'s first appearance moves earlier, normalised to tuning progress.
      P2  probe-worthy walls per candidate increase.
      P3  the share of families receiving wall text rises above 25%.
      P4  if P1-P3 hold and latency does NOT improve, "knowing about the wall earlier" is not the
          bottleneck and C2's problem is the REWRITE's conversion rate. That is a result, not a failure.

    WHAT THE SHIPPING CODE DID ON THE REAL CORPUS, which changes how P2/P3 read
    (`scripts/probes/s7_acceptance.py`, 19 L3 runs / 152 candidates / 790 recomputes; details in
    `docs/analysis-s7-acceptance-firing-rate.md`): it fires on 16 of 152 candidates (10.5%), enqueues 48
    points, fires EARLY (median 0.25 of the candidate's own sequence, so P1's precondition holds) on real
    slopes (median tail gain +34.8%) -- and declines 751 of 790 recomputes (95.1%) because there is NO
    ACTIONABLE WALL AT ALL. So S7 does not fix C2's coverage problem, it inherits it, and a P2/P3 failure
    means the criterion's applicability is binding rather than this mechanism's timing or dose.
    """

    # OFF. Unlike every other v3 switch this one changes the TRIAL SEQUENCE, so a run with it on cannot
    # be pooled with any finished run and needs a paired control arm. At False the tuner receives
    # `slope_guide=None` and takes the literal pre-S7 path -- no recompute, no enqueue, no event.
    enabled: bool = False

    # How many FINISHED trials between recomputes. Told, not asked: a wall is derived from measured
    # latencies, and with `constant_liar` there are asked-but-untold trials at any moment, so counting
    # asks would recompute against a stats table that has not moved.
    #
    # 10 against a 40-trial budget = 3 opportunities (at 10/20/30), which is the dose the feasibility
    # replay supports: the median earliest prefix holding a wall is 0.38, so the first recompute that
    # can see anything is the second one. Separate from `enabled` on purpose -- it is what distinguishes
    # "fired too late to matter" from "the signal is not useful" in a P4 reading.
    recompute_every: int = 10

    # How many points ONE recompute may enqueue. The dose, kept separate from the cadence for the same
    # P4 reason. 2 x 3 recomputes = at most 6 of 40 trials (15%) even if every recompute fires and every
    # suggestion survives dedup. The cap exists because 12 of 34 early walls VANISH by the end of
    # tuning: an uncapped mechanism would spend a large share of the budget on knobs the final
    # measurement does not support.
    max_enqueued_per_recompute: int = 2

    # Let the item-2 SPILL wall steer sampling too, not just the shared-memory wall. Separate switch,
    # and it must stay off unless `v3.soft_wall.enabled` is also on: a spill wall has no independent
    # probe confirmation (there is no cheap "would this spill" question apart from compiling), so
    # letting it move the sampler while item 2 is off would put an unconfirmed signal into the tuning
    # loop through a door nobody opened -- and in a run with both on, the two mechanisms' contributions
    # would be inseparable. Note it is the only criterion the local corpus can exercise at all, so a
    # run with this off is testing the hard wall alone.
    use_soft_wall: bool = False


class V3Config(StrictConfig):
    """The v3 stages, each behind its own switch, all off by default.

    Grouped rather than flat so that a stage's switches sit together and a YAML that sets one does
    not have to know the others exist. NOTE that `load_config` reads a single file with no base
    layer: an omitted key silently falls back to the default here, so THESE defaults are the
    production behaviour, not `configs/default.yaml`. That has bitten this project before -- an
    omitted `device:` block left every L3 agent being told its GPU was "unknown".
    """

    search: V3SearchConfig = V3SearchConfig()
    diagnosis: V3DiagnosisConfig = V3DiagnosisConfig()
    wall_attribution: V3WallAttributionConfig = V3WallAttributionConfig()
    soft_wall: V3SoftWallConfig = V3SoftWallConfig()
    ordered_categoricals: V3OrderedCategoricalsConfig = V3OrderedCategoricalsConfig()
    slope_guide: V3SlopeGuideConfig = V3SlopeGuideConfig()


class V4ConditionalScanConfig(StrictConfig):
    """v4.1: the conditional measurement layer (U/W probes + C/E four-slot scan).

    Spec `docs/implementation-conditional-scan-v4.1.md`, sign-off review
    `docs/review-implementation-conditional-scan-v4.1.md`. Replaces the MARGINAL
    gatekeepers (range-criterion walls + monotone filter over `latency_by_value`) with
    conditioned measurement: walls and slopes are read with every other knob frozen at the
    incumbent's partners. The action side (enqueue) was already conditioned; the defect this
    fixes was in the gatekeeping measurement (docs/next-round-changes.md §4.8).

    MUTUALLY EXCLUSIVE with the legacy consumers by protocol (v4.1 §8): an `active` run
    must have `v3.slope_guide.enabled=false` — both mechanisms enqueueing would be a double
    intervention no control arm can attribute. `load_config` enforces this.
    """

    # off = the literal v3 path (no probes, no scan, no events).
    # observe = probe layer runs and journals; scanner NEVER admits (zero latency trials).
    # active = full mechanism: probes + C4 sources + E actions + enqueue.
    mode: Literal["off", "observe", "active"] = "off"

    # Q = floor(f * trials_per_space). Ruling ③ keeps f = 0.1; changing it is a
    # preregistered dose decision, not a tuning knob.
    f_frac: float = 0.1

    # Probe batch cap (unique new points per batch) and per-space started-attempt cap.
    pcap: int = 48
    max_probe_attempts: int = 4

    # Cadence: evaluate ready work every N FINISHED trial records (failures and reused
    # count; internal PRUNED spins do not — the tuner's n_told is the clock).
    cadence_told: int = 10


class V4Config(StrictConfig):
    conditional_scan: V4ConditionalScanConfig = V4ConditionalScanConfig()


class UsageConfig(StrictConfig):
    mode: Literal["disabled", "observe_only"] = "disabled"
    path: Path | None = None


class ProjectDefaults(StrictConfig):
    """Reusable deployment settings for the optional plain-project entry."""
    devices: list[str] = Field(default_factory=list, description="Current-host GPU indices, UUIDs, auto or cpu; empty discovers all GPUs")
    lease_dir: Path = Path("~/.cache/opop/device-leases")
    tools: dict[str, str] = Field(default_factory=dict)
    profiling: dict[str, Any] = Field(default_factory=dict)
    prompt_versions: dict[Literal["project-intake", "project-evaluator", "project-readiness", "collection-planner", "selection", "candidate", "optimizer"], str] = Field(default_factory=dict)
    candidate_check: bool = False
    # v7 opt-in evaluator authoring check. When true, ordinary project-evaluator
    # preparation additionally receives a public evaluator-check command and an
    # additive contract as ordinary immutable inputs of the SAME agent session.
    # The command runs one real original-controls endpoint through the actual
    # LocalExecutor, the request's leased devices and
    # project.evaluation.worker_entry, and its result is evidence for that
    # session only: no publication, no regeneration loop, no collector, no new
    # role and no change to the independent original controls that preparation
    # still runs after generation. Default false keeps the exact previous input
    # set and behaviour; a disabled run never sees the command or the contract.
    evaluator_check: bool = False
    communication_evidence: Literal["structured", "raw"] = "structured"
    worker_timeout_s: float | None = 600.0
    # v7 joint optimization mode. "staged" (the default and the previous behaviour) keeps the
    # ordinary two-generation trial: a selection role fixes the editable closure, then a
    # candidate role implements inside it. "joint" is the opt-in architectural alternative:
    # ONE optimizer-role generation produces selection.json, candidate.py and proposal.json
    # together in a single session, and may query real leased execution through the public
    # optimizer-check command while authoring. Final bundle construction, the parameter
    # sampler, full quality checks and independent paired acceptance/publication are shared
    # with staged mode and unchanged; an authoring check never becomes acceptance.
    #
    # This is a testable hypothesis switch, not a promised speedup: joint mode changes WHO
    # chooses the scope and what evidence that choice can see, nothing about the frozen task.
    # Incompatible controls are rejected explicitly at trial entry rather than silently
    # rewritten (joint + the deterministic local_time selection control raises). Setting the
    # value back to "staged" -- the default -- plus the preserved pre-change source hashes
    # restores the exact previous behaviour with no joint code path reachable.
    optimization_mode: Literal["staged", "joint"] = "staged"
    # v7 opt-in same-session draft diagnostics for the joint optimizer. When
    # true, an ordinary joint trial additionally delivers a public
    # optimizer-diagnostics capability description and an additive contract as
    # ordinary immutable inputs of the SAME optimizer session (no extra agent).
    # The advertised command runs one original complete-quality evaluate
    # endpoint on the session's CURRENT saved selection/candidate/proposal
    # bytes and then, only if every expected rank completed, at most ONE
    # agent-selected existing resource diagnostic in a fresh worker. It is
    # authoring evidence only: never publication, current/discovery movement,
    # collection planning, parameter search, automatic repair or acceptance,
    # and the formal sampler/quality/paired acceptance path is unchanged.
    # Default false keeps the exact previous joint inputs and prompt; a
    # disabled run never sees the command or the contract, and replayed
    # generation snapshots keep the inputs captured with them.
    optimizer_diagnostics: bool = False
    # v7 opt-in execution policy contract. When true, ordinary intake must
    # structure a typed execution_policy for the four public PyTorch
    # algorithm-policy booleans (cuDNN deterministic, cuDNN benchmark,
    # deterministic algorithms, deterministic warn-only) from the source,
    # launch command and goal, frozen into the ProjectRequest before any
    # authoring, check or control runs. A request that carries the contract
    # gets real worker-scope application, boundary observation and entry-state
    # restoration in project.evaluation.worker_entry, and the additive
    # contract document reaches the same ordinary intake/evaluator/candidate/
    # joint-optimizer generations through their existing inputs and generation
    # snapshots. Default false keeps the exact previous inputs, prompts,
    # portable request bytes and behaviour; a request without the field is
    # unchanged even when the flag is on, and replayed snapshots keep only the
    # inputs captured with them.
    execution_policy_contract: bool = False
    # v7 opt-in same-optimizer lossless on-demand evidence access. When true,
    # a FRESH ordinary "optimizer" role delivery additionally moves ONLY the
    # explicit allowlist of complete read-only JSON evidence datasets
    # (groups, calls, per-call resources, communication ownership and full
    # observation datasets) from live sandbox inputs into the run's
    # content-addressed store, AFTER the existing structured/raw evidence
    # view has been applied, so raw mode never has withheld fields
    # reintroduced. The SAME single optimizer session instead receives an
    # additive catalog/contract input and a public read-only CPU query
    # command with a pinned catalog hash: deterministic pages, exact
    # group/call IDs and exact JSON pointers over the exact stored bytes,
    # with full-byte export. No dataset is pruned, ranked, selected,
    # summarized or altered; the request, source, adapter, schemas, search
    # policy/eligible IDs/installed bundles, checks, diagnostics
    # capabilities, selection/candidate outputs, previous failure feedback,
    # contracts, the complete overview/index and every quality/timing/
    # precision/acceptance rule stay ordinary unchanged inputs, and every
    # eligible group remains selectable. Default false keeps the exact
    # previous inputs and prompt for every role; the query is evidence
    # access only and never executes a workload, launches workers or becomes
    # acceptance, and replayed generation snapshots keep exactly the inputs
    # captured with them.
    optimizer_evidence_access: bool = False
    # v7 opt-in candidate target contract delivery. When true, the SAME staged
    # candidate or joint optimizer session additionally receives the additive
    # candidate-target-contract.md as an ordinary immutable input, with one
    # ordinary read instruction, before immutable generation capture. The
    # contract documents the explicit frozen rank-local replacement
    # declaration (BindingSession.install expected_calls), the additive
    # build-context fields (replacement_calls / replacement_targets) and the
    # pre-install exact-mapping validation the runtime now performs. This flag
    # governs authoring input/prompt delivery only: the runtime change is
    # additive (new optional keyword, new context keys, earlier validation of
    # the declaration the evaluator already derived) and is not byte-identical
    # to the old runtime when the flag is off. Default false adds no input and
    # no prompt text, every other role is unchanged, and replayed generation
    # snapshots keep exactly the inputs and prompt captured with them.
    candidate_target_contract: bool = False
    # v8 decoupled Pass-1/Pass-2 profiling & clean hardware-profile view.
    # Default false preserves exact v6/v7 inputs and behavior. When true:
    #   - Pass 1 (TorchDispatchMode) supplies structure/ownership only; hooked
    #     timing fields are stripped from agent-delivered groups/call-resources
    #     so profiler distortion cannot bias scope selection or attribution.
    #   - Pass 2 runs zero-Python-hook Nsys (with auto-probed 10 kHz GPU metrics
    #     when RmProfilingAdminOnly=0) and produces a <20 KB unit-normalized
    #     hardware-profile.json (7-dim Resource Balance & Slack Matrix, comm
    #     T_wire/T_exec/T_wait split, critical-path exposure, NCU summary).
    decoupled_profiling: bool = False
    # Bounded in-session draft diagnostic budget when optimizer_diagnostics=True.
    optimizer_diagnostics_budget: int = Field(default=2, ge=1, le=6)
    # v8 cross-round mechanism diversity & post-commit residual refresh.
    # Default false preserves legacy feedback routing.
    mechanism_ledger: bool = False
    # v8.1 controlled 2x2 (S x P) ablation delivery switch.
    # Default "none" preserves exact v8 behavior. When set to one of the four
    # ablation arms, all four arms share identical raw measurements, identical
    # fixed-partner performance slopes (dJ/dtheta), and identical 4-axis prompt,
    # toggling ONLY explicit slack summary (S) and paired resource slopes (P).
    ablation_arm: Literal[
        "none",
        "A_raw_perf_slopes",
        "B_slack_only",
        "C_resource_slopes_only",
        "D_slack_and_resource_slopes",
    ] = "none"
    # Restrict authoring optimizer-check modes (e.g. ["quality"] during controlled
    # ablation so arms cannot replace missing S/P with in-session timing probes).
    optimizer_check_modes: list[Literal["quality", "paired"]] = Field(default_factory=lambda: ["quality", "paired"])
    # When true, optimizer-check --mode quality verifies correctness/coverage only
    # and withholds timing/latency samples so ablation arms cannot probe timing in-session.
    optimizer_check_no_timing: bool = False
    # Optional path to a frozen parent fixed-partner probe table JSON so all 4
    # ablation arms start from byte-identical fixed-partner observations.
    parent_probe_observations_path: str | None = None
    # v8.4 opt-in exploratory microbenchmarking for the joint optimizer.
    # Default false preserves exact v8.3 prompts and sandbox instructions.
    # When true, the joint optimizer is explicitly permitted to author and run
    # bounded, timeout-protected GPU microbenchmarks under /tmp/kc_microbench/
    # to rapidly iterate on kernels/transports/precision before packaging into
    # selection.json + candidate.py + proposal.json for mandatory leased
    # optimizer-check and independent AB/BA acceptance.
    allow_exploratory_microbench: bool = False


class AppConfig(StrictConfig):
    project_defaults: ProjectDefaults = ProjectDefaults()
    usage: UsageConfig = UsageConfig()
    run: RunConfig = RunConfig()
    opencode: OpencodeConfig = OpencodeConfig()
    agents: AgentsConfig = AgentsConfig()
    budgets: BudgetConfig = BudgetConfig()
    evaluation: EvalConfig = EvalConfig()
    wsl: WslConfig = WslConfig()
    gpu: GpuConfig = GpuConfig()
    v3: V3Config = V3Config()
    v4: V4Config = V4Config()
    device: DeviceLimits = DeviceLimits()
    kernelbench_root: Path = Path("D:/Pyhon_projects/opop/KernelBench")


def _apply_override(data: dict[str, Any], dotted: str, value: str) -> None:
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    # YAML-parse the value so "8" -> int, "true" -> bool, etc.
    node[keys[-1]] = yaml.safe_load(value)


def load_config(path: Path | None = None, overrides: list[str] | None = None) -> AppConfig:
    data: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if loaded:
            data = loaded
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must be key.path=value, got: {ov}")
        key, _, value = ov.partition("=")
        _apply_override(data, key.strip(), value.strip())
    cfg = AppConfig.model_validate(data)
    # v4.1 §8: new and legacy enqueue consumers are mutually exclusive — both live would be
    # a double intervention no control arm can attribute. Refused HERE, loudly, because an
    # events-level check would only notice after 12 GPU-hours.
    if cfg.v4.conditional_scan.mode == "active" and cfg.v3.slope_guide.enabled:
        raise ValueError(
            "v4.conditional_scan.mode=active and v3.slope_guide.enabled=true are mutually "
            "exclusive (v4.1 §8: one enqueue consumer per run)")
    return cfg
