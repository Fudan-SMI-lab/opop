# InfraRSI run m1-ddp-gpt2-2gpu-bcomp-max-20261227-231411

Project **m1-ddp-gpt2-2gpu-bcomp-max** (2 GPU(s), 12 updates per run, timed updates 5-12 (the first 4 are warm-up)); loss tolerance **1.0%**.

## Recommendation

Use candidate **c1**: 0.1279 s per update vs 0.1347 s now (screen x1.053; fresh re-run x1.043).

| knob | now | recommended |
|---|---|---|
| bucket_cap_mb | 25 | 50 |
| gradient_as_bucket_view | False | True |
| static_graph | False | True |
| fused_adamw | False | True |
| torch_compile | False | True |
| compile_mode | default | reduce-overhead |
| nccl_buffsize | 4194304 | 8388608 |

Apply with `infrarsi apply /home/ubuntu/kc-runs/table4_infrarsi_m1_max/m1-ddp-gpt2-2gpu-bcomp-max-20261227-231411`.

Where the time of an update goes in one profiled run of the reference configuration: compute 89 ms (64 %), comm 34 ms (25 %), optimizer 3 ms (2 %); not covered by the top-level phases: 14 ms.
Tried on each phase class: unmapped: bucket_cap_mb=50 + gradient_as_bucket_view=True + static_graph=True + fused_adamw=True + torch_compile=True + compile_mode=reduce-overhead + nccl_buffsize=8388608 (x1.054), gradient_as_bucket_view=True + static_graph=True + fused_adamw=True + torch_compile=True + nccl_buffsize=8388608 (x1.010), bucket_cap_mb=1 + static_graph=True + fused_adamw=True + nccl_p2p_disable=1 + nccl_buffsize=2097152 (x0.995), bucket_cap_mb=5 + gradient_as_bucket_view=True + static_graph=True + fused_adamw=True + torch_compile=True + compile_mode=reduce-overhead + nccl_p2p_disable=1 + nccl_buffsize=8388608 (x0.995), bucket_cap_mb=10 + gradient_as_bucket_view=True + static_graph=True + fused_adamw=True + nccl_buffsize=8388608 (x1.021), review: train_step_mod.py: torch.compile is invoked with only the knob's mode ('reduce-overhead'/'default'), so inductor compiles the 88.8 ms compute phase with default kernel heuristics: no GEMM auto (x0.979).

Accounting (closed-form, +-25 %): about 8 GiB per GPU of 24 for the reference configuration.

Interconnect (node 0): intra pcie.

## Verifier

Speed is the only objective; every candidate is checked against the reference run.

| candidate | promotion item | status | detail |
|---|---|---|---|
| c1 | speed_reproduces | pass | re-run speedup x1.043 vs required > x1.029 (noise margin) |
| c1 | resume_continues | unchecked | no checkpoint commands configured (set checkpoint.save, checkpoint.resume and checkpoint.save_at in infrarsi.yaml) |
| c1 | eval_matches | unchecked | no eval command (or no checkpoint commands) configured (set verify.eval; it needs the checkpoint commands too) |
| c1 | user_tests | unchecked | no test commands in the manifest (set verify.tests) |

The fresh re-run must beat the reference by more than its noise margin (x1.029 for c1): twice the run-to-run noise (sigma_pair, measured or search.run_noise), else the spread of the reference's own updates.

Checklist items the signals could not check: same_data, same_model, grad_norm_within_tolerance. Expose them for a stronger verification: log them on each update's line, or call infrarsi.project.probe.Probe from the training loop.

## Search

Strategy `bcomp`: 10 full runs (6 valid, 4 aborted early as slower), 6 short/probe runs; stop: the budget of 10 full runs was used (budget:screens); proposals refused before any run: none.
Between-run noise (measured: 0 pair(s) of runs of one configuration, 8 split halves): sigma_pair 1.386 %; a single run resolves gains above 2.77 %.

Incumbent re-run: after c3 and c4 were aborted at the same speed (0.1353 s, 0.1353 s) against c1's screen (0.1279 s), c1 was run again: 0.1302 s (+1.8 %, within the noise), so its screen stands.


| candidate | change | result | step time (s) | loss vs ref | failed checks |
|---|---|---|---|---|---|
| c0 | (the reference) | valid | 0.1347 | - | - |
| c1 | bucket_cap_mb 25 -> 50, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, static_graph False -> True, ... (1 more) | valid | 0.1279 | +0.00 % | - |
| c2 | fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, static_graph False -> True, torch_compile False -> True | aborted (slower) | 0.1333 | - | completes: exit code -15, 10/12 updates |
| c3 | bucket_cap_mb 25 -> 1, fused_adamw False -> True, nccl_buffsize 4194304 -> 2097152, nccl_p2p_disable 0 -> 1, static_graph False -> True | aborted (slower) | 0.1353 | - | completes: exit code -15, 10/12 updates |
| c4 | bucket_cap_mb 25 -> 5, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, nccl_p2p_disable 0 -> 1, ... (2 more) | aborted (slower) | 0.1353 | - | completes: exit code -15, 10/12 updates |
| c5 | bucket_cap_mb 25 -> 10, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, static_graph False -> True | valid | 0.132 | +0.00 % | - |
| c6 | on c1: patch of train_step_mod.py | valid | 0.1307 | +0.00 % | - |
| c7 | on c1: patch of train_step_mod.py | valid | 0.1288 | +0.00 % | - |
| c8 | on c1: patch of train_step_mod.py | valid | 0.1303 | +0.00 % | - |
| c9 | on c1: patch of train_step_mod.py | aborted (slower) | 0.1553 | - | completes: exit code -15, 10/12 updates |
| c10 | on c1: patch of train_step_mod.py | valid | 0.1301 | +0.00 % | - |

Proposed but not measured in this search - queued on the final incumbent when the budget ended: compiled autograd: compile the backward pass including DDP reducer hooks instead of eager autograd dispatch (predicted +1.2 %).

## Code review

Before the search the model reviewed the mutable code: code changes worth a test run. The reference is already strongly tuned (compile=reduce-overhead, static_graph, gradient_as_bucket_view, fused AdamW, large NCCL buffers), and the comm phase (24.6%) is governed by knobs the search already sweeps (bucket_cap_mb, gradient_as_bucket_view, nccl_p2p_disable, nccl_buffsize), so no patch targets comm volume. Two code-only costs remain in train_step_mod.py. (1) The dominant compute phase (88.8 ms, 63.5%, ~13.5 effective TFLOPS for ~1.2 TFLOP/update) runs on inductor's default kernel selection: the code calls torch.compile with only the knob's mode, so GEMM autotuning and coordinate-d

| file | finding | knob that reaches it | patch |
|---|---|---|---|
| train_step_mod.py | torch.compile is invoked with only the knob's mode ('reduce-overhead'/'default'), so inductor compiles the 88.8 ms compute phase with default kernel heuristics: | code only | queued |
| train_step_mod.py | train_step hardcodes optimizer.zero_grad(set_to_none=True). With gradient_as_bucket_view=true (the reference's DDP setting) this destroys the bucket views every | gradient_as_bucket_view | - |

LLM: 5 calls, 221,851 tokens; every prompt and answer is in llm_calls/ of the run directory.

1 of the 5 model calls failed, so the search went on without their proposals; the first error: the reply was cut at the output limit (65536 tokens) before its JSON ended; no larger limit is left (llm.max_tokens 65536, the token or USD allowance): a reasoning model's thinking counts: raise llm.max_tokens or limit its reasoning (llm.extra_body)

## Cost

GPU-hours: reference 0.00544, search 0.178, promotion 0.014; LLM tokens 221851, USD not known (no llm.price for this model).

Break-even: the GPU-hours spent here are recovered after about 54,075 training updates (0.006771 s saved per update on 2 GPU(s)).

## How to read this report

- **c0** is the reference run (your current configuration); c1, c2, ... are the changes the search proposed (the result column says which ran), "on c4" = applied on top of candidate c4.
- **screen**: one full-length run of a candidate during the search; **fresh re-run**: the back-to-back re-run of the winner and of the reference at promotion (a rescore in run.log, which also names a confirmation repeat during the search).
- **timed updates**: the updates whose time is measured; the ones before are warm-up (compilation, caches, allocator).
- **promotion items**: speed_reproduces (the fresh re-run keeps the speed-up beyond the noise margin), resume_continues (a save and resume continues the loss), eval_matches (verify.eval agrees on the two checkpoints), user_tests (verify.tests pass); an item whose manifest keys are not set stays unchecked.
- **loss vs ref**: how far the candidate's loss was from the reference's on its full-length run (+: above it), as the loss check measured it - the window mean, or the worst update when the data order is proven - and compared it with the tolerance; "-": not measured (the reference itself, a candidate that did not run all its updates, a loss the check could not compare).
- **checks**: completes (every update ran and the job exited 0, or stopped where the run planned), no_errors (no NaN/Inf, OOM or traceback in the log; a collective error only after the last update is let through), memory_cap, same_workload (tokens / samples per update), same_data (the same batches: needs a data digest), optimizer_steps (the optimizer-step counter the job logs agrees with the reference's; unchecked without one), same_model (parameter count or digest), frozen_files, loss_within_tolerance, grad_norm_within_tolerance, timing_consistent (InfraRSI's clock agrees with the logged step time).
- **sigma_pair**: how much the step times of two runs of one configuration differ (from repeats and the two halves of runs); a single run resolves gains above twice that.
- **covered / null / partial / none**: what earlier measurements (experience packs) say about a knob: measured in an environment like this one / measured there, effect within the noise / measured elsewhere, only together with other changes or with conflicting results (a sign only) / nothing. Experience only orders the search.
- **GPU-hours**: the job's GPUs times the wall time of its runs (also for a job that runs on CPUs).
