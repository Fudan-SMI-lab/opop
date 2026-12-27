# InfraRSI run m1-ddp-gpt2-2gpu-optico-max-20261227-233729

Project **m1-ddp-gpt2-2gpu-optico-max** (2 GPU(s), 12 updates per run, timed updates 5-12 (the first 4 are warm-up)); loss tolerance **1.0%**.

## Recommendation

Use candidate **c4**: 0.1171 s per update vs 0.1302 s now (screen x1.112; fresh re-run x1.041).

| knob | now | recommended |
|---|---|---|
| bucket_cap_mb | 25 | 100 |
| gradient_as_bucket_view | False | True |
| static_graph | False | True |
| fused_adamw | False | True |
| torch_compile | False | True |
| compile_mode | default | reduce-overhead |
| nccl_buffsize | 4194304 | 2097152 |

Apply with `infrarsi apply /home/ubuntu/kc-runs/table4_optico_m1_max/m1-ddp-gpt2-2gpu-optico-max-20261227-233729`.

Where the time of an update goes in one profiled run of the reference configuration: compute 78 ms (59 %), comm 36 ms (27 %), optimizer 3 ms (2 %); not covered by the top-level phases: 16 ms.

Accounting (closed-form, +-25 %): about 8 GiB per GPU of 24 for the reference configuration.

Interconnect (node 0): intra pcie.

## Verifier

Speed is the only objective; every candidate is checked against the reference run.

| candidate | promotion item | status | detail |
|---|---|---|---|
| c4 | speed_reproduces | pass | re-run speedup x1.041 vs required > x1.038 (noise margin) |
| c4 | resume_continues | unchecked | no checkpoint commands configured (set checkpoint.save, checkpoint.resume and checkpoint.save_at in infrarsi.yaml) |
| c4 | eval_matches | unchecked | no eval command (or no checkpoint commands) configured (set verify.eval; it needs the checkpoint commands too) |
| c4 | user_tests | unchecked | no test commands in the manifest (set verify.tests) |

The fresh re-run must beat the reference by more than its noise margin (x1.038 for c4): twice the run-to-run noise (sigma_pair, measured or search.run_noise), else the spread of the reference's own updates.

Checklist items the signals could not check: same_data, same_model, grad_norm_within_tolerance. Expose them for a stronger verification: log them on each update's line, or call infrarsi.project.probe.Probe from the training loop.

## Search

Strategy `optico`: 10 full runs (10 valid, 0 aborted early as slower), 0 short/probe runs; stop: the budget of 10 full runs was used (budget:screens); proposals refused before any run: none.

| candidate | change | result | step time (s) | loss vs ref | failed checks |
|---|---|---|---|---|---|
| c0 | (the reference) | valid | 0.1302 | - | - |
| c1 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, static_graph False -> True, ... (1 more) | valid | 0.125 | +0.00 % | - |
| c2 | bucket_cap_mb 25 -> 50, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 8388608, static_graph False -> True, ... (1 more) | valid | 0.1275 | +0.00 % | - |
| c3 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, static_graph False -> True, torch_compile False -> True | valid | 0.1214 | +0.00 % | - |
| c4 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, static_graph False -> True, ... (1 more) | valid | 0.1171 | +0.00 % | - |
| c5 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, nccl_p2p_disable 0 -> 1, ... (2 more) | valid | 0.1245 | +0.00 % | - |
| c6 | bucket_cap_mb 25 -> 50, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, static_graph False -> True, ... (1 more) | valid | 0.1222 | +0.00 % | - |
| c7 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, nccl_buffsize 4194304 -> 2097152, static_graph False -> True, torch_compile False -> True | valid | 0.122 | +0.00 % | - |
| c8 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, static_graph False -> True, torch_compile False -> True | valid | 0.1216 | +0.00 % | - |
| c9 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, torch_compile False -> True | valid | 0.124 | +0.00 % | - |
| c10 | bucket_cap_mb 25 -> 100, fused_adamw False -> True, gradient_as_bucket_view False -> True, nccl_buffsize 4194304 -> 2097152, static_graph False -> True, torch_compile False -> True | valid | 0.1227 | +0.00 % | - |

LLM: 20 calls, 224,546 tokens; every prompt and answer is in llm_calls/ of the run directory.

## Cost

GPU-hours: reference 0.00511, search 0.0965, promotion 0.0158; LLM tokens 224546, USD not known (no llm.price for this model).

Break-even: the GPU-hours spent here are recovered after about 17,007 training updates (0.01309 s saved per update on 2 GPU(s)).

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
