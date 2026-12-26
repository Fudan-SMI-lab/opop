# InfraRSI run m1-ddp-gpt2-2gpu-20261226-103121

Project **m1-ddp-gpt2-2gpu** (2 GPU(s), 12 updates per run, timed updates 5-12 (the first 4 are warm-up)); loss tolerance **1.0%**.

## Recommendation

Use candidate **c5**: 0.1112 s per update vs 0.1162 s now (screen x1.045; fresh re-run x1.047).

| knob | now | recommended |
|---|---|---|
| bucket_cap_mb | 25 | 100 |

Apply with `infrarsi apply /home/ubuntu/kc-runs/table4_infrarsi_m1/m1-ddp-gpt2-2gpu-20261226-103121`.

Where the time of an update goes in one profiled run of the reference configuration: compute 78 ms (62 %), comm 30 ms (24 %), optimizer 3 ms (2 %); not covered by the top-level phases: 14 ms.
Tried on each phase class: unmapped: bucket_cap_mb=1 + static_graph=True + fused_adamw=True + nccl_p2p_disable=1 + nccl_buffsize=2097152 (x0.831), bucket_cap_mb=100 + nccl_p2p_disable=1 (x1.034), bucket_cap_mb=100 + nccl_buffsize=8388608 (x1.000), bucket_cap_mb=5 + nccl_p2p_disable=1 (x0.959), bucket_cap_mb=100 (x1.046), bucket_cap_mb=5 + torch_compile=True + compile_mode=reduce-overhead (x1.019).

Accounting (closed-form, +-25 %): about 8 GiB per GPU of 24 for the reference configuration.

Interconnect (node 0): intra pcie.

## Verifier

Speed is the only objective; every candidate is checked against the reference run.

| candidate | promotion item | status | detail |
|---|---|---|---|
| c5 | speed_reproduces | pass | re-run speedup x1.047 vs required > x1.037 (noise margin) |
| c5 | resume_continues | unchecked | no checkpoint commands configured (set checkpoint.save, checkpoint.resume and checkpoint.save_at in infrarsi.yaml) |
| c5 | eval_matches | unchecked | no eval command (or no checkpoint commands) configured (set verify.eval; it needs the checkpoint commands too) |
| c5 | user_tests | unchecked | no test commands in the manifest (set verify.tests) |

The fresh re-run must beat the reference by more than its noise margin (x1.037 for c5): twice the run-to-run noise (sigma_pair, measured or search.run_noise), else the spread of the reference's own updates.

Checklist items the signals could not check: same_data, same_model, grad_norm_within_tolerance. Expose them for a stronger verification: log them on each update's line, or call infrarsi.project.probe.Probe from the training loop.

## Search

Strategy `bcomp`: 10 full runs (8 valid, 2 aborted early as slower), 0 short/probe runs; stop: the budget of 10 full runs was used (budget:screens); proposals refused before any run: none.
Between-run noise (measured: 1 pair(s) of runs of one configuration, 9 split halves): sigma_pair 2.571 %; a single run resolves gains above 5.14 %.


| candidate | change | result | step time (s) | loss vs ref | failed checks |
|---|---|---|---|---|---|
| c0 | (the reference) | valid | 0.1162 | - | - |
| c1 | bucket_cap_mb 25 -> 1, fused_adamw False -> True, nccl_buffsize 4194304 -> 2097152, nccl_p2p_disable 0 -> 1, static_graph False -> True | aborted (slower) | 0.1427 | - | completes: exit code -15, 10/12 updates |
| c2 | bucket_cap_mb 25 -> 100, nccl_p2p_disable 0 -> 1 | valid | 0.1124 | +0.00 % | - |
| c3 | bucket_cap_mb 25 -> 100, nccl_buffsize 4194304 -> 8388608 | valid | 0.1163 | +0.00 % | - |
| c4 | bucket_cap_mb 25 -> 5, nccl_p2p_disable 0 -> 1 | aborted (slower) | 0.1213 | - | completes: exit code -15, 10/12 updates |
| c5 | bucket_cap_mb 25 -> 100 | valid | 0.1112 | +0.00 % | - |
| c6 | bucket_cap_mb 25 -> 5, compile_mode default -> reduce-overhead, torch_compile False -> True | valid | 0.114 | +0.00 % | - |
| c7 | bucket_cap_mb 25 -> 100, nccl_buffsize 4194304 -> 8388608, nccl_p2p_disable 0 -> 1, torch_compile False -> True | valid | 0.1169 | +0.00 % | - |
| c8 | bucket_cap_mb 25 -> 100, compile_mode default -> reduce-overhead | valid | 0.1196 | +0.00 % | - |
| c9 | gradient_as_bucket_view False -> True, nccl_p2p_disable 0 -> 1 | valid | 0.1171 | +0.00 % | - |
| c10 | bucket_cap_mb 25 -> 10, compile_mode default -> reduce-overhead, gradient_as_bucket_view False -> True, nccl_p2p_disable 0 -> 1, torch_compile False -> True | valid | 0.113 | +0.00 % | - |

## Code review

Before the search the model reviewed the mutable code: no usable answer, so the search showed the model the code. the reply was cut at the output limit (16000 tokens) before its JSON ended: a reasoning model's thinking counts: raise llm.max_tokens or limit its reasoning (llm.extra_body); the call's time budget (300 s, llm.timeout_s) ended the retries (transport error: TimeoutError: The read operation timed out)


LLM: 5 calls, 275,813 tokens; every prompt and answer is in llm_calls/ of the run directory.

5 of the 5 model calls failed, so the search went on without their proposals; the first error: the reply was cut at the output limit (8000 tokens) before its JSON ended: a reasoning model's thinking counts: raise llm.max_tokens or limit its reasoning (llm.extra_body); the call's time budget (300 s, llm.timeout_s) ended the retries (transport error: TimeoutError: The read operation timed out)

## Cost

GPU-hours: reference 0.00509, search 0.069, promotion 0.00968; LLM tokens 275813, USD not known (no llm.price for this model).

Break-even: the GPU-hours spent here are recovered after about 32,359 training updates (0.004957 s saved per update on 2 GPU(s)).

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
