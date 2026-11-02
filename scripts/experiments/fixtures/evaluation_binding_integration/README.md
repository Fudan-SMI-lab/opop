# Ordinary evaluator binding integration fixture

These three files are the exact GLM-generated sources executed once by
`v7_validate_evaluation_binding_integration.py` on 2026-11-02. They are retained
as an executable regression artifact, not a performance candidate or a model
adapter. The original execution and private histories remain on the server at
`framework-evaluation-binding-integration-20261103`.

The entry calls the real `evaluation.worker_entry` for controls and identity
evaluation, sequentially for legacy and scoped bindings. The original two-rank
NCCL endpoint passed 33 assertions per rank, complete continuous outputs,
negative controls, three binding sites and final default-process-group use.
It does not test CUDA Graph capture, nested activation, arbitrary concurrency,
all native finalizers or a performance gain. The reported 148 bytes describe
retained tensor state, not total process or GPU memory.

Keep the three files together and use the existing helper to declare any
future execution. The entry writes native evidence and overwrites the sandbox
`validation.json`; initial generated notes must be preserved separately.
Copying these files into the repository did not run another endpoint.

SHA-256 identities:

- `evaluation_binding_validation.py`: `d48e5329e09940ddcc8e3e96364c38fc918bed9e48d896272b37c2d56b6295ca`
- `adapter.py`: `d00be7e6c7cc1c69255c3611bd3237d3cd03aaa6fe96b7745684544b919453ac`
- `identity.py`: `27da411b823fc228c5a820e066b7841fbd26890f28cbaabf6eae6ec0117e40af`
