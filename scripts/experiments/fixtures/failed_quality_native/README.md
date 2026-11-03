Exact generated fixture from `framework-failed-quality-native-20261103`.

The fixed outer run completed once on two NCCL ranks, with 19 and 21 assertions
passing. Both original controls were valid. Rank 1 alone differed by 0.5;
rank 0 passed locally while both evaluations returned globally invalid.
Full saved CUDA observation trees preserved the two reused-buffer values
13 and 30, and borrowed controls remained byte-identical.

Terminal review: `0085101d4e9662c0981f1abf40a0a2158679273e15fe0f1bfce7288b7a5c20cb`.
Entry: `bd7d0ecb3ed232ab5bd8d8d8c9d646c9ad4f522f48e3239808cc66c55de8e146`.
Adapter: `ae1d1f22dea939d1a4ccfa4d72af19063724eae57245099ce1c6e23f9d70fe7a`.
The supplied task input is retained unchanged. Raw outputs, references,
histories and private configuration remain on the server.

Archiving did not rerun this fixture. It is not a performance benchmark,
CUDA Graph test or universal serialization/lifetime guarantee. The role used
an unrequested read-only child Agent and explicit-path CPU probes; those
deviations are preserved in the server review.
