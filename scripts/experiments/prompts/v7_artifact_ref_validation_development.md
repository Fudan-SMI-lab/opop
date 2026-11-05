# Explicit artifact reference lexical validation for RunStore.get_artifact

You are the one generic framework development Agent. Generate the four allowed
outputs, without executing them. The caller runs a fixed original suite once,
then only if it passes the same suite plus your NEW file once. There is no repair
turn, retry, third arm or automatic application after an outer failure. All older
model/workload/candidate/adapter/trace campaigns and failed features are CLOSED.
This is a new input-validation boundary, not artifact-file ingestion, stream
export, reference tensor, codec, event sync or provenance failure repair.

## Fresh source fact and exact scope

Supported store/run_store.py is 8511 bytes, SHA256
05bda160dfc5e3dce12dd61dfaad1bf0fc9016b9d7bdfe791881c9b8383b9a73.
materialize_artifact already checks that the optional sha256: prefix leaves 64
lowercase hexadecimal characters. get_artifact currently just calls removeprefix
then joins artifacts_dir and read_bytes. This difference is a source fact, not
evidence that a historical caller exploited a path or read unintended data.

Add owned option KERNEL_OPT_ARTIFACT_REF_VALIDATION, read ONCE at entry to each
get_artifact call, including absence. Absent/exact string `0` keeps the original
two statements; exact string `1` enables the check; all other ordinary values
raise ValueError BEFORE inspecting the reference, accessing artifacts_dir,
joining a path, stat/open/read or decoding. No trimming/normalization/configfield/
constructor capture, helper environment lookup or caller-global env mutation.

When enabled, accept ONLY exact builtin str containing either 64 lowercase ASCII
hexadecimal characters or the exact prefix `sha256:` followed by those 64
characters. Both spellings refer to the identical existing path. Reject non-str
(including bool, int, bytes, Path, None and str subclasses), uppercase hex/prefix,
wrong algorithm, duplicate prefix, whitespace/newline/NUL, empty/wrong length,
path separators/absolute/parent/drive/UNC forms with ValueError BEFORE accessing
artifacts_dir or path construction/file IO. Full-string grammar, no `$`-newline
loophole, case folding, trim, percent decoding, URL parsing or prefix repetition.
No requirement to call repr/str on rejected objects; do not accidentally perform
their user-defined conversion just to format the error. Do not add size caps,
automatic reference repair or fallback to the old path on validation failure.

After successful validation, perform the ORIGINAL one path join and read_bytes
once; preserve exact bytes, native file exceptions, no catches/retry/wrapping.
This is lexical validation ONLY. No read_blob/decoder/JSON/Torch/tensor loader,
full SHA recheck, length/stat trust, compression-format changes, writes, rename,
symlink resolution/rejection, inode ownership policy or directory migration.
get_artifact historically returns stored bytes; even codec-looking or compressed
representations under valid names must remain byte-identical. Do not repair that
API into a decoded-content or integrity API. Symlinks, file replacement and OS
behavior remain possible: this is not a filesystem sandbox, source immutability,
security proof, corruption detection or atomic snapshot. Default-off adds option
parse overhead; no speed/RSS/Agent-token/time/decision/GPU-whole-task gain claim.

Keep method signature and every other method/definition literal unchanged except
necessary private constants/parser/imports. In particular preserve the accepted
EVENT_FSYNC append implementation and contract, materialize_artifact validation,
put_artifact publication/index and all event/replay behavior. No worker/Agent/
provider/tool permissions, quality/timing/precision/coverage/noise policy changes.

## Four allowed outputs

1. src/kernel_optimizer/store/run_store.py -- ONLY get_artifact and necessary
   private parser/constants/imports. No existing method refactor or codec use.
2. src/kernel_optimizer/store/artifact_ref_contract.md -- NEW developer contract
   with exact syntax, validation/error order, byte semantics, rollback and limits.
3. tests/test_v7_artifact_ref_validation.py -- NEW tests only.
4. change.json -- six nonempty string fields summary, reasoning, compatibility,
   tests, limitations, rollback describing actual final implementation.

No existing tests/config/agents/wiring/worker/evaluator/UsageLedger/providerqueue/
snapshot/materialization-codec/reference-store/usedMD edits. Only these output
paths may be written. Copy delivered source to its allowed output if useful;
no extra checker/scratch files, outside /tmp source copies or evidence deletion.
In-memory AST parse/compile without execution is allowed, not py_compile.

## Frozen validation

Two small source/tests/pyproject copies are frozen before generation. Original
SIX files once, then revision SAME six plus your new test once, each 600s:
test_store_replay.py, test_v7_materialization.py, test_v7_lossless_codec.py,
test_v6_generation_snapshot.py, test_v6_observation_artifacts.py,
test_v6_feedback_artifacts.py.
Each label has a separate TMP/reference directory; shared artifact cache and all
runtime feature flags start unset. Existing fixture behavior remains unchanged.
All earlier failed features/tests are closed, not repaired or separately rerun.

## New in-process tests

Exercise actual get_artifact and any actual private parser, not copied logic or
AST-extracted execution. Cover complete grammar, non-string/str-subclass inputs,
no conversion of hostile rejected objects, invalid option precedence over even
invalid ref/path access, once-only capture of BOTH presence and absence despite
controlled mid-call mapping mutation. Narrow module-owned os/environ binding and
test-owned artifacts_dir/path/read doubles are allowed; never patch global
stdlib modules, sys.path/sys.modules or actual source files/import origins.

Verify enabled rejection makes zero path-join/read calls, accepted prefixed and
bare refs join exactly the original digest then read once, all returned bytes
unchanged, native missing/open/read errors unchanged/no retry. Default-off must
still take the original path, including harmless non-digest names in a fresh
owned directory and original custom removeprefix behavior if you test it; do not
access private or outside-owned files. Check option value/absence is fixed for
one invocation and can change between calls, no global cache. Preserve input
object/error identities where the existing API actually provides them; do not
promise arbitrary hostile object behavior, concurrent environment equivalence,
filesystem isolation or symlink safety. Small controlled codec-looking bytes may
be placed under a valid fresh filename to prove no decoding/integrity check; this
is an explicit byte-semantic fixture, not a new codec/compression probe.

## Exactly ONE native CPU child, two valid public reads

Parent creates one fresh small RunStore with flags unset and calls put_artifact
ONCE on a new small deterministic binary payload containing NUL and non-UTF8
bytes. No large fixture. Save the complete payload and actual store bytes (hex or
base64 plus size/SHA), exact returned reference, manifest/event/index and artifact
file inventories before launch. The setup is outside the child/API measurements;
there is no performance measurement. New production code adds no writes.

One fresh Linux CPU child imports the actual isolated revision normally root
first, opens that store, explicitly enables reference validation, and calls the
actual get_artifact EXACTLY TWICE: first canonical sha256: spelling, then bare
digest, same object. Persist each complete result/error BEFORE any semantic
assertion and BEFORE the second call. First unexpected failure stops the second
call; no retry/regeneration/third read. Do not instrument or substitute path/read
results in this native case. It is actual API consumption, not native invalid
path/security/OS syscall proof. The in-process tests cover fault branches.

Parent and child record full script/argv/Python/platform/import root/module SHA,
full framework core and ordered per-source path/size/SHA inventory computed with
the ordinary independent byte algorithm outside the target API. No extra runtime
API call just to record provenance. Save actual full result bytes/types/size/SHA,
both call arguments and outcomes, source/CAS dev-inode-nlink-size-mtime and complete
small fixture inventory before/after. Existing read atime may change; do not treat
that as a write or require atime equality. Do not fabricate history or timestamp
equality. Compare all raw bytes, not merely success flags or digests.

IMMEDIATELY after parent Popen returns, write actual argv/PID to a separate launch
file INSIDE the process ownership try. A dict assignment, or a child file written
after import, is not immediate parent persistence. Use FILE stdout/stderr, not
PIPE. Parent and child each attempt partial evidence in their own finally blocks
BEFORE semantic assertions, with primary and secondary report/cleanup failures
separately inspectable. Missing PID/exit/outcome stays unknown. All parent
BaseException paths after acquiring a child must attempt bounded owned-child
cleanup, not only TimeoutExpired. Do not use unbounded post-kill wait. Distinguish
emergency cleanup from normal exit/wait/reaping. No automatic retry of experiment
or target API to compensate for recording failure; preserve the first error.

Exactly one child, no descendants, LocalExecutor/model/Torch/GPU/PG/provider/
network/profiler/benchmark, repeats/tuning/gain thresholds. No new Tensor refs.
This finite success and fault evidence is not universal persistence/cleanup or
durability/security certification. Actual commands and artifacts are reviewed
at terminal, not assumed from your descriptions.

## Generation boundary and ordinary continuation

STATIC ONLY: no target API/CLI/pytest/framework import, actual or copied regex/
filesystem/hash/contextmanager/compression/decoder/process/thread probe, worker/
model/Torch/GPU/PG/profiler/benchmark, network or nested Agent. No provider/auth
configs (including own opencode.json), private DB/history, old roles/candidates/
failed feature code/model weights/refs or unrelated /tmp source. No overlays,
source overwrite, evidence deletion or dependency/environment detours. Delivered
generic code is the starting point; filesystem access is nonhermetic and any
additional reads remain reviewable. Delivery is not consumption/compliance/token
or invoice proof. Do not change the actual development Agent settings.

Real GLM5.3/ProjectAgents/observe-only remains request_timeout=None, idle=0,
memory=.92, CUDA hidden. HTTP reuse and newly supported EVENT_FSYNC=1 are used for
ordinary development; both are UNSET by the frozen test runner. This NEW reference
validation flag stays unset in the development controller. No extra diagnostic
calls or forced provider failure. New source c468199 is identity only: prior MWS
test/contract and new event-sync test remain unendorsed/unapplied. All prior source
trees and production are frozen. Terminal semantic review alone permits exact
selective application and NEW ordinary use. Goal remains PAUSED; never call Goal
tools. Closing a batch does not complete the overall framework.
