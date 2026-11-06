# Independent generic development: explicit sandbox input-directory creation

Implement one fresh capability using only the delivered supported current source,
generic evidence and fixed existing tests. This is issue-informed development,
not an unaided claim or a repair of any historical failed feature. The source
shows file-input methods create parents while writing a file; Sandbox has no
explicit method for preparing an input directory without writing a placeholder.
That capability difference is the sole motivation. Do not claim an actual past
incident, missing directory failure, security flaw, OOM, bottleneck or speed gain.

## Exact output and implementation boundary

Write exactly these four deliverables, in your own generation sandbox:

1. `src/kernel_optimizer/agents/sandbox.py`
2. `src/kernel_optimizer/agents/sandbox_input_directory_contract.md`
3. `tests/test_v7_sandbox_input_directory.py`
4. `change.json`

Start with the full delivered sandbox.py. Add ONLY one explicit instance method
`Sandbox.create_input_directory(self, rel: str) -> Path` and a narrow accurate
docstring/comment. Path is already imported; no import change is necessary.
The method must perform this sequence:

- Invoke the original `self._resolve(rel)` exactly once with the original rel.
- On that SAME resolved Path, call `mkdir(parents=True, exist_ok=True)` exactly
  once, with zero positional arguments and no other keywords (including mode).
- Ignore mkdir's return. Return that SAME Path object only after mkdir succeeds.

This is one framework-level delegation, not a promise of one underlying syscall:
Path.mkdir can create missing ancestors internally. Existing directories are
eligible; existing non-directory targets retain native mkdir error semantics.
An error from resolution prevents mkdir. An error from mkdir prevents return.
Actual exceptions and catchable BaseException propagate with their original
identity, preset cause and ordinary context. Do not catch, wrap, suppress,
retry, group exceptions, alter their attrs, log, or substitute another path.

Do not call write_input/write_input_exclusive/exists/list_outputs, inspect
mkdir's return, create a placeholder/file, precheck exists/is_dir/stat, invoke
extra resolve, normalize/stringify rel, alter mode/umask, chmod, unlink, delete,
replace, rename, copy, fsync, lock, create a temporary path, rollback or fallback.
No flag and no automatic call-site migration. ALL old definitions, signatures,
defaults, factories, permission configuration and responders remain LITERAL,
including accepted write_input_exclusive and the original _resolve. Do not
reformat old comments or line endings. No changes to runtime/wiring/worker,
existing tests, configs, model behavior, ledger, store, reference/snapshot infra,
used prompts or policies. Full source contains historical comments solely to
permit byte-preservation; they are not tasks or evidence for this new change.

Use ordinary str rel only; invent no unsupported-type guarantee. Existing
_resolve follows symlinks and rejects escapes as currently implemented; do not
invent a new symlink policy, security confinement or race-free guarantee. A
contained directory symlink can resolve to its target; dangling contained
targets and concurrent removal/replacement retain original resolution/mkdir
semantics. Parents can remain after a later failure; no rollback/transaction,
ownership claim, atomic snapshot, durability, power-loss or universal cleanup
promise. Reusing an existing directory does not prove exclusive ownership,
immutability or any provenance of its content. API return identity is only
within one call; separate calls need not return the identical Python object.
Default filesystem permissions remain subject to umask. No RSS/time bound,
Windows/security/performance/Agent-token/GPU whole-task benefit is established.

Official background, PARAPHRASE ONLY (already supplied; do not browse/probe):
https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.mkdir
parents=True creates missing ancestors; exist_ok=True tolerates an existing
directory, but does not turn an existing non-directory into a directory.
These are API semantics, not proof of syscall counts, concurrency or security.

## Generation is STATIC ONLY

During this generation, read only delivered inputs/task/evidence/environment
and your declared outputs. Do not read provider-config bodies (including your
own opencode.json), credentials/auth, histories, private snapshots, old sources,
closed artifacts or model data. No target API invocation, pytest/CLI, copied
mkdir/resolve behavior, pathlib/JSON/contextmanager/descriptor/filesystem
behavior experiments, framework or third-party imports (even __file__/signature
inspection), network, process/thread/lock worker, Torch/model/GPU/PG/profiler,
benchmark or child Agent. No source overlay/sys.path/sys.modules/__file__ hack.
No external or unrelated /tmp source copies. Do not create auxiliary checker,
patcher or assembly snippet files, including temporary ones or /dev/null probes.
In-memory source assembly and AST parse/compile WITHOUT execution are allowed;
do not py_compile/import generated code. Writing the four outputs is allowed.
Do not execute the tests or native child at generation time. The one outer
revision pytest invocation will execute them. Do not claim unrun checks passed.

## Fixed outer validation, no repair loop

The system made two small isolated source copies BEFORE generation. Once code
is returned, it runs the original six frozen files ONCE, and only if successful
runs the same six plus your new file ONCE, each with a 600s outer limit:
test_opencode_port_reservation, test_g18_cross_platform,
test_v6_provider_recovery, test_v6_usage, test_v6_generation_snapshot,
test_v6_worker_environment. Do not edit/select extra existing suites. Test
environments are isolated with CUDA hidden, normal revision root first, fresh
TMP/reference caches, shared artifact cache and feature flags unset. First
outer failure remains failed, preserved and unapplied. No autocorrection,
retry, post-test repair, extra arm or follow-up generation to make it green.

## In-process tests: actual new method with narrow owned doubles

Use the actual create_input_directory and only instance-owned resolution/Path
facades. No copied algorithm/AST exec/global stdlib patch/actual filesystem,
process, lock, network or GPU probes in unit cases. Do not exercise other
framework methods as additional experiments. Observe complete original rel
argument identity, resolve once before mkdir, exact zero args/two True kwargs,
same resolved target, same Path returned, and None/opaque mkdir return ignored
without truthiness/inspection. Model fresh/existing directory cases with these
narrow doubles without claiming real OS mkdir behavior. Preserve object attrs
and full event order/counts, not merely a final success boolean. Show resolution
failure prevents mkdir and mkdir failure prevents return; actual supplied
native-like FileExistsError/OSError and catchable BaseException preserve exact
instances plus separately saved preset cause and ordinary context. Include
error-handler context separately where applicable. Store the expected cause
BEFORE calling; comparing two aliases of the same mutated exception is not an
independent cause check. These doubles establish delegation, not syscalls,
concurrent ownership, security or arbitrary error-path coverage.

## Mandatory native test INSIDE the new pytest file

The new file itself MUST implement ONE fresh Linux CPU child performing EXACTLY
TWO actual create_input_directory calls, sequentially on one Sandbox and the
same relative path. This is a mandatory fixed scenario, not a future helper
responsibility. No other new real-FS/child/API experiment. Parent and child use
the supplied test Python, actual revision normal import root first and CUDA
hidden. Do not substitute _resolve, Path.mkdir, constructors or module paths.

Parent creates one fresh owned fixture root and an evidence directory OUTSIDE
that root. In the fixture root it writes a fixed small `kept.bin` sentinel
containing NUL, non-UTF8 bytes and UTF8 Unicode bytes using test-owned stdlib
setup. Target `inputs/nested` and its `inputs` parent are initially absent.
Capture the complete initial fixture inventory and exact sentinel bytes.
Parent must not invoke Sandbox or another framework API as an oracle.

Child constructs actual Sandbox(root) once. Call1 is exactly
create_input_directory('inputs/nested'). Count the attempt immediately before
the call. Record full concrete returned type/module/path, return presence,
original rel/root, all errors if any and the full fixture after this call. Both
new directories must exist and nested must be empty; kept.bin bytes remain
exact. Persist this call's initial outcome ONCE in its own partial finally,
BEFORE semantic assertions. Then validate it. Any failure in the first call,
recording or semantic checks stops the child BEFORE call2.

Call2 is the same actual method with the same rel on the same Sandbox. Its
purpose is to observe existing-directory behavior in this single fixed
scenario, not tuning/repetition/benchmark. Capture complete fixture inventory
before and after call2; directory/file bytes and lstat fields below must be
preserved. Persist call2 initial outcome ONCE in its own partial finally
BEFORE assertions. No third call, alternate path, collision arm, symlink/FIFO
probe, retry, cleanup/delete experiment, or old write/read/list API invocation.
Separate call return Paths may be distinct objects; do not demand cross-call
Python identity. Do not guess concrete Linux Path class by the abstract name.

Record FULL ordered owned-root/dir/file inventory, not only filenames or a
positive equality flag: relative paths, actual kind, lstat dev/inode/nlink/mode/
size/mtime_ns (exclude atime), and complete bytes in base64+hex+SHA for every
fixture file. Retain both before and after snapshots, including root directory
stats. First call is expected to change layout/root metadata; report that
honestly rather than asserting all stages identical. The second call's
before/after is the preservation comparison. Evidence files must not contaminate
the fixture inventory. All values and sentinel content are test-owned, never
provider/history/model data. This is sequential finite evidence, not a native
concurrent-winner, race-free or universal cleanup guarantee.

Persist child's actual sys.executable/sys.argv/PID/PPID/Python version/platform,
actual module __file__ and fullbytes SHA, actual import root, complete call args,
returned values/types and error class/module/message/structured args/cause/
context where present. No guessed module names or repr-only structured args.
State constructor calls separately from exactly two target attempts. Do not
import or call framework_source/LocalExecutor/worker/provenance/ledger/other
Sandbox APIs as additional experiments. No Tensorrefs/Torch/GPU/PG/network.

Parent independently captures COMPLETE ordered current package-relative .py/.md
source inventories BEFORE and AFTER the child, using relativepath UTF8 + NUL +
raw32byte SHA digest in sorted order for the aggregate. Store all entries with
sizes and SHA; do not label them lstat facts if you did not collect lstat. Hash
the actual src/kernel_optimizer tree, not an invented prefix. No source mutation.

Parent owns FILE stdout/stderr logs, script fullbytes/SHA, full launch argv/cwd
and allowlisted env. Its ownership try MUST start before the first log open,
cover both opens/rawFD-to-file handoff, Popen, and immediate PID recording.
Immediately after Popen returns, write actual proc.pid (CHILD PID, not os.getpid)
to a separate evidence file before a blocking wait. Child self-report or an
eventual parent JSON alone is insufficient. Record actual wait return/exit/reap
facts with bounded waits. Distinguish normal completion from emergency cleanup;
do not mark reaped=True without an observed return. If a fact is unavailable,
record unknown rather than fabricating it.

Use enclosing partial finally scopes in parent and child so setup/API/process/
observation failures preserve initial facts BEFORE semantic assertions. Keep
primary, report and cleanup failures separate; never overwrite an original
failure with a later positive summary. Initial outcomes should be written once
and kept immutable, verification in separate files. Report failure is a failed
test/nonzero child, not a suppressed warning followed by the next API call.
Use JSON-serializable full evidence (e.g. bytes explicitly encoded), not raw
opaque objects or only summaries. Log-close/record failures must not abandon
an owned child. Catch BaseException in test-owned cleanup as necessary, bound
every terminate-wait-kill-wait, preserve failed signals/waits independently;
formatting/report errors must not skip subsequent cleanup. Do not claim this
finite harness proves universal cleanup. Test has no blind retry.

All assertions must check actual persisted records, complete values and full
order/type/bytes evidence; source/controlflow is useful but not a substitute
for missing runtime facts. Persist all observations first, then semantic
assertions; a failed assertion must not erase the original record. Expected
values/layout are fixed literals, not another execution/copy of the method.
This native test is allowed only when the outer revision suite later runs.

## Contract and change description

Explain exact delegation, existing-directory/parent semantics, error identity,
return identity scope, no placeholder writes, no caller change, original
resolve/symlink/race behavior and partial-parent failure limitations. Keep
claims within source and finite tests. Do not claim all tests ran or passed
during generation. Do not overstate sequential repeat as concurrent safety.
`change.json` needs nonempty strings: summary, reasoning, compatibility, tests,
limitations, rollback. Rollback removes only this new method and its new
contract/test if applied, no edits to old methods/defaults/callers. The generated
revision remains isolated until separate semantic review; no production apply.
