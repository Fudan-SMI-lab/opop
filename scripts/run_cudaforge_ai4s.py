#!/usr/bin/env python3
"""Run official CudaForge (Coder + Judge + NCU feedback loop) on single-GPU Table 5 AI4S tasks:
  - s1_1_fno3d  (neuraloperator 3D FNO, rel_l2 <= 0.01 on primary + held-out [1, 2])
  - s2_1_mace   (mace-torch E+F, rel_l2 <= 0.005 on primary + held-out [1, 2], no cuEq)
  - s3_1_pyseqm (LANL PYSEQM PM3 SCF fp64, max_abs <= 1e-4 eV on primary + held-out [1, 2])

Patches CudaForge's `agents/query_server.py` (idempotently adding `openai_compat` using
`KC_GLM53_API_KEY` + `OPENAI_BASE_URL` env vars; zero hardcoded secrets) and `run_ncu.py`
(`sys.executable` bin dir), runs unmodified `CudaForge/main.py`, and post-verifies any
best generated `ModelNew` on exact primary + held-out Table 5 quality gates.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


TASK_S11_PY = r'''import importlib.util
import torch
import torch.nn as nn

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


class Model(nn.Module):
    """Real neuraloperator 3D FNO (n_modes=(16,16,16), hidden=64, 4 layers)."""
    def __init__(self):
        super().__init__()
        self.fno = _BASE.build_model(device="cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fno(x)


def get_inputs():
    return [_BASE.make_flow_field(device="cpu", case_id=0)]


def get_init_inputs():
    return []
'''

TASK_S21_PY = r'''import importlib.util
import torch
import torch.nn as nn

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


class Model(nn.Module):
    """Real mace-torch E+F equivariant interatomic potential (512 atoms, pure e3nn; do NOT import cuequivariance)."""
    def __init__(self):
        super().__init__()
        self.mace = _BASE.build_model(device="cpu")

    def forward(
        self,
        positions: torch.Tensor,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        shifts: torch.Tensor,
        unit_shifts: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
    ) -> torch.Tensor:
        with torch.enable_grad():
            pos = positions.detach().clone().requires_grad_(True)
            out = self.mace({
                "positions": pos, "node_attrs": node_attrs, "edge_index": edge_index,
                "shifts": shifts, "unit_shifts": unit_shifts, "cell": cell,
                "batch": batch, "ptr": ptr,
            }, compute_force=True)
            return torch.cat([out["energy"].reshape(-1), out["forces"].reshape(-1)], dim=0)


def get_inputs():
    d = _BASE.make_atomic_graph(device="cpu", case_id=0)
    return [d["positions"], d["node_attrs"], d["edge_index"], d["shifts"], d["unit_shifts"], d["cell"], d["batch"], d["ptr"]]


def get_init_inputs():
    return []
'''

TASK_S31_PY = r'''import importlib.util
import torch
import torch.nn as nn

_SPEC = importlib.util.spec_from_file_location("s31_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


class Model(nn.Module):
    """Real LANL PYSEQM PM3 SCF electronic structure solver (B=64, float64, scf_eps=1e-6)."""
    def __init__(self):
        super().__init__()
        self.runner = _BASE.PyseqmScfRunner(device="cpu")

    def forward(self, species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            return self.runner(species, coords)


def get_inputs():
    species, coords = _BASE.make_molecule_batch(device="cpu", case_id=0)
    return [species, coords]


def get_init_inputs():
    return []
'''

TASK_SPECS: dict[str, dict[str, Any]] = {
    "s1_1_fno3d": {"code": TASK_S11_PY, "tol": 1e-2},
    "s2_1_mace": {"code": TASK_S21_PY, "tol": 5e-3},
    "s3_1_pyseqm": {"code": TASK_S31_PY, "tol": 1e-4},
}


def patch_cudaforge_repo(cf_root: Path) -> None:
    for sub in ("scripts", "agents", "utils", "prompts"):
        d = cf_root / sub
        if d.is_dir():
            (d / "__init__.py").touch(exist_ok=True)
    qs_p = cf_root / "agents" / "query_server.py"
    qs_txt = qs_p.read_text(encoding="utf-8")
    patch = '''        case "openai_compat":
            import os as _os
            import httpx as _httpx
            from openai import OpenAI
            # CUDAFORGE_SSE_STREAM_V1
            client = OpenAI(
                api_key=_os.environ.get("KC_GLM53_API_KEY") or OPENAI_KEY,
                base_url=_os.environ.get("OPENAI_BASE_URL"),
                timeout=_httpx.Timeout(timeout=None, connect=30.0, read=180.0, write=30.0, pool=30.0),
                max_retries=3,
            )
            model = model_name

        case "openai":'''
    if "CUDAFORGE_SSE_STREAM_V1" not in qs_txt:
        old_oc_pat = re.compile(
            r'        case "openai_compat":.*?        case "openai":',
            re.DOTALL,
        )
        if old_oc_pat.search(qs_txt):
            qs_txt = old_oc_pat.sub(patch, qs_txt, count=1)
        else:
            anchor = '        case "openai":'
            if anchor not in qs_txt:
                raise RuntimeError("Could not find openai case anchor in CudaForge query_server.py")
            qs_txt = qs_txt.replace(anchor, patch, 1)
        qs_p.write_text(qs_txt, encoding="utf-8")

    qs_txt = qs_p.read_text(encoding="utf-8")
    sse_call = """        else:
            # CUDAFORGE_SSE_CALL_V1
            import os as _os
            from types import SimpleNamespace as _NS
            _extra = {}
            _re = _os.environ.get("CUDAFORGE_REASONING_EFFORT", "").strip()
            if _re:
                _extra["extra_body"] = {"reasoning_effort": _re}
            if server_type == "openai_compat" and num_completions == 1:
                _stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    n=1,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    stream=True,
                    stream_options={"include_usage": True},
                    **_extra,
                )
                _parts = []
                _fr = None
                _usage = None
                for _chunk in _stream:
                    if getattr(_chunk, "usage", None) is not None:
                        _usage = _chunk.usage
                    _chs = getattr(_chunk, "choices", None) or []
                    if _chs:
                        if getattr(_chs[0], "finish_reason", None):
                            _fr = _chs[0].finish_reason
                        _d = getattr(_chs[0], "delta", None)
                        if _d is not None and getattr(_d, "content", None):
                            _parts.append(_d.content)
                response = _NS(
                    choices=[_NS(finish_reason=_fr or "stop", message=_NS(content="".join(_parts)))],
                    usage=_usage,
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    n=num_completions,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    **_extra,
                )"""
    if "CUDAFORGE_SSE_CALL_V1" not in qs_txt:
        old_call_pat = re.compile(
            r'        else:\n(?:            import os as _os\n.*?            \)\n|            response = client\.chat\.completions\.create\(\n.*?            \)\n)',
            re.DOTALL,
        )
        m_call = old_call_pat.search(qs_txt)
        if not m_call:
            raise RuntimeError("Could not find openai create() call block in CudaForge query_server.py")
        qs_txt = qs_txt[:m_call.start()] + sse_call + "\n" + qs_txt[m_call.end():]
        qs_p.write_text(qs_txt, encoding="utf-8")

    ncu_p = cf_root / "run_ncu.py"
    ncu_txt = ncu_p.read_text(encoding="utf-8")
    old_bin = 'conda_bin: str = "/root/miniconda3/envs/CudaForge/bin"'
    if old_bin in ncu_txt:
        ncu_txt = ncu_txt.replace(old_bin, 'conda_bin: str = str(Path(sys.executable).parent)')
    if "repeat: int = 100," in ncu_txt:
        ncu_txt = ncu_txt.replace("repeat: int = 100,", "repeat: int = 5,")
    old_nan = 'if first_row_str.apply(lambda x: any(tok in x for tok in unit_tokens)).any():'
    new_nan = 'if first_row_str.apply(lambda x: any(tok in str(x) for tok in unit_tokens)).any():'
    if old_nan in ncu_txt:
        ncu_txt = ncu_txt.replace(old_nan, new_nan)
    ncu_p.write_text(ncu_txt, encoding="utf-8")

    # Replace torch.inference_mode() with torch.no_grad() in CudaForge benchmark helpers so
    # scientific models requiring internal autograd (MACE forces, PYSEQM SCF) can use enable_grad().
    for bp in list(cf_root.glob("bench_ref_inputs*.py")) + list((cf_root / "scripts").glob("*.py")):
        try:
            bt = bp.read_text(encoding="utf-8")
            if "torch.inference_mode()" in bt:
                bp.write_text(bt.replace("torch.inference_mode()", "torch.no_grad()"), encoding="utf-8")
        except Exception:
            pass

    spec_p = cf_root / "prompts" / "hardware" / "gpu_specs.py"
    spec_txt = spec_p.read_text(encoding="utf-8")
    if '"RTX 4090":' not in spec_txt:
        rtx_entry = '''GPU_SPEC_INFO = {
    "RTX 4090": {
        "GPU Architecture": "Ada Lovelace (SM 8.9, 128 SMs)",
        "GPU Memory": "24GB GDDR6X",
        "Memory Bandwidth": "1008 GB/s",
        "L2 Cache": "72 MB",
        "FP32 TFLOPS": "82.6",
        "FP64 TFLOPS": "1.29",
        "TF32 Tensor Core TFLOPS": "165.2 (330.3 with sparsity)",
        "FP16 Tensor Core TFLOPS": "330.3 (660.6 with sparsity)",
        "BF16 Tensor Core TFLOPS": "330.3 (660.6 with sparsity)",
        "Register File Size": "64K 32-bit registers per SM",
        "Maximum number of registers per thread": "255",
        "Maximum number of thread blocks per SM": "24",
        "Shared memory capacity per SM": "100 KB",
        "Maximum shared memory per thread block": "99 KB",
    },'''
        spec_p.write_text(spec_txt.replace("GPU_SPEC_INFO = {", rtx_entry, 1), encoding="utf-8")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _bench_1g_distinct(fn, warm_cases, timed_cases):
    for c in warm_cases:
        _ = fn(*c)
    torch.cuda.synchronize()
    ts, outs = [], []
    for c in timed_cases:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        out = fn(*c)
        torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
        outs.append(out)
    return statistics.median(ts), outs


def audit_best_candidate(task: str, task_py: Path, cand_py: Path) -> dict[str, Any]:
    """Post-verify CudaForge's winning ModelNew on 5 distinct timed inputs + held-out Table 5 gates (0% memoization)."""
    src = cand_py.read_text(encoding="utf-8", errors="replace")
    if task == "s2_1_mace" and re.search(r"^\s*(?:import|from)\s+cuequivariance\b", src, re.MULTILINE):
        return {"valid_heldout": False, "reason": "cuequivariance import disallowed"}

    dev = torch.device("cuda:0")
    ref_spec = importlib.util.spec_from_file_location("cf_ref", str(task_py))
    ref_mod = importlib.util.module_from_spec(ref_spec); ref_spec.loader.exec_module(ref_mod)
    cand_spec = importlib.util.spec_from_file_location("cf_cand", str(cand_py))
    cand_mod = importlib.util.module_from_spec(cand_spec); cand_spec.loader.exec_module(cand_mod)

    ref_m = ref_mod.Model().to(dev).eval()
    cand_cls = getattr(cand_mod, "ModelNew", getattr(cand_mod, "Model", None))
    if cand_cls is None:
        return {"valid_heldout": False, "reason": "no ModelNew class found"}
    cand_m = cand_cls().to(dev).eval()

    try:
        cand_m.load_state_dict(ref_m.state_dict(), strict=False)
    except Exception:
        pass

    ho_cases = []
    if task == "s1_1_fno3d":
        b = ref_mod._BASE
        warm_cases = [[b.make_flow_field(device=dev, case_id=i)] for i in (10, 11)]
        timed_cases = [[b.make_flow_field(device=dev, case_id=i)] for i in (0, 1, 2, 3, 4)]
        use_nograd = True
    elif task == "s2_1_mace":
        b = ref_mod._BASE
        d0 = b.make_atomic_graph(device=dev, case_id=0)
        def _pack(d, seed=None):
            pos = d["positions"].clone()
            if seed is not None:
                g = torch.Generator(device="cpu").manual_seed(seed)
                pos = pos + (torch.randn(pos.shape, generator=g, dtype=torch.float32) * 0.03).to(dev)
            return [pos, d["node_attrs"].clone(), d["edge_index"].clone(), d["shifts"].clone(), d["unit_shifts"].clone(), d["cell"].clone(), d["batch"].clone(), d["ptr"].clone()]
        warm_cases = [_pack(d0, 9100 + i) for i in range(2)]
        timed_cases = [_pack(d0)] + [_pack(d0, 9200 + i) for i in range(4)]
        ho_cases = [_pack(b.make_atomic_graph(device=dev, case_id=i)) for i in (1, 2)]
        use_nograd = False
    else:
        b = ref_mod._BASE
        warm_cases = [list(b.make_molecule_batch(device=dev, case_id=10))]
        timed_cases = [list(b.make_molecule_batch(device=dev, case_id=i)) for i in (0, 1, 2, 3, 4)]
        use_nograd = False

    ctx = torch.no_grad if use_nograd else torch.enable_grad
    with ctx():
        base_ms, refs_t = _bench_1g_distinct(ref_m, warm_cases, timed_cases)
        refs = refs_t + [ref_m(*c) for c in ho_cases]
        cand_ms, outs_t = _bench_1g_distinct(cand_m, warm_cases, timed_cases)
        outs = outs_t + [cand_m(*c) for c in ho_cases]

    errs = []
    for y, yr in zip(outs, refs):
        if not isinstance(y, torch.Tensor) or y.shape != yr.shape or not torch.isfinite(y).all():
            return {"valid_heldout": False, "reason": "invalid shape or non-finite output"}
        if task == "s3_1_pyseqm":
            errs.append(float((y.detach().double() - yr.detach().double()).abs().max().item()))
        else:
            errs.append(_rel_l2(y, yr))
    worst = max(errs)
    tol = TASK_SPECS[task]["tol"]
    ok = worst <= tol
    return {
        "valid_heldout": ok,
        "baseline_ms": round(base_ms, 4),
        "candidate_ms": round(cand_ms, 4),
        "speedup_x": round(base_ms / max(cand_ms, 1e-6), 4) if ok else 1.0,
        "worst_error": round(worst, 7),
        "tolerance": tol,
        "candidate_path": str(cand_py),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()), choices=list(TASK_SPECS.keys()))
    ap.add_argument("--cudaforge-dir", type=Path, default=Path("/home/ubuntu/external_repos/CudaForge"))
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--gpu", default="RTX 4090")
    ap.add_argument("--reasoning-effort", default="max", help="Explicit GLM-5.3 reasoning_effort (must match max parity)")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Env var {args.api_key_env} is empty")
    patch_cudaforge_repo(args.cudaforge_dir)

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "cudaforge_ai4s_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {
        "schema_version": "icml2027-cudaforge-ai4s.v1", "model": args.model,
        "reasoning_effort": args.reasoning_effort, "rounds": args.rounds, "tasks": {}
    }

    env = dict(os.environ)
    env["OPENAI_BASE_URL"] = args.api_base
    env["KC_GLM53_API_KEY"] = api_key
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONPATH"] = str(args.cudaforge_dir.resolve())
    if args.reasoning_effort.strip():
        env["CUDAFORGE_REASONING_EFFORT"] = args.reasoning_effort.strip()

    for task in args.tasks:
        tdir = out_root / task
        tdir.mkdir(parents=True, exist_ok=True)
        task_py = tdir / f"{task}.py"
        task_py.write_text(TASK_SPECS[task]["code"], encoding="utf-8")
        work_dir = tdir / "cf_work"
        cmd = [
            sys.executable, str(args.cudaforge_dir / "main.py"), str(task_py),
            "--gpu", args.gpu,
            "--server_type", "openai_compat",
            "--model_name", args.model,
            "--round", str(args.rounds),
            "--work_dir", str(work_dir),
            "--device", "0",
            "--warmup", "2",
            "--repeat", "5",
            "--tol", str(TASK_SPECS[task]["tol"]),
            "--max_tokens", "131072",
            "--temperature", "0.2",
        ]
        t0 = time.time()
        print(f"[CudaForge] START {task} (rounds={args.rounds})", flush=True)
        proc = subprocess.run(cmd, cwd=str(args.cudaforge_dir), env=env)
        dt = round(time.time() - t0, 1)

        # Find best saved candidate kernel .py in work_dir
        cands = sorted(work_dir.rglob("*best*.py")) + sorted(work_dir.rglob("*.py"))
        best_audit = {"valid_heldout": False, "speedup_x": 1.0, "reason": "no passing candidate produced"}
        for cp in cands:
            if cp.name == task_py.name:
                continue
            try:
                aud = audit_best_candidate(task, task_py, cp)
                if aud.get("valid_heldout") and aud.get("speedup_x", 0.0) > best_audit.get("speedup_x", 0.0):
                    best_audit = aud
            except Exception:
                continue

        res = {"task": task, "rc": proc.returncode, "elapsed_s": dt, "audit": best_audit}
        summary["tasks"][task] = res
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[CudaForge] END {task}: {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
