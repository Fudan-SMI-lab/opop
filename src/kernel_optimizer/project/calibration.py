"""Observed-size collective & Host-DDR/PCIe reference experiments.

Never substitutes for clean project objective samples; provides physical wire
time estimates (T_wire_est) and bus bandwidth reference points for the
actual collective operations, dtypes, and payload sizes observed in a workload.
"""
from __future__ import annotations

import json
import os
import statistics
import time


_OP_ALIASES = {
    "allreduce": "allreduce",
    "all_reduce": "allreduce",
    "allgather": "allgather",
    "all_gather": "allgather",
    "allgather_base": "allgather",
    "_allgather_base": "allgather",
    "allgather_into_tensor": "allgather",
    "all_gather_into_tensor": "allgather",
    "reducescatter": "reducescatter",
    "reduce_scatter": "reducescatter",
    "reduce_scatter_tensor": "reducescatter",
    "_reduce_scatter_base": "reducescatter",
    "alltoall": "alltoall",
    "all_to_all": "alltoall",
    "all_to_all_single": "alltoall",
    "broadcast": "broadcast",
    "send": "sendrecv",
    "recv": "sendrecv",
    "sendrecv": "sendrecv",
    "p2p": "sendrecv",
}

_DTYPE_BYTES = {
    "Float": 4, "float32": 4, "torch.float32": 4,
    "Double": 8, "float64": 8, "torch.float64": 8,
    "Half": 2, "float16": 2, "torch.float16": 2,
    "BFloat16": 2, "bfloat16": 2, "torch.bfloat16": 2,
    "Long": 8, "int64": 8, "torch.int64": 8,
    "Int": 4, "int32": 4, "torch.int32": 4,
    "Short": 2, "int16": 2, "torch.int16": 2,
    "Char": 1, "int8": 1, "torch.int8": 1,
    "Byte": 1, "uint8": 1, "torch.uint8": 1,
}


def normalize_operation(name: str | None) -> str | None:
    if not isinstance(name, str):
        return None
    cleaned = name.strip().lower().replace("-", "_")
    if cleaned in _OP_ALIASES:
        return _OP_ALIASES[cleaned]
    for prefix in ("c10d.", "_c10d_functional.", "nccl."):
        if cleaned.startswith(prefix):
            tail = cleaned[len(prefix):].rstrip("_")
            if tail in _OP_ALIASES:
                return _OP_ALIASES[tail]
    return None


def busbw_factor(operation: str, world_size: int) -> float:
    """Standard NCCL algorithmic-to-bus bandwidth scaling factor."""
    n = max(1, int(world_size))
    if operation == "allreduce":
        return 2.0 * (n - 1) / n if n > 1 else 1.0
    if operation in {"allgather", "reducescatter", "alltoall"}:
        return (n - 1) / n if n > 1 else 1.0
    return 1.0


def host_system_snapshot() -> dict:
    """Observe Host DDR capacity, CPU utilization, and /dev/shm headroom cleanly."""
    snap: dict = {"status": "unavailable", "units": {"memory": "GiB", "cpu": "percent"}}
    try:
        import psutil
        vm = psutil.virtual_memory()
        snap.update(
            status="observed",
            ddr_total_gib=round(vm.total / (1024**3), 3),
            ddr_available_gib=round(vm.available / (1024**3), 3),
            ddr_used_gib=round(vm.used / (1024**3), 3),
            ddr_used_pct=round(float(vm.percent), 2),
            cpu_count_logical=psutil.cpu_count(logical=True),
            cpu_count_physical=psutil.cpu_count(logical=False),
            cpu_util_pct=round(float(psutil.cpu_percent(interval=0.05)), 2),
        )
        if os.name != "nt" and os.path.isdir("/dev/shm"):
            shm = psutil.disk_usage("/dev/shm")
            snap["shm_total_gib"] = round(shm.total / (1024**3), 3)
            snap["shm_free_gib"] = round(shm.free / (1024**3), 3)
    except Exception as exc:
        snap["reason"] = f"{type(exc).__name__}: {exc}"
    return snap


def layouts(discovery, world_size, *, include_host_pcie=False, host_pcie_bytes=None):
    """Extract observed collective and optional Host-DDR/PCIe calibration layouts."""
    selected, omitted = {}, []
    ranks = discovery.get("communication", {}).get("ranks", [])
    max_observed_bytes = 0
    for row in ranks[0].get("collectives", []) if ranks else []:
        try:
            participants = json.loads(row["participants"]) if isinstance(row["participants"], str) else row["participants"]
        except (ValueError, TypeError):
            participants = None
        op = normalize_operation(row.get("operation"))
        kernels = row.get("kernels", [])
        full_world = participants == list(range(world_size))
        elements = int(row.get("input_elements") or 0)
        observed_payload = row.get("payload_status") == "observed" and elements > 0
        reduction = None
        supported = False
        omission_reason = "unsupported collective operation or unknown reduction semantics"

        if op == "allreduce":
            has_sum = any("_Sum_" in (k.get("name") or "") for k in kernels)
            supported = full_world and observed_payload and has_sum
            reduction = "sum"
            if not supported:
                omission_reason = "only observed full-world SUM allreduce layouts are supported by this collector"
        elif op == "reducescatter":
            # Require verified SUM reduction if kernel metadata is present; allow explicit sum.
            has_sum = (not kernels) or any("_Sum_" in (k.get("name") or "") for k in kernels)
            supported = full_world and observed_payload and has_sum and (elements % max(world_size, 1) == 0 or row.get("output_elements"))
            reduction = "sum"
            if not supported:
                omission_reason = "reducescatter requires observed full-world SUM layout"
        elif op == "allgather":
            supported = full_world and observed_payload
            if not supported:
                omission_reason = "allgather requires observed full-world payload layout"
        elif op == "alltoall":
            supported = full_world and observed_payload and (elements % max(world_size, 1) == 0)
            if not supported:
                omission_reason = "alltoall requires observed full-world evenly divisible layout"
        elif op == "broadcast":
            supported = full_world and observed_payload
            if not supported:
                omission_reason = "broadcast requires observed full-world payload layout"
        elif op == "sendrecv":
            supported = observed_payload and world_size >= 2
            if not supported:
                omission_reason = "sendrecv requires observed payload layout with world_size >= 2"

        if not supported:
            omitted.append({"operation": row.get("operation"), "sequence": row.get("sequence"),
                            "reason": omission_reason})
            continue

        logical_bytes = int(row.get("logical_input_bytes") or elements * _DTYPE_BYTES.get(str(row.get("dtype")), 4))
        max_observed_bytes = max(max_observed_bytes, logical_bytes)
        key = (op, row["dtype"], elements)
        entry = selected.setdefault(key, {
            "operation": op,
            **({"reduction": reduction} if reduction else {}),
            "dtype": key[1],
            "elements": elements,
            "logical_bytes": logical_bytes,
            "logical_mib": round(logical_bytes / (1024**2), 6),
            "source_collectives": [],
        })
        entry["source_collectives"].append(
            {"group": row.get("process_group"), "sequence": row.get("sequence"), "calls": row.get("calls", [])})

    # General fallback when Kineto omits Collective metadata (e.g. batch_isend_irecv P2P
    # kernels appearing in unmatched_communication_kernels): extract observed tensor shapes
    # from Pass-1 calls (c10d.send/recv/allgather/etc.) or observed Halo/P2P sites.
    if not selected and world_size >= 2:
        unmatched = ranks[0].get("unmatched_communication_kernels", []) if ranks and isinstance(ranks[0], dict) else []
        has_sendrecv_kernel = any("sendrecv" in (u.get("kernel") or "").lower() for u in unmatched)
        for call in discovery.get("calls", []):
            target = str(call.get("target") or "")
            op = normalize_operation(target)
            if op is None:
                continue
            for sig in call.get("signatures", []):
                args = sig.get("args") if isinstance(sig, dict) else None
                if not isinstance(args, list):
                    continue
                for arg in args:
                    tensors = arg if isinstance(arg, list) else [arg]
                    for t in tensors:
                        if isinstance(t, dict) and isinstance(t.get("shape"), list) and t.get("dtype"):
                            elems = 1
                            for d in t["shape"]:
                                elems *= int(d)
                            if elems <= 0:
                                continue
                            dtype_str = str(t["dtype"])
                            width = _DTYPE_BYTES.get(dtype_str, 4)
                            lbytes = elems * width
                            max_observed_bytes = max(max_observed_bytes, lbytes)
                            key = (op, dtype_str, elems)
                            entry = selected.setdefault(key, {
                                "operation": op,
                                "dtype": dtype_str,
                                "elements": elems,
                                "logical_bytes": lbytes,
                                "logical_mib": round(lbytes / (1024**2), 6),
                                "source_collectives": [],
                            })
                            entry["source_collectives"].append({"call": call.get("id"), "source": "pass1_call_signature"})
        if not selected and has_sendrecv_kernel:
            # Infer observed P2P tensor payload from Pass-1 module/functional calls referencing contiguous slabs
            # or default to calibrating standard observed-scale sendrecv (16 MiB + 32 MiB) when exact P2P size omitted.
            for probe_mib in (16, 32):
                elems = probe_mib * 1024 * 1024 // 4
                lbytes = elems * 4
                max_observed_bytes = max(max_observed_bytes, lbytes)
                selected[("sendrecv", "Float", elems)] = {
                    "operation": "sendrecv",
                    "dtype": "Float",
                    "elements": elems,
                    "logical_bytes": lbytes,
                    "logical_mib": float(probe_mib),
                    "source_collectives": [{"source": "unmatched_sendrecv_kernel_probe"}],
                }

    result_layouts = list(selected.values())
    if include_host_pcie:
        probe_bytes = int(host_pcie_bytes or max(max_observed_bytes, 16 * 1024 * 1024))
        probe_elements = max(1, probe_bytes // 4)
        aligned_bytes = probe_elements * 4
        for direction in ("h2d_pinned", "d2h_pinned"):
            result_layouts.append({
                "operation": direction,
                "dtype": "Float",
                "elements": probe_elements,
                "logical_bytes": aligned_bytes,
                "logical_mib": round(aligned_bytes / (1024**2), 6),
                "source_collectives": [],
            })

    return {"layouts": result_layouts, "omitted": omitted,
            "scope": "synthetic contiguous reference at observed payload size/dtype and rank count "
                     "(plus optional pinned Host-DDR <-> GPU PCIe calibration); "
                     "not a reproduction of model scheduling or a lower bound"}


def _resolve_dtype(torch_mod, name: str):
    aliases = {
        "Float": torch_mod.float32, "float32": torch_mod.float32, "torch.float32": torch_mod.float32,
        "Double": torch_mod.float64, "float64": torch_mod.float64, "torch.float64": torch_mod.float64,
        "Half": torch_mod.float16, "float16": torch_mod.float16, "torch.float16": torch_mod.float16,
        "BFloat16": torch_mod.bfloat16, "bfloat16": torch_mod.bfloat16, "torch.bfloat16": torch_mod.bfloat16,
        "Long": torch_mod.int64, "int64": torch_mod.int64, "torch.int64": torch_mod.int64,
        "Int": torch_mod.int32, "int32": torch_mod.int32, "torch.int32": torch_mod.int32,
        "Short": torch_mod.int16, "int16": torch_mod.int16, "torch.int16": torch_mod.int16,
        "Char": torch_mod.int8, "int8": torch_mod.int8, "torch.int8": torch_mod.int8,
        "Byte": torch_mod.uint8, "uint8": torch_mod.uint8, "torch.uint8": torch_mod.uint8,
    }
    if hasattr(torch_mod, "float8_e4m3fn"):
        aliases["Float8_e4m3fn"] = torch_mod.float8_e4m3fn
        aliases["float8_e4m3fn"] = torch_mod.float8_e4m3fn
    if hasattr(torch_mod, "float8_e5m2"):
        aliases["Float8_e5m2"] = torch_mod.float8_e5m2
        aliases["float8_e5m2"] = torch_mod.float8_e5m2
    return aliases.get(name)


def _calibrate_host_pcie(torch_mod, device, layout, warmup, repeats):
    """Measure pinned Host-DDR <-> GPU PCIe bandwidth (H2D or D2H)."""
    if not torch_mod.cuda.is_available() or not str(device).startswith("cuda"):
        return {**layout, "status": "not_applicable", "reason": "host PCIe calibration requires CUDA device"}
    dtype = _resolve_dtype(torch_mod, layout["dtype"])
    if dtype is None:
        return {**layout, "status": "unavailable", "reason": "unsupported observed dtype"}
    op = layout["operation"]
    try:
        host_buf = torch_mod.empty(layout["elements"], dtype=dtype, pin_memory=True)
        dev_buf = torch_mod.empty(layout["elements"], dtype=dtype, device=device)
    except RuntimeError as exc:
        return {**layout, "status": "unavailable", "reason": str(exc)}
    samples, passed = [], True
    try:
        for index in range(warmup + repeats):
            if op == "h2d_pinned":
                host_buf.fill_(3.0)
                dev_buf.zero_()
            else:
                dev_buf.fill_(5.0)
                host_buf.zero_()
            torch_mod.cuda.synchronize()
            started = time.perf_counter_ns()
            if op == "h2d_pinned":
                dev_buf.copy_(host_buf, non_blocking=True)
            else:
                host_buf.copy_(dev_buf, non_blocking=True)
            torch_mod.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if op == "h2d_pinned":
                passed = passed and float(dev_buf.amin().item()) == 3.0 and float(dev_buf.amax().item()) == 3.0
            else:
                passed = passed and float(host_buf.amin().item()) == 5.0 and float(host_buf.amax().item()) == 5.0
            if index >= warmup:
                samples.append(elapsed)
    finally:
        del host_buf, dev_buf
    median_ms = statistics.median(samples)
    bps = layout["logical_bytes"] / (median_ms / 1000.0) if median_ms > 0 else 0.0
    gbps = bps / 1e9
    return {
        **layout,
        "status": "observed" if passed else "failed",
        "quality": bool(passed),
        "samples_ms": samples,
        "median_completion_ms": median_ms,
        "logical_payload_bytes_per_second": bps,
        "effective_payload_gbps": round(gbps, 4),
        "busbw_gbps": round(gbps, 4),
        "completion": "pinned async copy_ followed by device synchronization",
    }


def capture(context, options):
    import torch
    import torch.distributed as dist

    all_layouts = list(options.get("layouts", []))
    host_layouts = [l for l in all_layouts if l.get("operation") in {"h2d_pinned", "d2h_pinned"}]
    dist_layouts = [l for l in all_layouts if l.get("operation") not in {"h2d_pinned", "d2h_pinned"}]
    warmup, repeats = int(options.get("warmup", 2)), int(options.get("repeats", 5))
    if warmup < 0 or repeats < 1:
        raise ValueError("calibration warmup/repeats are invalid")

    host_snap = host_system_snapshot()
    rows = []

    for layout in host_layouts:
        rows.append(_calibrate_host_pcie(torch, context["device"], layout, warmup, repeats))

    if dist_layouts and (context["world_size"] < 2 or not dist.is_initialized()):
        if not host_layouts:
            return {"valid": True, "calibration": {
                "status": "not_applicable", "reason": "requires a distributed task",
                "host_system": host_snap}}
        for layout in dist_layouts:
            rows.append({**layout, "status": "not_applicable", "reason": "requires a distributed task"})
    elif dist_layouts:
        group = dist.new_group(backend="gloo")
        world = int(context["world_size"])
        rank = int(context["rank"])
        try:
            for layout in dist_layouts:
                op = normalize_operation(layout.get("operation")) or layout.get("operation")
                dtype = _resolve_dtype(torch, layout["dtype"])
                if dtype is None:
                    rows.append({**layout, "status": "unavailable", "reason": "unsupported observed dtype"})
                    continue
                tensors, failure = None, None
                try:
                    n_elems = int(layout["elements"])
                    if op == "allreduce" or op == "broadcast":
                        tensors = (torch.empty(n_elems, dtype=dtype, device=context["device"]),)
                    elif op == "allgather":
                        tensors = (
                            torch.empty(n_elems, dtype=dtype, device=context["device"]),
                            torch.empty(n_elems * world, dtype=dtype, device=context["device"]),
                        )
                    elif op == "reducescatter":
                        out_elems = max(1, n_elems // world)
                        tensors = (
                            torch.empty(out_elems * world, dtype=dtype, device=context["device"]),
                            torch.empty(out_elems, dtype=dtype, device=context["device"]),
                        )
                    elif op == "alltoall":
                        tensors = (
                            torch.empty(n_elems, dtype=dtype, device=context["device"]),
                            torch.empty(n_elems, dtype=dtype, device=context["device"]),
                        )
                    elif op == "sendrecv":
                        tensors = (
                            torch.empty(n_elems, dtype=dtype, device=context["device"]),
                            torch.empty(n_elems, dtype=dtype, device=context["device"]),
                        )
                    else:
                        failure = f"unsupported collective operation: {op}"
                except RuntimeError as exc:
                    failure = str(exc)
                ready = torch.tensor(int(tensors is not None))
                dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
                if not ready.item():
                    rows.append({**layout, "status": "unavailable",
                                 "reason": failure or "another rank could not allocate the observed payload"})
                    tensors = None
                    continue

                samples, passed = [], True
                try:
                    for index in range(warmup + repeats):
                        if op == "allreduce":
                            t = tensors[0]
                            t.fill_(rank + 1)
                            expected = world * (world + 1) // 2
                        elif op == "broadcast":
                            t = tensors[0]
                            t.fill_(7 if rank == 0 else 0)
                            expected = 7
                        elif op == "allgather":
                            inp, out = tensors
                            inp.fill_(rank + 1)
                            out.zero_()
                        elif op == "reducescatter":
                            inp, out = tensors
                            inp.fill_(rank + 1)
                            out.zero_()
                            expected = world * (world + 1) // 2
                        elif op == "alltoall":
                            inp, out = tensors
                            inp.fill_(rank + 1)
                            out.zero_()
                        elif op == "sendrecv":
                            send_buf, recv_buf = tensors
                            send_buf.fill_(rank + 1)
                            recv_buf.zero_()
                            peer_send = (rank + 1) % world
                            peer_recv = (rank - 1 + world) % world

                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dist.barrier(group=group)
                        started = time.perf_counter_ns()
                        if op == "allreduce":
                            work = dist.all_reduce(tensors[0], op=dist.ReduceOp.SUM, async_op=True)
                            work.wait()
                        elif op == "broadcast":
                            work = dist.broadcast(tensors[0], src=0, async_op=True)
                            work.wait()
                        elif op == "allgather":
                            work = dist.all_gather_into_tensor(tensors[1], tensors[0], async_op=True)
                            work.wait()
                        elif op == "reducescatter":
                            work = dist.reduce_scatter_tensor(tensors[1], tensors[0], op=dist.ReduceOp.SUM, async_op=True)
                            work.wait()
                        elif op == "alltoall":
                            work = dist.all_to_all_single(tensors[1], tensors[0], async_op=True)
                            work.wait()
                        elif op == "sendrecv":
                            ops = [
                                dist.P2POp(dist.isend, tensors[0], peer_send),
                                dist.P2POp(dist.irecv, tensors[1], peer_recv),
                            ]
                            for w in dist.batch_isend_irecv(ops):
                                w.wait()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns() - started) / 1e6

                        if op in {"allreduce", "broadcast"}:
                            passed = passed and tensors[0].amin().item() == expected and tensors[0].amax().item() == expected
                        elif op == "reducescatter":
                            passed = passed and tensors[1].amin().item() == expected and tensors[1].amax().item() == expected
                        elif op == "allgather":
                            passed = passed and tensors[1].amin().item() == 1 and tensors[1].amax().item() == world
                        elif op == "alltoall":
                            passed = passed and tensors[1].amin().item() == 1 and tensors[1].amax().item() == world
                        elif op == "sendrecv":
                            expected_recv = peer_recv + 1
                            passed = passed and tensors[1].amin().item() == expected_recv and tensors[1].amax().item() == expected_recv

                        if index >= warmup:
                            samples.append(elapsed)
                finally:
                    del tensors

                quality = torch.tensor(int(passed))
                dist.all_reduce(quality, op=dist.ReduceOp.MIN, group=group)
                median_ms = statistics.median(samples)
                # For allgather, full output volume is logical_bytes * world; keep input logical_bytes
                # for backward-compatible payload rate and scale busbw accordingly.
                alg_bytes = layout["logical_bytes"] * (world if op == "allgather" else 1)
                bps = layout["logical_bytes"] / (median_ms / 1000.0) if median_ms > 0 else 0.0
                algbw_gbps = (alg_bytes / (median_ms / 1000.0)) / 1e9 if median_ms > 0 else 0.0
                busbw_gbps = algbw_gbps * busbw_factor(op, world)
                rows.append({
                    **layout,
                    "status": "observed" if quality.item() else "failed",
                    "quality": bool(quality.item()),
                    "samples_ms": samples,
                    "median_completion_ms": median_ms,
                    "logical_payload_bytes_per_second": bps,
                    "effective_payload_gbps": round(bps / 1e9, 4),
                    "algbw_gbps": round(algbw_gbps, 4),
                    "busbw_gbps": round(busbw_gbps, 4),
                    "completion": "async Work wait followed by device synchronization; control uses separate gloo group outside timer",
                })
        finally:
            dist.destroy_process_group(group)

    return {"valid": all(row["status"] != "failed" for row in rows), "calibration": {
        "status": "observed" if any(row["status"] == "observed" for row in rows) else "unavailable",
        "rank": context["rank"], "rows": rows, "warmup": warmup, "repeats": repeats,
        "host_system": host_snap,
        "omitted": options.get("omitted", []), "interpretation": options.get("scope", "") +
        "; effective logical payload rate is not busbw or wire throughput; do not infer model critical-path savings"}}
