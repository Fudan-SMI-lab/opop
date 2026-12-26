"""Fixed-partner single-axis performance and resource slopes for project tuning.

Reuses `kernel_optimizer.conditional.task_response.complete_response` across
all single-axis neighbor pairs holding partner parameters strictly fixed, and
separates performance slopes (dJ / dtheta) from resource slopes (dJ / dr_d) so
ablation arms can toggle resource slopes independently of performance slopes.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any

from kernel_optimizer.conditional.task_response import TaskResponse, complete_response
from kernel_optimizer.evaluation.task_eval import TaskEvaluation
from kernel_optimizer.models.core import ParamSet
from kernel_optimizer.tuning.objective import Objective


def _is_numeric_value(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _canonical_key(value: Any) -> tuple[int, Any]:
    if _is_numeric_value(value):
        return (0, float(value))
    return (1, str(value))


def _is_better(candidate: TaskEvaluation, incumbent: TaskEvaluation, objective: Objective) -> bool:
    if candidate.valid and not incumbent.valid:
        return True
    if not candidate.valid:
        return False
    if candidate.score is None:
        return False
    if incumbent.score is None:
        return True
    if objective.direction == "minimize":
        return candidate.score < incumbent.score
    return candidate.score > incumbent.score


def compute_single_axis_responses(
    observations: list[dict[str, Any]],
    *,
    objective: Objective,
    resource_fields: dict[str, dict[str, Any]],
    candidate_id: str,
) -> list[dict[str, Any]]:
    """Compute fixed-partner single-axis contrasts across all observed points.

    Each item in `observations` must expose:
      - `params`: dict[str, Any] (or `bundle.parameters`)
      - `result`: `TaskEvaluation`
    """
    normalized: list[tuple[dict[str, Any], TaskEvaluation]] = []
    all_axes: set[str] = set()
    for item in observations:
        if "params" in item:
            params = dict(item["params"])
        else:
            bundle = item["bundle"]
            params = dict(bundle.parameters if hasattr(bundle, "parameters") else bundle["parameters"])
        result = item["result"]
        if not isinstance(result, TaskEvaluation):
            result = TaskEvaluation.model_validate(result)
        normalized.append((params, result))
        all_axes.update(params.keys())

    if not normalized or not all_axes:
        return []

    resource_names = sorted(resource_fields.keys())
    responses: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, tuple[tuple[str, Any], ...], Any, Any]] = set()

    for axis in sorted(all_axes):
        # Group observations by exact partner values (all keys except `axis`).
        by_partner: dict[tuple[tuple[str, Any], ...], dict[Any, tuple[dict[str, Any], TaskEvaluation]]] = defaultdict(dict)
        for params, result in normalized:
            if axis not in params:
                continue
            partner_key = tuple(sorted((k, v) for k, v in params.items() if k != axis))
            val = params[axis]
            if val not in by_partner[partner_key] or _is_better(result, by_partner[partner_key][val][1], objective):
                by_partner[partner_key][val] = (params, result)

        for partner_key in sorted(by_partner.keys(), key=lambda pk: tuple((k, _canonical_key(v)) for k, v in pk)):
            level_map = by_partner[partner_key]
            if len(level_map) < 2:
                continue
            levels = sorted(level_map.keys(), key=_canonical_key)
            all_numeric = all(_is_numeric_value(v) for v in levels)
            if all_numeric:
                pairs = list(zip(levels, levels[1:]))
            else:
                pairs = []
                for i in range(len(levels)):
                    for j in range(i + 1, len(levels)):
                        pairs.append((levels[i], levels[j]))
                        if len(pairs) >= 15:
                            break
                    if len(pairs) >= 15:
                        break
            fixed_partners = dict(partner_key)
            for left_val, right_val in pairs:
                sig = (axis, partner_key, left_val, right_val)
                if sig in seen_pairs:
                    continue
                seen_pairs.add(sig)
                a_params, a_res = level_map[left_val]
                b_params, b_res = level_map[right_val]
                numeric = _is_numeric_value(left_val) and _is_numeric_value(right_val)
                resp = complete_response(
                    TaskResponse(
                        candidate_id=candidate_id,
                        axis=axis,
                        a_params=ParamSet(values=a_params),
                        b_params=ParamSet(values=b_params),
                        a=a_res,
                        b=b_res,
                        unknown_resources=resource_names,
                    ),
                    objective,
                    numeric,
                )
                dumped = resp.model_dump(mode="json")
                dumped["fixed_partners"] = fixed_partners
                responses.append(dumped)

    return responses


def split_slope_views(
    responses: list[dict[str, Any]],
    *,
    resource_fields: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Split fixed-partner responses into disjoint performance vs. resource slope views.

    - `performance_slopes`: strictly dJ / dtheta (NO resource deltas or resource slopes).
    - `resource_slopes`: strictly per-resource dJ / dr_d with explicit units/scopes.
    """
    fields = resource_fields or {}
    perf_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []

    for r in responses:
        axis = r["axis"]
        a_vals = (r.get("a_params") or {}).get("values") or {}
        b_vals = (r.get("b_params") or {}).get("values") or {}
        fixed_partners = r.get("fixed_partners")
        if fixed_partners is None:
            fixed_partners = {k: v for k, v in a_vals.items() if k != axis and b_vals.get(k) == v}
        a_res = r.get("a") or {}
        b_res = r.get("b") or {}
        perf_rows.append({
            "candidate_id": r.get("candidate_id"),
            "axis": axis,
            "fixed_partners": fixed_partners,
            "a_value": a_vals.get(axis),
            "b_value": b_vals.get(axis),
            "a_valid": a_res.get("valid"),
            "b_valid": b_res.get("valid"),
            "a_score": a_res.get("score"),
            "b_score": b_res.get("score"),
            "delta_j": r.get("delta_j"),
            "gain": r.get("gain"),
            "parameter_slope": r.get("parameter_slope"),
            "reason": r.get("reason"),
        })

        res_deltas = r.get("resource_deltas") or {}
        res_slopes = r.get("resource_slopes") or {}
        delta_j = r.get("delta_j")
        for res_name in sorted(res_deltas.keys()):
            delta_r = res_deltas[res_name]
            slope = res_slopes.get(res_name)
            spec = fields.get(res_name) or {}
            res_rows.append({
                "candidate_id": r.get("candidate_id"),
                "axis": axis,
                "fixed_partners": fixed_partners,
                "a_value": a_vals.get(axis),
                "b_value": b_vals.get(axis),
                "delta_j": delta_j,
                "gain": r.get("gain"),
                "resource": res_name,
                "a_resource": (a_res.get("metrics") or {}).get(res_name),
                "b_resource": (b_res.get("metrics") or {}).get(res_name),
                "delta_r": delta_r,
                "resource_slope_dj_per_dr": slope if (slope is not None and isfinite(float(slope))) else None,
                "unit": spec.get("unit"),
                "kind": spec.get("kind"),
                "scope": spec.get("scope"),
            })

    return {
        "performance_slopes": {
            "schema_version": "performance-slopes.v1",
            "definition": "Fixed-partner single-axis objective differences (delta_j = J(b) - J(a)) and parameter slopes (delta_j / delta_theta) only; zero resource slopes.",
            "count": len(perf_rows),
            "pairs": perf_rows,
        },
        "resource_slopes": {
            "schema_version": "resource-slopes.v1",
            "definition": "Fixed-partner single-axis paired resource-performance slopes (delta_j / delta_r_d) measuring how objective J responds to measured resource changes along each axis.",
            "count": len(res_rows),
            "pairs": res_rows,
        },
    }


def build_slope_views_from_probe_records(
    probe_payload: dict[str, Any],
) -> dict[str, Any]:
    """Compute canonical performance_slopes and resource_slopes from a frozen probe table JSON."""
    obj_spec = probe_payload["objective"]
    objective = Objective(
        direction=obj_spec["direction"],
        label=obj_spec["name"],
        unit=obj_spec.get("unit", ""),
    )
    resource_fields = dict(probe_payload.get("resource_fields") or {})
    candidate_id = str(probe_payload.get("candidate_id", "parent"))
    obs = []
    for row in probe_payload.get("observations") or []:
        ev = TaskEvaluation(
            valid=bool(row.get("valid", True)),
            score=row.get("score"),
            metrics=dict(row.get("metrics") or {}),
            detail=row.get("detail"),
        )
        params = row.get("parameters") if "parameters" in row else row.get("params")
        obs.append({"params": dict(params or {}), "result": ev})
    responses = compute_single_axis_responses(
        obs,
        objective=objective,
        resource_fields=resource_fields,
        candidate_id=candidate_id,
    )
    views = split_slope_views(responses, resource_fields=resource_fields)
    views["responses"] = responses
    views["resource_fields"] = resource_fields
    return views
