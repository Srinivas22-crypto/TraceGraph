"""Turn raw spans and metrics into a graph with per-service change features."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from .simulator import FAULTS, Incident, Span

CHANGE_FEATURES = ["self_time_log2", "self_time_z", "duration_log2", "duration_z",
                   "error_rate", "own_error_rate", "volume_log2", "cpu", "memory"]
FEATURES = CHANGE_FEATURES + ["has_spans", "has_metrics"] + [f"{f}_rel" for f in CHANGE_FEATURES]


@dataclass
class ServiceGraph:
    services: list[str]
    x: torch.Tensor        # [N, F]
    adj: torch.Tensor      # [N, N], adj[a, b] = 1 when a calls b
    raw: list[dict]        # readable values, used for explanations
    root: int = -1
    fault: int = -1
    system: int = -1


def _covered(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, -math.inf
    for a, b in sorted(intervals):
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def summarise(spans: list[Span]) -> dict[str, dict]:
    """Per-service statistics. Self time = duration minus time covered by child spans."""
    children: dict[tuple, list[Span]] = defaultdict(list)
    for s in spans:
        if s.parent_id is not None:
            children[s.trace_id, s.parent_id].append(s)
    acc: dict[str, dict] = defaultdict(lambda: {"self": [], "dur": [], "err": 0, "own": 0})
    for s in spans:
        kids = children.get((s.trace_id, s.span_id), [])
        lo, hi = s.start, s.start + s.duration
        busy = _covered([(max(lo, k.start), min(hi, k.start + k.duration))
                         for k in kids if k.start < hi and k.start + k.duration > lo])
        a = acc[s.service]
        a["self"].append(max(0.0, s.duration - busy))
        a["dur"].append(s.duration)
        a["err"] += s.error
        a["own"] += s.error and not any(k.error for k in kids)

    def stats(v: list[float]) -> tuple[float, float]:
        m = sum(v) / len(v)
        return m, sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)

    return {svc: {"n": len(a["dur"]), "self": stats(a["self"]), "dur": stats(a["dur"]),
                  "err": a["err"] / len(a["dur"]), "own": a["own"] / len(a["dur"])}
            for svc, a in acc.items()}


def span_edges(spans: list[Span]) -> set[tuple[str, str]]:
    owner = {(s.trace_id, s.span_id): s.service for s in spans}
    pairs = ((owner.get((s.trace_id, s.parent_id)), s.service) for s in spans)
    return {(a, b) for a, b in pairs if a is not None and a != b}


def _slog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def build_graph(inc: Incident, system: int = -1) -> ServiceGraph:
    before, after = summarise(inc.baseline), summarise(inc.incident)
    # Compare request volume per trace, since the two windows may differ in length.
    traces_b = max(1, len({s.trace_id for s in inc.baseline}))
    traces_a = max(1, len({s.trace_id for s in inc.incident}))
    rows, raw = [], []
    for svc in inc.services:
        b, a = before.get(svc), after.get(svc)
        f = dict.fromkeys(CHANGE_FEATURES, 0.0)
        info: dict = {}
        if a and b:
            for key, name in (("self", "self_time"), ("dur", "duration")):
                (mb, vb), (ma, va) = b[key], a[key]
                f[f"{name}_log2"] = math.log2((ma + 0.1) / (mb + 0.1))
                f[f"{name}_z"] = _slog((ma - mb) / math.sqrt(vb / b["n"] + va / a["n"] + 1e-3))
                info[f"{name}_before_ms"], info[f"{name}_after_ms"] = mb, ma
            f["error_rate"] = a["err"] - b["err"]
            f["own_error_rate"] = a["own"] - b["own"]
            info["own_error_before"], info["own_error_after"] = b["own"], a["own"]
            info["error_before"], info["error_after"] = b["err"], a["err"]
        if a or b:
            f["volume_log2"] = math.log2(((a["n"] if a else 0) / traces_a + 0.02)
                                         / ((b["n"] if b else 0) / traces_b + 0.02))
        mb, ma = inc.baseline_metrics.get(svc), inc.incident_metrics.get(svc)
        has_metrics = mb is not None and ma is not None
        if has_metrics:
            f["cpu"], f["memory"] = 5 * (ma[0] - mb[0]), 5 * (ma[1] - mb[1])
            info["cpu_before"], info["cpu_after"] = mb[0], ma[0]
            info["memory_before"], info["memory_after"] = mb[1], ma[1]
        info["has_spans"] = bool(a or b)
        rows.append([f[k] for k in CHANGE_FEATURES] + [float(bool(a or b)), float(has_metrics)])
        raw.append(info)

    x = torch.tensor(rows, dtype=torch.float32)
    c = x[:, :len(CHANGE_FEATURES)]
    # Position within this incident, so even the non-graph model sees global context.
    rel = (c - c.mean(0)) / (c.std(0, unbiased=False) + 0.1)
    idx = {s: i for i, s in enumerate(inc.services)}
    adj = torch.zeros(len(idx), len(idx))
    for a_, b_ in inc.edges:
        adj[idx[a_], idx[b_]] = 1.0
    return ServiceGraph(inc.services, torch.cat([x, rel], 1), adj, raw,
                        idx[inc.root] if inc.root else -1,
                        FAULTS.index(inc.fault) if inc.fault else -1, system)
