"""Synthetic microservice incidents with a known root cause.

Every incident has a healthy baseline window and an incident window, both made of
distributed-trace spans plus per-service CPU and memory averages.

Effects that make localisation non-trivial, all of which are ASSUMPTIONS of this
simulator rather than measurements of a real system:
  * callers wait for callees, so slowness spreads upstream
  * back-pressure: a slow callee also raises its callers' own time and CPU
  * errors usually, but not always, propagate to the caller
  * a network fault on a service appears as extra time in its CALLERS' spans
  * unrelated services drift at the same time (red herrings)
  * some services may emit no spans at all (blind spots)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import NamedTuple

FAULTS = ["latency", "error", "cpu", "memory", "network"]


class Span(NamedTuple):
    trace_id: str
    span_id: str
    parent_id: str | None
    service: str
    start: float      # ms
    duration: float   # ms
    error: bool


@dataclass
class System:
    services: list[str]
    calls: dict[str, list[str]]        # caller -> callees
    call_prob: dict[tuple[str, str], float]
    base_ms: dict[str, float]
    parallel: dict[str, bool]
    cpu: dict[str, float]
    mem: dict[str, float]


@dataclass
class Incident:
    services: list[str]
    edges: list[tuple[str, str]]
    baseline: list[Span]
    incident: list[Span]
    baseline_metrics: dict[str, tuple[float, float]] = field(default_factory=dict)
    incident_metrics: dict[str, tuple[float, float]] = field(default_factory=dict)
    root: str | None = None
    fault: str | None = None


NAMES = ("cart checkout payment catalog search user auth shipping email pricing "
         "inventory review recommend ads currency order session media coupon wallet "
         "fraud tax geo notify billing profile rating stock invoice loyalty route "
         "quote token audit config feed chat report image export").split()


def make_system(rng: random.Random, n: int) -> System:
    """Random layered call graph. Every service is reachable from the gateway."""
    if not 3 <= n <= len(NAMES) + 1:
        raise ValueError(f"n must be between 3 and {len(NAMES) + 1}")
    services = ["gateway"] + rng.sample(NAMES, n - 1)
    calls: dict[str, list[str]] = {s: [] for s in services}
    for i in range(1, n):
        # Prefer recent services as parents, which gives realistic depth.
        lo = max(0, i - 6)
        calls[services[rng.randrange(lo, i)]].append(services[i])
        if i > 2 and rng.random() < 0.25:
            extra = services[rng.randrange(0, i)]
            if services[i] not in calls[extra]:
                calls[extra].append(services[i])
    return System(
        services=services,
        calls=calls,
        call_prob={(a, b): rng.uniform(0.5, 1.0) for a in calls for b in calls[a]},
        base_ms={s: rng.lognormvariate(1.8, 0.7) for s in services},
        parallel={s: rng.random() < 0.3 for s in services},
        cpu={s: rng.uniform(0.1, 0.5) for s in services},
        mem={s: rng.uniform(0.2, 0.6) for s in services},
    )


@dataclass
class _Effects:
    slow: dict[str, float]
    err: dict[str, float]
    net: dict[str, float]
    cpu: dict[str, float]
    mem: dict[str, float]


def _healthy(sys_: System) -> _Effects:
    return _Effects({s: 1.0 for s in sys_.services}, {s: 0.003 for s in sys_.services},
                    {s: 0.0 for s in sys_.services}, {s: 0.0 for s in sys_.services},
                    {s: 0.0 for s in sys_.services})


def _inject(rng: random.Random, sys_: System, root: str, fault: str) -> _Effects:
    e = _healthy(sys_)
    if fault == "latency":
        e.slow[root] = rng.uniform(1.6, 5)
    elif fault == "error":
        e.err[root] = rng.uniform(0.1, 0.6)
    elif fault == "cpu":
        e.slow[root] = rng.uniform(1.3, 3)
        e.cpu[root] = rng.uniform(0.15, 0.45)
    elif fault == "memory":
        e.slow[root] = rng.uniform(1.1, 1.7)
        e.mem[root] = rng.uniform(0.12, 0.35)
        e.err[root] = rng.uniform(0.02, 0.15)
    elif fault == "network":
        e.net[root] = sys_.base_ms[root] * rng.uniform(1.5, 5)
    else:
        raise ValueError(f"unknown fault: {fault}")

    # Back-pressure: moves upstream from the root and fades with distance.
    strength = (e.slow[root] - 1) + e.net[root] / sys_.base_ms[root]
    frontier, seen = {root}, {root}
    while frontier and strength > 0.05:
        strength *= rng.uniform(0.1, 0.5)
        callers = {a for a in sys_.services
                   if a not in seen and any(b in frontier for b in sys_.calls[a])}
        for c in sorted(callers):
            k = strength * rng.uniform(0.3, 1.0)
            e.slow[c] *= 1 + k
            e.cpu[c] += min(0.25, 0.12 * k)
        seen |= callers
        frontier = callers

    # Red herrings: unrelated drift.
    others = [s for s in sys_.services if s != root]
    for s in rng.sample(others, rng.randint(0, 2)):
        kind = rng.choice(["slow", "cpu", "mem"])
        if kind == "slow":
            e.slow[s] *= rng.uniform(1.15, 1.8)
        elif kind == "cpu":
            e.cpu[s] += rng.uniform(0.08, 0.25)
        else:
            e.mem[s] += rng.uniform(0.08, 0.2)
    return e


def _run_window(rng: random.Random, sys_: System, e: _Effects, traces: int) -> list[Span]:
    spans: list[Span] = []
    counter = 0

    def call(trace: str, service: str, parent: str | None, start: float) -> tuple[float, bool]:
        nonlocal counter
        counter += 1
        sid = f"s{counter}"
        own = sys_.base_ms[service] * e.slow[service] * rng.lognormvariate(0, 0.3)
        t = start + own * 0.5
        failed = rng.random() < e.err[service]
        if not failed:   # a service that fails early makes no downstream calls
            kids = [c for c in sys_.calls[service] if rng.random() < sys_.call_prob[service, c]]
            end = t
            for c in kids:
                # Network delay sits between the caller's and the callee's spans.
                delay = 0.2 + e.net[c] * rng.lognormvariate(0, 0.3)
                d, bad = call(trace, c, sid, t + delay / 2)
                finish = t + delay + d
                end = max(end, finish)
                if not sys_.parallel[service]:
                    t = finish
                if bad and rng.random() < 0.7:
                    failed = True
            t = end
        duration = t + own * 0.5 - start
        spans.append(Span(trace, sid, parent, service, start, duration, failed))
        return duration, failed

    for i in range(traces):
        call(f"t{i}", sys_.services[0], None, i * 1000.0)
    return spans


def _metrics(rng: random.Random, sys_: System, e: _Effects) -> dict[str, tuple[float, float]]:
    def clip(x: float) -> float:
        return min(1.0, max(0.0, x))
    return {s: (clip(sys_.cpu[s] + e.cpu[s] + rng.gauss(0, 0.03)),
                clip(sys_.mem[s] + e.mem[s] + rng.gauss(0, 0.02))) for s in sys_.services}


def _hide(spans: list[Span], blind: set[str]) -> list[Span]:
    """Drop blind services' spans and attach their children to the nearest visible caller."""
    by_id = {s.span_id: s for s in spans}
    out = []
    for s in spans:
        if s.service in blind:
            continue
        p = s.parent_id
        while p is not None and by_id[p].service in blind:
            p = by_id[p].parent_id
        out.append(s._replace(parent_id=p))
    return out


def make_incident(rng: random.Random, sys_: System, fault: str | None = None,
                  root: str | None = None, blind_rate: float = 0.0,
                  with_metrics: bool = True, traces: int = 60) -> Incident:
    fault = fault or rng.choice(FAULTS)
    # Uniform choice over services, so a model cannot win by memorising likely culprits.
    # A network fault needs a caller to observe it, so it never hits the gateway.
    root = root or rng.choice(sys_.services[1:] if fault == "network" else sys_.services)
    if root not in sys_.services:
        raise ValueError(f"unknown service: {root}")
    if fault == "network" and root == sys_.services[0]:
        raise ValueError("a network fault needs a service that has a caller")
    ok, bad = _healthy(sys_), _inject(rng, sys_, root, fault)
    base = _run_window(rng, sys_, ok, traces)
    inc = _run_window(rng, sys_, bad, traces)
    blind = {s for s in sys_.services[1:] if rng.random() < blind_rate}
    if blind:
        base, inc = _hide(base, blind), _hide(inc, blind)
    return Incident(
        services=list(sys_.services),
        edges=[(a, b) for a in sys_.services for b in sys_.calls[a]],
        baseline=base, incident=inc,
        baseline_metrics=_metrics(rng, sys_, ok) if with_metrics else {},
        incident_metrics=_metrics(rng, sys_, bad) if with_metrics else {},
        root=root, fault=fault,
    )
