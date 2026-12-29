"""Load traces, rank suspects and explain the ranking.

    python -m tracegraph.analyze --baseline healthy.json --incident broken.json

Both files use the Jaeger JSON export format: {"data": [{"spans": ..., "processes": ...}]}.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import torch

from .graph import build_graph, span_edges
from .model import RootCauseNet, collate
from .simulator import FAULTS, Incident, Span

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.pt"


@lru_cache(maxsize=1)
def load_model() -> RootCauseNet:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model. Run: python -m tracegraph.train")
    saved = torch.load(MODEL_PATH, weights_only=True)
    model = RootCauseNet(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.eval()


def _is_error(tags: list[dict]) -> bool:
    for t in tags:
        key, value = t.get("key"), str(t.get("value")).lower()
        if key == "error" and value == "true":
            return True
        if key == "otel.status_code" and value == "error":
            return True
    return False


def parse_jaeger(doc: dict) -> list[Span]:
    spans = []
    try:
        for trace in doc["data"]:
            for s in trace["spans"]:
                parent = next((r["spanID"] for r in s.get("references") or []
                               if r.get("refType", "CHILD_OF") == "CHILD_OF"), None)
                spans.append(Span(s["traceID"], s["spanID"], parent,
                                  trace["processes"][s["processID"]]["serviceName"],
                                  s["startTime"] / 1000, s["duration"] / 1000,   # us -> ms
                                  _is_error(s.get("tags") or [])))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"not a valid Jaeger JSON export: {e!r}") from e
    if not spans:
        raise ValueError("the export contains no spans")
    return spans


def incident_from_spans(baseline: list[Span], incident: list[Span]) -> Incident:
    return Incident(services=sorted({s.service for s in baseline + incident}),
                    edges=sorted(span_edges(baseline) | span_edges(incident)),
                    baseline=baseline, incident=incident)


def _evidence(service: str, raw: dict, slow_or_failing_callers: list[str]) -> list[str]:
    out = []
    if not raw["has_spans"]:
        out.append("Emits no spans, so this is inferred from its neighbours and metrics")
    if "self_time_after_ms" in raw:
        b, a = raw["self_time_before_ms"], raw["self_time_after_ms"]
        if a > 1.15 * b and a - b > 0.5:
            out.append(f"Own time rose from {b:.1f} to {a:.1f} ms ({a / max(b, 0.1):.1f}x)")
        b, a = raw["own_error_before"], raw["own_error_after"]
        if a - b > 0.02:
            out.append(f"Errors starting here rose from {b:.1%} to {a:.1%}")
    for key, label in (("cpu", "CPU"), ("memory", "Memory")):
        if f"{key}_after" in raw and raw[f"{key}_after"] - raw[f"{key}_before"] > 0.08:
            out.append(f"{label} rose from {raw[f'{key}_before']:.0%} to {raw[f'{key}_after']:.0%}")
    if slow_or_failing_callers:
        out.append("Affected callers: " + ", ".join(slow_or_failing_callers))
    return out or ["No strong signal of its own; ranked on graph context"]


@torch.no_grad()
def analyze(inc: Incident) -> dict:
    g = build_graph(inc)
    x, adj, mask, _, _ = collate([g])
    scores, types = load_model()(x, adj, mask)
    share = scores[0].softmax(0)
    index = {s: i for i, s in enumerate(g.services)}

    def affected(i: int) -> bool:
        r = g.raw[i]
        return "duration_after_ms" in r and (
            r["duration_after_ms"] > 1.2 * r["duration_before_ms"]
            or r["error_after"] - r["error_before"] > 0.05)

    suspects = []
    for i in share.argsort(descending=True).tolist():
        s = g.services[i]
        callers = [a for a, b in inc.edges if b == s and affected(index[a])]
        suspects.append({"service": s, "score": share[i].item(),
                         "fault": FAULTS[types[0, i].argmax().item()],
                         "affected": affected(i),
                         "evidence": _evidence(s, g.raw[i], callers)})
    return {"suspects": suspects, "edges": [list(e) for e in inc.edges],
            "truth": {"service": inc.root, "fault": inc.fault} if inc.root else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Rank likely root causes from Jaeger exports")
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--incident", type=Path, required=True)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    base, inc = (parse_jaeger(json.loads(p.read_text())) for p in (args.baseline, args.incident))
    for n, s in enumerate(analyze(incident_from_spans(base, inc))["suspects"][:args.top], 1):
        print(f"{n}. {s['service']}  score {s['score']:.2f}  likely fault: {s['fault']}")
        for line in s["evidence"]:
            print(f"   - {line}")


if __name__ == "__main__":
    main()
