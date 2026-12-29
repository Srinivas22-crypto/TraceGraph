import random

import pytest
import torch
from fastapi.testclient import TestClient

from tracegraph.analyze import analyze, incident_from_spans, parse_jaeger
from tracegraph.api import app
from tracegraph.graph import build_graph, summarise
from tracegraph.model import RootCauseNet, collate
from tracegraph.simulator import FAULTS, Span, make_incident, make_system
from tracegraph.train import ranks


def incident(seed=0, n=12, **kw):
    rng = random.Random(seed)
    return make_incident(rng, make_system(rng, n), **kw)


def jaeger(spans):
    """Write spans in Jaeger's export format."""
    names = sorted({s.service for s in spans})
    traces = {}
    for s in spans:
        traces.setdefault(s.trace_id, []).append({
            "traceID": s.trace_id, "spanID": s.span_id, "processID": s.service,
            "references": [{"refType": "CHILD_OF", "spanID": s.parent_id}] if s.parent_id else [],
            "startTime": int(s.start * 1000), "duration": int(s.duration * 1000),
            "tags": [{"key": "error", "value": True}] if s.error else []})
    return {"data": [{"spans": v, "processes": {n: {"serviceName": n} for n in names}}
                     for v in traces.values()]}


def test_self_time_handles_overlapping_children_and_error_origin():
    s = summarise([Span("t", "1", None, "a", 0, 100, True),
                   Span("t", "2", "1", "b", 10, 40, True),
                   Span("t", "3", "1", "c", 30, 40, False)])
    assert s["a"]["self"][0] == pytest.approx(40)     # 100 minus the 10-70 union
    assert s["a"]["err"] == 1 and s["a"]["own"] == 0  # the error came from b
    assert s["b"]["own"] == 1


@pytest.mark.parametrize("fault", FAULTS)
def test_incidents_are_reproducible_and_well_formed(fault):
    a, b = incident(3, fault=fault), incident(3, fault=fault)
    assert a.incident == b.incident and a.root in a.services
    ids = {s.span_id for s in a.incident}
    assert all(s.parent_id is None or s.parent_id in ids for s in a.incident)


def test_blind_services_emit_no_spans_and_leave_no_orphans():
    inc = incident(5, blind_rate=0.5)
    seen = {s.service for s in inc.incident}
    assert len(seen) < len(inc.services)
    ids = {s.span_id for s in inc.incident}
    assert all(s.parent_id is None or s.parent_id in ids for s in inc.incident)


def test_scores_do_not_depend_on_service_order_or_padding():
    torch.manual_seed(0)
    g, big = build_graph(incident(1)), build_graph(incident(2, n=20))
    model = RootCauseNet().eval()
    x, adj, mask, _, _ = collate([g])
    base = model(x, adj, mask)[0][0]
    p = torch.randperm(len(g.services))
    moved = model(x[:, p], adj[:, p][:, :, p], mask)[0][0]
    assert torch.allclose(base[p], moved, atol=1e-4)
    x, adj, mask, _, _ = collate([g, big])
    assert torch.allclose(model(x, adj, mask)[0][0, :len(p)], base, atol=1e-4)


def test_mlp_ignores_edges_and_gnn_uses_them():
    torch.manual_seed(0)
    x, adj, mask, _, _ = collate([build_graph(incident(1))])
    for use_graph in (False, True):
        m = RootCauseNet(use_graph).eval()
        same = torch.allclose(m(x, adj, mask)[0], m(x, torch.zeros_like(adj), mask)[0])
        assert same is not use_graph


def test_ties_count_against_the_method():
    assert ranks(torch.zeros(1, 4), torch.tensor([2])).item() == 4


def test_jaeger_round_trip_keeps_structure():
    inc = incident(4, with_metrics=False)
    back = parse_jaeger(jaeger(inc.incident))
    assert len(back) == len(inc.incident)
    a, b = summarise(inc.incident), summarise(back)
    assert a.keys() == b.keys()
    assert all(a[k]["self"][0] == pytest.approx(b[k]["self"][0], abs=0.01) for k in a)


def test_api():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    r = client.post("/api/simulate", json={"seed": 1, "services": 10})
    assert r.status_code == 200
    assert sum(s["score"] for s in r.json()["suspects"]) == pytest.approx(1, abs=1e-3)
    inc = incident(4)
    body = {"baseline": jaeger(inc.baseline), "incident": jaeger(inc.incident)}
    r = client.post("/api/analyze", json=body)
    assert r.status_code == 200 and r.json()["truth"] is None
    assert client.post("/api/analyze", json={"baseline": {}, "incident": {}}).status_code == 422
    assert client.post("/api/simulate", json={"services": 999}).status_code == 422


def test_trained_model_finds_an_obvious_fault_from_traces_alone():
    def window(db_ms):
        out = []
        for i in range(40):
            wobble = 1 + (i % 5) / 50
            db = db_ms * wobble
            out += [Span(f"t{i}", f"a{i}", None, "frontend", 0, 20 + db, False),
                    Span(f"t{i}", f"b{i}", f"a{i}", "orders", 5, 10 + db, False),
                    Span(f"t{i}", f"c{i}", f"b{i}", "database", 10, db, False)]
        return out
    top = analyze(incident_from_spans(window(10), window(45)))["suspects"][0]
    assert top["service"] == "database"
