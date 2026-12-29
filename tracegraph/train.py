"""Train the models and compare them on systems they have never seen.

    python -m tracegraph.train            full run
    python -m tracegraph.train --quick    small smoke run (does not overwrite results)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from .graph import ServiceGraph, build_graph
from .model import RULES, RootCauseNet, collate
from .simulator import make_incident, make_system

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

# name: (systems, incidents per system, min services, max services, blind rate)
SPLITS = {
    "train": (120, 20, 8, 20, None),       # None = blind rate drawn from 0 to 0.25
    "val": (25, 16, 8, 20, None),
    "test_unseen": (40, 20, 8, 20, 0.0),
    "test_large": (25, 20, 28, 40, 0.0),
    "test_blind": (40, 20, 8, 20, 0.2),
}
QUICK = {k: (max(4, v[0] // 12), 5, *v[2:]) for k, v in SPLITS.items()}


def _one_system(job) -> list[ServiceGraph]:
    split, index, count, lo, hi, blind = job
    rng = random.Random(f"{split}-{index}")     # splits never share a system
    system = make_system(rng, rng.randint(lo, hi))
    training = split in ("train", "val")
    return [build_graph(make_incident(
        rng, system,
        blind_rate=rng.uniform(0, 0.25) if blind is None else blind,
        with_metrics=not (training and rng.random() < 0.2)), system=index)
        for _ in range(count)]


def make_data(splits: dict) -> dict[str, list[ServiceGraph]]:
    out = {}
    with ProcessPoolExecutor() as pool:
        for name, (systems, count, lo, hi, blind) in splits.items():
            jobs = [(name, i, count, lo, hi, blind) for i in range(systems)]
            out[name] = [g for gs in pool.map(_one_system, jobs) for g in gs]
    return out


def shuffled(g: ServiceGraph, seed: int) -> ServiceGraph:
    """Control: same number of edges, attached to the wrong services."""
    p = torch.randperm(len(g.services), generator=torch.Generator().manual_seed(seed))
    return ServiceGraph(g.services, g.x, g.adj[p][:, p], g.raw, g.root, g.fault, g.system)


def ranks(scores: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    """Rank of the true root, 1 = best. Ties count against the method."""
    return (scores >= scores.gather(1, roots[:, None])).sum(1)


@torch.no_grad()
def evaluate(model: RootCauseNet, graphs: list[ServiceGraph]):
    model.eval()
    x, adj, mask, root, fault = collate(graphs)
    scores, types = model(x, adj, mask)
    at_top = types[torch.arange(len(graphs)), scores.argmax(1)].argmax(1)
    both = (scores.argmax(1) == root) & (at_top == fault)
    return ranks(scores, root), both.float().mean().item()


def fit(train, val, seed: int, use_graph: bool, epochs: int) -> RootCauseNet:
    torch.manual_seed(seed)
    model = RootCauseNet(use_graph)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, adj, mask, root, fault = collate(train)
    best, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(train)).split(64):
            scores, types = model(x[idx], adj[idx], mask[idx])
            at_root = types[torch.arange(len(idx)), root[idx]]
            loss = F.cross_entropy(scores, root[idx]) + 0.3 * F.cross_entropy(at_root, fault[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        mrr = (1 / evaluate(model, val)[0].float()).mean().item()   # validation only
        if mrr > best:
            best, best_state = mrr, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def summary(r: torch.Tensor) -> dict:
    """r: ranks, shape [seeds, incidents]."""
    return {"top1": (r == 1).float().mean().item(), "top3": (r <= 3).float().mean().item(),
            "mrr": (1 / r.float()).mean().item(),
            "top1_seed_std": (r == 1).float().mean(1).std(unbiased=False).item()}


def gap_interval(a: torch.Tensor, b: torch.Tensor, systems: list[int], reps: int = 2000) -> dict:
    """95% interval for the top-1 gap a - b, resampling whole systems."""
    diff = (a == 1).float().mean(0) - (b == 1).float().mean(0)
    s = torch.tensor(systems)
    per = torch.stack([diff[s == k].mean() for k in s.unique()])
    pick = torch.randint(len(per), (reps, len(per)), generator=torch.Generator().manual_seed(0))
    boots = per[pick].mean(1)
    return {"gap": per.mean().item(), "low": boots.quantile(0.025).item(),
            "high": boots.quantile(0.975).item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs = 2, 5
    t0 = time.time()
    data = make_data(QUICK if args.quick else SPLITS)
    print({k: len(v) for k, v in data.items()}, f"generated in {time.time() - t0:.0f}s")

    variants = {"MLP (no graph)": (False, False), "GNN, shuffled edges": (True, True),
                "TraceGraph GNN": (True, False)}
    models: dict[str, list[RootCauseNet]] = {}
    for name, (use_graph, shuffle) in variants.items():
        tr, va = data["train"], data["val"]
        if shuffle:
            tr = [shuffled(g, i) for i, g in enumerate(tr)]
            va = [shuffled(g, i) for i, g in enumerate(va)]
        models[name] = [fit(tr, va, s, use_graph, args.epochs) for s in range(args.seeds)]
        print(f"trained {name} ({time.time() - t0:.0f}s)")

    report: dict = {"seeds": args.seeds, "splits": {}}
    for split in [s for s in data if s.startswith("test")]:
        gs = data[split]
        rows = {"Random guess": {
            "top1": sum(1 / len(g.services) for g in gs) / len(gs),
            "top3": sum(3 / len(g.services) for g in gs) / len(gs),
            "mrr": sum(sum(1 / k for k in range(1, len(g.services) + 1)) / len(g.services)
                       for g in gs) / len(gs)}}
        for name, rule in RULES.items():
            r = torch.stack([ranks(rule(g)[None], torch.tensor([g.root]))[0] for g in gs])
            rows[name] = summary(r[None])
        saved = {}
        for name, (_, shuffle) in variants.items():
            use = [shuffled(g, i) for i, g in enumerate(gs)] if shuffle else gs
            res = [evaluate(m, use) for m in models[name]]
            saved[name] = torch.stack([r for r, _ in res])
            rows[name] = summary(saved[name])
            rows[name]["top1_and_fault"] = sum(f for _, f in res) / len(res)
        faults = torch.tensor([g.fault for g in gs])
        from .simulator import FAULTS
        by_fault = {f: {n: (r[:, faults == i] == 1).float().mean().item()
                        for n, r in saved.items()} for i, f in enumerate(FAULTS)}
        systems = [g.system for g in gs]
        report["splits"][split] = {
            "incidents": len(gs), "methods": rows, "top1_by_fault": by_fault,
            "gnn_minus_mlp": gap_interval(saved["TraceGraph GNN"], saved["MLP (no graph)"], systems)}
        print(f"\n{split}")
        for name, m in rows.items():
            print(f"  {name:22s} top1 {m['top1']:.3f}  top3 {m['top3']:.3f}  mrr {m['mrr']:.3f}")
        print("  GNN - MLP top1:", {k: round(v, 3) for k, v in
                                    report["splits"][split]["gnn_minus_mlp"].items()})
    if not args.quick:
        ARTIFACTS.mkdir(exist_ok=True)
        m = models["TraceGraph GNN"][0]     # seed 0, fixed in advance, not picked on test
        torch.save({"config": m.config, "state": m.state_dict()}, ARTIFACTS / "model.pt")
        (ARTIFACTS / "results.json").write_text(json.dumps(report, indent=2))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
