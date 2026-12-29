"""The GNN, written in plain PyTorch, plus the simple baselines it has to beat."""
from __future__ import annotations

import torch
from torch import nn

from .graph import FEATURES, ServiceGraph
from .simulator import FAULTS


class Layer(nn.Module):
    """One round of message passing, with callers and callees kept separate."""

    def __init__(self, dim: int, use_graph: bool):
        super().__init__()
        self.own = nn.Linear(dim, dim)
        self.use_graph = use_graph
        if use_graph:
            self.callee_mean = nn.Linear(dim, dim, bias=False)
            self.callee_max = nn.Linear(dim, dim, bias=False)
            self.caller_mean = nn.Linear(dim, dim, bias=False)
            self.caller_max = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.1)

    @staticmethod
    def _pool(h: torch.Tensor, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        deg = adj.sum(-1, keepdim=True)
        mean = adj @ h / deg.clamp(min=1)
        spread = h.unsqueeze(1).masked_fill(adj.unsqueeze(-1) == 0, -1e9)
        biggest = spread.max(2).values.masked_fill(deg == 0, 0.0)
        return mean, biggest

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        m = self.own(h)
        if self.use_graph:
            mean, big = self._pool(h, adj)                       # services I call
            m = m + self.callee_mean(mean) + self.callee_max(big)
            mean, big = self._pool(h, adj.transpose(1, 2))       # services that call me
            m = m + self.caller_mean(mean) + self.caller_max(big)
        return self.norm(h + self.drop(torch.relu(m)))


class RootCauseNet(nn.Module):
    """Scores every service as a suspect and predicts a fault type for each.

    use_graph=False removes only the neighbour terms, which gives a fair MLP baseline.
    """

    def __init__(self, use_graph: bool = True, dim: int = 64, layers: int = 3):
        super().__init__()
        self.config = {"use_graph": use_graph, "dim": dim, "layers": layers}
        self.inp = nn.Linear(len(FEATURES), dim)
        self.layers = nn.ModuleList(Layer(dim, use_graph) for _ in range(layers))
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.fault = nn.Linear(dim, len(FAULTS))

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor):
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            h = layer(h, adj)
        return self.score(h).squeeze(-1).masked_fill(~mask, -1e9), self.fault(h)


def collate(graphs: list[ServiceGraph]):
    n = max(len(g.services) for g in graphs)
    x = torch.zeros(len(graphs), n, len(FEATURES))
    adj = torch.zeros(len(graphs), n, n)
    mask = torch.zeros(len(graphs), n, dtype=torch.bool)
    for i, g in enumerate(graphs):
        k = len(g.services)
        x[i, :k], adj[i, :k, :k], mask[i, :k] = g.x, g.adj, True
    return (x, adj, mask, torch.tensor([g.root for g in graphs]),
            torch.tensor([g.fault for g in graphs]))


# Rule-based baselines: each returns one score per service.
def _col(g: ServiceGraph, name: str) -> torch.Tensor:
    return g.x[:, FEATURES.index(name)]


def slowest_service(g: ServiceGraph) -> torch.Tensor:
    """What an on-call engineer sees first: the biggest rise in total latency."""
    return _col(g, "duration_log2")


def self_time_rule(g: ServiceGraph) -> torch.Tensor:
    return _col(g, "self_time_log2")


def combined_rule(g: ServiceGraph) -> torch.Tensor:
    """Hand-tuned mix of own time, own errors, CPU and memory. No training."""
    return (_col(g, "self_time_log2") + 5 * _col(g, "own_error_rate").clamp(min=0)
            + _col(g, "cpu").clamp(min=0) + 1.5 * _col(g, "memory").clamp(min=0))


RULES = {"Slowest service": slowest_service, "Self-time rule": self_time_rule,
         "Combined rule": combined_rule}
