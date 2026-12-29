"""HTTP API and dashboard. Run: uvicorn tracegraph.api:app"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .analyze import MODEL_PATH, analyze, incident_from_spans, parse_jaeger
from .simulator import make_incident, make_system

app = FastAPI(title="TraceGraph")


class SimulateRequest(BaseModel):
    seed: int = 1
    services: int = Field(12, ge=5, le=30)
    fault: Literal["latency", "error", "cpu", "memory", "network"] | None = None
    blind_rate: float = Field(0.0, ge=0, le=0.5)


class AnalyzeRequest(BaseModel):
    baseline: dict
    incident: dict


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict:
    rng = random.Random(f"demo-{req.seed}")
    system = make_system(rng, req.services)
    return analyze(make_incident(rng, system, fault=req.fault, blind_rate=req.blind_rate))


@app.post("/api/analyze")
def analyze_traces(req: AnalyzeRequest) -> dict:
    try:
        return analyze(incident_from_spans(parse_jaeger(req.baseline), parse_jaeger(req.incident)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/results")
def results() -> dict:
    path = MODEL_PATH.with_name("results.json")
    if not path.exists():
        raise HTTPException(404, "No results yet. Run: python -m tracegraph.train")
    return json.loads(path.read_text())


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(Path(__file__).with_name("dashboard.html"))
