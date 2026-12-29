# TraceGraph

Finds the likely root cause of a microservice incident from distributed traces, using a graph neural network (GNN).

When one service breaks, the services that call it slow down or fail too. TraceGraph compares a healthy window with the incident window, builds a graph of who calls whom, and ranks every service as a suspect with supporting evidence.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn tracegraph.api:app
```

Open http://127.0.0.1:8000. A trained model is included.

| Task | Command |
|---|---|
| Analyse the sample traces | `python -m tracegraph.analyze --baseline samples/baseline.json --incident samples/incident.json` |
| Run the tests | `python -m pytest` |
| Quick training check | `python -m tracegraph.train --quick` |
| Full training and evaluation (about 11 minutes on 2 CPU cores) | `python -m tracegraph.train` |

To use your own data, export both windows from Jaeger as JSON. The API accepts the same format at `POST /api/analyze`, as `{"baseline": ..., "incident": ...}`.

The API has no login and no upload size limit. Keep it on your own machine or add both before deploying it.

## How it works

1. `simulator.py` creates random systems, requests and faults (latency, error, CPU, memory, network).
2. `graph.py` turns spans into a graph. Each service gets 9 change features, such as own time, errors that started there, CPU and memory.
3. `model.py` passes messages between callers and callees for three rounds, then scores each service and predicts a fault type.
4. `train.py` trains the models and compares them on systems never used in training.
5. `analyze.py`, `api.py` and `dashboard.html` present the ranking and evidence.

## Results

How often the true root cause was ranked first (top 1) or in the first three (top 3), on simulated data. Trained models are averaged over 5 runs.

| Method | Unseen systems, top 1 | top 3 | Larger systems, top 1 | top 3 | 20% untraced, top 1 | top 3 |
|---|---|---|---|---|---|---|
| Random guess | 7.7% | 23.2% | 3.1% | 9.2% | 7.8% | 23.3% |
| Slowest service | 35.1% | 51.5% | 30.4% | 39.8% | 34.3% | 44.7% |
| Combined rule (no training) | 74.8% | 82.0% | 73.2% | 79.0% | 65.9% | 73.9% |
| MLP, no graph | 80.0% | 84.9% | 75.6% | 80.0% | 68.5% | 79.4% |
| GNN, shuffled edges | 78.4% | 82.9% | 75.7% | 79.8% | 67.8% | 78.7% |
| **TraceGraph GNN** | **85.3%** | **98.1%** | **84.2%** | **97.2%** | **80.0%** | **96.6%** |

The GNN's top-1 lead over the MLP on unseen systems is 5.3 points (95% interval 3.4 to 7.4, resampling whole systems). Shuffling the edges removes the gain, so the real call structure is what helps.

### Where the gain comes from

Top-1 accuracy by fault, on unseen systems:

| Fault | MLP, no graph | TraceGraph GNN |
|---|---|---|
| Latency | 97.1% | 89.0% |
| Error | 97.1% | 97.7% |
| CPU | 98.9% | 97.8% |
| Memory | 98.8% | 96.8% |
| Network | 5.6% | 43.6% |

On fully traced systems the overall gain comes almost entirely from network faults, and the GNN is **worse** on latency faults. A network fault shows up as extra time in the caller, so a model without the graph has little chance. The GNN sometimes confuses the two: it blames a callee's network when the caller itself is slow. When 20% of services are untraced, the GNN also does better on latency and error faults.

## Limits

- **All results are on synthetic data.** The simulator's fault behaviour is assumed, not measured, and training and test data share those assumptions. Real accuracy is unknown.
- Every incident has exactly one root cause.
- Scores rank suspects. They are not calibrated probabilities.
- The Jaeger loader reads traces only, not metrics, so CPU and memory evidence is missing there. It has been tested on generated files, not on an export from a live Jaeger server.
- With Jaeger input, services that emit no spans are not in the graph and cannot be suspected.

## Next steps

1. Test on [RCAEval](https://github.com/phamquiluan/RCAEval), a public benchmark. Compare against a ranker that ignores telemetry, because its faults hit only a few services.
2. Read client and server spans separately. The gap between them measures network delay directly and should reduce the latency and network mix-ups.
3. Add Prometheus metrics to the real-data path.
