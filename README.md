# WorldPlan: Learning Action-Conditioned Database Dynamics for Workload-Aware Query Optimization

Core implementation of **WorldPlan**, a stateful query optimizer for PostgreSQL 16 that models how candidate physical plans reshape shared buffer residency across upcoming queries and selects plans under explicit Step-0 latency risk bounds.

## Project Structure

```text
WorldPlan/
├── README.md                  # Architecture overview, setup, CLI, and Python API guide
├── requirements.txt           # Minimal runtime dependencies (numpy, torch, psycopg)
├── run_worldplan.py           # Unified CLI entry point (`collect`, `train`, `optimize`)
└── worldplan/
    ├── __init__.py            # Public package exports
    ├── config.py              # WorldPlanConfig hyperparameters, operator vocabulary, and hint arms
    ├── postgres.py            # PostgreSQL 16 catalog stripe parser, EXPLAIN plan binder, lock-free
    │                          #   pg_statio observer, and pg_buffercache / pg_prewarm snapshot manager
    ├── world_model.py         # OG-DBWM: KKT capped-simplex projection, Step-0 contextual Transformer,
    │                          #   monotone rollout cost head, and ring-bypass + Clock-Sweep kernel
    ├── dacr.py                # DACR: downstream I/O sensitivity, restored-snapshot counterfactual
    │                          #   branch collection, and joint L_s0 + L_seq + L_cf ensemble training
    └── planner.py             # RC-WMP & WorldPlan-0Q: vectorized CPU ensemble rollouts, reference-
                               #   relative horizon discounting, one-sided conformal gate, and Kalman filter
```

## Core Method Modules

1. **Operator-Grounded Database World Model (`OG-DBWM`, `worldplan/world_model.py`)**
   - Summarizes buffer state over physical value stripes $(\hat{M}_t, \hat{w}_t, \hat{P}_t)$ with $G = 16$ stripes per relation and B-tree index using `pg_stats` physical correlation and Cardenas-Yao block estimation (`worldplan/postgres.py`).
   - Enforces PostgreSQL `BAS_BULKREAD` ring-buffer bypass (`relpages > B / 4`), Clock-Sweep warmth eviction, and fast primal-dual KKT bisection projection onto the page-weighted capacity simplex $\mathcal{C}_B$.
   - Combines a Step-0 cache-contextualized operator-tree Transformer with an amortized monotone rollout cost head.

2. **Decision-Aligned Counterfactual Rollout Training (`DACR`, `worldplan/dacr.py`)**
   - Captures live buffer states via `pg_buffercache` and replays distinct candidate plan branches from identical restored memory states (`pg_ctl restart` + `POSIX_FADV_DONTNEED` + two-pass stratified `pg_prewarm`).
   - Jointly trains Step-0 latency, downstream-sensitivity-weighted I/O state transitions, pairwise counterfactual log-regret ranking, synergy magnitude calibration, and catastrophic slowdown margins.

3. **Reliability-Constrained Planning & Zero-Queue Mode (`RC-WMP` & `WorldPlan-0Q`, `worldplan/planner.py`)**
   - Discounts predicted future cost savings relative to the native PostgreSQL plan so model uncertainty shrinks multi-step rollouts smoothly toward Step-0 estimates without biasing toward uncertain states.
   - Applies a ring-protection-aware, one-sided adaptive conformal Step-0 gate ($\hat{q}_t \in [0.94, 1.38]$) with automatic fallback to native PostgreSQL 16.
   - Updates stripe beliefs online from lock-free `pg_statio` block hit/read deltas via a diagonal Kalman filter, and supports **WorldPlan-0Q** (`PrototypeTransitionMemory`) when no upcoming query queue is exposed.

## Installation & Prerequisites

- **PostgreSQL 16** with `pg_hint_plan`, `pg_buffercache`, and `pg_prewarm` enabled in `shared_preload_libraries`.
- **Python 3.10+**:

```bash
pip install -r requirements.txt
```

## Command-Line Usage

Prepare a SQL workload file in JSON or JSONL format where each item specifies `qid`, `template_id`, `sql`, and optional numeric range `predicates` (`[[table, column, low, high], ...]`).

### 1. Collect Sequential Windows & Counterfactual Snapshots (`DACR`)

```bash
python run_worldplan.py collect \
  --dsn "host=127.0.0.1 port=5432 user=postgres dbname=mydb" \
  --pg-data-dir /var/lib/postgresql/16/main \
  --workload ./workload_train.jsonl \
  --output ./artifacts/train_traces.pkl \
  --cf-anchors 16 \
  --horizon 4
```

### 2. Train WorldPlan Ensemble

```bash
python run_worldplan.py train \
  --traces ./artifacts/train_traces.pkl \
  --checkpoint ./artifacts/worldplan_ens.pt \
  --epochs 40 \
  --ensemble-size 5 \
  --horizon 4 \
  --device cuda
```

### 3. Run Online Stateful Optimization (`RC-WMP` / `WorldPlan-0Q`)

With lookahead queue (`WorldPlan`, $H = 4$):

```bash
python run_worldplan.py optimize \
  --dsn "host=127.0.0.1 port=5432 user=postgres dbname=mydb" \
  --checkpoint ./artifacts/worldplan_ens.pt \
  --workload ./workload_eval.jsonl \
  --horizon 4 \
  --output ./artifacts/eval_summary.json
```

Without lookahead queue (`WorldPlan-0Q`):

```bash
python run_worldplan.py optimize \
  --dsn "host=127.0.0.1 port=5432 user=postgres dbname=mydb" \
  --checkpoint ./artifacts/worldplan_ens.pt \
  --workload ./workload_eval.jsonl \
  --zero-queue
```

## Python API Quickstart

```python
from worldplan import PGPlanExecutor, WorldPlanEngine, extract_catalog_meta

dsn = "host=127.0.0.1 port=5432 user=postgres dbname=mydb"
meta = extract_catalog_meta(dsn)
executor = PGPlanExecutor(dsn, meta)

engine = WorldPlanEngine.from_checkpoint("./artifacts/worldplan_ens.pt", device="cpu")
engine.reset_online_state(relpages=meta.relpages, buffer_blocks=meta.buffer_blocks, cold_start=True)

# 1. Select candidate hint arm for incoming query q_t with lookahead queue
cands_t, _ = executor.explain_candidates(q_t)
decision = engine.select_plan(
    cur_q=q_t,
    cur_candidates=cands_t,
    future_queue_candidates=future_cands_window,
    zero_queue_mode=False,
)
chosen_arm = decision["arm_idx"]

# 2. Execute on PostgreSQL 16 and assimilate lock-free pg_statio counters
exec_obs = executor.execute_plan(q_t, chosen_arm)
engine.assimilate_and_advance(
    cands_t[chosen_arm],
    exec_obs,
    decision["pred_mean_ms"],
    decision["pred_std_ms"],
)
```
