from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import Any

from worldplan import (
    HINT_ARMS,
    PGPlanExecutor,
    QueryInstance,
    WorldPlanConfig,
    WorldPlanEngine,
    collect_dacr_traces,
    extract_catalog_meta,
    train_worldplan_ensemble,
)
from worldplan.postgres import restart_pg_cold


def load_query_stream(path: str) -> list[QueryInstance]:
    """Load a SQL query stream from JSON or JSONL (`[{"qid": ..., "template_id": ..., "sql": ..., "predicates": ...}]`)."""
    with open(path, encoding="utf-8") as f:
        raw = f.read().strip()
    items: list[dict[str, Any]] = (
        json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )
    return [
        QueryInstance(
            qid=str(it["qid"]),
            template_id=str(it.get("template_id", it["qid"])),
            sql=str(it["sql"]),
            predicates=[tuple(p) for p in it.get("predicates", [])],
        )
        for it in items
    ]


def cmd_collect(args: argparse.Namespace) -> None:
    meta = extract_catalog_meta(args.dsn, num_buckets=args.num_buckets)
    executor = PGPlanExecutor(args.dsn, meta, num_buckets=args.num_buckets)
    stream = load_query_stream(args.workload)
    payload = collect_dacr_traces(
        executor=executor,
        stream=stream,
        reset_fn=lambda: restart_pg_cold(args.pg_data_dir, args.pg_ctl),
        num_cf_anchors=args.cf_anchors,
        horizon=args.horizon,
        seed=args.seed,
    )
    executor.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(payload, f)
    print(
        f"Saved {len(payload['seq_windows'])} sequential windows and "
        f"{len(payload['cf_anchors'])} counterfactual anchors -> {args.output}"
    )


def cmd_train(args: argparse.Namespace) -> None:
    with open(args.traces, "rb") as f:
        data = pickle.load(f)
    cfg = WorldPlanConfig(
        num_buckets=args.num_buckets,
        ensemble_size=args.ensemble_size,
        horizon=args.horizon,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )
    engine = WorldPlanEngine(cfg, device=args.device)
    stats = train_worldplan_ensemble(
        engine=engine,
        seq_windows=data["seq_windows"],
        cf_anchors=data["cf_anchors"],
        relpages=data["relpages"],
        buffer_blocks=data["buffer_blocks"],
        seed=args.seed,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.checkpoint)), exist_ok=True)
    engine.save_checkpoint(args.checkpoint)
    print(f"Saved trained WorldPlan checkpoint -> {args.checkpoint} | losses={stats}")


def cmd_optimize(args: argparse.Namespace) -> None:
    meta = extract_catalog_meta(args.dsn, num_buckets=args.num_buckets)
    executor = PGPlanExecutor(args.dsn, meta, num_buckets=args.num_buckets)
    stream = load_query_stream(args.workload)

    engine = WorldPlanEngine.from_checkpoint(args.checkpoint, device="cpu")
    engine.reset_online_state(meta.relpages, meta.buffer_blocks, cold_start=not args.warm_start)

    cand_window: dict[int, list[dict[str, Any]]] = {}
    h_pre = 0 if args.zero_queue else args.horizon
    for idx in range(min(len(stream), h_pre + 1)):
        cands, _ = executor.explain_candidates(stream[idx], use_template_cache=True)
        cand_window[idx] = cands
        engine.prewarm_queue_plans(cands)

    records = []
    total_exec_ms = 0.0
    for t, q in enumerate(stream):
        if t not in cand_window:
            cand_window[t], _ = executor.explain_candidates(q, use_template_cache=True)
        if not args.zero_queue:
            tail = t + args.horizon
            if tail < len(stream) and tail not in cand_window:
                fc, _ = executor.explain_candidates(stream[tail], use_template_cache=True)
                cand_window[tail] = fc
                engine.prewarm_queue_plans(fc)

        cands_t = cand_window.pop(t)
        fut_cands = (
            None
            if args.zero_queue
            else [cand_window[s] for s in range(t + 1, min(len(stream), t + 1 + args.horizon))]
        )
        decision = engine.select_plan(
            cur_q=q,
            cur_candidates=cands_t,
            future_queue_candidates=fut_cands,
            explain_fn=lambda fq: executor.explain_candidates(fq, use_template_cache=True),
            zero_queue_mode=args.zero_queue,
            override_horizon=args.horizon,
        )
        arm = int(decision["arm_idx"])
        obs = executor.execute_plan(q, arm)
        kalman_ms = engine.assimilate_and_advance(
            cands_t[arm], obs, decision["pred_mean_ms"], decision["pred_std_ms"]
        )
        total_exec_ms += float(obs["latency_ms"])
        records.append(
            {
                "qid": q.qid,
                "chosen_arm": HINT_ARMS[arm][0],
                "latency_ms": round(float(obs["latency_ms"]), 3),
                "hits": int(obs["total_hits"]),
                "reads": int(obs["total_reads"]),
                "rollout_ms": round(float(decision["rollout_ms"]), 3),
                "kalman_ms": round(float(kalman_ms), 3),
            }
        )

    executor.close()
    summary = {"num_queries": len(records), "total_exec_ms": round(total_exec_ms, 2), "queries": records}
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(f"Completed {len(records)} queries | total execution time = {total_exec_ms / 1000.0:.3f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="WorldPlan core CLI (`collect`, `train`, `optimize`).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect sequential windows and DACR counterfactual snapshots.")
    p_col.add_argument("--dsn", required=True, help="PostgreSQL 16 connection string.")
    p_col.add_argument("--pg-data-dir", required=True, help="Local PostgreSQL 16 data directory for snapshot resets.")
    p_col.add_argument("--pg-ctl", default="pg_ctl", help="Path to `pg_ctl` binary.")
    p_col.add_argument("--workload", required=True, help="Path to SQL stream JSON/JSONL file.")
    p_col.add_argument("--output", required=True, help="Output `.pkl` trace file.")
    p_col.add_argument("--cf-anchors", type=int, default=16)
    p_col.add_argument("--horizon", type=int, default=4)
    p_col.add_argument("--num-buckets", type=int, default=16)
    p_col.add_argument("--seed", type=int, default=42)
    p_col.set_defaults(func=cmd_collect)

    p_trn = sub.add_parser("train", help="Train a WorldPlan ensemble checkpoint (`DACR`).")
    p_trn.add_argument("--traces", required=True, help="Input `.pkl` file from `collect`.")
    p_trn.add_argument("--checkpoint", required=True, help="Output `.pt` checkpoint path.")
    p_trn.add_argument("--epochs", type=int, default=40)
    p_trn.add_argument("--ensemble-size", type=int, default=5)
    p_trn.add_argument("--horizon", type=int, default=4)
    p_trn.add_argument("--num-buckets", type=int, default=16)
    p_trn.add_argument("--batch-size", type=int, default=192)
    p_trn.add_argument("--lr", type=float, default=1.8e-3)
    p_trn.add_argument("--seed", type=int, default=42)
    p_trn.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_trn.set_defaults(func=cmd_train)

    p_opt = sub.add_parser("optimize", help="Run online stateful query optimization (`RC-WMP` / `WorldPlan-0Q`).")
    p_opt.add_argument("--dsn", required=True, help="PostgreSQL 16 connection string.")
    p_opt.add_argument("--checkpoint", required=True, help="Trained `.pt` checkpoint path.")
    p_opt.add_argument("--workload", required=True, help="Path to SQL stream JSON/JSONL file.")
    p_opt.add_argument("--horizon", type=int, default=4)
    p_opt.add_argument("--num-buckets", type=int, default=16)
    p_opt.add_argument("--zero-queue", action="store_true", help="Enable WorldPlan-0Q mode.")
    p_opt.add_argument("--warm-start", action="store_true", help="Initialize belief for a warm buffer pool.")
    p_opt.add_argument("--output", default=None, help="Optional JSON execution log output path.")
    p_opt.set_defaults(func=cmd_optimize)

    parsed = parser.parse_args()
    parsed.func(parsed)


if __name__ == "__main__":
    main()
