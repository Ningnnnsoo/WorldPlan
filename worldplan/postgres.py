from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None

from worldplan.config import HINT_ARMS


def _require_psycopg() -> Any:
    if psycopg is None:
        raise RuntimeError("psycopg is required for PostgreSQL execution. Install via `pip install psycopg[binary]`.")
    return psycopg


@dataclass
class CatalogMeta:
    """Schema-level entity metadata and equi-depth value-stripe boundaries from PostgreSQL catalogs."""

    dbname: str
    buffer_blocks: int
    entities: list[str]
    entity_idx: dict[str, int]
    is_index: list[bool]
    parent_table: dict[str, str]
    relpages: list[int]
    index_lead_col: dict[str, str]
    table_cluster_col: dict[str, tuple[str, float]]
    col_corr: dict[tuple[str, str], float]
    col_bounds: dict[tuple[str, str], list[float]]


@dataclass
class QueryInstance:
    """Incoming SQL query with optional parsed range predicates `(table, column, low, high)`."""

    qid: str
    template_id: str
    sql: str
    predicates: list[tuple[str, str, float, float]] = field(default_factory=list)


def _parse_pg_bound(val: str) -> float | None:
    val = val.strip().strip('"').strip("'")
    try:
        return float(val)
    except ValueError:
        pass
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", val)
    if m:
        return float(int(m.group(1)) * 10000 + int(m.group(2)) * 100 + int(m.group(3)))
    return None


def extract_catalog_meta(
    dsn: str,
    num_buckets: int = 16,
) -> CatalogMeta:
    """Extract storage entities, page counts, physical correlations, and histogram stripe bounds."""
    pg = _require_psycopg()
    with pg.connect(dsn) as conn:
        dbname = conn.execute("SELECT current_database();").fetchone()[0]
        buf_setting = conn.execute(
            "SELECT setting::bigint FROM pg_settings WHERE name = 'shared_buffers';"
        ).fetchone()[0]
        rows = conn.execute(
            """
            SELECT c.relname, c.relkind, GREATEST(c.relpages, 1) AS pages
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind IN ('r', 'i')
            ORDER BY c.relkind DESC, c.relname ASC;
            """
        ).fetchall()
        entities = [r[0] for r in rows]
        entity_idx = {name: i for i, name in enumerate(entities)}
        is_index = [r[1] == "i" for r in rows]
        relpages = [int(r[2]) for r in rows]

        idx_rows = conn.execute(
            """
            SELECT i.relname AS idx_name, t.relname AS tbl_name, a.attname AS lead_col
            FROM pg_index ix
            JOIN pg_class i ON i.oid = ix.indexrelid
            JOIN pg_class t ON t.oid = ix.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            LEFT JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = ix.indkey[0]
            WHERE n.nspname = 'public';
            """
        ).fetchall()
        parent_table: dict[str, str] = {}
        index_lead_col: dict[str, str] = {}
        for iname, tname, lcol in idx_rows:
            parent_table[iname] = tname
            if lcol:
                index_lead_col[iname] = lcol

        stat_rows = conn.execute(
            """
            SELECT tablename, attname, COALESCE(correlation, 0.0), histogram_bounds::text
            FROM pg_stats
            WHERE schemaname = 'public';
            """
        ).fetchall()
        col_corr: dict[tuple[str, str], float] = {}
        col_bounds: dict[tuple[str, str], list[float]] = {}
        table_cluster_col: dict[str, tuple[str, float]] = {}

        for tname, cname, corr, htxt in stat_rows:
            corr_f = float(corr)
            col_corr[(tname, cname)] = corr_f
            prev = table_cluster_col.get(tname)
            if prev is None or abs(corr_f) > abs(prev[1]):
                table_cluster_col[tname] = (cname, corr_f)
            if htxt and htxt.startswith("{") and htxt.endswith("}"):
                raw_items = htxt[1:-1].split(",")
                nums = [x for x in (_parse_pg_bound(it) for it in raw_items) if x is not None]
                if len(nums) >= 2:
                    qs = np.linspace(0, len(nums) - 1, num_buckets + 1)
                    edges = [float(np.interp(q, np.arange(len(nums)), nums)) for q in qs]
                    col_bounds[(tname, cname)] = edges

        return CatalogMeta(
            dbname=str(dbname),
            buffer_blocks=int(buf_setting),
            entities=entities,
            entity_idx=entity_idx,
            is_index=is_index,
            parent_table=parent_table,
            relpages=relpages,
            index_lead_col=index_lead_col,
            table_cluster_col=table_cluster_col,
            col_corr=col_corr,
            col_bounds=col_bounds,
        )


def restart_pg_cold(pg_data_dir: str, pg_ctl_bin: str = "pg_ctl") -> None:
    """Restart a local PostgreSQL instance to clear `shared_buffers` and drop OS page-cache hints."""
    log_path = os.path.join(pg_data_dir, "pg.log")
    subprocess.run([pg_ctl_bin, "-D", pg_data_dir, "-l", log_path, "restart", "-m", "fast"], check=True)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        base_dir = os.path.join(pg_data_dir, "base")
        for root, _, files in os.walk(base_dir):
            for fn in files:
                if fn.isdigit():
                    fp = os.path.join(root, fn)
                    try:
                        fd = os.open(fp, os.O_RDONLY)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.close(fd)
                    except OSError:
                        pass


class PGPlanExecutor:
    """
    PostgreSQL 16 plan binder, lock-free `pg_statio` observer, and DACR snapshot manager:
      - `EXPLAIN (FORMAT JSON)` candidate binding with Cardenas-Yao stripe access masks
      - Lock-free `pg_statio_user_tables` and `pg_statio_user_indexes` delta collection
      - `pg_buffercache` snapshot capture and two-pass stratified `pg_prewarm` restoration.
    """

    def __init__(
        self,
        dsn: str,
        meta: CatalogMeta,
        num_buckets: int = 16,
        statement_timeout_ms: int = 3500,
    ):
        self.dsn = dsn
        self.meta = meta
        self.num_buckets = num_buckets
        self.statement_timeout_ms = statement_timeout_ms
        self.conn = self._open_conn()
        self.explain_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self.template_skeleton_cache: dict[tuple[str, int], dict[str, Any]] = {}

    def _open_conn(self) -> Any:
        pg = _require_psycopg()
        conn = pg.connect(self.dsn, autocommit=True)
        conn.execute(f"SET statement_timeout = {self.statement_timeout_ms};")
        conn.execute("LOAD 'pg_hint_plan';")
        return conn

    def close(self) -> None:
        self.conn.close()

    def build_hint_prefix(self, q: QueryInstance, arm_idx: int) -> str:
        if arm_idx != 2:
            return HINT_ARMS[arm_idx][1]
        b_quarter = self.meta.buffer_blocks // 4
        large_targets = []
        for m in re.finditer(
            r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?",
            q.sql,
            re.IGNORECASE,
        ):
            tbl = m.group(1).lower()
            alias = (m.group(2) or tbl).lower()
            if alias in {"where", "on", "join", "group", "order", "limit", "inner", "left"}:
                alias = tbl
            eid = self.meta.entity_idx.get(tbl)
            if eid is not None and self.meta.relpages[eid] > b_quarter:
                large_targets.append(f"SeqScan({alias})")
        if large_targets:
            return "/*+ " + " ".join(large_targets) + " */ "
        return HINT_ARMS[2][1]

    def read_statio_snapshot(self) -> dict[str, tuple[int, int]]:
        self.conn.execute("SELECT pg_stat_force_next_flush(); SELECT pg_stat_clear_snapshot();")
        res: dict[str, tuple[int, int]] = {}
        t_rows = self.conn.execute(
            """
            SELECT relname,
                   COALESCE(heap_blks_hit, 0) + COALESCE(toast_blks_hit, 0),
                   COALESCE(heap_blks_read, 0) + COALESCE(toast_blks_read, 0)
            FROM pg_statio_user_tables;
            """
        ).fetchall()
        for rname, h, rd in t_rows:
            res[rname] = (int(h), int(rd))
        i_rows = self.conn.execute(
            """
            SELECT indexrelname, COALESCE(idx_blks_hit, 0), COALESCE(idx_blks_read, 0)
            FROM pg_statio_user_indexes;
            """
        ).fetchall()
        for iname, h, rd in i_rows:
            res[iname] = (int(h), int(rd))
        return res

    def explain_candidates(
        self, q: QueryInstance, use_template_cache: bool = True
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        plans = []
        for arm_idx, (arm_name, _) in enumerate(HINT_ARMS):
            tkey = (q.template_id, arm_idx)
            qkey = (q.qid, arm_idx)
            if qkey in self.explain_cache:
                pdesc = self.explain_cache[qkey]
            elif use_template_cache and tkey in self.template_skeleton_cache:
                pdesc = self._rebind_skeleton(self.template_skeleton_cache[tkey], q)
                self.explain_cache[qkey] = pdesc
            else:
                hinted_sql = self.build_hint_prefix(q, arm_idx) + q.sql
                raw = self.conn.execute(f"EXPLAIN (FORMAT JSON) {hinted_sql}").fetchone()[0]
                plan_root = raw[0]["Plan"] if isinstance(raw, list) else json.loads(raw)[0]["Plan"]
                pdesc = self._parse_plan_tree(plan_root, q, arm_idx, arm_name)
                self.explain_cache[qkey] = pdesc
                self.template_skeleton_cache.setdefault(tkey, pdesc)
            plans.append(pdesc)
        nat_cost = float(plans[0]["pg_total_cost"])
        for p in plans:
            p["pg_native_cost"] = nat_cost
        return plans, (time.perf_counter() - t0) * 1000.0

    def _compute_bucket_mask(self, entity: str, is_idx: bool, est_rows: float, q: QueryInstance) -> list[float]:
        g_cnt = self.num_buckets
        eid = self.meta.entity_idx[entity]
        n_pages = max(1, self.meta.relpages[eid])
        tbl = self.meta.parent_table.get(entity, entity) if is_idx else entity

        matched_preds = [p for p in q.predicates if p[0] == tbl]
        if is_idx:
            lead_col = self.meta.index_lead_col.get(entity)
            col_preds = [p for p in matched_preds if p[1] == lead_col]
            if col_preds and (tbl, lead_col) in self.meta.col_bounds:
                _, _, lo, hi = col_preds[0]
                edges = self.meta.col_bounds[(tbl, lead_col)]
                mask = []
                for g in range(g_cnt):
                    b_lo, b_hi = edges[g], edges[g + 1]
                    if b_hi <= lo or b_lo >= hi:
                        mask.append(0.02 if g == 0 else 0.0)
                    else:
                        ov = (min(b_hi, hi) - max(b_lo, lo)) / max(b_hi - b_lo, 1e-6)
                        mask.append(float(np.clip(ov, 0.05, 1.0)))
                return mask
            yao = 1.0 - math.exp(-max(1.0, est_rows) / (n_pages * 40.0 + 1.0))
            return [float(np.clip(yao, 0.03, 1.0))] * g_cnt

        yao_prob = float(np.clip(1.0 - math.exp(-max(1.0, est_rows) / float(n_pages)), 0.01, 1.0))
        clust_info = self.meta.table_cluster_col.get(tbl)
        if clust_info and matched_preds:
            c_best, corr_best = clust_info
            c_preds = [p for p in matched_preds if p[1] == c_best]
            if c_preds and (tbl, c_best) in self.meta.col_bounds:
                _, _, lo, hi = c_preds[0]
                edges = self.meta.col_bounds[(tbl, c_best)]
                rho2 = float(corr_best ** 2)
                mask = []
                for g in range(g_cnt):
                    b_lo, b_hi = edges[g], edges[g + 1]
                    if b_hi <= lo or b_lo >= hi:
                        key_ov = 0.0
                    else:
                        key_ov = float(np.clip((min(b_hi, hi) - max(b_lo, lo)) / max(b_hi - b_lo, 1e-6), 0.02, 1.0))
                    mask.append(rho2 * key_ov + (1.0 - rho2) * yao_prob)
                return mask
        return [yao_prob] * g_cnt

    def _parse_plan_tree(self, root: dict[str, Any], q: QueryInstance, arm_idx: int, arm_name: str) -> dict[str, Any]:
        ops = []
        struct_tokens = []
        g_cnt = self.num_buckets

        def dfs(node: dict[str, Any], depth: int, loop_mult: float = 1.0) -> None:
            ntype = node.get("Node Type", "Unknown")
            rel = node.get("Relation Name")
            idx_name = node.get("Index Name")
            per_loop_rows = float(node.get("Plan Rows", 1.0))
            est_rows = max(1.0, per_loop_rows * loop_mult)
            est_width = float(node.get("Plan Width", 16.0))
            tot_cost = float(node.get("Total Cost", 1.0)) * loop_mult
            startup_cost = float(node.get("Startup Cost", 0.0)) * loop_mult
            struct_tokens.append(f"{depth}:{ntype}:{rel or ''}:{idx_name or ''}")

            if rel and rel in self.meta.entity_idx and ntype != "Index Only Scan":
                eid = self.meta.entity_idx[rel]
                n_pages = self.meta.relpages[eid]
                is_seq = ntype == "Seq Scan"
                ring_flag = 1.0 if (is_seq and n_pages > (self.meta.buffer_blocks // 4)) else 0.0
                if is_seq:
                    mask = [1.0] * g_cnt
                    est_blks = float(n_pages) * loop_mult
                else:
                    mask = self._compute_bucket_mask(rel, False, est_rows, q)
                    est_blks = max(1.0, float(n_pages) * (sum(mask) / float(g_cnt)))
                ops.append(
                    {
                        "op_type": ntype,
                        "entity": rel,
                        "eid": eid,
                        "is_index": False,
                        "is_seq": is_seq,
                        "ring_flag": ring_flag,
                        "depth": depth,
                        "loop_mult": loop_mult,
                        "est_rows": est_rows,
                        "est_width": est_width,
                        "est_blks": max(1.0, est_blks),
                        "relpages": n_pages,
                        "pg_cost": tot_cost,
                        "mask": mask,
                    }
                )

            if idx_name and idx_name in self.meta.entity_idx:
                ieid = self.meta.entity_idx[idx_name]
                in_pages = self.meta.relpages[ieid]
                imask = self._compute_bucket_mask(idx_name, True, est_rows, q)
                iest_blks = max(1.0, float(in_pages) * (sum(imask) / float(g_cnt)))
                ops.append(
                    {
                        "op_type": ntype + ":Index",
                        "entity": idx_name,
                        "eid": ieid,
                        "is_index": True,
                        "is_seq": False,
                        "ring_flag": 0.0,
                        "depth": depth,
                        "loop_mult": loop_mult,
                        "est_rows": est_rows,
                        "est_width": est_width,
                        "est_blks": iest_blks,
                        "relpages": in_pages,
                        "pg_cost": tot_cost * 0.3,
                        "mask": imask,
                    }
                )

            if rel is None and idx_name is None:
                ops.append(
                    {
                        "op_type": ntype,
                        "entity": None,
                        "eid": -1,
                        "is_index": False,
                        "is_seq": False,
                        "ring_flag": 0.0,
                        "depth": depth,
                        "loop_mult": loop_mult,
                        "est_rows": est_rows,
                        "est_width": est_width,
                        "est_blks": 0.0,
                        "relpages": 0,
                        "pg_cost": max(0.0, tot_cost - startup_cost),
                        "mask": [0.0] * g_cnt,
                    }
                )

            children = node.get("Plans", [])
            if ntype == "Nested Loop" and len(children) == 2:
                dfs(children[0], depth + 1, loop_mult)
                outer_total = max(1.0, float(children[0].get("Plan Rows", 1.0)) * loop_mult)
                inner_node_type = children[1].get("Node Type", "")
                inner_mult = loop_mult if inner_node_type in {"Materialize", "Hash"} else min(outer_total, 1e6)
                dfs(children[1], depth + 1, inner_mult)
            else:
                for ch in children:
                    dfs(ch, depth + 1, loop_mult)

        dfs(root, 0, 1.0)
        plan_hash = hashlib.md5("|".join(struct_tokens).encode("utf-8")).hexdigest()[:12]
        return {
            "cand_uid": f"{q.qid}:{arm_idx}",
            "arm_idx": arm_idx,
            "arm_name": arm_name,
            "plan_hash": plan_hash,
            "pg_total_cost": float(root.get("Total Cost", 1.0)),
            "pg_plan_rows": float(root.get("Plan Rows", 1.0)),
            "ops": ops,
        }

    def _rebind_skeleton(self, skel: dict[str, Any], q: QueryInstance) -> dict[str, Any]:
        g_cnt = float(self.num_buckets)
        new_ops = []
        for op in skel["ops"]:
            if op["eid"] >= 0 and not op["is_seq"]:
                mask = self._compute_bucket_mask(op["entity"], op["is_index"], op["est_rows"], q)
                cp = dict(op)
                cp["mask"] = mask
                cp["est_blks"] = max(1.0, float(op["relpages"]) * (sum(mask) / g_cnt))
                new_ops.append(cp)
            else:
                new_ops.append(op)
        out = {k: v for k, v in skel.items() if not k.startswith("_np_")}
        out["cand_uid"] = f"{q.qid}:{skel['arm_idx']}"
        out["ops"] = new_ops
        return out

    def execute_plan(self, q: QueryInstance, arm_idx: int) -> dict[str, Any]:
        sql_exec = self.build_hint_prefix(q, arm_idx) + q.sql
        before = self.read_statio_snapshot()
        t0 = time.perf_counter()
        timed_out = False
        pg = _require_psycopg()
        try:
            with self.conn.cursor() as cur:
                cur.execute(sql_exec)
                cur.fetchall()
        except pg.errors.QueryCanceled:
            timed_out = True
        lat_ms = (time.perf_counter() - t0) * 1000.0
        after = self.read_statio_snapshot()

        entity_hits: dict[int, int] = {}
        entity_reads: dict[int, int] = {}
        tot_hit = 0
        tot_read = 0
        for ename, (h1, r1) in after.items():
            h0, r0 = before.get(ename, (0, 0))
            dh = max(0, h1 - h0)
            dr = max(0, r1 - r0)
            if (dh > 0 or dr > 0) and ename in self.meta.entity_idx:
                eid = self.meta.entity_idx[ename]
                entity_hits[eid] = dh
                entity_reads[eid] = dr
                tot_hit += dh
                tot_read += dr

        return {
            "latency_ms": lat_ms,
            "timed_out": timed_out,
            "total_hits": tot_hit,
            "total_reads": tot_read,
            "entity_hits": entity_hits,
            "entity_reads": entity_reads,
        }

    def snapshot_buffer_pool(self) -> list[tuple[str, int, int]]:
        rows = self.conn.execute(
            """
            SELECT c.relname, b.relblocknumber::integer, COALESCE(b.usagecount, 1)::integer
            FROM pg_buffercache b
            JOIN pg_database d ON d.oid = b.reldatabase AND d.datname = current_database()
            JOIN pg_class c ON c.relfilenode = pg_relation_filenode(c.oid) AND c.relfilenode = b.relfilenode
            JOIN pg_namespace n ON n.oid = c.relnamespace AND n.nspname = 'public'
            WHERE b.relforknumber = 0 AND b.relblocknumber IS NOT NULL;
            """
        ).fetchall()
        return [(r[0], int(r[1]), int(r[2])) for r in rows]

    def restore_buffer_pool(
        self,
        snapshot: list[tuple[str, int, int]],
        reset_fn: Callable[[], None],
    ) -> None:
        """Reset PostgreSQL buffer state via `reset_fn` and replay two-pass stratified `pg_prewarm`."""
        self.conn.close()
        reset_fn()
        self.conn = self._open_conn()
        if not snapshot:
            return
        by_rel: dict[str, list[int]] = {}
        hot_by_rel: dict[str, list[int]] = {}
        for rel, blk, ucnt in snapshot:
            by_rel.setdefault(rel, []).append(blk)
            if ucnt >= 3:
                hot_by_rel.setdefault(rel, []).append(blk)

        def _prewarm_groups(groups: dict[str, list[int]]) -> None:
            stmts = []
            for rel, blks in groups.items():
                blks_s = sorted(set(blks))
                if not blks_s:
                    continue
                start = prev = blks_s[0]
                for b in blks_s[1:]:
                    if b == prev + 1:
                        prev = b
                    else:
                        stmts.append(f"SELECT pg_prewarm('{rel}'::regclass, 'buffer', 'main', {start}, {prev});")
                        start = prev = b
                stmts.append(f"SELECT pg_prewarm('{rel}'::regclass, 'buffer', 'main', {start}, {prev});")
            for i in range(0, len(stmts), 200):
                self.conn.execute("\n".join(stmts[i : i + 200]))

        _prewarm_groups(by_rel)
        _prewarm_groups(hot_by_rel)
