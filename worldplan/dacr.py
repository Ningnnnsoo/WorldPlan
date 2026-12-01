from __future__ import annotations

import math
import random
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from worldplan.planner import WorldPlanEngine
from worldplan.postgres import PGPlanExecutor, QueryInstance
from worldplan.world_model import featurize_plan_batch


class _AnalyticalStripeTracker:
    """Lightweight pre-training analytical stripe tracker used only during initial DACR trace collection."""

    def __init__(self, relpages: list[int], buffer_blocks: int, num_buckets: int = 16):
        self.relpages = np.asarray(relpages, dtype=np.float32)
        self.buffer_blocks = float(max(1, buffer_blocks))
        self.num_buckets = num_buckets
        self.M = np.zeros((len(relpages), num_buckets), dtype=np.float32)

    def update(self, plan: dict[str, Any], exec_obs: dict[str, Any]) -> None:
        ehits = exec_obs.get("entity_hits", {})
        ereads = exec_obs.get("entity_reads", {})
        for eid in set(ehits.keys()) | set(ereads.keys()):
            tot = ehits.get(eid, 0) + ereads.get(eid, 0)
            if tot > 0 and eid < len(self.relpages):
                r_obs = float(ehits.get(eid, 0)) / float(tot)
                self.M[eid] = 0.5 * self.M[eid] + 0.5 * r_obs

        b_quarter = self.buffer_blocks / 4.0
        admitted = np.zeros_like(self.M)
        touched_eids = set()
        for op in plan.get("ops", []):
            eid = op["eid"]
            if 0 <= eid < len(self.relpages):
                touched_eids.add(eid)
                if op["is_seq"] and self.relpages[eid] > b_quarter:
                    continue
                m_mask = np.asarray(op["mask"], dtype=np.float32)
                admitted[eid] = np.maximum(admitted[eid], (1.0 - self.M[eid]) * np.clip(m_mask, 0.0, 1.0) * 0.7)

        self.M = np.clip(self.M + admitted, 0.0, 1.0)
        pw = self.relpages[:, None] / float(self.num_buckets)
        used = float((self.M * pw).sum())
        if used > self.buffer_blocks:
            overflow = used - self.buffer_blocks
            untouched_mask = np.ones_like(self.M)
            for eid in touched_eids:
                untouched_mask[eid] = 0.2
            susc = self.M * untouched_mask
            denom = float((susc * pw).sum()) + 1e-6
            self.M = np.clip(self.M - overflow * (susc / denom), 0.0, 1.0)


def compute_future_sensitivity(
    fut_cand_lists: list[list[dict[str, Any]]], n_ent: int, gamma: float = 0.85
) -> np.ndarray:
    """Compute normalized per-entity downstream I/O sensitivity `zeta_{t,e}` in [0, 1]."""
    sens = np.zeros((n_ent,), dtype=np.float32)
    for h, cands in enumerate(fut_cand_lists):
        if len(cands) < 2:
            continue
        ent_mat = np.zeros((len(cands), n_ent), dtype=np.float32)
        for k, p in enumerate(cands):
            for op in p.get("ops", []):
                eid = op["eid"]
                if 0 <= eid < n_ent and not (op.get("is_seq", False) and op.get("ring_flag", 0.0) > 0.5):
                    ent_mat[k, eid] += float(op.get("est_blks", 1.0)) / float(max(1, op.get("relpages", 1)))
        spread = ent_mat.max(axis=0) - ent_mat.min(axis=0)
        sens += (gamma ** h) * np.clip(spread, 0.0, 2.0)
    mx = float(sens.max())
    return sens / mx if mx > 1e-6 else sens


def collect_dacr_traces(
    executor: PGPlanExecutor,
    stream: list[QueryInstance],
    reset_fn: Callable[[], None],
    num_cf_anchors: int = 16,
    horizon: int = 4,
    gamma: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Collect sequential execution windows and restored-snapshot counterfactual branches (`DACR`).

    At sampled anchor steps, `pg_buffercache` state is captured and replayed across each unique
    candidate plan arm via `reset_fn` + two-pass stratified `pg_prewarm`, followed by fixed
    reference continuation `pi_ref` over the next `horizon` queries.
    """
    reset_fn()
    executor.conn = executor._open_conn()
    meta = executor.meta
    tracker = _AnalyticalStripeTracker(meta.relpages, meta.buffer_blocks, executor.num_buckets)
    rng = random.Random(seed)

    all_cands = [executor.explain_candidates(q, use_template_cache=True)[0] for q in stream]
    valid_idxs = list(range(4, max(5, len(stream) - horizon - 1)))
    anchor_set = (
        set(rng.sample(valid_idxs, k=min(num_cf_anchors, len(valid_idxs))))
        if (num_cf_anchors > 0 and valid_idxs)
        else set()
    )

    seq_steps = []
    cf_anchors = []
    w_est = np.zeros_like(tracker.M)
    n_ent = len(meta.relpages)

    for t, q in enumerate(stream):
        cands_t = all_cands[t]
        fut_cands = all_cands[t + 1 : t + 1 + horizon]

        if t in anchor_set and len(fut_cands) == horizon:
            snap = executor.snapshot_buffer_pool()
            M_snap = tracker.M.copy()
            w_snap = w_est.copy()

            seen_h: dict[str, int] = {}
            uniq_arms = []
            for k, cd in enumerate(cands_t):
                if cd["plan_hash"] not in seen_h:
                    seen_h[cd["plan_hash"]] = k
                    uniq_arms.append(k)

            if len(uniq_arms) >= 2:
                branches = []
                for arm_k in uniq_arms:
                    executor.restore_buffer_pool(snap, reset_fn=reset_fn)
                    obs0 = executor.execute_plan(q, arm_k)
                    lats = [float(obs0["latency_ms"])]
                    plans_seq = [cands_t[arm_k]]
                    for h_i in range(horizon):
                        qh = stream[t + 1 + h_i]
                        ch_cands = fut_cands[h_i]
                        f_arm = 0 if "scan" in qh.template_id else 3
                        obsh = executor.execute_plan(qh, f_arm)
                        lats.append(float(obsh["latency_ms"]))
                        plans_seq.append(ch_cands[f_arm])
                    gt_ret = sum((gamma ** s) * lats[s] for s in range(len(lats)))
                    branches.append(
                        {
                            "arm_idx": arm_k,
                            "plans_seq": plans_seq,
                            "step_lats": lats,
                            "gt_return_ms": float(gt_ret),
                            "downstream_ms": float(sum(lats[1:])),
                        }
                    )
                executor.restore_buffer_pool(snap, reset_fn=reset_fn)
                cf_anchors.append(
                    {
                        "qid": q.qid,
                        "M_init": M_snap,
                        "w_init": w_snap,
                        "cands_t": cands_t,
                        "fut_cands": fut_cands,
                        "branches": branches,
                    }
                )

        arm = rng.choices([0, 1, 2, 3, 4, 5], weights=[0.20, 0.18, 0.16, 0.20, 0.08, 0.18], k=1)[0]
        M_before = tracker.M.copy()
        w_before = w_est.copy()
        obs = executor.execute_plan(q, arm)

        r_vec = np.zeros((n_ent,), dtype=np.float32)
        r_mask = np.zeros((n_ent,), dtype=np.float32)
        for eid in set(obs["entity_hits"].keys()) | set(obs["entity_reads"].keys()):
            tot = obs["entity_hits"].get(eid, 0) + obs["entity_reads"].get(eid, 0)
            if tot > 0 and eid < n_ent:
                r_vec[eid] = float(obs["entity_hits"].get(eid, 0)) / float(tot)
                r_mask[eid] = 1.0

        seq_steps.append(
            {
                "M_step": M_before,
                "w_step": w_before,
                "plan": cands_t[arm],
                "latency_ms": float(obs["latency_ms"]),
                "entity_hit_ratio": r_vec,
                "entity_mask": r_mask,
                "sens_weight": compute_future_sensitivity(fut_cands, n_ent, gamma=gamma),
            }
        )

        tracker.update(cands_t[arm], obs)
        for op in cands_t[arm].get("ops", []):
            if 0 <= op["eid"] < n_ent:
                w_est[op["eid"]] = np.clip(w_est[op["eid"]] + 0.2 * np.asarray(op["mask"], dtype=np.float32), 0.0, 1.0)
        w_est *= 0.96

    win_len = horizon + 1
    seq_windows = [
        {
            "M_init": seq_steps[i]["M_step"],
            "w_init": seq_steps[i]["w_step"],
            "steps": seq_steps[i : i + win_len],
        }
        for i in range(0, max(0, len(seq_steps) - win_len + 1), 2)
    ]
    return {
        "relpages": meta.relpages,
        "buffer_blocks": meta.buffer_blocks,
        "seq_windows": seq_windows,
        "cf_anchors": cf_anchors,
    }


def train_worldplan_ensemble(
    engine: WorldPlanEngine,
    seq_windows: list[dict[str, Any]],
    cf_anchors: list[dict[str, Any]],
    relpages: list[int],
    buffer_blocks: int,
    seed: int = 42,
) -> dict[str, float]:
    """
    DACR offline training across all ensemble members:
      - Pass 1: Step-0 cache-contextualized latency Huber loss (`L_{s0}`)
      - Pass 2: Multi-step rollout latency + downstream-sensitivity-weighted I/O dynamics (`L_{seq}`)
                jointly with pairwise counterfactual regret ranking, synergy magnitude calibration,
                and Step-0 catastrophic margin calibration (`L_{cf}`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = engine.cfg
    device = engine.device
    n_ent = len(relpages)
    g = cfg.num_buckets

    pw = np.asarray(relpages, dtype=np.float32)[:, None] / float(g)
    pw_t = torch.as_tensor(np.repeat(pw, g, axis=1)[None, :, :], device=device)
    cap = float(buffer_blocks)

    aug_windows = list(seq_windows)
    win_len = len(seq_windows[0]["steps"]) if seq_windows else 5
    for anc in cf_anchors:
        for br in anc["branches"]:
            if len(br["plans_seq"]) == win_len:
                steps_br = [
                    {
                        "plan": br["plans_seq"][s_i],
                        "latency_ms": float(br["step_lats"][s_i]),
                        "entity_hit_ratio": np.zeros((n_ent,), dtype=np.float32),
                        "entity_mask": np.zeros((n_ent,), dtype=np.float32),
                        "sens_weight": np.zeros((n_ent,), dtype=np.float32),
                    }
                    for s_i in range(win_len)
                ]
                aug_windows.append({"M_init": anc["M_init"], "w_init": anc["w_init"], "steps": steps_br})

    n_seq = len(aug_windows)
    M0_all = torch.as_tensor(np.stack([w["M_init"] for w in aug_windows]), dtype=torch.float32, device=device)
    w0_all = torch.as_tensor(np.stack([w["w_init"] for w in aug_windows]), dtype=torch.float32, device=device)
    P0_all = torch.full_like(M0_all, 0.04)

    step_pbatches, step_lat, step_r_obs, step_r_mask, step_sens = [], [], [], [], []
    for h in range(win_len):
        plans_h = [w["steps"][h]["plan"] for w in aug_windows]
        step_pbatches.append(featurize_plan_batch(plans_h, buffer_blocks, g, device=device))
        step_lat.append(
            torch.as_tensor([w["steps"][h]["latency_ms"] for w in aug_windows], dtype=torch.float32, device=device)
        )
        step_r_obs.append(
            torch.as_tensor(
                np.stack([w["steps"][h]["entity_hit_ratio"] for w in aug_windows]), dtype=torch.float32, device=device
            )
        )
        step_r_mask.append(
            torch.as_tensor(
                np.stack([w["steps"][h]["entity_mask"] for w in aug_windows]), dtype=torch.float32, device=device
            )
        )
        step_sens.append(
            torch.as_tensor(
                np.stack([w["steps"][h]["sens_weight"] for w in aug_windows]), dtype=torch.float32, device=device
            )
        )

    s0_plans, s0_M_list, s0_logy = [], [], []
    for w in seq_windows:
        m_init = w["M_init"]
        for st in w["steps"]:
            s0_plans.append(st["plan"])
            s0_M_list.append(st.get("M_step", m_init))
            s0_logy.append(math.log(float(st["latency_ms"]) + 1.0))
    for anc in cf_anchors:
        for br in anc["branches"]:
            s0_plans.append(br["plans_seq"][0])
            s0_M_list.append(anc["M_init"])
            s0_logy.append(math.log(float(br["step_lats"][0]) + 1.0))

    s0_pb_all = featurize_plan_batch(s0_plans, buffer_blocks, g, device=device)
    s0_M_all = torch.as_tensor(np.stack(s0_M_list), dtype=torch.float32, device=device)
    s0_y_all = torch.as_tensor(s0_logy, dtype=torch.float32, device=device)
    n_s0 = len(s0_plans)

    K_MAX = 6
    valid_cf = [anc for anc in cf_anchors if len(anc["branches"]) >= 2]
    n_cf = len(valid_cf)
    if n_cf > 0:
        h_cf = len(valid_cf[0]["branches"][0]["plans_seq"])
        cf_M0_np = np.zeros((n_cf, K_MAX, n_ent, g), dtype=np.float32)
        cf_w0_np = np.zeros((n_cf, K_MAX, n_ent, g), dtype=np.float32)
        cf_gt_np = np.zeros((n_cf, K_MAX), dtype=np.float32)
        cf_c0_gt_np = np.zeros((n_cf, K_MAX), dtype=np.float32)
        cf_down_gt_np = np.zeros((n_cf, K_MAX), dtype=np.float32)
        cf_val_np = np.zeros((n_cf, K_MAX), dtype=np.float32)
        flat_plans_by_step: list[list[dict[str, Any]]] = [[] for _ in range(h_cf)]

        for i, anc in enumerate(valid_cf):
            brs = anc["branches"][:K_MAX]
            cf_M0_np[i] = anc["M_init"][None, :, :]
            cf_w0_np[i] = anc["w_init"][None, :, :]
            for k_i in range(K_MAX):
                b_use = brs[k_i] if k_i < len(brs) else brs[0]
                if k_i < len(brs):
                    cf_val_np[i, k_i] = 1.0
                cf_gt_np[i, k_i] = float(b_use["gt_return_ms"])
                cf_c0_gt_np[i, k_i] = float(b_use["step_lats"][0])
                cf_down_gt_np[i, k_i] = float(sum((cfg.gamma ** s) * b_use["step_lats"][s] for s in range(1, h_cf)))
                for s in range(h_cf):
                    flat_plans_by_step[s].append(b_use["plans_seq"][s])

        cf_M0 = torch.as_tensor(cf_M0_np.reshape(n_cf * K_MAX, n_ent, g), device=device)
        cf_w0 = torch.as_tensor(cf_w0_np.reshape(n_cf * K_MAX, n_ent, g), device=device)
        cf_gt = torch.as_tensor(cf_gt_np, device=device)
        cf_c0_gt = torch.as_tensor(cf_c0_gt_np, device=device)
        cf_down_gt = torch.as_tensor(cf_down_gt_np, device=device)
        cf_val = torch.as_tensor(cf_val_np, device=device)
        cf_step_pb = [featurize_plan_batch(flat_plans_by_step[s], buffer_blocks, g, device=device) for s in range(h_cf)]
    else:
        h_cf = 0
        cf_M0 = cf_w0 = cf_gt = cf_c0_gt = cf_down_gt = cf_val = None
        cf_step_pb = []

    stats = {}
    for m_idx, model in enumerate(engine.models):
        torch.manual_seed(seed + m_idx * 131)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)
        rng_m = np.random.default_rng(seed + m_idx * 977)
        boot_idx = rng_m.integers(0, n_seq, size=n_seq) if m_idx > 0 else np.arange(n_seq)
        s0_boot = rng_m.integers(0, n_s0, size=n_s0) if m_idx > 0 else np.arange(n_s0)
        cf_boot = (
            rng_m.integers(0, n_cf, size=n_cf) if (n_cf > 0 and m_idx > 0) else (np.arange(n_cf) if n_cf > 0 else None)
        )

        model.train()
        final_loss = 0.0
        for _ in range(cfg.epochs):
            s0_perm = rng_m.permutation(s0_boot)
            for s_st in range(0, n_s0, 192):
                s_idx = torch.as_tensor(s0_perm[s_st : s_st + 192], dtype=torch.long, device=device)
                pb_s = {k: v[s_idx] for k, v in s0_pb_all.items()}
                pred_log_ctx = model.predict_step0_log(pb_s, s0_M_all[s_idx])
                loss_s0 = F.huber_loss(pred_log_ctx, s0_y_all[s_idx], delta=0.45)
                opt.zero_grad()
                loss_s0.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            perm = rng_m.permutation(boot_idx)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_seq, cfg.batch_size):
                idx = torch.as_tensor(perm[start : start + cfg.batch_size], dtype=torch.long, device=device)
                bsz_cur = idx.shape[0]
                M_c = M0_all[idx]
                w_c = w0_all[idx]
                P_c = P0_all[idx]

                loss_ve_steps = torch.tensor(0.0, device=device)
                loss_io = torch.tensor(0.0, device=device)
                pred_cum_j = torch.zeros((bsz_cur,), device=device)
                gt_cum_j = torch.zeros((bsz_cur,), device=device)

                pb_cat = {
                    k: torch.cat([step_pbatches[h][k][idx] for h in range(win_len)], dim=0)
                    for k in step_pbatches[0].keys()
                }
                eb_cat = model.encode_static_plan(pb_cat)

                for h in range(win_len):
                    eb_h = {k: v[h * bsz_cur : (h + 1) * bsz_cur] for k, v in eb_cat.items()}
                    c_hat, r_hat, M_c, w_c, P_c = model.step_from_encoded(M_c, w_c, P_c, eb_h, pw_t, cap)
                    c_gt = step_lat[h][idx]
                    disc = cfg.gamma ** h
                    pred_cum_j = pred_cum_j + disc * c_hat
                    gt_cum_j = gt_cum_j + disc * c_gt

                    loss_ve_steps = loss_ve_steps + disc * F.huber_loss(
                        torch.log(c_hat + 1.0), torch.log(c_gt + 1.0), delta=0.45
                    )
                    rmask = step_r_mask[h][idx]
                    sw = 1.0 + cfg.sens_beta * step_sens[h][idx]
                    io_err = F.smooth_l1_loss(r_hat, step_r_obs[h][idx], reduction="none", beta=0.08)
                    loss_io = loss_io + disc * ((io_err * rmask * sw).sum() / (rmask.sum() + 1.0))

                loss_ve_traj = F.huber_loss(torch.log(pred_cum_j + 1.0), torch.log(gt_cum_j + 1.0), delta=0.45)
                batch_loss = cfg.lambda_ve * (loss_ve_steps + 0.5 * loss_ve_traj) + cfg.lambda_io * loss_io

                if n_cf > 0:
                    cf_idx_t = torch.as_tensor(cf_boot, dtype=torch.long, device=device)
                    flat_idx = (
                        cf_idx_t.unsqueeze(1) * K_MAX + torch.arange(K_MAX, device=device).unsqueeze(0)
                    ).reshape(-1)
                    cf_bsz = flat_idx.shape[0]
                    M_b = cf_M0[flat_idx]
                    w_b = cf_w0[flat_idx]
                    P_b = torch.full_like(M_b, 0.04)

                    pb0_cf = {k: v[flat_idx] for k, v in cf_step_pb[0].items()}
                    c0_ctx_flat = model.predict_step0_ctx(pb0_cf, M_b)

                    down_pred_flat = torch.zeros((cf_bsz,), device=device)
                    c0_roll_flat = None

                    cf_pb_cat = {
                        k: torch.cat([cf_step_pb[s][k][flat_idx] for s in range(h_cf)], dim=0)
                        for k in cf_step_pb[0].keys()
                    }
                    cf_eb_cat = model.encode_static_plan(cf_pb_cat)

                    for s in range(h_cf):
                        eb_s = {k: v[s * cf_bsz : (s + 1) * cf_bsz] for k, v in cf_eb_cat.items()}
                        cb, _, M_b, w_b, P_b = model.step_from_encoded(M_b, w_b, P_b, eb_s, pw_t, cap)
                        if s == 0:
                            c0_roll_flat = cb
                        else:
                            down_pred_flat = down_pred_flat + (cfg.gamma ** s) * cb

                    c0_ctx = c0_ctx_flat.view(-1, K_MAX)
                    c0_roll = c0_roll_flat.view(-1, K_MAX)
                    down_pred = down_pred_flat.view(-1, K_MAX)
                    j_pred = c0_ctx + down_pred

                    j_gt = cf_gt[cf_idx_t]
                    c0_gt_b = cf_c0_gt[cf_idx_t]
                    down_gt_b = cf_down_gt[cf_idx_t]
                    v_mask = cf_val[cf_idx_t]

                    def _pairwise_log_rank(p_mat: torch.Tensor, g_mat: torch.Tensor) -> torch.Tensor:
                        lp = torch.log(p_mat + 2.0)
                        lg = torch.log(g_mat + 2.0)
                        dg = lg.unsqueeze(1) - lg.unsqueeze(2)
                        pv = (v_mask.unsqueeze(2) * v_mask.unsqueeze(1)) * (dg > 0.02).float()
                        rw = (dg * 4.2).clamp(max=4.5) * pv
                        dp = lp.unsqueeze(1) - lp.unsqueeze(2)
                        return (F.softplus(-cfg.tau_rank * dp) * rw).sum() / (pv.sum() + 1.0)

                    is_cat = (c0_gt_b > (1.40 * c0_gt_b[:, 0:1] + 5.0)).float() * v_mask
                    ratio_ctx = torch.log(c0_ctx + 3.0) - torch.log(c0_ctx[:, 0:1] + 3.0)
                    ratio_roll = torch.log(c0_roll + 3.0) - torch.log(c0_roll[:, 0:1] + 3.0)
                    loss_cat = (
                        (F.relu(math.log(cfg.alpha_cap) - ratio_ctx) + 0.5 * F.relu(math.log(cfg.alpha_cap) - ratio_roll))
                        * is_cat
                    ).sum() / (is_cat.sum() + 1.0)

                    syn_pred = torch.asinh((down_pred[:, 0:1] - down_pred) / 20.0)
                    syn_gt = torch.asinh((down_gt_b[:, 0:1] - down_gt_b) / 20.0)
                    loss_syn_mag = (
                        F.smooth_l1_loss(syn_pred, syn_gt, reduction="none", beta=0.25) * v_mask
                    ).sum() / (v_mask.sum() + 1.0)

                    loss_cf = (
                        3.6 * _pairwise_log_rank(j_pred, j_gt)
                        + 3.0 * _pairwise_log_rank(c0_ctx, c0_gt_b)
                        + 2.4 * _pairwise_log_rank(c0_roll, c0_gt_b)
                        + 3.6 * _pairwise_log_rank(down_pred, down_gt_b)
                        + 3.5 * loss_syn_mag
                        + 2.4 * loss_cat
                    )
                    batch_loss = batch_loss + loss_cf

                opt.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss += float(batch_loss.item())
                n_batches += 1
            sched.step()
            final_loss = ep_loss / max(1, n_batches)
        model.eval()
        stats[f"member_{m_idx}_loss"] = round(final_loss, 4)

    engine.invalidate_caches()
    return stats
