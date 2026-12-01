from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from worldplan.config import OP_TO_ID, OP_VOCAB, WorldPlanConfig


def project_capped_simplex(
    m_tilde: torch.Tensor, page_weights: torch.Tensor, capacity_blocks: float, n_iter: int = 4
) -> torch.Tensor:
    """Page-weighted KKT bisection projection onto C_B = {M in [0, 1]^{...,E,G} : sum N_{e,g} M[e,g] <= B}."""
    m_clamped = torch.clamp(m_tilde, 0.0, 1.0)
    used = (m_clamped * page_weights).sum(dim=(-2, -1), keepdim=True)
    need_proj = used > capacity_blocks

    lo = torch.zeros_like(used)
    hi = torch.amax(m_tilde, dim=(-2, -1), keepdim=True).clamp(min=1.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cand = torch.clamp(m_tilde - mid, 0.0, 1.0)
        c_used = (cand * page_weights).sum(dim=(-2, -1), keepdim=True)
        over = c_used > capacity_blocks
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    projected = torch.clamp(m_tilde - hi, 0.0, 1.0)
    return torch.where(need_proj, projected, m_clamped)


def project_capped_simplex_np(
    m_tilde: np.ndarray, page_weights: np.ndarray, capacity_blocks: float, n_iter: int = 3
) -> np.ndarray:
    """NumPy page-weighted KKT projection used during online CPU rollouts."""
    m_clamped = np.clip(m_tilde, 0.0, 1.0)
    used = (m_clamped * page_weights).sum(axis=(-2, -1), keepdims=True)
    if not np.any(used > capacity_blocks):
        return m_clamped
    lo = np.zeros_like(used)
    hi = np.maximum(np.amax(m_tilde, axis=(-2, -1), keepdims=True), 1.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cand = np.clip(m_tilde - mid, 0.0, 1.0)
        c_used = (cand * page_weights).sum(axis=(-2, -1), keepdims=True)
        over = c_used > capacity_blocks
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    projected = np.clip(m_tilde - hi, 0.0, 1.0)
    return np.where(used > capacity_blocks, projected, m_clamped)


def sanitize_pg_cost(raw_cost: float) -> tuple[float, float]:
    """Strip PostgreSQL `disable_cost = 1e10` penalties injected by `Set(enable_* off)` hints."""
    c = float(max(0.1, raw_cost))
    if c >= 5e9:
        n_dis = round(c / 1e10)
        rem = c - n_dis * 1e10
        if rem < 0.1:
            rem = math.fmod(c, 1e9)
        return max(0.1, rem), min(float(max(1, n_dis)), 4.0)
    return c, 0.0


def featurize_single_plan_np(
    p: dict[str, Any], buffer_blocks: int, num_buckets: int = 16, max_ops: int = 18
) -> tuple[Any, ...]:
    """Extract schema-invariant operator features and value-stripe block-access masks for one plan."""
    cached = p.get("_np_feat")
    if cached is not None:
        return cached

    op_ids = np.zeros((max_ops,), dtype=np.int64)
    op_feats = np.zeros((max_ops, 8), dtype=np.float32)
    op_valid = np.zeros((max_ops,), dtype=np.float32)
    op_eid = np.full((max_ops,), -1, dtype=np.int64)
    op_mask = np.zeros((max_ops, num_buckets), dtype=np.float32)
    op_nvg = np.zeros((max_ops, num_buckets), dtype=np.float32)
    op_ring = np.zeros((max_ops,), dtype=np.float32)
    op_is_seq = np.zeros((max_ops,), dtype=np.float32)

    b_float = float(max(1, buffer_blocks))
    clean_tot, n_dis = sanitize_pg_cost(p.get("pg_total_cost", 1.0))
    clean_nat, _ = sanitize_pg_cost(p.get("pg_native_cost", clean_tot))
    pg_rel_log = float(np.clip(math.log((clean_tot + 1.0) / (clean_nat + 1.0)), -4.5, 4.5))
    arm_idx = int(p.get("arm_idx", 0))

    seq_blks_sum = 0.0
    idx_blks_sum = 0.0
    max_loop = 1.0

    for j, op in enumerate(p.get("ops", [])[:max_ops]):
        op_valid[j] = 1.0
        op_ids[j] = OP_TO_ID.get(op["op_type"], OP_TO_ID["Other"])
        eid = int(op["eid"])
        op_eid[j] = eid
        relpages = float(max(0, op.get("relpages", 0)))
        est_blks = float(max(0.0, op.get("est_blks", 0.0)))
        est_rows = float(max(1.0, op.get("est_rows", 1.0)))
        loop_mult = float(max(1.0, op.get("loop_mult", 1.0)))
        max_loop = max(max_loop, loop_mult)
        ring = float(op.get("ring_flag", 0.0))
        is_seq = 1.0 if op.get("is_seq", False) else 0.0
        is_idx = 1.0 if op.get("is_index", False) else 0.0

        op_ring[j] = ring
        op_is_seq[j] = is_seq
        if eid >= 0 and relpages > 0:
            if is_seq > 0.5:
                seq_blks_sum += est_blks
            else:
                idx_blks_sum += est_blks
            raw_m = np.asarray(op["mask"], dtype=np.float32)
            op_mask[j] = raw_m
            eff_scale = min(loop_mult, 20.0) if is_seq else 1.0
            op_nvg[j] = (relpages / float(num_buckets)) * raw_m * eff_scale

        op_feats[j, 0] = math.log1p(est_rows) / 15.0
        op_feats[j, 1] = math.log1p(est_blks) / 12.0
        op_feats[j, 2] = min(relpages / b_float, 20.0) / 5.0
        op_feats[j, 3] = min(est_blks / (relpages + 1.0), 5.0)
        op_feats[j, 4] = ring
        op_feats[j, 5] = is_seq
        op_feats[j, 6] = is_idx
        op_feats[j, 7] = math.log1p(loop_mult) / 10.0

    plan_work = np.array(
        [
            math.log1p(clean_tot) / 15.0,
            pg_rel_log / 3.0,
            math.log1p(seq_blks_sum) / 12.0,
            math.log1p(idx_blks_sum) / 12.0,
            math.log1p(max_loop) / 10.0,
            n_dis / 2.0,
        ],
        dtype=np.float32,
    )

    q_mask_bytes = np.rint(op_mask * 40.0).astype(np.uint8).tobytes()
    fp = (
        p.get("plan_hash", ""),
        arm_idx,
        round(math.log1p(clean_tot), 2),
        round(math.log1p(seq_blks_sum + idx_blks_sum), 2),
        q_mask_bytes,
    )

    struct_bad = 1.0 if (arm_idx > 0 and n_dis > 0.5 and pg_rel_log > 1.75) else 0.0
    phys_cold = np.float32(seq_blks_sum + 2.5 * idx_blks_sum + 20.0)

    tup = (
        op_ids,
        op_feats,
        op_valid,
        op_eid,
        op_mask,
        op_nvg,
        op_ring,
        op_is_seq,
        np.float32(clean_tot),
        np.float32(pg_rel_log),
        plan_work,
        np.float32(struct_bad),
        fp,
        phys_cold,
    )
    p["_np_feat"] = tup
    return tup


def featurize_plan_batch(
    plans: list[dict[str, Any]],
    buffer_blocks: int,
    num_buckets: int = 16,
    max_ops: int = 18,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Collate candidate physical plans into schema-invariant PyTorch tensors."""
    tups = [featurize_single_plan_np(p, buffer_blocks, num_buckets, max_ops) for p in plans]
    return {
        "op_ids": torch.as_tensor(np.stack([t[0] for t in tups]), device=device),
        "op_feats": torch.as_tensor(np.stack([t[1] for t in tups]), device=device),
        "op_valid": torch.as_tensor(np.stack([t[2] for t in tups]), device=device),
        "op_eid": torch.as_tensor(np.stack([t[3] for t in tups]), device=device),
        "op_mask_phys": torch.as_tensor(np.stack([t[4] for t in tups]), device=device),
        "op_n_vg": torch.as_tensor(np.stack([t[5] for t in tups]), device=device),
        "op_ring": torch.as_tensor(np.stack([t[6] for t in tups]), device=device),
        "op_is_seq": torch.as_tensor(np.stack([t[7] for t in tups]), device=device),
        "pg_cost": torch.as_tensor(np.array([t[8] for t in tups], dtype=np.float32), device=device),
        "pg_rel_log": torch.as_tensor(np.array([t[9] for t in tups], dtype=np.float32), device=device),
        "plan_work": torch.as_tensor(np.stack([t[10] for t in tups]), device=device),
        "struct_bad": torch.as_tensor(np.array([t[11] for t in tups], dtype=np.float32), device=device),
    }


class OperatorGroundedWorldModel(nn.Module):
    """
    Operator-Grounded Database World Model (OG-DBWM):
      - Step-0 operator-tree Transformer (`predict_step0_ctx`) conditioned on stripe residency `M_t`
      - Amortized static plan encoder + monotone rollout cost head (`encode_static_plan`)
      - Rule-consistent transition kernel `T_theta` (`step_from_encoded`) enforcing `BAS_BULKREAD`
        ring-buffer bypass, Clock-Sweep warmth eviction, and page-weighted KKT capacity projection.
    """

    def __init__(self, cfg: WorldPlanConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Step-0 cache-contextualized operator-tree Transformer
        d_ctx = 80
        self.ctx_op_emb = nn.Embedding(len(OP_VOCAB), 24)
        self.ctx_proj = nn.Linear(24 + 8 + 2, d_ctx)
        ctx_layer = nn.TransformerEncoderLayer(
            d_model=d_ctx,
            nhead=4,
            dim_feedforward=d_ctx * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.ctx_enc = nn.TransformerEncoder(ctx_layer, num_layers=2, enable_nested_tensor=False)
        self.ctx_head = nn.Sequential(nn.Linear(d_ctx + 6, 48), nn.SiLU(), nn.Linear(48, 1))

        # Static operator-tree encoder + monotone rollout cost and transition gates
        self.op_emb = nn.Embedding(len(OP_VOCAB), 24)
        self.node_proj = nn.Linear(32, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=d * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.tree_encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers, enable_nested_tensor=False)

        self.warm_cost_head = nn.Sequential(nn.Linear(d + 7, d // 2), nn.SiLU(), nn.Linear(d // 2, 5))
        self.op_span_head = nn.Sequential(nn.Linear(d + 6, 48), nn.SiLU(), nn.Linear(48, 3))

        self.mlp_rho = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.mlp_rho[-1].weight)
        nn.init.zeros_(self.mlp_rho[-1].bias)
        self.mlp_gamma = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        self.psi_warmth = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        self.log_beta_w = nn.Parameter(torch.tensor(0.2))

    def predict_step0_log(self, pbatch: dict[str, torch.Tensor], M_t: torch.Tensor) -> torch.Tensor:
        op_ids = pbatch["op_ids"]
        op_feats = pbatch["op_feats"]
        op_valid = pbatch["op_valid"]
        op_eid = pbatch["op_eid"]
        op_n_vg = pbatch["op_n_vg"]
        plan_work = pbatch["plan_work"]

        n_buck = M_t.shape[-1]
        is_st = (op_eid >= 0).float() * op_valid
        safe_eid = op_eid.clamp(min=0)
        M_op = torch.gather(M_t, 1, safe_eid.unsqueeze(-1).expand(-1, -1, n_buck)) * is_st.unsqueeze(-1)
        op_blks = op_n_vg.sum(dim=-1)
        hit_p = (M_op * op_n_vg).sum(dim=-1) / (op_blks + 1e-5)
        log_miss = torch.log1p(op_blks * (1.0 - hit_p)) / 10.0

        x = torch.cat([self.ctx_op_emb(op_ids), op_feats, hit_p.unsqueeze(-1), log_miss.unsqueeze(-1)], dim=-1)
        pad = (op_valid < 0.5).clone()
        pad[:, 0] = False
        h_enc = self.ctx_enc(self.ctx_proj(x), src_key_padding_mask=pad)
        pooled = (h_enc * op_valid.unsqueeze(-1)).sum(dim=1) / op_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        raw = self.ctx_head(torch.cat([pooled, plan_work], dim=-1)).squeeze(-1)
        return F.softplus(raw + 0.5)

    def predict_step0_ctx(self, pbatch: dict[str, torch.Tensor], M_t: torch.Tensor) -> torch.Tensor:
        log_c = self.predict_step0_log(pbatch, M_t)
        return torch.expm1(log_c.clamp(max=10.6)).clamp(min=0.15, max=30000.0)

    def encode_static_plan(self, pbatch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        op_ids = pbatch["op_ids"]
        op_feats = pbatch["op_feats"]
        op_valid = pbatch["op_valid"]
        op_is_seq = pbatch["op_is_seq"]
        plan_work = pbatch["plan_work"]
        x_op = torch.cat([self.op_emb(op_ids), op_feats], dim=-1)
        h = self.node_proj(x_op)
        pad_mask = (op_valid < 0.5).clone()
        pad_mask[:, 0] = False
        h_enc = self.tree_encoder(h, src_key_padding_mask=pad_mask)

        pooled = (h_enc * op_valid.unsqueeze(-1)).sum(dim=1) / op_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        est_k_tuples = (torch.expm1(op_feats[:, :, 0] * 15.0).clamp(max=1e7) * op_valid).sum(dim=-1) / 1000.0
        warm_in = torch.cat([pooled, plan_work, torch.log1p(est_k_tuples).unsqueeze(-1) / 10.0], dim=-1)
        plan_heads = self.warm_cost_head(warm_in)
        c_warm_ms = torch.expm1(F.softplus(plan_heads[:, 0] - 0.8).clamp(max=5.8))
        w_int_ms = torch.expm1(F.softplus(plan_heads[:, 1:5] - 0.3).clamp(max=8.6))

        pooled_exp = pooled.unsqueeze(1).expand(-1, h_enc.shape[1], -1)
        span_in = torch.cat(
            [
                0.7 * h_enc + 0.3 * pooled_exp,
                op_feats[:, :, 1:2],
                op_is_seq.unsqueeze(-1),
                op_feats[:, :, 6:7],
                plan_work[:, 1:2].unsqueeze(1).expand(-1, h_enc.shape[1], 1),
                op_feats[:, :, 7:8],
                plan_work[:, 5:6].unsqueeze(1).expand(-1, h_enc.shape[1], 1),
            ],
            dim=-1,
        )
        span_raw = self.op_span_head(span_in)
        is_storage = (pbatch["op_eid"] >= 0).float() * op_valid
        delta_io_span_ms = torch.expm1(F.softplus(span_raw[:, :, 0]).clamp(max=8.8)) * is_storage

        blk_corr = torch.exp(torch.tanh(span_raw[:, :, 1]) * 1.4)
        sigma_pipe = torch.sigmoid(span_raw[:, :, 2]) * is_storage
        n_eff_vg = pbatch["op_n_vg"] * blk_corr.unsqueeze(-1)

        prior_logit = torch.where(
            pbatch["op_ring"] > 0.5,
            torch.tensor(3.5, device=x_op.device),
            torch.tensor(-3.8, device=x_op.device),
        )
        rho_tilde = torch.sigmoid(prior_logit + self.mlp_rho(x_op).squeeze(-1))
        gamma_v = F.softplus(self.mlp_gamma(x_op).squeeze(-1) + 0.65)

        return {
            "op_valid": op_valid,
            "op_eid": pbatch["op_eid"],
            "op_is_seq": op_is_seq,
            "op_n_vg": pbatch["op_n_vg"],
            "n_eff_vg": n_eff_vg,
            "c_warm_ms": c_warm_ms,
            "w_int_ms": w_int_ms,
            "delta_io_span_ms": delta_io_span_ms,
            "sigma_pipe": sigma_pipe,
            "rho_tilde": rho_tilde,
            "gamma_v": gamma_v,
            "struct_bad": pbatch["struct_bad"],
        }

    def step_from_encoded(
        self,
        M_t: torch.Tensor,
        w_t: torch.Tensor,
        P_t: torch.Tensor,
        ebatch: dict[str, torch.Tensor],
        page_weights: torch.Tensor,
        capacity_blocks: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_ent, n_buck = M_t.shape
        op_valid = ebatch["op_valid"]
        op_eid = ebatch["op_eid"]
        op_is_seq = ebatch["op_is_seq"]
        op_n_vg = ebatch["op_n_vg"]
        n_eff_vg = ebatch["n_eff_vg"]
        c_warm_ms = ebatch["c_warm_ms"]
        w_int_ms = ebatch["w_int_ms"]
        delta_io_span_ms = ebatch["delta_io_span_ms"]
        sigma_pipe = ebatch["sigma_pipe"]
        rho_tilde = ebatch["rho_tilde"]
        gamma_v = ebatch["gamma_v"]

        is_storage = (op_eid >= 0).float() * op_valid
        safe_eid = op_eid.clamp(min=0)
        gather_idx = safe_eid.unsqueeze(-1).expand(-1, -1, n_buck)
        M_op = torch.gather(M_t, 1, gather_idx) * is_storage.unsqueeze(-1)

        op_blks = op_n_vg.sum(dim=-1)
        miss_frac_v = (op_n_vg * (1.0 - M_op)).sum(dim=-1) / (op_blks + 1e-5)

        idx_mask = (1.0 - op_is_seq) * is_storage
        seq_mask = op_is_seq * is_storage
        m_idx = (op_blks * miss_frac_v * idx_mask).sum(dim=-1) / ((op_blks * idx_mask).sum(dim=-1) + 1.0)
        m_seq = (op_blks * miss_frac_v * seq_mask).sum(dim=-1) / ((op_blks * seq_mask).sum(dim=-1) + 1.0)
        pipe_miss = (sigma_pipe * miss_frac_v).amax(dim=-1)
        u_vec = torch.stack([m_idx, m_seq, pipe_miss, m_idx * m_idx], dim=-1)

        c_hat = (c_warm_ms + (delta_io_span_ms * miss_frac_v).sum(dim=-1) + (w_int_ms * u_vec).sum(dim=-1)).clamp(
            min=0.15, max=30000.0
        )

        hit_vg = op_n_vg * M_op
        ent_hits = torch.zeros((bsz, n_ent), device=M_t.device, dtype=M_t.dtype)
        ent_tot = torch.zeros((bsz, n_ent), device=M_t.device, dtype=M_t.dtype)
        ent_hits.scatter_add_(1, safe_eid, hit_vg.sum(dim=-1) * is_storage)
        ent_tot.scatter_add_(1, safe_eid, op_blks * is_storage)
        r_hat = ent_hits / (ent_tot + 1e-5)

        N_eg_op = torch.gather(page_weights.expand(bsz, -1, -1), 1, gather_idx).clamp(min=1.0)

        op_rate = ((1.0 - rho_tilde) * gamma_v * is_storage).unsqueeze(-1) * (n_eff_vg / N_eg_op)
        Lambda_t = torch.zeros_like(M_t)
        Lambda_t.scatter_add_(1, gather_idx, op_rate)
        delta_in = (1.0 - M_t) * (1.0 - torch.exp(-Lambda_t.clamp(max=15.0)))

        touch_op = (op_n_vg / N_eg_op).clamp(0.0, 0.999) * is_storage.unsqueeze(-1)
        log_not_touch = torch.zeros_like(M_t)
        log_not_touch.scatter_add_(1, gather_idx, torch.log1p(-touch_op))
        tau_t = 1.0 - torch.exp(log_not_touch)

        used_after_admit = ((M_t + delta_in) * page_weights).sum(dim=(-2, -1), keepdim=True)
        E_t = F.relu(used_after_admit - capacity_blocks)
        eta_t = E_t / max(1.0, capacity_blocks)

        beta_w = F.softplus(self.log_beta_w)
        w_next = torch.clamp(
            tau_t * torch.clamp(w_t + 0.2, max=1.0) + (1.0 - tau_t) * w_t * torch.exp(-beta_w * eta_t),
            0.0,
            1.0,
        )

        psi_val = self.psi_warmth(w_t.unsqueeze(-1)).squeeze(-1).clamp(-4.0, 4.0)
        evict_susc = M_t * (1.0 - tau_t) * torch.exp(-psi_val)
        denom = (evict_susc * page_weights).sum(dim=(-2, -1), keepdim=True) + 1e-5
        M_tilde = M_t + delta_in - E_t * (evict_susc / denom)
        M_next = project_capped_simplex(M_tilde, page_weights, capacity_blocks)

        P_next = torch.clamp(((1.0 - tau_t) ** 2) * P_t + 0.004 * (1.0 + eta_t), 0.0, 0.25)
        return c_hat, r_hat, M_next, w_next, P_next

    def step(
        self,
        M_t: torch.Tensor,
        w_t: torch.Tensor,
        P_t: torch.Tensor,
        pbatch: dict[str, torch.Tensor],
        page_weights: torch.Tensor,
        capacity_blocks: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ebatch = self.encode_static_plan(pbatch)
        return self.step_from_encoded(M_t, w_t, P_t, ebatch, page_weights, capacity_blocks)
