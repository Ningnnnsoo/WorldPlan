from __future__ import annotations

import copy
import math
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from worldplan.config import WorldPlanConfig
from worldplan.world_model import (
    OperatorGroundedWorldModel,
    featurize_plan_batch,
    featurize_single_plan_np,
    project_capped_simplex_np,
)


class PrototypeTransitionMemory:
    """Parameter-free SQL template transition memory for WorldPlan-0Q (zero-queue mode)."""

    def __init__(self, max_history: int = 256):
        self.max_history = max_history
        self.trans_counts: dict[str, Counter] = defaultdict(Counter)
        self.global_counts: Counter = Counter()
        self.recent_by_tpl: dict[str, list[Any]] = defaultdict(list)
        self.last_tpl: str | None = None

    def observe(self, q: Any) -> None:
        tpl = q.template_id
        if self.last_tpl is not None:
            self.trans_counts[self.last_tpl][tpl] += 1
        self.global_counts[tpl] += 1
        buf = self.recent_by_tpl[tpl]
        buf.append(q)
        if len(buf) > 16:
            buf.pop(0)
        self.last_tpl = tpl

    def sample_linear_chains(self, cur_q: Any, horizon: int, b_proto: int = 2) -> tuple[list[list[Any]], list[float]]:
        if not self.global_counts or horizon <= 0:
            return [[cur_q] * horizon], [1.0]
        cur_tpl = cur_q.template_id
        cand_counter = self.trans_counts.get(cur_tpl) or self.global_counts
        top_next = cand_counter.most_common(b_proto)
        while len(top_next) < b_proto:
            top_next.append(top_next[-1])

        chains, weights = [], []
        tot_w = sum(c for _, c in top_next) + 1e-6
        for rank_idx, (t1, cnt) in enumerate(top_next):
            weights.append(float(cnt) / tot_w)
            chain = []
            curr = t1
            for _ in range(horizon):
                q_pool = self.recent_by_tpl.get(curr)
                chain.append(q_pool[-1] if q_pool else cur_q)
                nxt = self.trans_counts.get(curr)
                if nxt:
                    most = nxt.most_common(2)
                    curr = most[min(rank_idx, len(most) - 1)][0]
            chains.append(chain)
        return chains, weights


class WorldPlanEngine:
    """
    Online WorldPlan Optimizer combining:
      - OG-DBWM ensemble rollouts (vectorized L1/L2 NumPy CPU execution)
      - Lock-free `pg_statio` diagonal Kalman belief assimilation
      - RC-WMP reference-relative horizon discounting and ring-aware one-sided conformal gate
      - WorldPlan-0Q zero-queue template transition rollouts.
    """

    def __init__(self, cfg: WorldPlanConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
        self.models = nn.ModuleList([OperatorGroundedWorldModel(cfg) for _ in range(cfg.ensemble_size)]).to(self.device)

        self.M_t: torch.Tensor | None = None
        self.w_t: torch.Tensor | None = None
        self.P_t: torch.Tensor | None = None
        self.page_weights: torch.Tensor | None = None
        self.page_weights_np: np.ndarray | None = None
        self.capacity_blocks: float = 4096.0
        self.q_conformal: float = 0.98
        self.proto_mem = PrototypeTransitionMemory()

        self._plan_np_cache: dict[Any, dict[str, np.ndarray]] = {}
        self._tuple_np_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}
        self._phys_np: dict[str, np.ndarray] | None = None
        self._ctx_np: dict[str, Any] | None = None
        self._cpu_models: nn.ModuleList | None = None
        self.M_np: np.ndarray | None = None
        self.w_np: np.ndarray | None = None
        self.P_np: np.ndarray | None = None

    def save_checkpoint(self, path: str) -> None:
        """Save ensemble weights and configuration to disk."""
        torch.save(
            {
                "state_dicts": [m.state_dict() for m in self.models],
                "cfg": dict(self.cfg.__dict__),
            },
            path,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: str = "cuda",
        cfg_override: dict[str, Any] | None = None,
    ) -> WorldPlanEngine:
        """Load a trained WorldPlanEngine ensemble from checkpoint."""
        map_loc = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        payload = torch.load(path, map_location=map_loc, weights_only=False)
        cdict = {k: v for k, v in payload["cfg"].items() if k in WorldPlanConfig.__dataclass_fields__}
        if cfg_override:
            cdict.update(cfg_override)
        engine = cls(WorldPlanConfig(**cdict), device=device)
        for m, sd in zip(engine.models, payload["state_dicts"]):
            m.load_state_dict(sd, strict=False)
            m.eval()
        engine._ensure_cpu_models()
        engine._ensure_phys_np()
        engine._ensure_ctx_np()
        return engine

    def invalidate_caches(self) -> None:
        self._plan_np_cache.clear()
        self._tuple_np_cache.clear()
        self._phys_np = None
        self._ctx_np = None
        self._cpu_models = None

    def _ensure_cpu_models(self) -> nn.ModuleList:
        if self._cpu_models is None:
            self._cpu_models = copy.deepcopy(self.models).to("cpu").eval()
        return self._cpu_models

    @torch.no_grad()
    def _ensure_ctx_np(self) -> dict[str, Any]:
        if self._ctx_np is None:
            ms = self.models
            layers_np = []
            for l_idx in range(len(ms[0].ctx_enc.layers)):
                layers = [m.ctx_enc.layers[l_idx] for m in ms]
                layers_np.append(
                    {
                        "in_w": np.stack([ly.self_attn.in_proj_weight.detach().cpu().numpy().T for ly in layers], axis=0),
                        "in_b": np.stack([ly.self_attn.in_proj_bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "out_w": np.stack([ly.self_attn.out_proj.weight.detach().cpu().numpy().T for ly in layers], axis=0),
                        "out_b": np.stack([ly.self_attn.out_proj.bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ln1_w": np.stack([ly.norm1.weight.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ln1_b": np.stack([ly.norm1.bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ff1_w": np.stack([ly.linear1.weight.detach().cpu().numpy().T for ly in layers], axis=0),
                        "ff1_b": np.stack([ly.linear1.bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ff2_w": np.stack([ly.linear2.weight.detach().cpu().numpy().T for ly in layers], axis=0),
                        "ff2_b": np.stack([ly.linear2.bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ln2_w": np.stack([ly.norm2.weight.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                        "ln2_b": np.stack([ly.norm2.bias.detach().cpu().numpy() for ly in layers], axis=0)[
                            :, None, None, :
                        ],
                    }
                )
            self._ctx_np = {
                "emb": np.stack([m.ctx_op_emb.weight.detach().cpu().numpy() for m in ms], axis=0),
                "proj_w": np.stack([m.ctx_proj.weight.detach().cpu().numpy().T for m in ms], axis=0),
                "proj_b": np.stack([m.ctx_proj.bias.detach().cpu().numpy() for m in ms], axis=0)[:, None, None, :],
                "layers": layers_np,
                "h0_w": np.stack([m.ctx_head[0].weight.detach().cpu().numpy().T for m in ms], axis=0),
                "h0_b": np.stack([m.ctx_head[0].bias.detach().cpu().numpy() for m in ms], axis=0)[:, None, :],
                "h2_w": np.stack([m.ctx_head[2].weight.detach().cpu().numpy().T for m in ms], axis=0),
                "h2_b": np.stack([m.ctx_head[2].bias.detach().cpu().numpy() for m in ms], axis=0)[:, None, :],
            }
        return self._ctx_np

    @torch.no_grad()
    def _ensure_phys_np(self) -> dict[str, np.ndarray]:
        if self._phys_np is None:
            w_grid = torch.linspace(0.0, 1.0, 17, device=self.device).unsqueeze(-1)
            psi_vals = torch.stack([m.psi_warmth(w_grid).squeeze(-1) for m in self.models], dim=0).cpu().numpy()
            beta_w = torch.stack([F.softplus(m.log_beta_w) for m in self.models], dim=0).cpu().numpy()
            self._phys_np = {
                "beta_w": beta_w.reshape(-1, 1, 1, 1).astype(np.float32),
                "psi_slope": (psi_vals[:, -1] - psi_vals[:, 0]).reshape(-1, 1, 1, 1).astype(np.float32),
                "psi_bias": psi_vals[:, 0].reshape(-1, 1, 1, 1).astype(np.float32),
            }
        return self._phys_np

    def reset_online_state(self, relpages: list[int], buffer_blocks: int, cold_start: bool = True) -> None:
        n_ent = len(relpages)
        g = self.cfg.num_buckets
        pw = np.asarray(relpages, dtype=np.float32)[:, None] / float(g)
        pw = np.repeat(pw, g, axis=1)[None, :, :]
        self.page_weights_np = pw.astype(np.float32)
        self.page_weights = torch.as_tensor(pw, device=self.device)
        self.capacity_blocks = float(buffer_blocks)
        if cold_start:
            self.M_np = np.zeros((1, n_ent, g), dtype=np.float32)
            self.w_np = np.zeros((1, n_ent, g), dtype=np.float32)
            self.P_np = np.full((1, n_ent, g), 0.04, dtype=np.float32)
        else:
            self.M_np = np.full((1, n_ent, g), 0.15, dtype=np.float32)
            self.w_np = np.full((1, n_ent, g), 0.20, dtype=np.float32)
            self.P_np = np.full((1, n_ent, g), 0.15, dtype=np.float32)
        self.M_t = torch.as_tensor(self.M_np)
        self.w_t = torch.as_tensor(self.w_np)
        self.P_t = torch.as_tensor(self.P_np)
        self.q_conformal = 0.98
        self.proto_mem = PrototypeTransitionMemory()
        self._plan_np_cache.clear()
        self._tuple_np_cache.clear()
        self._ensure_phys_np()
        self._ensure_ctx_np()

    def _predict_step0_ctx_np(self, unique_plans: list[dict[str, Any]], M0_np: np.ndarray) -> np.ndarray:
        """Vectorized CPU Step-0 Transformer inference across all ensemble members."""
        cw = self._ensure_ctx_np()
        b_int = int(self.capacity_blocks)
        g = self.cfg.num_buckets
        tups = [featurize_single_plan_np(p, b_int, g) for p in unique_plans]
        U = len(tups)
        M_cnt = cw["emb"].shape[0]

        op_valid = np.stack([t[2] for t in tups], axis=0)
        L = max(2, int(op_valid.sum(axis=1).max()))
        op_valid = op_valid[:, :L]
        op_ids = np.stack([t[0][:L] for t in tups], axis=0)
        op_feats = np.stack([t[1][:L] for t in tups], axis=0)
        op_eid = np.stack([t[3][:L] for t in tups], axis=0)
        op_nvg = np.stack([t[5][:L] for t in tups], axis=0)
        plan_work = np.stack([t[10] for t in tups], axis=0)

        is_st = ((op_eid >= 0) * op_valid).astype(np.float32)
        safe_eid = np.maximum(op_eid, 0)
        M_op = M0_np[0][safe_eid] * is_st[:, :, None]
        op_blks = op_nvg.sum(axis=-1)
        hit_p = (M_op * op_nvg).sum(axis=-1) / (op_blks + 1e-5)
        log_miss = np.log1p(op_blks * (1.0 - hit_p)) / 10.0

        UL = U * L
        emb_u = cw["emb"][:, op_ids]
        dyn_u = np.concatenate([op_feats, hit_p[:, :, None], log_miss[:, :, None]], axis=-1)
        x_in = np.concatenate([emb_u, np.broadcast_to(dyn_u[None], (M_cnt, U, L, 10))], axis=-1).reshape(M_cnt, UL, 34)
        x = (np.matmul(x_in, cw["proj_w"]) + cw["proj_b"][:, 0]).reshape(M_cnt, U, L, 80)

        pad = op_valid < 0.5
        pad[:, 0] = False
        mask_add = np.where(pad[None, :, None, None, :], -1e9, 0.0).astype(np.float32)

        for ly in cw["layers"]:
            qkv = (np.matmul(x.reshape(M_cnt, UL, 80), ly["in_w"]) + ly["in_b"][:, 0]).reshape(M_cnt, U, L, 240)
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(M_cnt, U, L, 4, 20).transpose(0, 1, 3, 2, 4)
            k = k.reshape(M_cnt, U, L, 4, 20).transpose(0, 1, 3, 2, 4)
            v = v.reshape(M_cnt, U, L, 4, 20).transpose(0, 1, 3, 2, 4)
            scores = np.matmul(q, k.swapaxes(-1, -2)) * 0.22360679775 + mask_add
            scores = scores - scores.max(axis=-1, keepdims=True)
            attn = np.exp(scores)
            attn = attn / (attn.sum(axis=-1, keepdims=True) + 1e-9)
            ctx = np.matmul(attn, v).transpose(0, 1, 3, 2, 4).reshape(M_cnt, UL, 80)
            x1 = x + (np.matmul(ctx, ly["out_w"]) + ly["out_b"][:, 0]).reshape(M_cnt, U, L, 80)
            mu1 = x1.mean(axis=-1, keepdims=True)
            var1 = x1.var(axis=-1, keepdims=True)
            x = ((x1 - mu1) / np.sqrt(var1 + 1e-5)) * ly["ln1_w"] + ly["ln1_b"]

            z = np.matmul(x.reshape(M_cnt, UL, 80), ly["ff1_w"]) + ly["ff1_b"][:, 0]
            gelu_z = 0.5 * z * (1.0 + np.tanh(0.79788456 * (z + 0.044715 * z * z * z)))
            x2 = x + (np.matmul(gelu_z, ly["ff2_w"]) + ly["ff2_b"][:, 0]).reshape(M_cnt, U, L, 80)
            mu2 = x2.mean(axis=-1, keepdims=True)
            var2 = x2.var(axis=-1, keepdims=True)
            x = ((x2 - mu2) / np.sqrt(var2 + 1e-5)) * ly["ln2_w"] + ly["ln2_b"]

        v_exp = op_valid[None, :, :, None]
        pooled = (x * v_exp).sum(axis=2) / np.maximum(v_exp.sum(axis=2), 1.0)
        hin = np.concatenate([pooled, np.broadcast_to(plan_work[None], (M_cnt, U, 6))], axis=-1)
        h1 = np.matmul(hin, cw["h0_w"]) + cw["h0_b"]
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))
        raw = (np.matmul(h1, cw["h2_w"]) + cw["h2_b"]).squeeze(-1) + 0.5
        log_c = np.where(raw > 20.0, raw, np.log1p(np.exp(np.clip(raw, -20.0, 20.0))))
        return np.clip(np.expm1(np.minimum(log_c, 10.6)), 0.15, 30000.0).astype(np.float32)

    @torch.no_grad()
    def _encode_missing_plans(self, plans: list[dict[str, Any]], fps: list[Any]) -> None:
        if len(self._plan_np_cache) > 4096:
            self._plan_np_cache.clear()
            self._tuple_np_cache.clear()

        n_ent = self.M_np.shape[1]
        g = self.cfg.num_buckets
        prev_t = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu_ms = self._ensure_cpu_models()
            pb_cpu = featurize_plan_batch(plans, int(self.capacity_blocks), g, device="cpu")
            per_m = [m.encode_static_plan(pb_cpu) for m in cpu_ms]
            keys = list(per_m[0].keys())
            s_np = {k: torch.stack([pm[k] for pm in per_m], dim=0).numpy() for k in keys}
        finally:
            torch.set_num_threads(prev_t)

        M_cnt, B = s_np["c_warm_ms"].shape
        MB = M_cnt * B
        op_valid = s_np["op_valid"].reshape(MB, -1)
        op_eid = s_np["op_eid"].reshape(MB, -1)
        op_n_vg = s_np["op_n_vg"].reshape(MB, -1, g)
        n_eff_vg = s_np["n_eff_vg"].reshape(MB, -1, g)
        rho_tilde = s_np["rho_tilde"].reshape(MB, -1)
        gamma_v = s_np["gamma_v"].reshape(MB, -1)

        is_storage = ((op_eid >= 0) * op_valid).astype(np.float32)
        safe_eid = np.maximum(op_eid, 0)
        pw_1 = self.page_weights_np[0]
        N_eg_op = np.maximum(pw_1[safe_eid], 1.0)
        op_rate = ((1.0 - rho_tilde) * gamma_v * is_storage)[:, :, None] * (n_eff_vg / N_eg_op)
        touch_op = np.clip(op_n_vg / N_eg_op, 0.0, 0.999) * is_storage[:, :, None]
        log_not = np.log1p(-touch_op)

        Lambda_t = np.zeros((MB, n_ent, g), dtype=np.float32)
        log_not_touch = np.zeros((MB, n_ent, g), dtype=np.float32)
        r_flat = np.arange(MB)
        for j in range(safe_eid.shape[1]):
            ej = safe_eid[:, j]
            Lambda_t[r_flat, ej] += op_rate[:, j]
            log_not_touch[r_flat, ej] += log_not[:, j]

        admit_fac = (1.0 - np.exp(-np.minimum(Lambda_t, 15.0))).reshape(M_cnt, B, n_ent, g)
        tau_static = (1.0 - np.exp(log_not_touch)).reshape(M_cnt, B, n_ent, g)
        op_blks = op_n_vg.sum(axis=-1).reshape(M_cnt, B, -1)

        s_np["is_storage"] = is_storage.reshape(M_cnt, B, -1)
        s_np["safe_eid"] = safe_eid.reshape(M_cnt, B, -1)
        s_np["op_blks"] = op_blks
        s_np["admit_fac"] = admit_fac
        s_np["tau_static"] = tau_static

        for idx, fp in enumerate(fps):
            entry = {k: v[:, idx] for k, v in s_np.items()}
            self._plan_np_cache[fp] = entry
            self._tuple_np_cache[(fp,)] = {k: val[:, None] for k, val in entry.items()}

    @torch.no_grad()
    def prewarm_queue_plans(self, cands: list[dict[str, Any]]) -> None:
        """Encode deduplicated incoming queue plans upon arrival."""
        b_int = int(self.capacity_blocks)
        seen: dict[Any, dict[str, Any]] = {}
        uniq_fps = []
        seen_hash = set()
        for c in cands:
            fp = featurize_single_plan_np(c, b_int, self.cfg.num_buckets)[-2]
            if fp not in self._plan_np_cache and fp not in seen:
                seen[fp] = c
            if c["plan_hash"] not in seen_hash:
                seen_hash.add(c["plan_hash"])
                uniq_fps.append(fp)
        if seen:
            self._encode_missing_plans(list(seen.values()), list(seen.keys()))
        if uniq_fps:
            u4 = []
            sh4 = set()
            for c in cands[:4]:
                if c["plan_hash"] not in sh4:
                    sh4.add(c["plan_hash"])
                    u4.append(featurize_single_plan_np(c, b_int, self.cfg.num_buckets)[-2])
            for u_slice in (uniq_fps, u4):
                tfp = tuple(u_slice)
                if tfp and tfp not in self._tuple_np_cache:
                    entries = [self._plan_np_cache[f] for f in tfp]
                    self._tuple_np_cache[tfp] = {k: np.stack([e[k] for e in entries], axis=1) for k in entries[0].keys()}

    def _get_np_stacked(self, cands: list[dict[str, Any]]) -> tuple[tuple[Any, ...], dict[str, np.ndarray]]:
        b_int = int(self.capacity_blocks)
        fps = []
        missing_p, missing_f, m_set = [], [], set()
        for c in cands:
            fp = featurize_single_plan_np(c, b_int, self.cfg.num_buckets)[-2]
            fps.append(fp)
            if fp not in self._plan_np_cache and fp not in m_set:
                m_set.add(fp)
                missing_p.append(c)
                missing_f.append(fp)
        if missing_p:
            self._encode_missing_plans(missing_p, missing_f)
        tfp = tuple(fps)
        st = self._tuple_np_cache.get(tfp)
        if st is None:
            entries = [self._plan_np_cache[f] for f in tfp]
            st = {k: np.stack([e[k] for e in entries], axis=1) for k in entries[0].keys()}
            self._tuple_np_cache[tfp] = st
        return tfp, st

    def _np_fused_step(
        self,
        M_mb: np.ndarray,
        w_mb: np.ndarray,
        P_mb: np.ndarray,
        st: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized L1/L2 rollout step using precomputed `admit_fac` and `tau_static`."""
        M_cnt, bsz, n_ent, n_buck = M_mb.shape
        MB = M_cnt * bsz
        M_f = M_mb.reshape(MB, n_ent, n_buck)
        w_f = w_mb.reshape(MB, n_ent, n_buck)
        P_f = P_mb.reshape(MB, n_ent, n_buck)

        is_storage = st["is_storage"]
        safe_eid = st["safe_eid"]
        op_is_seq = st["op_is_seq"]
        op_n_vg = st["op_n_vg"]
        op_blks = st["op_blks"]
        c_warm_ms = st["c_warm_ms"]
        w_int_ms = st["w_int_ms"]
        delta_io_span_ms = st["delta_io_span_ms"]
        sigma_pipe = st["sigma_pipe"]
        admit_fac = st["admit_fac"]
        tau_t = st["tau_static"]

        if is_storage.shape[1] != bsz:
            Kf = is_storage.shape[1]
            U_rep = bsz // Kf
            L_op = is_storage.shape[2]
            is_storage = np.broadcast_to(is_storage[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(MB, L_op)
            safe_eid = np.broadcast_to(safe_eid[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(MB, L_op)
            op_is_seq = np.broadcast_to(op_is_seq[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(MB, L_op)
            op_n_vg = np.broadcast_to(op_n_vg[:, None, :, :, :], (M_cnt, U_rep, Kf, L_op, n_buck)).reshape(
                MB, L_op, n_buck
            )
            op_blks = np.broadcast_to(op_blks[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(MB, L_op)
            c_warm_ms = np.broadcast_to(c_warm_ms[:, None, :], (M_cnt, U_rep, Kf)).reshape(MB)
            w_int_ms = np.broadcast_to(w_int_ms[:, None, :, :], (M_cnt, U_rep, Kf, 4)).reshape(MB, 4)
            delta_io_span_ms = np.broadcast_to(delta_io_span_ms[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(
                MB, L_op
            )
            sigma_pipe = np.broadcast_to(sigma_pipe[:, None, :, :], (M_cnt, U_rep, Kf, L_op)).reshape(MB, L_op)
            admit_fac = np.broadcast_to(admit_fac[:, None, :, :], (M_cnt, U_rep, Kf, n_ent, n_buck)).reshape(
                MB, n_ent, n_buck
            )
            tau_t = np.broadcast_to(tau_t[:, None, :, :, :], (M_cnt, U_rep, Kf, n_ent, n_buck)).reshape(
                MB, n_ent, n_buck
            )
        else:
            is_storage = is_storage.reshape(MB, -1)
            safe_eid = safe_eid.reshape(MB, -1)
            op_is_seq = op_is_seq.reshape(MB, -1)
            op_n_vg = op_n_vg.reshape(MB, -1, n_buck)
            op_blks = op_blks.reshape(MB, -1)
            c_warm_ms = c_warm_ms.reshape(MB)
            w_int_ms = st["w_int_ms"].reshape(MB, 4)
            delta_io_span_ms = delta_io_span_ms.reshape(MB, -1)
            sigma_pipe = sigma_pipe.reshape(MB, -1)
            admit_fac = admit_fac.reshape(MB, n_ent, n_buck)
            tau_t = tau_t.reshape(MB, n_ent, n_buck)

        row_idx = np.arange(MB)[:, None]
        M_op = M_f[row_idx, safe_eid] * is_storage[:, :, None]
        miss_frac_v = (op_n_vg * (1.0 - M_op)).sum(axis=-1) / (op_blks + 1e-5)

        idx_mask = (1.0 - op_is_seq) * is_storage
        seq_mask = op_is_seq * is_storage
        m_idx = (op_blks * miss_frac_v * idx_mask).sum(axis=-1) / ((op_blks * idx_mask).sum(axis=-1) + 1.0)
        m_seq = (op_blks * miss_frac_v * seq_mask).sum(axis=-1) / ((op_blks * seq_mask).sum(axis=-1) + 1.0)
        pipe_miss = (sigma_pipe * miss_frac_v).max(axis=-1)
        u_vec = np.stack([m_idx, m_seq, pipe_miss, m_idx * m_idx], axis=-1)

        c_hat = np.clip(
            c_warm_ms + (delta_io_span_ms * miss_frac_v).sum(axis=-1) + (w_int_ms * u_vec).sum(axis=-1),
            0.15,
            30000.0,
        ).reshape(M_cnt, bsz)

        delta_in = (1.0 - M_f) * admit_fac
        used_after = ((M_f + delta_in) * self.page_weights_np).sum(axis=(-2, -1), keepdims=True)
        E_t = np.maximum(used_after - self.capacity_blocks, 0.0)
        eta_t = E_t / max(1.0, self.capacity_blocks)

        phys = self._ensure_phys_np()
        beta_w = np.broadcast_to(phys["beta_w"], (M_cnt, bsz, 1, 1)).reshape(MB, 1, 1)
        w_next = np.clip(
            tau_t * np.minimum(w_f + 0.2, 1.0) + (1.0 - tau_t) * w_f * np.exp(-beta_w * eta_t),
            0.0,
            1.0,
        )

        psi_s = np.broadcast_to(phys["psi_slope"], (M_cnt, bsz, 1, 1)).reshape(MB, 1, 1)
        psi_b = np.broadcast_to(phys["psi_bias"], (M_cnt, bsz, 1, 1)).reshape(MB, 1, 1)
        psi_val = np.clip(psi_b + psi_s * w_f, -4.0, 4.0)
        evict_susc = M_f * (1.0 - tau_t) * np.exp(-psi_val)
        denom = (evict_susc * self.page_weights_np).sum(axis=(-2, -1), keepdims=True) + 1e-5
        M_tilde = M_f + delta_in - E_t * (evict_susc / denom)
        M_next = project_capped_simplex_np(M_tilde, self.page_weights_np, self.capacity_blocks, n_iter=3)
        P_next = np.clip(((1.0 - tau_t) ** 2) * P_f + 0.004 * (1.0 + eta_t), 1e-4, 0.25)

        return (
            c_hat,
            M_next.reshape(M_cnt, bsz, n_ent, n_buck),
            w_next.reshape(M_cnt, bsz, n_ent, n_buck),
            P_next.reshape(M_cnt, bsz, n_ent, n_buck),
        )

    @torch.no_grad()
    def assimilate_and_advance(
        self,
        chosen_plan: dict[str, Any],
        exec_obs: dict[str, Any],
        last_pred_mean_ms: float | None = None,
        last_pred_std_ms: float | None = None,
    ) -> float:
        """Update one-sided conformal quantile `q_t` and advance `(M_t, w_t, P_t)` via `pg_statio` deltas."""
        t0 = time.perf_counter()
        obs_lat = float(exec_obs["latency_ms"])
        if last_pred_mean_ms is not None and last_pred_std_ms is not None:
            upper_log_err = max(0.0, math.log(obs_lat + 2.0) - math.log(max(0.5, last_pred_mean_ms) + 2.0))
            rel_sd = max(0.12, last_pred_std_ms / max(2.0, last_pred_mean_ms))
            ind = 1.0 if (upper_log_err / rel_sd) > self.q_conformal else 0.0
            self.q_conformal = float(
                np.clip(self.q_conformal + self.cfg.aci_lr * (ind - self.cfg.conformal_alpha), 0.94, 1.38)
            )

        M_cnt = len(self.models)
        _, st_enc = self._get_np_stacked([chosen_plan])
        M_cur = self.M_np[0].copy()
        w_cur = self.w_np[0].copy()
        P_cur = self.P_np[0].copy()

        ehits: dict[int, int] = exec_obs.get("entity_hits", {})
        ereads: dict[int, int] = exec_obs.get("entity_reads", {})
        op_eid = st_enc["op_eid"][0, 0]
        op_nvg = st_enc["op_n_vg"][0, 0]
        for eid in set(ehits.keys()) | set(ereads.keys()):
            h_cnt = ehits.get(eid, 0)
            r_cnt = ereads.get(eid, 0)
            s_tot = h_cnt + r_cnt
            if s_tot <= 0 or eid < 0 or eid >= M_cur.shape[0]:
                continue
            r_obs = float(h_cnt) / float(s_tot)
            mask_ops = op_eid == eid
            agg_n = op_nvg[mask_ops].sum(axis=0) if np.any(mask_ops) else np.ones((self.cfg.num_buckets,), dtype=np.float32)
            alpha_bar = agg_n / (float(agg_n.sum()) + 1e-6)
            sigma_obs2 = 0.25 / float(s_tot + 1) + 0.002
            p_vec = P_cur[eid]
            innov_var = float(np.dot(alpha_bar, p_vec * alpha_bar)) + sigma_obs2
            K_e = (p_vec * alpha_bar) / innov_var
            r_pred = float(np.dot(alpha_bar, M_cur[eid]))
            M_cur[eid] = np.clip(M_cur[eid] + K_e * (r_obs - r_pred), 0.0, 1.0)
            P_cur[eid] = np.clip((1.0 - K_e * alpha_bar) * p_vec, 1e-4, 0.25)
        M_cur = project_capped_simplex_np(M_cur[None, :, :], self.page_weights_np, self.capacity_blocks, n_iter=3)[0]

        _, M_nx, w_nx, P_nx = self._np_fused_step(
            np.broadcast_to(M_cur[None, None, :, :], (M_cnt, 1, M_cur.shape[0], M_cur.shape[1])),
            np.broadcast_to(w_cur[None, None, :, :], (M_cnt, 1, w_cur.shape[0], w_cur.shape[1])),
            np.broadcast_to(P_cur[None, None, :, :], (M_cnt, 1, P_cur.shape[0], P_cur.shape[1])),
            st_enc,
        )
        self.M_np = M_nx.mean(axis=0)
        self.w_np = w_nx.mean(axis=0)
        self.P_np = np.clip(P_nx.mean(axis=0) + 0.25 * M_nx.var(axis=0), 1e-4, 0.25)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def select_plan(
        self,
        cur_q: Any,
        cur_candidates: list[dict[str, Any]],
        future_queue_candidates: list[list[dict[str, Any]]] | None,
        explain_fn: Any = None,
        zero_queue_mode: bool = False,
        override_horizon: int | None = None,
    ) -> dict[str, Any]:
        """Select a candidate hint arm via RC-WMP (or WorldPlan-0Q when `zero_queue_mode=True`)."""
        t0 = time.perf_counter()
        K = len(cur_candidates)
        M_cnt = len(self.models)
        H = self.cfg.horizon if override_horizon is None else override_horizon
        n_ent = self.M_np.shape[1]
        g = self.cfg.num_buckets

        unique_hashes: dict[str, int] = {}
        unique_plans: list[dict[str, Any]] = []
        arm_to_uniq: list[int] = []
        for cand in cur_candidates:
            ph = cand["plan_hash"]
            if ph not in unique_hashes:
                unique_hashes[ph] = len(unique_plans)
                unique_plans.append(cand)
            arm_to_uniq.append(unique_hashes[ph])
        U = len(unique_plans)

        if U == 1:
            self.proto_mem.observe(cur_q)
            return {
                "arm_idx": 0,
                "pred_mean_ms": None,
                "pred_std_ms": None,
                "j_scores": [0.0] * K,
                "adv_lcb": [0.0] * K,
                "rollout_ms": (time.perf_counter() - t0) * 1000.0,
                "fallback_used": True,
            }

        chains_plans: list[list[list[dict[str, Any]]]] = []
        chain_weights: list[float] = []
        if H > 0:
            if not zero_queue_mode and future_queue_candidates:
                chains_plans = [future_queue_candidates[:H]]
                chain_weights = [1.0]
            elif zero_queue_mode and explain_fn is not None and len(self.proto_mem.global_counts) > 0:
                q_chains, chain_weights = self.proto_mem.sample_linear_chains(cur_q, H, b_proto=2)
                for qc in q_chains:
                    chains_plans.append([explain_fn(fq)[0] for fq in qc])
        H_eff = len(chains_plans[0]) if chains_plans else 0
        B_proto = max(1, len(chains_plans))

        M0_np = self.M_np
        w0_np = self.w_np
        P0_np = self.P_np

        c0_mat = self._predict_step0_ctx_np(unique_plans, M0_np)

        _, st_enc0 = self._get_np_stacked(unique_plans)
        _, M_curr_base, w_curr_base, P_curr_base = self._np_fused_step(
            np.broadcast_to(M0_np[None, :, :, :], (M_cnt, U, n_ent, g)),
            np.broadcast_to(w0_np[None, :, :, :], (M_cnt, U, n_ent, g)),
            np.broadcast_to(P0_np[None, :, :, :], (M_cnt, U, n_ent, g)),
            st_enc0,
        )

        fut_adv = np.zeros((M_cnt, U), dtype=np.float32)
        if H_eff > 0:
            for b_idx in range(B_proto):
                w_chain = chain_weights[b_idx]
                M_s = M_curr_base.copy()
                w_s = w_curr_base.copy()
                P_s = P_curr_base.copy()
                obs_prod = np.ones((U,), dtype=np.float32)

                for h_idx in range(H_eff):
                    raw_fc = chains_plans[b_idx][h_idx]
                    f_seen: dict[str, dict[str, Any]] = {}
                    for fc_item in raw_fc[:4]:
                        f_seen.setdefault(fc_item["plan_hash"], fc_item)
                    fut_cands = list(f_seen.values())
                    Kf = len(fut_cands)

                    _, st_encf = self._get_np_stacked(fut_cands)
                    cf_uk, mn_uk, wn_uk, pn_uk = self._np_fused_step(
                        np.broadcast_to(M_s[:, :, None, :, :], (M_cnt, U, Kf, n_ent, g)).reshape(M_cnt, U * Kf, n_ent, g),
                        np.broadcast_to(w_s[:, :, None, :, :], (M_cnt, U, Kf, n_ent, g)).reshape(M_cnt, U * Kf, n_ent, g),
                        np.broadcast_to(P_s[:, :, None, :, :], (M_cnt, U, Kf, n_ent, g)).reshape(M_cnt, U * Kf, n_ent, g),
                        st_encf,
                    )
                    cf_stack = cf_uk.reshape(M_cnt, U, Kf)
                    cf_ucb = cf_stack.mean(axis=0) + 0.25 * cf_stack.std(axis=0)
                    best_af = np.argmin(cf_ucb, axis=-1)

                    u_ar = np.arange(U)
                    step_c = cf_stack[:, u_ar, best_af]
                    M_s = mn_uk.reshape(M_cnt, U, Kf, n_ent, g)[:, u_ar, best_af]
                    w_s = wn_uk.reshape(M_cnt, U, Kf, n_ent, g)[:, u_ar, best_af]
                    P_s = pn_uk.reshape(M_cnt, U, Kf, n_ent, g)[:, u_ar, best_af]

                    step_diff = step_c[:, 0:1] - step_c
                    P_pair = np.maximum(P_s[:, 0:1], P_s).mean(axis=0).mean(axis=(-2, -1))
                    delta_pair = np.maximum(M_s[:, 0:1].std(axis=0), M_s.std(axis=0)).mean(axis=(-2, -1))
                    step_obs = np.clip(1.0 - 3.5 * P_pair, 0.0, 1.0) * np.exp(-self.cfg.kappa_disagree * delta_pair)
                    obs_prod = obs_prod * step_obs
                    omega_h = self.cfg.lambda_fut * (self.cfg.gamma ** (h_idx + 1)) * obs_prod
                    fut_adv = fut_adv + w_chain * omega_h[None, :] * step_diff

        J_mat = c0_mat - fut_adv
        u_idx = np.asarray(arm_to_uniq, dtype=np.int64)
        c0_k = c0_mat[:, u_idx]
        fut_adv_k = fut_adv[:, u_idx]
        J_k = J_mat[:, u_idx]

        b_int = int(self.capacity_blocks)
        cand_tups = [featurize_single_plan_np(c, b_int, self.cfg.num_buckets) for c in cur_candidates]
        arm_struct_bad = np.array([t[11] for t in cand_tups], dtype=np.float32)
        nat_ring = float(cand_tups[0][6].max())
        nat_giant_ring = float(np.max(cand_tups[0][6] * (cand_tups[0][1][:, 2] > 0.22)))
        arm_ring = np.array([float(t[6].max()) for t in cand_tups], dtype=np.float32)

        c0_mean = c0_k.mean(axis=0)
        c0_std = c0_k.std(axis=0) + 0.04 * c0_mean
        j_mean = J_k.mean(axis=0)
        native_c0 = float(c0_mean[0])

        adv_mat = J_k[:, 0:1] - J_k
        adv_mean = adv_mat.mean(axis=0)

        q_mult = self.q_conformal
        adv_lcb = adv_mean - 0.24 * q_mult * adv_mat.std(axis=0)
        fut_gain_lcb = fut_adv_k.mean(axis=0) - 0.32 * q_mult * fut_adv_k.std(axis=0)

        ring_pollute = ((nat_ring > 0.5) & (arm_ring < 0.5) & (fut_gain_lcb < -1.5)) | (
            (nat_giant_ring > 0.5) & (arm_ring < 0.5) & (fut_gain_lcb <= 0.06 * native_c0)
        )
        beta_ucb = np.where(ring_pollute, 1.05, 0.50)
        c0_ucb = c0_mean + beta_ucb * q_mult * c0_std
        base_tol = np.where(ring_pollute, np.minimum(fut_gain_lcb, 0.0), 0.082 * native_c0 + 1.3)
        allowed_c0 = native_c0 + np.minimum(
            (self.cfg.alpha_cap - 1.0) * native_c0 + 3.8,
            np.maximum(base_tol, 0.85 * fut_gain_lcb),
        )
        safe_mask = (c0_ucb <= allowed_c0) & (arm_struct_bad < 0.5)
        safe_mask[0] = True

        best_arm = 0
        best_val = float(self.cfg.eta_min * native_c0)
        for k in range(1, K):
            if safe_mask[k] and float(adv_lcb[k]) > best_val:
                best_val = float(adv_lcb[k])
                best_arm = k

        rollout_ms = (time.perf_counter() - t0) * 1000.0
        self.proto_mem.observe(cur_q)
        return {
            "arm_idx": best_arm,
            "pred_mean_ms": float(c0_mean[best_arm]),
            "pred_std_ms": float(c0_std[best_arm]),
            "j_scores": j_mean.tolist(),
            "adv_lcb": adv_lcb.tolist(),
            "rollout_ms": rollout_ms,
            "fallback_used": best_arm == 0,
        }
