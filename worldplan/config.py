from __future__ import annotations

from dataclasses import dataclass

OP_VOCAB = [
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Heap Scan",
    "Bitmap Index Scan",
    "Index Scan:Index",
    "Index Only Scan:Index",
    "Bitmap Index Scan:Index",
    "Nested Loop",
    "Hash Join",
    "Merge Join",
    "Hash",
    "Sort",
    "Aggregate",
    "Gather",
    "Limit",
    "Materialize",
    "Other",
]
OP_TO_ID = {name: idx for idx, name in enumerate(OP_VOCAB)}

HINT_ARMS = [
    ("native", ""),
    ("warm_selective_hash", "/*+ Set(enable_seqscan off) Set(enable_nestloop off) */ "),
    ("ring_protect_seq", "/*+ Set(enable_indexscan off) Set(enable_bitmapscan off) Set(enable_indexonlyscan off) */ "),
    ("warm_cache_ram_cost", "/*+ Set(random_page_cost 1.0) Set(seq_page_cost 1.0) Set(effective_cache_size '512MB') */ "),
    ("cold_cache_disk_cost", "/*+ Set(random_page_cost 4.5) Set(effective_cache_size '4MB') Set(enable_nestloop off) */ "),
    ("warm_idx_all", "/*+ Set(enable_seqscan off) Set(random_page_cost 1.1) */ "),
]


@dataclass
class WorldPlanConfig:
    """Hyperparameters for WorldPlan (OG-DBWM + DACR + RC-WMP)."""

    # Architecture and lookahead parameters
    num_buckets: int = 16
    ensemble_size: int = 5
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    horizon: int = 4
    gamma: float = 0.85

    # Online RC-WMP planning and conformal safety parameters
    eta_min: float = 0.005
    alpha_cap: float = 1.45
    lambda_fut: float = 0.35
    conformal_alpha: float = 0.08
    aci_lr: float = 0.04
    kappa_disagree: float = 2.2

    # Offline DACR training parameters
    lr: float = 1.8e-3
    weight_decay: float = 1e-4
    batch_size: int = 192
    epochs: int = 40
    tau_rank: float = 9.0
    lambda_ve: float = 0.50
    lambda_io: float = 1.50
    sens_beta: float = 4.0
