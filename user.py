from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np

from config import BioQvaultConfig
from math_utils import shamir_split_vector
from primitives import branch_bit, compute_gamma, h1_elem


def generate_trapdoor(omega: dict, t_bid: Dict[int, np.ndarray], keywords: List[str], bid: List[str]) -> dict:
    cfg: BioQvaultConfig = omega["cfg"]
    q, l, t = omega["q"], omega["l"], omega["t"]
    mpk, v = omega["mpk"], omega["v"]

    if len(bid) != l:
        raise ValueError(f"Expected {l} biometric components in BID, got {len(bid)}")

    gamma = compute_gamma(omega, keywords)
    v_shares = shamir_split_vector(v, l=l, t=t, q=q, seed_label="|".join(sorted(keywords)))

    beta_w: Dict[int, np.ndarray] = {}
    for idx, id_j in enumerate(bid):
        j = idx + 1
        q_j = mpk[(j, branch_bit(id_j))]
        h1_j = h1_elem(cfg, id_j, j)
        seed_bytes = v_shares[j].tobytes() + t_bid[j].tobytes() + gamma.tobytes() + h1_j.tobytes() + q_j.tobytes()
        seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")
        size = (cfg.ring_deg,) if cfg.mode == "ring_lwe" else (cfg.m,)
        beta_w[j] = np.random.default_rng(seed).integers(-1, 2, size=size, dtype=np.int64) % q

    return {
        "mode": cfg.mode,
        "beta": beta_w,
        "bid": list(bid),
        "v_shares": v_shares,
        "keywords": list(keywords),
    }