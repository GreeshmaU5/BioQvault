from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from config import BioQvaultConfig
from math_utils import matrix_inv_mod_q, poly_inv_negacyclic, poly_mul_negacyclic, seeded_rng
from primitives import branch_bit, h1_elem, trapgen


def setup(cfg: BioQvaultConfig = BioQvaultConfig()) -> Tuple[dict, dict]:
    mpk: Dict[Tuple[int, str], np.ndarray] = {}
    msk: Dict[Tuple[int, str], np.ndarray] = {}

    for j in range(1, cfg.l + 1):
        for br in ("0", "1"):
            q_val, s_val = trapgen(cfg, f"{j}:{br}")
            mpk[(j, br)] = q_val
            msk[(j, br)] = s_val

    vec_len = cfg.ring_deg if cfg.mode == "ring_lwe" else cfg.n
    v = seeded_rng("setup:v").integers(0, cfg.q, size=(vec_len,), dtype=np.int64)
    omega = {
        "cfg": cfg,
        "mpk": mpk,
        "v": v,
        "q": cfg.q,
        "l": cfg.l,
        "t": cfg.t,
        "eta": cfg.eta,
        "sk_idx": cfg.sk_idx,
    }
    return omega, msk


def key_extract(omega: dict, msk: dict, bid: List[str]) -> Dict[int, np.ndarray]:
    cfg: BioQvaultConfig = omega["cfg"]
    q, l = omega["q"], omega["l"]

    if len(bid) != l:
        raise ValueError(f"Expected {l} biometric components, got {len(bid)}")

    t_bid: Dict[int, np.ndarray] = {}
    for idx, id_j in enumerate(bid):
        j = idx + 1
        br = branch_bit(id_j)
        s_j = msk[(j, br)]
        h1_j = h1_elem(cfg, id_j, j)
        if cfg.mode == "ring_lwe":
            t_bid[j] = poly_mul_negacyclic(s_j, poly_inv_negacyclic(h1_j, q), q)
        else:
            t_bid[j] = (s_j @ matrix_inv_mod_q(h1_j, q)) % q

    return t_bid