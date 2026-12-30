from __future__ import annotations

import hashlib
from typing import List, Tuple

import numpy as np

from config import BioQvaultConfig
from math_utils import seeded_rng


def branch_bit(id_comp: str) -> str:
    return "1" if (hashlib.sha256(id_comp.encode("utf-8")).digest()[0] & 1) else "0"


def trapgen(cfg: BioQvaultConfig, label: str) -> Tuple[np.ndarray, np.ndarray]:
    if cfg.mode == "ring_lwe":
        q_poly = seeded_rng(f"rlwe:Q:{label}").integers(0, cfg.q, size=(cfg.ring_deg,), dtype=np.int64)
        s_poly = seeded_rng(f"rlwe:S:{label}").integers(-1, 2, size=(cfg.ring_deg,), dtype=np.int64) % cfg.q
        return q_poly, s_poly
    q_mat = seeded_rng(f"lwe:Q:{label}").integers(0, cfg.q, size=(cfg.n, cfg.m), dtype=np.int64)
    s_mat = seeded_rng(f"lwe:S:{label}").integers(-1, 2, size=(cfg.m, cfg.m), dtype=np.int64)
    return q_mat, s_mat


def h1_elem(cfg: BioQvaultConfig, id_comp: str, j: int) -> np.ndarray:
    if cfg.mode == "ring_lwe":
        poly = seeded_rng(f"rlwe:H1:{j}:{id_comp}").integers(0, cfg.q, size=(cfg.ring_deg,), dtype=np.int64)
        poly[0] = (poly[0] + 1) % cfg.q
        return poly
    mat = seeded_rng(f"lwe:H1:{j}:{id_comp}").integers(0, cfg.q, size=(cfg.m, cfg.m), dtype=np.int64)
    return (mat + np.eye(cfg.m, dtype=np.int64)) % cfg.q


def psi_encode(cfg: BioQvaultConfig, keyword: str, sk_idx: str) -> np.ndarray:
    tag = f"{sk_idx}:{keyword}"
    if cfg.mode == "ring_lwe":
        return seeded_rng(f"rlwe:Psi:{tag}").integers(0, cfg.q, size=(cfg.ring_deg,), dtype=np.int64)
    return seeded_rng(f"lwe:Psi:{tag}").integers(0, cfg.q, size=(cfg.m, cfg.m), dtype=np.int64)


def h2_elem(cfg: BioQvaultConfig, v: np.ndarray, psi_sum: np.ndarray) -> np.ndarray:
    raw = v.tobytes() + psi_sum.tobytes()
    seed = int.from_bytes(hashlib.sha256(b"H2:" + raw).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    if cfg.mode == "ring_lwe":
        poly = rng.integers(0, cfg.q, size=(cfg.ring_deg,), dtype=np.int64)
        poly[0] = (poly[0] + 1) % cfg.q
        return poly
    mat = rng.integers(0, cfg.q, size=(cfg.m, cfg.m), dtype=np.int64)
    return (mat + np.eye(cfg.m, dtype=np.int64)) % cfg.q


def compute_gamma(omega: dict, keywords: List[str]) -> np.ndarray:
    cfg: BioQvaultConfig = omega["cfg"]
    q, v, sk_idx = omega["q"], omega["v"], omega["sk_idx"]
    shape = (cfg.ring_deg,) if cfg.mode == "ring_lwe" else (cfg.m, cfg.m)
    psi_sum = np.zeros(shape, dtype=np.int64)
    for kw in keywords:
        psi_sum = (psi_sum + psi_encode(cfg, kw, sk_idx)) % q
    return h2_elem(cfg, v, psi_sum)