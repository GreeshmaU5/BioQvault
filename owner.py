from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from config import BioQvaultConfig
from math_utils import matrix_inv_mod_q, poly_inv_negacyclic, poly_mul_negacyclic, seeded_rng
from primitives import branch_bit, compute_gamma, h1_elem


def generate_index(omega: dict, keywords: List[str], bid_prime: List[str]) -> dict:
    cfg: BioQvaultConfig = omega["cfg"]
    q, eta, l = omega["q"], omega["eta"], omega["l"]
    mpk, v = omega["mpk"], omega["v"]

    if len(bid_prime) != l:
        raise ValueError(f"Expected {l} biometric components in BID', got {len(bid_prime)}")

    h = (math.factorial(l)) ** 2
    gamma = compute_gamma(omega, keywords)
    q_half = q // 2

    if cfg.mode == "ring_lwe":
        n_deg = cfg.ring_deg
        p_poly = seeded_rng("rlwe:P").integers(0, q, size=(n_deg,), dtype=np.int64)
        sigma = seeded_rng("rlwe:sigma").integers(-2, 3, size=(n_deg,), dtype=np.int64) % q
        y_poly = seeded_rng("rlwe:Y").integers(-2, 3, size=(n_deg,), dtype=np.int64) % q
        gamma_inv = poly_inv_negacyclic(gamma, q)

        c_j_map: Dict[int, np.ndarray] = {}
        for idx, id_prime_j in enumerate(bid_prime):
            j = idx + 1
            q_j = mpk[(j, branch_bit(id_prime_j))]
            h1_inv = poly_inv_negacyclic(h1_elem(cfg, id_prime_j, j), q)
            a_j = poly_mul_negacyclic(q_j, h1_inv, q)
            term = poly_mul_negacyclic(a_j, gamma_inv, q)
            c_j_map[j] = (poly_mul_negacyclic(term, p_poly, q) + h * y_poly) % q

        alpha_poly = np.ones((n_deg,), dtype=np.int64)
        c_0 = (poly_mul_negacyclic(v, p_poly, q) + h * sigma + alpha_poly * q_half) % q
    else:
        p_mat = seeded_rng("lwe:P").integers(0, q, size=(cfg.n, eta), dtype=np.int64)
        sigma = seeded_rng("lwe:sigma").integers(-2, 3, size=(eta,), dtype=np.int64)
        y_mat = seeded_rng("lwe:Y").integers(-2, 3, size=(cfg.m, eta), dtype=np.int64)
        gamma_inv = matrix_inv_mod_q(gamma, q)

        c_j_map = {}
        for idx, id_prime_j in enumerate(bid_prime):
            j = idx + 1
            q_j = mpk[(j, branch_bit(id_prime_j))]
            h1_inv = matrix_inv_mod_q(h1_elem(cfg, id_prime_j, j), q)
            a_j = (q_j @ h1_inv) % q
            term = (a_j @ gamma_inv) % q
            c_j_map[j] = (term.T @ p_mat + h * y_mat) % q

        alpha_vec = np.ones((eta,), dtype=np.int64)
        c_0 = ((v.T @ p_mat) + (h * sigma) + (alpha_vec * q_half)) % q

    return {
        "mode": cfg.mode,
        "C_j": c_j_map,
        "c_0": c_0,
        "bid_prime": list(bid_prime),
        "keywords": list(keywords),
    }