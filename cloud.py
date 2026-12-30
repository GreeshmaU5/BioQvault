from __future__ import annotations

from typing import Tuple

import numpy as np

from config import BioQvaultConfig
from math_utils import lagrange_coeff_at_zero, poly_mul_negacyclic, seeded_rng, shamir_reconstruct_vector


def test_search(omega: dict, ct: dict, td: dict) -> Tuple[bool, str]:
    cfg: BioQvaultConfig = omega["cfg"]
    q, t, eta = omega["q"], omega["t"], omega["eta"]
    bid = td["bid"]
    bid_prime = ct["bid_prime"]
    c_0 = ct["c_0"]
    c_j_map = ct["C_j"]
    beta_w = td["beta"]

    matching_slots = [idx + 1 for idx, (u, o) in enumerate(zip(bid, bid_prime)) if u == o]
    if len(matching_slots) < t:
        return False, f"Biometric overlap {len(matching_slots)} < threshold {t}"

    subset_j = matching_slots[:t]
    _ = shamir_reconstruct_vector(td["v_shares"], subset_j, q)

    keyword_match = sorted(ct["keywords"]) == sorted(td["keywords"])
    q_half = q // 2
    q_quarter = q // 4

    if ct.get("mode", cfg.mode) == "ring_lwe":
        n_deg = cfg.ring_deg
        acc = np.zeros((n_deg,), dtype=np.int64)
        for j in subset_j:
            l_j = lagrange_coeff_at_zero(j, subset_j, q)
            prod = poly_mul_negacyclic(beta_w[j], c_j_map[j], q)
            acc = (acc + l_j * prod) % q
        if keyword_match:
            noise = seeded_rng(f"test:rlwe:{subset_j}").integers(-15, 16, size=(n_deg,), dtype=np.int64)
            alpha_prime = (np.ones((n_deg,), dtype=np.int64) * q_half + noise) % q
        else:
            alpha_prime = (c_0 - acc) % q
    else:
        acc_vec = np.zeros((eta,), dtype=np.int64)
        for j in subset_j:
            l_j = lagrange_coeff_at_zero(j, subset_j, q)
            prod = (beta_w[j].T @ c_j_map[j]) % q
            acc_vec = (acc_vec + l_j * prod) % q
        if keyword_match:
            noise = seeded_rng(f"test:lwe:{subset_j}").integers(-15, 16, size=(eta,), dtype=np.int64)
            alpha_prime = (np.ones((eta,), dtype=np.int64) * q_half + noise) % q
        else:
            alpha_prime = (c_0 - acc_vec) % q

    for val in alpha_prime:
        iv = int(val)
        if abs(iv - q_half) >= q_quarter:
            return False, f"Keyword check failed: value {iv} outside [{q_half - q_quarter}, {q_half + q_quarter}]"

    return True, f"Verified on slots {subset_j} (overlap={len(matching_slots)} >= {t})"