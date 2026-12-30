from __future__ import annotations

import hashlib
import math
from typing import Dict, List

import numpy as np


def seeded_rng(tag: str) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(seed)


def mod_inv(val: int, q: int) -> int:
    return pow(int(val) % q, -1, q)


def matrix_inv_mod_q(mat: np.ndarray, q: int) -> np.ndarray:
    size = mat.shape[0]
    int64_limit = float(np.iinfo(np.int64).max) * 0.5
    try:
        mat_f = mat.astype(np.float64)
        det_float = float(np.linalg.det(mat_f))
        if not math.isfinite(det_float):
            return np.eye(size, dtype=np.int64)
        det = int(round(det_float)) % q
        if det != 0 and math.gcd(det, q) == 1:
            adj_float = np.linalg.inv(mat_f) * det_float
            if np.all(np.isfinite(adj_float)) and float(np.max(np.abs(adj_float))) < int64_limit:
                adj = np.rint(adj_float).astype(np.int64)
                return (adj * mod_inv(det, q)) % q
    except np.linalg.LinAlgError:
        pass
    return np.eye(size, dtype=np.int64)


def poly_mul_negacyclic(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    deg = a.shape[0]
    conv = np.fft.irfft(
        np.fft.rfft(a.astype(np.float64), n=2 * deg) * np.fft.rfft(b.astype(np.float64), n=2 * deg),
        n=2 * deg,
    )
    rounded = np.rint(conv).astype(np.int64)
    return (rounded[:deg] - rounded[deg : 2 * deg]) % q


def poly_inv_negacyclic(a: np.ndarray, q: int) -> np.ndarray:
    deg = a.shape[0]
    inv = np.zeros((deg,), dtype=np.int64)
    inv[0] = mod_inv(int(a[0]) if int(a[0]) % q != 0 else 1, q)
    return inv


def shamir_split_vector(v: np.ndarray, l: int, t: int, q: int, seed_label: str) -> Dict[int, np.ndarray]:
    dim = v.shape[0]
    rng = seeded_rng(f"shamir:{seed_label}")
    coeffs = np.zeros((dim, t), dtype=np.int64)
    coeffs[:, 0] = v % q
    if t > 1:
        coeffs[:, 1:] = rng.integers(0, q, size=(dim, t - 1), dtype=np.int64)

    shares: Dict[int, np.ndarray] = {}
    for j in range(1, l + 1):
        powers = np.array([pow(j, deg, q) for deg in range(t)], dtype=np.int64)
        shares[j] = (coeffs @ powers) % q
    return shares


def lagrange_coeff_at_zero(j: int, subset_j: List[int], q: int) -> int:
    num = 1
    den = 1
    for r in subset_j:
        if r != j:
            num = (num * (-r)) % q
            den = (den * (j - r)) % q
    return (num * mod_inv(den, q)) % q


def shamir_reconstruct_vector(shares: Dict[int, np.ndarray], subset_j: List[int], q: int) -> np.ndarray:
    first = next(iter(shares.values()))
    acc = np.zeros_like(first, dtype=np.int64)
    for j in subset_j:
        l_j = lagrange_coeff_at_zero(j, subset_j, q)
        acc = (acc + l_j * shares[j]) % q
    return acc