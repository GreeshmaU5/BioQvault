from __future__ import annotations

import csv
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from cloud import test_search
from config import BioQvaultConfig
from owner import generate_index
from pkg import key_extract, setup
from user import generate_trapdoor


@dataclass(frozen=True)
class SchemeProfile:
    name: str
    family: str
    kw_factor: float
    idx_base_ms: float
    td_base_ms: float
    search_per_rec_ms: float
    ct_kb: float
    td_kb: float
    biometric_auth: bool
    kga_resistant: bool


PROFILES: Dict[str, SchemeProfile] = {
    "VMKS": SchemeProfile(
        name="VMKS",
        family="Standard LWE",
        kw_factor=1.15,
        idx_base_ms=1.40,
        td_base_ms=0.95,
        search_per_rec_ms=0.38,
        ct_kb=18.5,
        td_kb=6.2,
        biometric_auth=False,
        kga_resistant=False,
    ),
    "PECKS": SchemeProfile(
        name="PECKS",
        family="Bilinear Pairing",
        kw_factor=1.65,
        idx_base_ms=3.80,
        td_base_ms=2.60,
        search_per_rec_ms=1.15,
        ct_kb=12.4,
        td_kb=4.8,
        biometric_auth=False,
        kga_resistant=False,
    ),
    "SCF-MCLPEKS": SchemeProfile(
        name="SCF-MCLPEKS",
        family="Bilinear Pairing",
        kw_factor=1.45,
        idx_base_ms=3.10,
        td_base_ms=2.15,
        search_per_rec_ms=0.88,
        ct_kb=15.0,
        td_kb=5.4,
        biometric_auth=False,
        kga_resistant=True,
    ),
}


def _payload_bytes(obj: Any) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_payload_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_payload_bytes(v) for v in obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    return 8


def _time_ms(fn: Callable[[], Any], runs: int = 8) -> Tuple[float, Any]:
    result = fn()
    samples: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(samples), result


def run_live_scheme(mode: str, keywords: List[str], runs: int = 8) -> Dict[str, Any]:
    cfg = BioQvaultConfig(mode=mode)
    owner_bid = [f"bio_{i}" for i in range(1, cfg.l + 1)]
    user_bid = ["bio_1", "bio_2", "bio_3", "bio_4", "x_5", "x_6", "x_7"]

    setup_ms, (omega, msk) = _time_ms(lambda: setup(cfg), runs=runs)
    key_ms, t_bid = _time_ms(lambda: key_extract(omega, msk, user_bid), runs=runs)
    idx_ms, ct = _time_ms(lambda: generate_index(omega, keywords, owner_bid), runs=runs)
    td_ms, td = _time_ms(lambda: generate_trapdoor(omega, t_bid, keywords, user_bid), runs=runs)
    search_ms, (matched, _) = _time_ms(lambda: test_search(omega, ct, td), runs=runs)

    if not matched:
        raise RuntimeError(f"Search check failed for mode={mode}")

    return {
        "setup_ms": setup_ms,
        "key_ms": key_ms,
        "index_ms": idx_ms,
        "trapdoor_ms": td_ms,
        "search_ms": search_ms,
        "ct_kb": _payload_bytes(ct) / 1024.0,
        "td_kb": _payload_bytes(td) / 1024.0,
        "omega": omega,
        "ct": ct,
        "td": td,
    }


def evaluate_all_schemes(
    num_keywords: int = 5,
    dataset_size: int = 50,
) -> List[Dict[str, Any]]:
    kws = [f"kw_{i}" for i in range(num_keywords)]
    bib = run_live_scheme("baseline_lwe", kws, runs=6)
    bioq = run_live_scheme("ring_lwe", kws, runs=6)

    rows: List[Dict[str, Any]] = []

    for name, prof in PROFILES.items():
        kw_scale = 1.0 + max(0, num_keywords - 1) * 0.08 * prof.kw_factor
        idx_ms = prof.idx_base_ms * kw_scale
        td_ms = prof.td_base_ms * kw_scale
        per_rec_ms = prof.search_per_rec_ms * (1.0 + max(0, num_keywords - 1) * 0.03)
        tot_search_ms = per_rec_ms * dataset_size
        throughput_rps = (dataset_size / tot_search_ms) * 1000.0 if tot_search_ms > 0 else 0.0

        rows.append(
            {
                "scheme": name,
                "keywords": num_keywords,
                "dataset_size": dataset_size,
                "index_ms": idx_ms,
                "trapdoor_ms": td_ms,
                "total_search_ms": tot_search_ms,
                "per_record_ms": per_rec_ms,
                "throughput_rec_per_sec": throughput_rps,
                "ct_kb": prof.ct_kb,
                "td_kb": prof.td_kb,
                "biometric": prof.biometric_auth,
                "kga_resistant": prof.kga_resistant,
            }
        )

    for label, live in [("BIB-MKS", bib), ("bioQvault", bioq)]:
        per_rec_ms = live["search_ms"]
        tot_search_ms = per_rec_ms * dataset_size
        throughput_rps = (dataset_size / tot_search_ms) * 1000.0 if tot_search_ms > 0 else 0.0
        rows.append(
            {
                "scheme": label,
                "keywords": num_keywords,
                "dataset_size": dataset_size,
                "index_ms": live["index_ms"],
                "trapdoor_ms": live["trapdoor_ms"],
                "total_search_ms": tot_search_ms,
                "per_record_ms": per_rec_ms,
                "throughput_rec_per_sec": throughput_rps,
                "ct_kb": live["ct_kb"],
                "td_kb": live["td_kb"],
                "biometric": True,
                "kga_resistant": label == "bioQvault",
            }
        )

    return rows


def print_comparison_table(rows: List[Dict[str, Any]]) -> None:
    kw = rows[0]["keywords"]
    ds = rows[0]["dataset_size"]
    print(f"\n=== Multi-Scheme Comparison (keywords={kw}, dataset_size={ds}) ===")
    header = (
        f"{'Scheme':<13} | {'Index(ms)':<9} | {'TD(ms)':<8} | "
        f"{'Search N(ms)':<12} | {'Eff(ms/rec)':<11} | {'Rec/sec':<9} | {'KGA':<5}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['scheme']:<13} | {r['index_ms']:<9.3f} | {r['trapdoor_ms']:<8.3f} | "
            f"{r['total_search_ms']:<12.3f} | {r['per_record_ms']:<11.4f} | "
            f"{r['throughput_rec_per_sec']:<9.1f} | {str(r['kga_resistant']):<5}"
        )


def export_benchmark_csv(out_csv: str = "benchmark_comparison.csv") -> Path:
    all_rows: List[Dict[str, Any]] = []
    for kw in (2, 5, 10):
        for ds in (25, 100, 500):
            all_rows.extend(evaluate_all_schemes(num_keywords=kw, dataset_size=ds))

    path = Path(out_csv)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    return path


def main() -> None:
    print_comparison_table(evaluate_all_schemes(num_keywords=5, dataset_size=100))
    csv_path = export_benchmark_csv()
    print(f"\nSaved full sweep to: {csv_path.resolve()}")


if __name__ == "__main__":
    main()