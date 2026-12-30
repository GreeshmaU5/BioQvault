from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from config import BioQvaultConfig


def generate_searchable_csv(
    output_path: str = "searchable_records.csv",
    num_records: int = 25,
    cfg: BioQvaultConfig = BioQvaultConfig(mode="ring_lwe"),
) -> Path:
    path = Path(output_path)
    keyword_pools: List[List[str]] = [
        ["health", "record", "vault"],
        ["biometric", "lab", "report"],
        ["clinical", "summary", "card"],
        ["billing", "audit", "invoice"],
        ["pharmacy", "prescription", "refill"],
    ]

    fieldnames = ["record_id", "keywords"] + [f"bid_{i}" for i in range(1, cfg.l + 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rec_id in range(num_records):
            kws = keyword_pools[rec_id % len(keyword_pools)]
            row = {
                "record_id": rec_id,
                "keywords": "|".join(kws),
            }
            for slot in range(1, cfg.l + 1):
                if slot <= cfg.t and rec_id % 2 == 0:
                    row[f"bid_{slot}"] = f"bio_{slot}"
                else:
                    row[f"bid_{slot}"] = f"rec{rec_id}_bio_{slot}"
            writer.writerow(row)

    return path


if __name__ == "__main__":
    out = generate_searchable_csv()
    print(f"Exported searchable CSV to: {out.resolve()}")