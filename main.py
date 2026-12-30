from __future__ import annotations

from cloud import test_search
from config import BioQvaultConfig
from owner import generate_index
from pkg import key_extract, setup
from user import generate_trapdoor


def run_mode_checks(cfg: BioQvaultConfig) -> None:
    omega, msk = setup(cfg)

    owner_bid = ["bio_1", "bio_2", "bio_3", "bio_4", "bio_5", "bio_6", "bio_7"]
    user_bid_ok = ["bio_1", "bio_2", "bio_3", "bio_4", "x_5", "x_6", "x_7"]
    user_bid_low = ["bio_1", "bio_2", "x_3", "x_4", "x_5", "x_6", "x_7"]
    keywords = ["health", "record", "vault"]

    ct = generate_index(omega, keywords, owner_bid)

    t_bid_ok = key_extract(omega, msk, user_bid_ok)
    td_ok = generate_trapdoor(omega, t_bid_ok, keywords, user_bid_ok)
    td_wrong_kw = generate_trapdoor(omega, t_bid_ok, ["billing", "audit"], user_bid_ok)

    t_bid_low = key_extract(omega, msk, user_bid_low)
    td_low = generate_trapdoor(omega, t_bid_low, keywords, user_bid_low)

    print(f"\n=== bioQvault Checks ({cfg.mode}) ===")
    print("1. Threshold + Matching Keywords :", test_search(omega, ct, td_ok))
    print("2. Threshold + Mismatched Kw   :", test_search(omega, ct, td_wrong_kw))
    print("3. Below Threshold Biometric   :", test_search(omega, ct, td_low))


def main() -> None:
    run_mode_checks(BioQvaultConfig(mode="baseline_lwe"))
    run_mode_checks(BioQvaultConfig(mode="ring_lwe"))


if __name__ == "__main__":
    main()