from dataclasses import dataclass


@dataclass(frozen=True)
class BioQvaultConfig:
    mode: str = "ring_lwe"                      # "baseline_lwe" or "ring_lwe"
    n: int = 8                                  # Standard LWE dimension n (baseline mode)
    m: int = 16                                 # Standard LWE rank m (baseline mode)
    ring_deg: int = 64                          # Polynomial degree N for R_q = Z_q[x]/(x^N + 1)
    q: int = 12289                              # Prime modulus q (NTT-friendly prime)
    eta: int = 4                                # Ciphertext / vector width eta
    l: int = 7                                  # Total biometric components l
    t: int = 4                                  # Matching threshold t
    delta_1: float = 2.0                        # Preimage sampling parameter
    delta_2: float = 2.0                        # Basis delegation parameter
    sk_idx: str = "bioqvault_secret_idx_key"    # Secret indexing key for KGA resistance