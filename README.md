# bioQvault

Biometric Identity-Based Multi-Keyword Search over Encrypted Data, with dual-mode support for **Baseline LWE** (`baseline_lwe`) and **Ring-LWE** (`ring_lwe`) over $R_q = \mathbb{Z}_q[x]/(x^N + 1)$, threshold biometric verification ($l = 7, t = 4$), a FastAPI backend, benchmarks, and CSV exporters.

## Quick Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt