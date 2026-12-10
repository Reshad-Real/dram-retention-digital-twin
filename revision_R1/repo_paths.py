"""Locate the framework, dataset, results, and models.

This folder sits at the top level of the repository, next to code/, dataset/,
results/, tables/, models/, and manifests/.  Set DRAM_REPO_ROOT to use another
checkout.  The framework's own working layout (src/, data/processed/, results/
with tables/ and xai/ inside, models/, logs/) is also accepted.
"""
import os
from pathlib import Path

_HERE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DRAM_REPO_ROOT", _HERE_ROOT))


def _first(*rel):
    cands = [base / r for r in rel for base in (ROOT, _HERE_ROOT)]
    for c in cands:
        if c.exists():
            return c
    return cands[0]


SRC = _first("code/src", "src")
SCRIPTS = _first("code/scripts", "scripts")
PROC = _first("dataset/main_processed.parquet", "data/processed/main_processed.parquet")
MODELS = _first("models")
MANIFESTS = _first("manifests", "logs")
REAN = _first("reanalysis/data", "TVLSI_submission/reanalysis/data")

# Result folders under their working-layout name; the repository keeps the tables
# in tables/csv and the explainability outputs in results/explainability.
_REPO_NAME = {"tables": "tables/csv", "xai": "results/explainability"}


class _Results:
    def __truediv__(self, sub):
        return _first(f"results/{sub}", _REPO_NAME.get(sub, f"results/{sub}"))


RES = _Results()
