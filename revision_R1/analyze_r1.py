"""Collect the R1 numbers quoted in the revised manuscript and supplementary material.

Writes data/r1_numbers.json and prints a readable digest.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
N = {}


def agree(q, t):
    q, t = np.asarray(q, float), np.asarray(t, float)
    m = np.isfinite(q) & np.isfinite(t) & (q > 0) & (t > 0)
    e = np.log10(q[m] / t[m])
    return {"n": int(m.sum()), "median_dec": float(np.median(e)), "p90_abs_dec": float(np.percentile(np.abs(e), 90)),
            "max_abs_dec": float(np.max(np.abs(e))), "r_log": float(np.corrcoef(np.log10(q[m]), np.log10(t[m]))[0, 1])}


def exp1():
    s1 = json.loads((D / "exp1_summary.json").read_text())
    N["exp1"] = s1
    if (D / "exp1d_summary.json").exists():
        N["exp1d"] = json.loads((D / "exp1d_summary.json").read_text())
    c = pd.read_csv(D / "exp1c_boundary_cnode.csv")
    e = pd.read_csv(D / "exp1d_designspace_sweep401.csv") if (D / "exp1d_designspace_sweep401.csv").exists() else None
    out = {}
    if e is not None:
        m = c.merge(e[["sample_id", "ret_qs_cnode_log_s", "ret_qs_cs_log_s"]], on="sample_id", how="left",
                    suffixes=("", "_401"))
        col = "ret_qs_cnode_log_s_401" if "ret_qs_cnode_log_s_401" in m.columns else "ret_qs_cnode_log_s"
        for grp in sorted(m["tag"].dropna().unique()):
            g = m[m["tag"] == grp]
            t = g["ret_transient_s"]
            out[grp] = {
                "n": int(len(g)),
                "campaign": agree(g["ret_qs_cs_s"], t),
                "refined": agree(g[col], t),
                "flips_campaign": int(((g["ret_qs_cs_s"] >= 0.128) != (t >= 0.128)).sum()),
                "flips_cnode51": int(((g["ret_qs_cnode_s"] >= 0.128) != (t >= 0.128)).sum()),
                "flips_refined": int(((g[col] >= 0.128) != (t >= 0.128)).sum()),
            }
    N["exp1c_post"] = out


def main():
    exp1()
    (D / "r1_numbers.json").write_text(json.dumps(N, indent=1))
    print(json.dumps({k: v for k, v in N.items() if k != "exp1"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
