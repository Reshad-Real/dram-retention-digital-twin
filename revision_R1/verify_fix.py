"""Corrected SPICE verification of the 12 selected designs (true corners).

The original stage-5 verification (scripts/05_optimize.py) built the technology with
generate=False, so every condition was simulated with the TT card.  Exp 1e re-simulated
the 12 designs at the four conditions with the corner cards; this script rebuilds
Table IV (worst case over Q) and Table V (twin against NGSpice) from it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import RES as _RES                                    # noqa: E402
RES = _RES / "optimization"
sel = pd.read_csv(RES / "selected_designs_main.csv")
sim = pd.read_csv(HERE / "data" / "exp1e_pareto_refined.csv")
old = pd.read_csv(RES / "spice_verification_main.csv")
OBJ = ["retention_time_s", "read_delay_ns", "total_power_nw", "read_margin_mv"]
rows = []
for _, r in sim.iterrows():
    i = int(r["sample_id"])
    key = f"temperature_c{r['temperature_c']:.1f}_corner{r['corner']}"
    rec = {"design": i, "selection": sel.loc[i, "selection"], "found_by": sel.loc[i, "found_by"],
           "temperature_c": r["temperature_c"], "corner": r["corner"],
           "read_success": bool(r["read_success"]), "write_success": bool(r["write_success"]),
           "write_efficiency": r["write_efficiency"]}
    for o in OBJ:
        rec[o + "_sim"] = r[o]
        rec[o + "_twin"] = sel.loc[i, f"{o}@{key}"]
    rows.append(rec)
v = pd.DataFrame(rows)
v.to_csv(HERE / "data" / "verification_corrected.csv", index=False)
out = {"n_points": int(len(v)), "read_success_pct": float(100 * v.read_success.mean()),
       "write_success_pct": float(100 * v.write_success.mean()),
       "constraints_met_pct": float(100 * (v.read_success & v.write_success & (v.read_margin_mv_sim >= 25)
                                           & (v.read_delay_ns_sim <= 30) & (v.write_efficiency >= 0.85)).mean())}
for o in OBJ:
    e = (v[o + "_twin"] - v[o + "_sim"]).abs() / v[o + "_sim"].abs() * 100
    out[o] = {"median_pct": float(e.median()), "p90_pct": float(e.quantile(0.9)), "max_pct": float(e.max())}
    if o == "retention_time_s":
        d = np.log10(v[o + "_twin"] / v[o + "_sim"]).abs()
        out[o].update({"median_dec": float(d.median()), "p90_dec": float(d.quantile(0.9))})
# old (TT-only) numbers, for the record
for o in OBJ:
    e = old[o + "_rel_error_pct"].abs()
    out[o]["old_tt_median_pct"] = float(e.median())
    out[o]["old_tt_p90_pct"] = float(e.quantile(0.9))
# Table IV: worst case over Q per representative design
lab = {"knee": "Knee", "weighted": "Weighted", "best_retention_time_s": "Best ret.",
       "best_read_delay_ns": "Best delay", "best_total_power_nw": "Best power", "best_read_margin_mv": "Best margin"}
t4 = []
for i, r in sel.iterrows():
    if r["selection"] not in lab:
        continue
    g = v[v.design == i]
    t4.append({"design": lab[r["selection"]], "by": r["found_by"], "vdd": r["vdd"], "cs_fF": r["cs"] * 1e15,
               "kappa": r["cbl_ratio"], "ret_ms": 1e3 * g.retention_time_s_sim.min(),
               "delay_ns": g.read_delay_ns_sim.max(), "power_nw": g.total_power_nw_sim.max(),
               "margin_mv": g.read_margin_mv_sim.min()})
out["table4"] = t4
wc_ret = v.groupby("design").retention_time_s_sim.min()
out["best_worstcase_ret_ms_all12"] = float(1e3 * wc_ret.max())
(HERE / "data" / "verification_corrected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
