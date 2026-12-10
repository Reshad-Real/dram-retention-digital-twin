#!/usr/bin/env python
"""Collect every number quoted in the TVLSI manuscript tables from saved data.

Writes reanalysis/data/table_values.json so that each table entry is traceable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import ROOT, RES, REAN as DATA, MANIFESTS, PROC        # noqa: E402
out: dict = {}

# --- Table: selected surrogate per response (CV and test) ----------------
lb = pd.read_csv(RES / "surrogate" / "leaderboard_main.csv")
sel = lb.sort_values("cv_r2_mean").groupby("target").tail(1).set_index("target")
out["surrogates"] = {
    t: {"model": r["model"], "cv_r2": float(r["cv_r2_mean"]), "test_r2": float(r["test_r2"]),
        "test_rmse": float(r["test_rmse"]), "ci_low": float(r["test_r2_ci_low"]),
        "ci_high": float(r["test_r2_ci_high"])}
    for t, r in sel.iterrows()}
med = lb.groupby("model")["test_r2"].median().sort_values(ascending=False)
out["model_median_test_r2"] = {k: float(v) for k, v in med.items()}

# --- optimizer table ---------------------------------------------------------
ind = pd.read_csv(RES / "optimization" / "indicators_main.csv")
g = ind.groupby("label")
ranks = pd.read_csv(RES / "statistics" / "optimizer_hypervolume_ranks.csv").set_index("group")
key = {"Bayesian optimization (multi-objective TPE)": "bayesian", "NSGA-II": "nsga2",
       "NSGA-III": "nsga3", "Differential evolution": "de", "Particle-swarm optimization": "pso",
       "MOEA/D": "moead"}
out["optimizers"] = {
    lab: {"runs": int(len(s)), "hv_median": float(s["hypervolume"].median()),
          "hv_sd": float(s["hypervolume"].std()), "igd_plus_median": float(s["igd_plus"].median()),
          "solutions_median": float(s["n_solutions"].median()),
          "mean_rank": float(ranks.loc[key[lab], "mean_rank"]),
          "runtime_s_median": float(s["runtime_s"].median()),
          "evaluations": int(s["n_evaluations"].median())}
    for lab, s in g}
out["optimizer_total_runtime_h"] = float(ind["runtime_s"].sum() / 3600.0)
out["optimizer_candidate_evaluations"] = int(ind["n_evaluations"].sum())
out["hv_omnibus"] = json.loads((RES / "statistics" / "optimizer_hypervolume_omnibus.json").read_text())
post = pd.read_csv(RES / "statistics" / "optimizer_hypervolume_posthoc.csv")
out["hv_cd"] = float(post["critical_difference"].iloc[0])
out["hv_significant_pairs"] = int(post["significant"].sum())

# --- SPICE verification: worst case over the four PVT conditions, per design --
ver = pd.read_csv(RES / "optimization" / "spice_verification_main.csv")
rep = ["knee", "weighted", "best_retention_time_s", "best_read_delay_ns",
       "best_total_power_nw", "best_read_margin_mv"]
designs = pd.read_csv(RES / "optimization" / "selected_designs_main.csv")
rows = {}
for sname in rep:
    v = ver[ver["selection"] == sname]
    d = designs[designs["selection"] == sname].iloc[0]
    rows[sname] = {
        "found_by": d["found_by"], "vdd": float(d["vdd"]), "cs_ff": float(d["cs"]) * 1e15,
        "kappa": float(d["cbl_ratio"]), "rho": float(d["vblpre_ratio"]),
        "vboost": float(d["vwl_boost"]),
        "twin_ret_ms": float(d["retention_time_s"]) * 1e3, "twin_delay_ns": float(d["read_delay_ns"]),
        "twin_power_nw": float(d["total_power_nw"]), "twin_margin_mv": float(d["read_margin_mv"]),
        "spice_ret_ms": float(v["retention_time_s_simulated"].min()) * 1e3,
        "spice_delay_ns": float(v["read_delay_ns_simulated"].max()),
        "spice_power_nw": float(v["total_power_nw_simulated"].max()),
        "spice_margin_mv": float(v["read_margin_mv_simulated"].min()),
        "n_conditions": int(len(v)),
        "all_read_write_ok": bool(v["read_success"].all() and v["write_success"].all()),
    }
out["representative_designs"] = rows
err = {}
for m in ["read_margin_mv", "total_power_nw", "retention_time_s", "read_delay_ns"]:
    x = ver[f"{m}_rel_error_pct"].abs()
    err[m] = {"median_pct": float(x.median()), "p90_pct": float(np.percentile(x, 90))}
p, s = ver["retention_time_s_predicted"], ver["retention_time_s_simulated"]
dl = np.abs(np.log10(p / s))
err["retention_time_s"].update({"median_dec": float(np.median(dl)), "p90_dec": float(np.percentile(dl, 90))})
out["verification_errors"] = err
out["verification_points"] = int(len(ver))
out["verification_rw_ok_pct"] = float(100 * (ver["read_success"] & ver["write_success"]).mean())

# --- twin benchmark, campaign, dataset --------------------------------------
tb = pd.read_csv(RES / "surrogate" / "twin_benchmark_main.csv")
out["twin_benchmark"] = tb.to_dict(orient="records")
man = json.loads((MANIFESTS / "manifest_dataset_main.json").read_text())
out["dataset_manifest_keys"] = sorted(man.keys())
proc = pd.read_parquet(PROC)
out["dataset"] = {
    "rows": int(len(proc)), "feasible_pct": float(100 * proc["design_feasible"].astype(bool).mean()),
    "read_success_pct": float(100 * proc["read_success"].astype(bool).mean()),
    "write_success_pct": float(100 * proc["write_success"].astype(bool).mean()),
    "zero_retention_pct": float(100 * (proc["retention_time_s"] <= 0).mean()),
    "retention_max_s": float(proc["retention_time_s"].max()),
    "split": proc["split"].value_counts().to_dict(),
}
for col in ["retention_time_s", "read_delay_ns", "read_margin_mv", "total_power_nw",
            "leakage_current_fa", "write_efficiency"]:
    x = pd.to_numeric(proc[col], errors="coerce").dropna()
    out["dataset"][col] = {q: float(np.percentile(x, v)) for q, v in
                           (("min", 0), ("p25", 25), ("median", 50), ("p75", 75), ("max", 100))}

# --- robustness: twin worst case over the full corner sweep --------------------
wc = pd.read_csv(RES / "robustness" / "worst_case_main.csv").set_index("design_id")
out["worst_case_retention_ms"] = {k: float(v) * 1e3 for k, v in wc["retention_time_s_worst"].items()}
sob = pd.read_csv(RES / "robustness" / "sobol_main.csv")
out["sobol_top"] = {r: sob[sob["response"] == r].nlargest(5, "ST")[["variable", "S1", "ST"]].round(3)
                    .to_dict(orient="records") for r in sob["response"].unique()}
mc = pd.read_parquet(RES / "robustness" / "monte_carlo_best_retention_time_s_2.parquet")
out["mc_best_retention_median_s"] = float(pd.to_numeric(mc["retention_time_s"]).median())

(DATA / "table_values.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps({k: out[k] for k in ["representative_designs", "verification_errors", "optimizer_total_runtime_h",
                                      "optimizer_candidate_evaluations", "dataset"]}, indent=1, default=str))
