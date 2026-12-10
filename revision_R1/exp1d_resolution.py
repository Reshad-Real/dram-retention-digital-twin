"""R1 experiment 1d -- leakage-sweep resolution of the quasi-static integral.

Exp 1a showed that C_node(V) removes the systematic bias for most validation
designs, but a minority with a steep I_leak(V) (strong DIBL / subthreshold
leakage) or a small V_init - V_fail window still read low.  The campaign sweep
has 51 points (about 24 mV); linear interpolation of an exponential I(V)
over-estimates the current between points and shortens the integral.

(i)  The 230 validation designs re-characterized with a 401-point sweep (about
     3 mV): QS with C_s / C_node(V) and linear / log interpolation, against the
     direct transients of Exp 1a (the transient does not depend on the sweep).
(ii) The 3000 design-space rows of Exp 1b with the 401-point sweep and C_par:
     the converged QS against the campaign QS (51 points, linear, C_s), i.e.
     the total modeling error of the published campaign, decomposed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

SEED = 20261210


def main():
    fine = L.Variant(name="sweep401", sweep_points=401)
    out = {}
    # (i) validation designs
    rows = L.validation_designs()
    a51 = pd.read_csv(L.DATA / "exp1a_validation_cnode.csv")
    L.log(f"(d-i) {len(rows)} validation designs, 401-point sweep")
    d = L.run_parallel(L.tasks_from_rows(rows, fine, cpar=True), label="valid401")
    d = d.merge(a51[["sample_id", "set", "ret_transient_s", "ret_qs_cs_s", "ret_qs_cnode_s"]]
                .rename(columns={"ret_qs_cs_s": "ret_qs_cs51_s", "ret_qs_cnode_s": "ret_qs_cnode51_s"}),
                on=["sample_id"], how="left", suffixes=("", "_a"))
    d.to_csv(L.DATA / "exp1d_validation_sweep401.csv", index=False)
    for name, sub in (("short", d[d["set"] == "short"]), ("long", d[d["set"] == "long"]), ("pooled", d)):
        out[f"i_{name}_cs51_lin"] = L.agreement(sub["ret_qs_cs51_s"], sub["ret_transient_s"])
        out[f"i_{name}_cnode51_lin"] = L.agreement(sub["ret_qs_cnode51_s"], sub["ret_transient_s"])
        out[f"i_{name}_cs401_lin"] = L.agreement(sub["ret_qs_cs_s"], sub["ret_transient_s"])
        out[f"i_{name}_cs401_log"] = L.agreement(sub["ret_qs_cs_log_s"], sub["ret_transient_s"])
        out[f"i_{name}_cnode401_lin"] = L.agreement(sub["ret_qs_cnode_s"], sub["ret_transient_s"])
        out[f"i_{name}_cnode401_log"] = L.agreement(sub["ret_qs_cnode_log_s"], sub["ret_transient_s"])
    L.log(json.dumps({k: v for k, v in out.items() if k.startswith("i_pooled")}))

    # (ii) design space
    b = pd.read_csv(L.DATA / "exp1b_designspace_cnode.csv")
    df = L.campaign().set_index("sample_id")
    samp = df.loc[b["sample_id"].to_numpy()].reset_index()
    L.log(f"(d-ii) {len(samp)} design-space rows, 401-point sweep")
    e = L.run_parallel(L.tasks_from_rows(samp, fine, cpar=True), label="space401")
    e = e.merge(b[["sample_id", "ret_qs_cs_s", "ret_qs_cnode_s"]]
                .rename(columns={"ret_qs_cs_s": "ret_qs_cs51_s", "ret_qs_cnode_s": "ret_qs_cnode51_s"}),
                on="sample_id", how="left")
    e.to_csv(L.DATA / "exp1d_designspace_sweep401.csv", index=False)
    f = e[np.isfinite(e["ret_qs_cs51_s"]) & (e["ret_qs_cs51_s"] > 0)
          & np.isfinite(e["ret_qs_cnode_log_s"]) & (e["ret_qs_cnode_log_s"] > 0)].copy()
    f["d_total"] = np.log10(f["ret_qs_cnode_log_s"] / f["ret_qs_cs51_s"])      # converged vs campaign
    f["d_cap"] = np.log10(f["ret_qs_cnode_log_s"] / f["ret_qs_cs_log_s"])      # capacitance part
    f["d_interp"] = np.log10(f["ret_qs_cs_log_s"] / f["ret_qs_cs51_s"])        # sweep/interp part
    f["v_margin_v"] = f["v_sn_written_v"] - f["v_fail_v"]
    cls_c = f["ret_qs_cs51_s"] >= 0.128
    cls_f = f["ret_qs_cnode_log_s"] >= 0.128

    def st(s, col):
        x = s[col]
        return {"n": int(len(s)), "median_pct": float(100 * (10 ** x.median() - 1)),
                "p90_pct": float(100 * (10 ** x.quantile(0.9) - 1)),
                "p99_pct": float(100 * (10 ** x.quantile(0.99) - 1)),
                "max_pct": float(100 * (10 ** x.max() - 1)),
                "p90_abs_dec": float(x.abs().quantile(0.9)), "max_abs_dec": float(x.abs().max())}

    near = f[(np.log10(f["ret_qs_cs51_s"]) - np.log10(0.128)).abs() <= 0.3]
    edge = f[f["v_margin_v"] <= 0.05]
    for nm, s in (("all", f), ("near128ms", near), ("near_failure", edge)):
        for col in ("d_total", "d_cap", "d_interp"):
            out[f"ii_{nm}_{col}"] = st(s, col)
    out["ii_flips"] = {"pass_to_fail": int((cls_c & ~cls_f).sum()), "fail_to_pass": int((~cls_c & cls_f).sum()),
                       "n": int(len(f)), "n_pass_campaign": int(cls_c.sum())}
    (L.DATA / "exp1d_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out["ii_flips"]))
    L.log("done")


if __name__ == "__main__":
    main()
