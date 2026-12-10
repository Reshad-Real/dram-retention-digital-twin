"""R1 experiment 1 -- node capacitance C_node = C_s + C_par(V).

(a) The 230 validation designs of Table I: re-simulated, with the parasitic
    capacitance of the access device extracted, and the direct transient re-run.
    Quasi-static retention with C_node = C_s and with C_node(V) = C_s + C_par(V)
    are compared with the transient.
(b) The full design space: 3000 random campaign rows (all temperatures and
    corners): the change of retention when C_par(V) is included, overall, near
    the 64-ms refresh boundary, and near the write/sense failure boundary.
(c) Boundary designs: the 60 rows of (b) closest to t_ret = 128 ms and the 60 with
    the smallest V_init - V_fail are run as direct transients.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

SEED = 20261210


def main():
    base = L.Variant()
    out = {}

    # (a) validation designs
    rows = L.validation_designs()
    L.log(f"(a) {len(rows)} validation designs: characterization + C_par + transient")
    a = L.run_parallel(L.tasks_from_rows(rows, base, transient=True, cpar=True), label="valid")
    a = a.merge(rows[["sample_id", "set", "ret_transient_published_s", "ret_qs_published_s"]],
                on="sample_id", how="left")
    a.to_csv(L.DATA / "exp1a_validation_cnode.csv", index=False)
    for name, sub in (("short", a[a["set"] == "short"]), ("long", a[a["set"] == "long"]), ("pooled", a)):
        out[f"a_{name}_cs"] = L.agreement(sub["ret_qs_cs_s"], sub["ret_transient_s"])
        out[f"a_{name}_cnode"] = L.agreement(sub["ret_qs_cnode_s"], sub["ret_transient_s"])
        out[f"a_{name}_published"] = L.agreement(sub["ret_qs_published_s"], sub["ret_transient_published_s"])
    rep = np.log10(a["ret_qs_cs_s"] / a["ret_qs_published_s"]).abs()
    out["a_reproduction_max_abs_dec"] = float(rep.max())
    out["a_cpar_af_range"] = [float(a["cpar_mean_af"].min()), float(a["cpar_mean_af"].max())]

    # (b) full design space sample
    df = L.campaign()
    ok = df["simulation_ok"].astype(bool)
    samp = df[ok].sample(n=3000, random_state=SEED)
    L.log(f"(b) {len(samp)} random campaign designs: characterization + C_par")
    b = L.run_parallel(L.tasks_from_rows(samp, base, cpar=True), label="space")
    b.to_csv(L.DATA / "exp1b_designspace_cnode.csv", index=False)
    fin = b[np.isfinite(b["ret_qs_cs_s"]) & (b["ret_qs_cs_s"] > 0) & np.isfinite(b["ret_qs_cnode_s"])].copy()
    fin["dlog"] = np.log10(fin["ret_qs_cnode_s"] / fin["ret_qs_cs_s"])
    fin["cpar_over_cs"] = fin["cpar_mean_af"] * 1e-18 / fin["cs_f"]
    fin["v_margin_v"] = fin["v_sn_written_v"] - fin["v_fail_v"]

    def stats(s):
        return {"n": int(len(s)), "median_pct": float(100 * (10 ** s["dlog"].median() - 1)),
                "p90_pct": float(100 * (10 ** s["dlog"].quantile(0.9) - 1)),
                "max_pct": float(100 * (10 ** s["dlog"].max() - 1)),
                "cpar_over_cs_median_pct": float(100 * s["cpar_over_cs"].median()),
                "cpar_over_cs_max_pct": float(100 * s["cpar_over_cs"].max())}
    out["b_all"] = stats(fin)
    near_ref = fin[np.abs(np.log10(fin["ret_qs_cs_s"] / 0.128)) <= 0.3]
    out["b_near_128ms"] = stats(near_ref)
    near_fail = fin[fin["v_margin_v"] <= 0.05]
    out["b_near_fail"] = stats(near_fail)
    small_cs = fin[fin["cs_f"] <= 7e-15]
    out["b_cs_le_7fF"] = stats(small_cs)
    flips = ((fin["ret_qs_cs_s"] >= 0.128) != (fin["ret_qs_cnode_s"] >= 0.128)).sum()
    out["b_flips_at_128ms"] = int(flips)
    out["b_n_with_retention"] = int(len(fin))
    out["b_n_zero_retention"] = int((b["ret_qs_cs_s"] == 0).sum())
    out["b_cpar_af_range"] = [float(fin["cpar_mean_af"].min()), float(fin["cpar_mean_af"].max())]
    out["b_cpar_af_median"] = float(fin["cpar_mean_af"].median())

    # (c) boundary designs with direct transient
    near1 = fin.reindex(np.abs(np.log10(fin["ret_qs_cs_s"] / 0.128)).sort_values().index).head(60)
    near2 = fin.sort_values("v_margin_v").head(60)
    sel = pd.concat([near1.assign(set="near_128ms"), near2.assign(set="near_fail")])
    src = df.set_index("sample_id").loc[sel["sample_id"].to_numpy(), L.DESIGN_VARS + ["temperature_c", "corner"]]
    src = src.reset_index()
    src["set"] = sel["set"].to_numpy()
    L.log(f"(c) {len(src)} boundary designs: transient")
    c = L.run_parallel(L.tasks_from_rows(src, base, transient=True, cpar=True), label="boundary")
    c = c.merge(src[["sample_id", "set"]].drop_duplicates("sample_id"), on="sample_id", how="left")
    c.to_csv(L.DATA / "exp1c_boundary_cnode.csv", index=False)
    for name in ("near_128ms", "near_fail"):
        sub = c[c["set"] == name]
        out[f"c_{name}_cs"] = L.agreement(sub["ret_qs_cs_s"], sub["ret_transient_s"])
        out[f"c_{name}_cnode"] = L.agreement(sub["ret_qs_cnode_s"], sub["ret_transient_s"])
        sub2 = sub[np.isfinite(sub["ret_transient_s"])]
        out[f"c_{name}_flips_cs"] = int(((sub2["ret_qs_cs_s"] >= 0.128) != (sub2["ret_transient_s"] >= 0.128)).sum())
        out[f"c_{name}_flips_cnode"] = int(((sub2["ret_qs_cnode_s"] >= 0.128) != (sub2["ret_transient_s"] >= 0.128)).sum())
    (L.DATA / "exp1_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
