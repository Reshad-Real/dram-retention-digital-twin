"""R1 experiment 2 -- GMIN and dielectric-leakage sensitivity.

(a) Reference design, six temperatures: dc GMIN 1e-12..1e-18 S crossed with
    eight dielectric models (linear shunt 1e14/1e15/1e16/1e17 Ohm, none, and
    Poole-Frenkel x0.1/x1/x10).
(b) 800 random campaign designs, five leakage settings: retention change against
    the campaign setting, per temperature band.
(c) The 12 verified Pareto designs at the four optimization conditions under the
    same five settings: worst-case retention (does any reach 128 ms at 125 C?).
(d) Transient validation of the quasi-static model under each setting
    (60 random designs per setting, including the nonlinear Poole-Frenkel law).
"""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

SEED = 20261211
TEMPS = [-40.0, -10.0, 27.0, 55.0, 85.0, 125.0]
GMINS = [1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18]
DIELS = {"R1e14": dict(diel="linear", rdiel=1e14), "R1e15": dict(diel="linear", rdiel=1e15),
         "R1e16": dict(diel="linear", rdiel=1e16), "R1e17": dict(diel="linear", rdiel=1e17),
         "none": dict(diel="none"), "PFx0.1": dict(diel="pf", pf_scale=0.1),
         "PFx1": dict(diel="pf", pf_scale=1.0), "PFx10": dict(diel="pf", pf_scale=10.0)}
SETTINGS = {  # name -> Variant kwargs
    "campaign (GMIN 1e-15, R 1e15)": dict(dc_gmin=1e-15, diel="linear", rdiel=1e15),
    "floor-free (GMIN 1e-18, no shunt)": dict(dc_gmin=1e-18, diel="none"),
    "leaky linear (R 1e14)": dict(dc_gmin=1e-15, diel="linear", rdiel=1e14),
    "Poole-Frenkel x1": dict(dc_gmin=1e-15, diel="pf", pf_scale=1.0),
    "Poole-Frenkel x10": dict(dc_gmin=1e-15, diel="pf", pf_scale=10.0),
}
CONDS = [(27.0, "TT"), (85.0, "SS"), (125.0, "SS"), (85.0, "FF")]


def main():
    out = {}
    ref = L.reference_design()

    # (a) reference grid
    tasks = []
    for g in GMINS:
        for dn, dk in DIELS.items():
            v = L.Variant(name=f"{dn}|{g:.0e}", dc_gmin=g, **dk)
            for T in TEMPS:
                tasks.append({"design": ref, "temperature_c": T, "corner": "TT",
                              "variant": asdict(v), "tag": dn})
    L.log(f"(a) reference grid: {len(tasks)} runs")
    a = L.run_parallel(tasks, label="grid")
    a["gmin_s"] = a["variant"].str.split("|").str[1].astype(float)
    a["diel"] = a["tag"]
    a.to_csv(L.DATA / "exp2a_reference_grid.csv", index=False)

    # (b) campaign designs under five settings
    df = L.campaign()
    samp = df[df["simulation_ok"].astype(bool) & (df["retention_time_s"] > 0)].sample(n=800, random_state=SEED)
    tasks = []
    for sn, kw in SETTINGS.items():
        tasks += L.tasks_from_rows(samp.assign(set=sn), L.Variant(name=sn, **kw))
    L.log(f"(b) campaign designs: {len(tasks)} runs")
    b = L.run_parallel(tasks, label="settings")
    b.to_csv(L.DATA / "exp2b_campaign_settings.csv", index=False)
    piv = b.pivot_table(index="sample_id", columns="variant", values="ret_qs_cs_s", aggfunc="first")
    temp = b.groupby("sample_id")["temperature_c"].first()
    basecol = "campaign (GMIN 1e-15, R 1e15)"
    bands = [(-40, 0), (0, 55), (55, 85), (85, 105), (105, 125.01)]
    res_b = {}
    for sn in SETTINGS:
        if sn == basecol:
            continue
        d = np.log10(piv[sn] / piv[basecol])
        res_b[sn] = {}
        for lo, hi in bands:
            m = (temp >= lo) & (temp < hi) & np.isfinite(d)
            dd = d[m]
            res_b[sn][f"{lo}..{hi:.0f}C"] = {
                "n": int(m.sum()), "median_pct": float(100 * (10 ** dd.median() - 1)),
                "p10_pct": float(100 * (10 ** dd.quantile(0.1) - 1)),
                "p90_pct": float(100 * (10 ** dd.quantile(0.9) - 1)),
                "frac_abs_gt_10pct": float(np.mean(np.abs(10 ** dd - 1) > 0.10))}
    out["b"] = res_b

    # (c) Pareto designs, worst case over the four optimization conditions
    sel = pd.read_csv(L.RES / "optimization" / "selected_designs_main.csv")
    tasks = []
    for sn, kw in SETTINGS.items():
        for i, r in sel.iterrows():
            for T, c in CONDS:
                tasks.append({"design": {k: float(r[k]) for k in L.DESIGN_VARS}, "temperature_c": T,
                              "corner": c, "variant": asdict(L.Variant(name=sn, **kw)),
                              "sample_id": int(i), "tag": r["selection"]})
    L.log(f"(c) Pareto designs: {len(tasks)} runs")
    c = L.run_parallel(tasks, label="pareto")
    c.to_csv(L.DATA / "exp2c_pareto_settings.csv", index=False)
    c_ok = c[c["ret_qs_cs_s"].notna()]
    wc = c_ok.groupby(["variant", "sample_id"])["ret_qs_cs_s"].min().unstack(0)
    hot = c_ok[c_ok["temperature_c"] == 125.0].groupby(["variant", "sample_id"])["ret_qs_cs_s"].min().unstack(0)
    out["c_worstcase_max_ms"] = {k: float(wc[k].max() * 1e3) for k in wc.columns}
    out["c_125C_max_ms"] = {k: float(hot[k].max() * 1e3) for k in hot.columns}
    out["c_any_ge_128ms_at_125C"] = {k: bool((hot[k] >= 0.128).any()) for k in hot.columns}

    # (d) transient validation under each setting
    pool = df[df["simulation_ok"].astype(bool) & (df["retention_time_s"] > 0)
              & ~df["retention_censored"].astype(bool)]
    samp_d = pool.sample(n=60, random_state=SEED + 1)
    tasks = []
    for sn, kw in SETTINGS.items():
        tasks += L.tasks_from_rows(samp_d.assign(set=sn), L.Variant(name=sn, **kw), transient=True, cpar=True)
    L.log(f"(d) transient validation: {len(tasks)} runs")
    d = L.run_parallel(tasks, label="validate")
    d.to_csv(L.DATA / "exp2d_validation_settings.csv", index=False)
    out["d"] = {sn: {"cs": L.agreement(d.loc[d["variant"] == sn, "ret_qs_cs_s"], d.loc[d["variant"] == sn, "ret_transient_s"]),
                     "cnode": L.agreement(d.loc[d["variant"] == sn, "ret_qs_cnode_s"], d.loc[d["variant"] == sn, "ret_transient_s"])}
                for sn in SETTINGS}
    (L.DATA / "exp2_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
