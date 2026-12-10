"""R1 experiment 5 -- first-order array effects on the selected designs.

The lumped bitline capacitance of the slice is replaced by an 8-segment
distributed RC line with total resistance R_BL and total capacitance C_BL; the
cell sits at the far end and the sense amplifier, precharge, and write driver
at the near end.  Bitline-to-bitline coupling is a total capacitance
eta*C_BL from the selected bitline, distributed along it, to aggressor lines
that mirror it about V_BLpre (neighbours read the opposite data: the worst case
for charge sharing).  The reference line carries the same RC and coupling to a
quiet line (held at V_BLpre), so the two rails stay capacitively balanced.

The 12 selected designs of Table IV are simulated at the four conditions of Q
for R_BL in {0, 2, 10} kOhm and eta in {0, 0.1, 0.25}.  Retention uses the
effective bitline capacitance implied by the simulated charge-sharing signal,
so that V_fail in (5) includes the coupling penalty.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

NSEG = 8
RBL = [0.0, 2e3, 10e3]
ETA = [0.0, 0.10, 0.25]
CONDS = [(27.0, "TT"), (85.0, "SS"), (125.0, "SS"), (85.0, "FF")]


def ladder(prefix: str, near: str, far: str, cbl: float, rbl: float, eta: float, mirror: bool) -> list[str]:
    nodes = [near] + [f"{prefix}{k}" for k in range(1, NSEG)] + [far]
    out = [f"* distributed bitline {near}..{far}: R={rbl:g}, C={cbl:.4e}, eta={eta:g}"]
    rseg = max(rbl / NSEG, 1e-3)
    for k in range(NSEG):
        out.append(f"R{prefix}s{k} {nodes[k]} {nodes[k + 1]} {rseg:.6e}")
    for k in range(1, NSEG + 1):
        out.append(f"C{prefix}g{k} {nodes[k]} 0 {cbl / NSEG:.9e}")
        if eta > 0:
            cc = eta * cbl / NSEG
            if mirror:
                out.append(f"B{prefix}a{k} {prefix}a{k} 0 V=2*v(vpre)-v({nodes[k]})")
                out.append(f"C{prefix}c{k} {nodes[k]} {prefix}a{k} {cc:.9e}")
            else:
                out.append(f"C{prefix}c{k} {nodes[k]} vpre {cc:.9e}")
    return out


def patch_array(net: str, p, rbl: float, eta: float) -> str:
    out = []
    for line in net.split("\n"):
        s = line.strip()
        if s.startswith("Maccess "):
            parts = line.split()
            parts[1] = "blc"
            line = " ".join(parts)
        elif s.startswith("Cbl "):
            out += ladder("xb", "bl", "blc", p.cbl, rbl, eta, mirror=True)
            continue
        elif s.startswith("Cblb "):
            out += ladder("xr", "blb", "blbc", p.cbl, rbl, eta, mirror=False)
            continue
        out.append(line)
    return "\n".join(out)


def simulate(task):
    v = L.Variant()
    cfg, env, tech, builder, extractor = L.stack(v)
    s = L.full_sample(cfg, task["design"], task["temperature_c"], task["corner"])
    p = builder.parameters_from_sample(s, sample_id=int(task["design_id"]))
    p.rdiel = v.rdiel
    net = L.patch_netlist(builder.build_characterization_netlist(p), p, v, tech.nmos_model)
    net = patch_array(net, p, task["rbl"], task["eta"])
    res = L.runner().run(net, tag="arr")
    rec = extractor.extract(res, p).to_record()
    out = {"design_id": task["design_id"], "rbl": task["rbl"], "eta": task["eta"],
           "temperature_c": task["temperature_c"], "corner": task["corner"]}
    for k in ("v_sn_written_v", "write_success", "read_success", "write_efficiency", "read_margin_mv",
              "read_delay_ns", "total_power_nw", "energy_per_access_fj", "retention_time_s"):
        out[k] = rec.get(k)
    vw, m = rec.get("v_sn_written_v"), rec.get("read_margin_mv")
    out["ret_eff_s"] = float("nan")
    if res.has_leakage_curve and vw and m and math.isfinite(vw) and m > 0:
        sig = vw - p.vblpre
        cbl_eff = p.cs * (sig / (m * 1e-3) - 1.0) if sig > 0 else float("nan")
        out["cbl_eff_over_cbl"] = cbl_eff / p.cbl
        if math.isfinite(cbl_eff) and cbl_eff > 0:
            vfail = p.vblpre + 0.025 * (p.cs + cbl_eff) / p.cs
            out["ret_eff_s"] = L.qs_retention(res.leakage_v, res.leakage_i,
                                              lambda g: np.full_like(g, p.cs), vw, vfail)[0]
    return out


def main():
    sel = pd.read_csv(L.RES / "optimization" / "selected_designs_main.csv")
    tasks = []
    for i, r in sel.iterrows():
        d = {k: float(r[k]) for k in L.DESIGN_VARS}
        for T, c in CONDS:
            for rbl in RBL:
                for eta in ETA:
                    tasks.append({"design": d, "design_id": int(i), "temperature_c": T, "corner": c,
                                  "rbl": rbl, "eta": eta})
    L.log(f"{len(tasks)} array-effect runs")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    recs = []
    with ProcessPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(simulate, t) for t in tasks]
        for f in as_completed(futs):
            try:
                recs.append(f.result())
            except Exception as exc:
                recs.append({"error": repr(exc)})
    df = pd.DataFrame(recs)
    df.to_csv(L.DATA / "exp5_array_effects.csv", index=False)
    summarize(df)


def summarize(df):
    base = df[(df["rbl"] == 0) & (df["eta"] == 0)].set_index(["design_id", "temperature_c", "corner"])
    summ = {}
    for (rbl, eta), g in df.groupby(["rbl", "eta"]):
        g = g.set_index(["design_id", "temperature_c", "corner"])
        b = base.loc[g.index]
        rel = lambda k: 100 * (g[k] - b[k]) / b[k].abs()                           # noqa: E731
        ok = (g["read_success"].astype(bool) & g["write_success"].astype(bool)
              & (g["read_margin_mv"] >= 25) & (g["read_delay_ns"] <= 30) & (g["write_efficiency"] >= 0.85))
        wc_ret = g.groupby(level=0)["ret_eff_s"].min()
        summ[f"R{rbl:g}_eta{eta:g}"] = {
            "margin_change_pct_median": float(rel("read_margin_mv").median()),
            "margin_change_pct_worst": float(rel("read_margin_mv").min()),
            "delay_change_pct_median": float(rel("read_delay_ns").median()),
            "delay_change_pct_worst": float(rel("read_delay_ns").max()),
            "weff_change_pct_median": float(rel("write_efficiency").median()),
            "ret_change_pct_median": float((100 * (g["ret_eff_s"] - b["ret_eff_s"]) / b["ret_eff_s"]).median()),
            "ret_change_pct_worst": float((100 * (g["ret_eff_s"] - b["ret_eff_s"]) / b["ret_eff_s"]).min()),
            "feasible_points_pct": float(100 * ok[g["write_efficiency"].notna()].mean()),
            "n_not_converged": int(g["write_efficiency"].isna().sum()),
            "best_worstcase_ret_ms": float(1e3 * wc_ret.max()),
            "n": int(len(g))}
    (L.DATA / "exp5_summary.json").write_text(json.dumps(summ, indent=2))
    L.log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
