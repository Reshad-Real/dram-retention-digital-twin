"""R1 experiment 3c -- the 12 selected designs re-simulated with DRAM-like access devices.

Negative body bias and a long effective channel (the variants of exp3) applied to the
12 selected Pareto designs at the four optimization conditions, refined evaluation
(401-point sweep, C_node(V)).  Reports worst-case retention and constraint status:
does any design sustain 64-ms refresh (t_ret >= 128 ms) at 125 C with such a device?
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

CONDS = [(27.0, "TT"), (85.0, "SS"), (125.0, "SS"), (85.0, "FF")]
VARIANTS = {"45-nm LP (campaign)": dict(), "VBB = -0.3 V": dict(vbb=-0.3), "VBB = -0.6 V": dict(vbb=-0.6),
            "L x 3": dict(l_scale=3.0), "VBB = -0.6 V, L x 3": dict(vbb=-0.6, l_scale=3.0),
            "GMIN 1e-18, no shunt": dict(dc_gmin=1e-18, diel="none"), "R 1e14": dict(diel="linear", rdiel=1e14),
            "PF x1": dict(diel="pf", pf_scale=1.0), "PF x10": dict(diel="pf", pf_scale=10.0)}


def main():
    sel = pd.read_csv(L.RES / "optimization" / "selected_designs_main.csv")
    tasks = []
    for vn, kw in VARIANTS.items():
        v = L.Variant(name=vn, sweep_points=401, **kw)
        for i, r in sel.iterrows():
            for T, c in CONDS:
                tasks.append({"design": {k: float(r[k]) for k in L.DESIGN_VARS}, "temperature_c": T, "corner": c,
                              "variant": asdict(v), "sample_id": int(i), "tag": r["selection"], "cpar": True})
    a = L.run_parallel(tasks, label="pareto-device")
    a.to_csv(L.DATA / "exp3c_pareto_device.csv", index=False)
    ok = (a["read_success"].astype(bool) & a["write_success"].astype(bool) & (a["read_margin_mv"] >= 25)
          & (a["read_delay_ns"] <= 30) & (a["write_efficiency"] >= 0.85))
    a["ok"] = ok
    out = {}
    for vn, g in a.groupby("variant"):
        wc = g.groupby("sample_id")["ret_qs_cnode_log_s"].min()
        hot = g[g["temperature_c"] == 125.0].set_index("sample_id")["ret_qs_cnode_log_s"]
        feas = g.groupby("sample_id")["ok"].all()
        out[vn] = {"best_worstcase_ms": float(1e3 * wc.max()),
                   "best_worstcase_feasible_ms": float(1e3 * wc[feas].max()) if feas.any() else None,
                   "best_125C_ms": float(1e3 * hot.max()),
                   "n_feasible_designs": int(feas.sum()),
                   "any_ge_128ms_at_125C": bool((hot >= 0.128).any()),
                   "median_ratio_to_campaign_125C": None}
    base = a[(a["variant"] == "45-nm LP (campaign)") & (a["temperature_c"] == 125.0)].set_index("sample_id")["ret_qs_cnode_log_s"]
    for vn, g in a.groupby("variant"):
        hot = g[g["temperature_c"] == 125.0].set_index("sample_id")["ret_qs_cnode_log_s"]
        out[vn]["median_ratio_to_campaign_125C"] = float((hot / base).median())
    (L.DATA / "exp3c_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
