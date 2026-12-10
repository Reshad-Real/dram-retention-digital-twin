"""R1 experiment 1e -- refined retention (C_node(V), 401-point sweep) of the 12 verified designs."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

CONDS = [(27.0, "TT"), (85.0, "SS"), (125.0, "SS"), (85.0, "FF")]


def main():
    sel = pd.read_csv(L.RES / "optimization" / "selected_designs_main.csv")
    v = L.Variant(name="sweep401", sweep_points=401)
    tasks = []
    for i, r in sel.iterrows():
        for T, c in CONDS:
            tasks.append({"design": {k: float(r[k]) for k in L.DESIGN_VARS}, "temperature_c": T, "corner": c,
                          "variant": vars(v), "sample_id": int(i), "tag": r["selection"], "cpar": True})
    a = L.run_parallel(tasks, label="pareto401")
    a.to_csv(L.DATA / "exp1e_pareto_refined.csv", index=False)
    wc_c = a.groupby("sample_id")["retention_time_s"].min()
    wc_r = a.groupby("sample_id")["ret_qs_cnode_log_s"].min()
    hot = a[a["temperature_c"] == 125.0].set_index("sample_id")
    out = {"campaign_best_worstcase_ms": float(1e3 * wc_c.max()),
           "refined_best_worstcase_ms": float(1e3 * wc_r.max()),
           "refined_best_125C_ms": float(1e3 * hot["ret_qs_cnode_log_s"].max()),
           "campaign_best_125C_ms": float(1e3 * hot["retention_time_s"].max()),
           "max_change_pct": float(100 * (a["ret_qs_cnode_log_s"] / a["retention_time_s"] - 1).max()),
           "median_change_pct": float(100 * (a["ret_qs_cnode_log_s"] / a["retention_time_s"] - 1).median())}
    (L.DATA / "exp1e_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
