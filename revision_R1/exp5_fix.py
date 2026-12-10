"""Re-simulate exp5 points whose simulation returned no result, then rebuild the summary."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402
import exp5_array as E                                                # noqa: E402

df = pd.read_csv(L.DATA / "exp5_array_effects.csv")
bad = df["read_margin_mv"].isna() & df["write_efficiency"].isna()
sel = pd.read_csv(L.RES / "optimization" / "selected_designs_main.csv")
for i in df.index[bad]:
    r = df.loc[i]
    d = {k: float(sel.loc[int(r["design_id"]), k]) for k in L.DESIGN_VARS}
    task = {"design": d, "design_id": int(r["design_id"]), "temperature_c": float(r["temperature_c"]),
            "corner": r["corner"], "rbl": float(r["rbl"]), "eta": float(r["eta"])}
    out = E.simulate(task)
    print("rerun", task["design_id"], task["temperature_c"], task["corner"], task["rbl"], task["eta"], "->",
          out["read_success"], out["write_success"], out["read_margin_mv"], out["read_delay_ns"])
    for k, v in out.items():
        df.loc[i, k] = v
df.to_csv(L.DATA / "exp5_array_effects.csv", index=False)
E.summarize(df)
