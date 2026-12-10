"""R1 experiment 2e -- exp2(d) repeated with the refined evaluation (401-point sweep, C_node(V)).

Same 60 designs and the same five leakage settings as exp2(d); reports the agreement of
the refined quasi-static retention with the direct transient under each dielectric law.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402
import exp2_shunts as E                                               # noqa: E402


def main():
    df = L.campaign()
    pool = df[df["simulation_ok"].astype(bool) & (df["retention_time_s"] > 0)
              & ~df["retention_censored"].astype(bool)]
    samp_d = pool.sample(n=60, random_state=E.SEED + 1)
    tasks = []
    for sn, kw in E.SETTINGS.items():
        tasks += L.tasks_from_rows(samp_d.assign(set=sn), L.Variant(name=sn, sweep_points=401, **kw),
                                   transient=True, cpar=True)
    L.log(f"(e) refined transient validation: {len(tasks)} runs")
    d = L.run_parallel(tasks, label="validate401")
    d.to_csv(L.DATA / "exp2e_validation_settings401.csv", index=False)
    out = {sn: {"cnode_log": L.agreement(d.loc[d["variant"] == sn, "ret_qs_cnode_log_s"],
                                         d.loc[d["variant"] == sn, "ret_transient_s"]),
                "cs": L.agreement(d.loc[d["variant"] == sn, "ret_qs_cs_s"],
                                  d.loc[d["variant"] == sn, "ret_transient_s"])}
           for sn in E.SETTINGS}
    (L.DATA / "exp2e_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
