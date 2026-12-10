"""R1 experiment 3 -- access-device realism and portability.

Production DRAM access transistors are recessed or buried-channel devices with a
long effective channel, a high threshold, and (in many generations) a negative
back-gate (body) bias.  Their compact models are proprietary, so the method is
exercised on device variants that emulate these features, and on two other
technology nodes, and its accuracy is re-measured on each:

    45-nm LP (campaign)        body at 0 V
    VBB = -0.3 V, -0.6 V       negative back-gate bias on the access device
    L x 3                      long effective channel
    VBB = -0.6 V and L x 3     both
    32-nm LP, 22-nm LP PTM     other nodes (their own design spaces)

(a) For each variant, 80 random designs (temperature -40..125 C, all corners) are
    characterized, and those that retain charge are validated against the
    direct transient (C_node = C_s and C_node(V)).
(b) Reference design per variant, temperature sweep, with GMIN 1e-18 and no
    dielectric shunt so that the access-device leakage alone is reported, plus
    its activation energy.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

SEED = 20261212
N = 80
VARIANTS = {
    "45-nm LP (campaign)": dict(),
    "VBB = -0.3 V": dict(vbb=-0.3),
    "VBB = -0.6 V": dict(vbb=-0.6),
    "L x 3": dict(l_scale=3.0),
    "VBB = -0.6 V, L x 3": dict(vbb=-0.6, l_scale=3.0),
    "32-nm LP": dict(config="dram_1t1c_32nm_lp.yaml"),
    "22-nm LP": dict(config="dram_1t1c_22nm_lp.yaml"),
}
TEMPS = [27.0, 55.0, 85.0, 105.0, 125.0]


def random_designs(config: str, n: int, seed: int) -> pd.DataFrame:
    cfg = L.stack(L.Variant(config=config))[0]
    ds = cfg.design_space
    rng = np.random.default_rng(seed)
    rows = [ds.decode_row(u) for u in rng.random((n, ds.n_dim))]
    df = pd.DataFrame(rows)
    df["sample_id"] = np.arange(n)
    return df


def reference_for(config: str) -> dict:
    cfg = L.stack(L.Variant(config=config))[0]
    ds = cfg.design_space
    s = ds.decode_row([0.5] * ds.n_dim)
    s.update({"vwl_low": 0.0, "vblpre_ratio": 0.5, "cbl_ratio": 5.0,
              "vdd": float(cfg["technology"]["vdd_nominal"])})
    if config.startswith("dram_1t1c_45"):
        s.update(L.REFERENCE)
    return {k: float(s[k]) for k in L.DESIGN_VARS}


def main():
    out = {"a": {}, "b": {}}
    designs = {}
    tasks = []
    for vn, kw in VARIANTS.items():
        v = L.Variant(name=vn, sweep_points=401, **kw)
        if v.config not in designs:
            designs[v.config] = random_designs(v.config, N, SEED)
        tasks += L.tasks_from_rows(designs[v.config].assign(set=vn), v, transient=True, cpar=True)
    L.log(f"(a) {len(tasks)} runs")
    a = L.run_parallel(tasks, label="device")
    a.to_csv(L.DATA / "exp3a_device_validation.csv", index=False)
    for vn in VARIANTS:
        s = a[a["variant"] == vn]
        out["a"][vn] = {"n_designs": int(len(s)),
                        "n_retaining": int((s["ret_qs_cs_s"] > 0).sum()),
                        "cs": L.agreement(s["ret_qs_cs_s"], s["ret_transient_s"]),
                        "cnode": L.agreement(s["ret_qs_cnode_s"], s["ret_transient_s"]),
                        "cnode_log": L.agreement(s["ret_qs_cnode_log_s"], s["ret_transient_s"]),
                        "write_success_pct": float(100 * s["write_success"].astype(bool).mean()),
                        "cpar_af_median": float(s["cpar_mean_af"].median())}

    # (b) reference design, device leakage only
    tasks = []
    for vn, kw in VARIANTS.items():
        v = L.Variant(name=vn, dc_gmin=1e-18, diel="none", **kw)
        ref = reference_for(v.config)
        for T in TEMPS:
            tasks.append({"design": ref, "temperature_c": T, "corner": "TT", "variant": asdict(v),
                          "tag": vn, "keep_curve": False})
    b = L.run_parallel(tasks, label="reference")
    b.to_csv(L.DATA / "exp3b_reference_device_leakage.csv", index=False)
    for vn in VARIANTS:
        s = b[b["variant"] == vn].sort_values("temperature_c")
        rec = {f"I_{T:.0f}C_fA": float(s.loc[s["temperature_c"] == T, "i_leak_written_fa"].iloc[0]) for T in TEMPS}
        rec.update({f"ret_{T:.0f}C_s": float(s.loc[s["temperature_c"] == T, "ret_qs_cs_s"].iloc[0]) for T in TEMPS})
        hot = s[s["temperature_c"].isin([85.0, 125.0])]
        x = 1.0 / (L.KB_EV * (hot["temperature_c"].to_numpy() + 273.15))
        y = np.log(hot["i_leak_written_fa"].to_numpy())
        rec["Ea_85_125_eV"] = float((y[1] - y[0]) / (x[0] - x[1]))
        mid = s[s["temperature_c"].isin([27.0, 55.0])]
        x = 1.0 / (L.KB_EV * (mid["temperature_c"].to_numpy() + 273.15))
        y = np.log(mid["i_leak_written_fa"].to_numpy())
        rec["Ea_27_55_eV"] = float((y[1] - y[0]) / (x[0] - x[1]))
        rec["cs_fF"] = float(s["cs_f"].iloc[0] * 1e15)
        rec["vdd"] = float(s["vdd"].iloc[0])
        out["b"][vn] = rec
    (L.DATA / "exp3_summary.json").write_text(json.dumps(out, indent=2))
    L.log(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
