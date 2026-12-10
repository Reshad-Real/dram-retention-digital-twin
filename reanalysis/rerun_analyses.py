#!/usr/bin/env python
"""Re-run the analyses whose data were not saved with the JCEL manuscript.

Every number the TVLSI manuscript reports from these four studies is produced
here and written to ``reanalysis/data``; nothing is copied from the earlier text.

    gmin         DC-GMIN convergence of the storage-node leakage floor
                 (reference design, six temperatures, five GMIN values)
    longret      direct-transient validation of the quasi-static retention
                 model for long retention (1-26 s), pooled with the saved
                 200-point short-retention set
    mismatch     Pelgrom (delvto) local-mismatch yield in NGSpice at 125 C / SS,
                 1,000 trials per design
    feasibility  retention-feasibility classifier and feasible-only twin
                 accuracy on the held-out test split

    python rerun_analyses.py all
    python rerun_analyses.py gmin longret
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import ROOT, SRC, PROC, RES                            # noqa: E402
sys.path.insert(0, str(SRC))

from dramdt.config import load_config                       # noqa: E402
from dramdt.dataset import campaign as camp                  # noqa: E402
from dramdt.env import resolve_environment                   # noqa: E402
from dramdt.models import DramCellBuilder, Technology        # noqa: E402
from dramdt.seeds import derive_seed                         # noqa: E402
from dramdt.simulation import MetricExtractor, SpiceRunner   # noqa: E402
from dramdt.simulation.retention import validate_against_transient  # noqa: E402
from dramdt.simulation.runner import parse_measurements      # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)
CONFIG = "dram_1t1c_45nm_lp.yaml"
MASTER_SEED = 20260723

# reference design of the leakage figure (identical to scripts/13_manuscript_figures.py)
REFERENCE = {"vdd": 1.1, "vwl_boost": 0.95, "vwl_low": 0.0, "vblpre_ratio": 0.5,
             "cs": 20e-15, "cbl_ratio": 5.0, "corner": "TT"}
TEMPS = [-40.0, -10.0, 27.0, 55.0, 85.0, 125.0]
GMINS = [1e-14, 1e-15, 1e-16, 1e-17, 1e-18]

SPEC_MARGIN_MV = 25.0
SPEC_DELAY_NS = 30.0
SPEC_RET_S = 64e-3


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save(df: pd.DataFrame, name: str) -> Path:
    path = DATA / f"{name}.csv"
    df.to_csv(path, index=False)
    log(f"  wrote {path.name} ({len(df)} rows)")
    return path


def stack(cfg=None, generate=True):
    cfg = cfg or load_config(CONFIG)
    env = resolve_environment(probe=False)
    tech = Technology.from_config(cfg, generate=generate)
    return cfg, env, tech, DramCellBuilder(cfg, tech), MetricExtractor(cfg)


def reference_sample(cfg, temperature_c: float) -> dict:
    ds = cfg.design_space
    s = ds.decode_row([0.5] * ds.n_dim)
    s.update(REFERENCE)
    s["temperature_c"] = float(temperature_c)
    return ds.apply_derived(s)


# =====================================================================
# 1. GMIN convergence of the leakage floor
# =====================================================================
def run_gmin() -> None:
    log("GMIN study: reference design, %d temperatures x %d GMIN values" % (len(TEMPS), len(GMINS)))
    rows, curves = [], []
    for g in GMINS:
        cfg = load_config(CONFIG)
        cfg["simulation"]["dc_gmin"] = g
        _, env, tech, builder, extractor = stack(cfg)
        with SpiceRunner(env, timeout_s=600) as runner:
            for i, T in enumerate(TEMPS):
                p = builder.parameters_from_sample(reference_sample(cfg, T), i)
                res = runner.run(builder.build_characterization_netlist(p), tag="gmin")
                met = extractor.extract(res, p)
                if not res.has_leakage_curve:
                    log(f"  no leakage curve at GMIN={g:g}, T={T}")
                    continue
                vw = float(met.v_sn_written)
                i_w = float(np.interp(vw, res.leakage_v, res.leakage_i))
                i_gmin = g * vw                           # GMIN shunt across the SN junction
                i_diel = (vw - p.vplate) / p.rdiel         # fixed dielectric shunt to the plate
                rows.append({
                    "gmin_s": g, "temperature_c": T, "v_written_v": vw, "v_fail_v": met.v_fail,
                    "v_plate_v": p.vplate, "rdiel_ohm": p.rdiel,
                    "i_leak_written_fa": i_w * 1e15,
                    "i_gmin_fa": i_gmin * 1e15, "i_diel_fa": i_diel * 1e15,
                    "i_residual_fa": (i_w - i_gmin - i_diel) * 1e15,
                    "conductance_over_gmin": i_w / (vw * g),
                    "retention_s": met.retention_s, "retention_censored": met.retention_censored,
                })
                for v, cur in zip(res.leakage_v, res.leakage_i):
                    curves.append({"gmin_s": g, "temperature_c": T, "v_sn_v": float(v),
                                   "i_leak_fa": float(cur) * 1e15})
                log(f"  GMIN={g:.0e} T={T:6.1f}C  I(Vw)={i_w*1e15:10.4g} fA  t_ret={met.retention_s:.4g} s")
    df = pd.DataFrame(rows)
    save(df, "gmin_floor_study")
    save(pd.DataFrame(curves), "leakage_curves_by_gmin")

    # activation energy from the converged sweep, hot (thermally activated) regime
    kB = 8.617333262e-5
    summ = {}
    for g in (1e-15, 1e-17):
        sub = df[(df["gmin_s"] == g) & (df["temperature_c"].isin([85.0, 125.0]))].sort_values("temperature_c")
        if len(sub) == 2:
            x = 1.0 / (kB * (sub["temperature_c"].to_numpy() + 273.15))
            y = np.log(sub["i_leak_written_fa"].to_numpy())
            summ[f"Ea_85_125C_eV_gmin_{g:.0e}"] = float((y[1] - y[0]) / (x[0] - x[1]))
        sub3 = df[(df["gmin_s"] == g) & (df["temperature_c"].isin([55.0, 85.0, 125.0]))]
        if len(sub3) == 3:
            x = 1.0 / (kB * (sub3["temperature_c"].to_numpy() + 273.15))
            y = np.log(sub3["i_leak_written_fa"].to_numpy())
            slope = np.polyfit(x, y, 1)[0]
            summ[f"Ea_fit_55_125C_eV_gmin_{g:.0e}"] = float(-slope)
    (DATA / "gmin_summary.json").write_text(json.dumps(summ, indent=2))
    log(f"  activation energies: {summ}")


# =====================================================================
# 2. Long-retention direct-transient validation
# =====================================================================
def _long_one(args):
    idx, row, timeout = args
    cfg, env, tech, builder, _ = stack(generate=False)
    tech.corner_cards = _corner_cards()
    p = builder.parameters_from_sample(row, sample_id=int(row["sample_id"]))
    t_ret = float(row["retention_time_s"])
    deck = builder.build_retention_netlist(p, t_stop=t_ret * 2.5, v_fail=float(row["v_fail_v"]),
                                          n_points=4000, v_init=float(row["v_sn_written_v"]))
    with SpiceRunner(env, timeout_s=timeout) as runner:
        res = runner.run(deck, tag=f"lr{idx}")
    vals, _ = parse_measurements(res.log_excerpt)
    return {"sample_id": int(row["sample_id"]),
            "retention_quasistatic_s": t_ret,
            "retention_transient_s": vals.get("t_ret_tran", float("nan")),
            "v_sn_end_v": vals.get("v_sn_end", float("nan")),
            "v_init_v": float(row["v_sn_written_v"]), "v_fail_v": float(row["v_fail_v"]),
            "temperature_c": float(row["temperature_c"]), "corner": row["corner"],
            "sim_runtime_s": res.runtime_s, "ok": bool(res.ok)}


_CC = {}


def _corner_cards():
    if not _CC:
        cfg = load_config(CONFIG)
        tech = Technology.from_config(cfg, generate=True)
        _CC.update(tech.corner_cards)
    return dict(_CC)


def run_longret(n_points: int = 30, workers: int = 10) -> None:
    df = pd.read_parquet(PROC)
    ok = (df["simulation_ok"].astype(bool) & ~df["retention_censored"].astype(bool)
          & (df["retention_time_s"] >= 1.0) & (df["retention_time_s"] <= 26.0)
          & (df["v_sn_written_v"] > df["v_fail_v"]))
    pool = df[ok].copy()
    log(f"long-retention pool: {len(pool)} eligible rows (1-26 s)")
    rng = np.random.default_rng(derive_seed(MASTER_SEED, "tvlsi_long_retention_validation"))
    edges = np.linspace(0.0, math.log10(26.0), 11)
    lr = np.log10(pool["retention_time_s"].to_numpy())
    picks = []
    for b in range(10):
        members = np.nonzero((lr >= edges[b]) & (lr < edges[b + 1] + (1e-9 if b == 9 else 0)))[0]
        if len(members):
            take = rng.choice(members, min(3, len(members)), replace=False)
            picks.extend(int(t) for t in take)
    if len(picks) < n_points:                       # top up from the remaining pool
        rest = np.setdiff1d(np.arange(len(pool)), picks)
        picks.extend(int(t) for t in rng.choice(rest, n_points - len(picks), replace=False))
    sel = pool.iloc[picks[:n_points]]
    items = [(k, r.to_dict(), 3600.0) for k, (_, r) in enumerate(sel.iterrows())]
    out = []
    log(f"running {len(items)} long transients on {workers} workers ...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_long_one, it) for it in items]
        for f in as_completed(futs):
            r = f.result()
            out.append(r)
            log(f"  sample {r['sample_id']:6d}: QS {r['retention_quasistatic_s']:.4g} s  "
                f"TR {r['retention_transient_s']:.4g} s  ({r['sim_runtime_s']:.1f} s)")
    longdf = pd.DataFrame(out).sort_values("retention_quasistatic_s")
    save(longdf, "retention_validation_long")

    short = pd.read_csv(RES / "tables" / "retention_validation_main.csv")
    summary = {}
    for name, frame in (("short", short), ("long", longdf),
                        ("pooled", pd.concat([short, longdf], ignore_index=True))):
        q = pd.to_numeric(frame["retention_quasistatic_s"])
        t = pd.to_numeric(frame["retention_transient_s"])
        st = validate_against_transient(q, t)
        m = (q > 0) & (t > 0) & np.isfinite(q) & np.isfinite(t)
        err = np.log10(q[m] / t[m])
        st.update({"median_log10_error": float(np.median(err)),
                   "min_transient_s": float(t[m].min()), "max_transient_s": float(t[m].max())})
        summary[name] = st
    (DATA / "retention_validation_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        log(f"  {k:7s} n={int(v['n_pairs'])} r={v['pearson_r_log10']:.5f} "
            f"median={v['median_log10_error']:+.4f} dec p90|err|={v['p90_abs_log10_error']:.3f} "
            f"within2x={v['within_factor_2_pct']:.0f}%  range {v['min_transient_s']:.3g}-{v['max_transient_s']:.3g} s")


# =====================================================================
# 3. Pelgrom mismatch yield at 125 C / SS
# =====================================================================
DESIGN_VARS = ["vdd", "vwl_boost", "vwl_low", "vblpre_ratio", "cs", "cbl_ratio", "wacc",
               "lacc", "wsan", "wsap_ratio", "wen_ratio", "t_write_pulse", "t_sense_delay"]


def full_sample(ds, design: dict, temperature_c: float, corner: str) -> dict:
    """Constants + design variables + condition, with derived quantities evaluated."""
    s = dict(ds.constants)
    s.update({v: float(design[v]) for v in DESIGN_VARS})
    s.update({"temperature_c": float(temperature_c), "corner": corner})
    return ds.apply_derived(s)


def _devices(s: dict) -> dict:
    wsan, lsa = float(s["wsan"]), float(s.get("lsa", 45e-9))
    wsap = float(s.get("wsap", wsan * float(s["wsap_ratio"])))
    return {"access": (float(s["wacc"]), float(s["lacc"])),
            "sa_n1": (wsan, lsa), "sa_n2": (wsan, lsa),
            "sa_p1": (wsap, lsa), "sa_p2": (wsap, lsa)}


def _pool_kwargs(cfg, env, tech):
    env_desc = {"ngspice_exe": str(env.exe) if env.exe else "",
                "ngspice_dll": str(env.dll) if env.dll else "",
                "corner_cards": {k: str(v) for k, v in tech.corner_cards.items()}}
    return dict(initializer=camp._worker_init, initargs=(dict(cfg), env_desc, False, None))


def _simulate(items, workers, cfg, env, tech, chunk=25):
    chunks = [(c, items[i:i + chunk]) for c, i in enumerate(range(0, len(items), chunk))]
    recs = []
    with ProcessPoolExecutor(max_workers=workers, **_pool_kwargs(cfg, env, tech)) as ex:
        futs = [ex.submit(camp._simulate_chunk, ch) for ch in chunks]
        for k, f in enumerate(as_completed(futs), start=1):
            recs.extend(f.result()[1])
            if k % 20 == 0 or k == len(futs):
                log(f"    {k}/{len(futs)} chunks")
    return pd.DataFrame.from_records(recs)


def _electrical_pass(df: pd.DataFrame) -> pd.Series:
    return (df["read_success"].astype(bool) & df["write_success"].astype(bool)
            & (pd.to_numeric(df["read_margin_mv"]) >= SPEC_MARGIN_MV)
            & (pd.to_numeric(df["read_delay_ns"]) <= SPEC_DELAY_NS))


def run_mismatch(n_trials: int = 1000, workers: int = 18) -> None:
    cfg, env, tech, builder, _ = stack()
    ds = cfg.design_space
    sel = pd.read_csv(RES / "optimization" / "selected_designs_main.csv")
    chosen = {"best_read_margin_mv": "Best read margin", "knee": "Knee",
              "best_total_power_nw": "Best total power"}
    designs = {}
    for key, label in chosen.items():
        r = sel[sel["selection"] == key].iloc[0]
        s = {v: float(r[v]) for v in DESIGN_VARS}
        designs[key] = {"label": label, "found_by": r["found_by"], "sample": s}

    # deliberately marginal design: among campaign points at the SS corner above 110 C,
    # the one whose NOMINAL read margin at 125 C / SS lies closest above the 25-mV spec.
    df = pd.read_parquet(PROC)
    cand = df[(df["corner"] == "SS") & (df["temperature_c"] >= 110.0)
              & df["read_success"].astype(bool) & df["write_success"].astype(bool)
              & (df["read_margin_mv"].between(SPEC_MARGIN_MV, 45.0))
              & (df["read_delay_ns"] <= SPEC_DELAY_NS)].sort_values("read_margin_mv").head(40)
    log(f"marginal-design candidates: {len(cand)}")
    items = [(int(r["sample_id"]), full_sample(ds, r, 125.0, "SS"), None)
             for _, r in cand.iterrows()]
    nom = _simulate(items, workers, cfg, env, tech, chunk=2)
    nom = nom[_electrical_pass(nom)].sort_values("read_margin_mv")
    pick = int(nom.iloc[0]["sample_id"])
    r = df[df["sample_id"] == pick].iloc[0]
    designs["marginal"] = {"label": "Marginal (stress)", "found_by": f"campaign #{pick}",
                           "sample": {v: float(r[v]) for v in DESIGN_VARS}}
    log(f"  marginal design = campaign sample {pick}, nominal margin "
        f"{float(nom.iloc[0]['read_margin_mv']):.1f} mV at 125 C SS")

    all_trials, summary = [], []
    for key, d in designs.items():
        base = full_sample(ds, d["sample"], 125.0, "SS")
        devs = _devices(base)
        sig = {k: tech.sigma_vth(*wl) for k, wl in devs.items()}
        rng = np.random.default_rng(derive_seed(MASTER_SEED, f"tvlsi_mismatch:{key}"))
        trials = [(t, base, {k: float(rng.normal(0.0, sig[k])) for k in devs}) for t in range(n_trials)]
        log(f"design {key}: {n_trials} mismatch trials at 125 C SS "
            f"(sigma acc/san/sap = {sig['access']*1e3:.1f}/{sig['sa_n1']*1e3:.1f}/{sig['sa_p1']*1e3:.1f} mV)")
        nomrun = _simulate([(-1, base, None)], 1, cfg, env, tech, chunk=1)
        res = _simulate(trials, workers, cfg, env, tech)
        res["design"] = key
        all_trials.append(res)
        okd = res["simulation_ok"].astype(bool)
        epass = _electrical_pass(res) & okd
        rm = pd.to_numeric(res.loc[okd, "read_margin_mv"])
        ret = pd.to_numeric(res.loc[okd, "retention_time_s"])
        summary.append({
            "design": key, "label": d["label"], "found_by": d["found_by"],
            **{f"{v}": d["sample"][v] for v in DESIGN_VARS},
            "sigma_vth_access_mv": sig["access"] * 1e3, "sigma_vth_san_mv": sig["sa_n1"] * 1e3,
            "sigma_vth_sap_mv": sig["sa_p1"] * 1e3,
            "nominal_read_margin_mv": float(nomrun["read_margin_mv"].iloc[0]),
            "nominal_read_delay_ns": float(nomrun["read_delay_ns"].iloc[0]),
            "nominal_retention_s": float(nomrun["retention_time_s"].iloc[0]),
            "n_trials": int(n_trials), "n_sim_ok": int(okd.sum()),
            "read_margin_mean_mv": float(rm.mean()), "read_margin_std_mv": float(rm.std()),
            "read_success_pct": float(100 * res.loc[okd, "read_success"].astype(bool).mean()),
            "write_success_pct": float(100 * res.loc[okd, "write_success"].astype(bool).mean()),
            "electrical_yield_pct": float(100 * epass.sum() / n_trials),
            "retention_ge_64ms_pct": float(100 * (ret >= SPEC_RET_S).mean()),
            "retention_median_ms": float(ret.median() * 1e3),
        })
        log(f"  -> electrical yield {summary[-1]['electrical_yield_pct']:.1f} %, read success "
            f"{summary[-1]['read_success_pct']:.1f} %, margin {summary[-1]['read_margin_mean_mv']:.1f} "
            f"+/- {summary[-1]['read_margin_std_mv']:.1f} mV, retention median "
            f"{summary[-1]['retention_median_ms']:.2f} ms")
    save(pd.concat(all_trials, ignore_index=True), "mismatch_trials_125C_SS")
    save(pd.DataFrame(summary), "mismatch_yield_125C_SS")


# =====================================================================
# 4. Feasibility classifier and feasible-only twin accuracy
# =====================================================================
def run_feasibility() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, average_precision_score, r2_score, roc_auc_score

    df = pd.read_parquet(PROC)
    cfg = load_config(CONFIG)
    engineered = ["charge_share_ratio", "signal_charge_c", "stored_charge_c", "vwl_overdrive",
                  "vgs_retention", "access_aspect", "access_area", "inv_thermal_v",
                  "sa_drive_ratio", "sa_aspect"]           # cbl_over_cs, temperature_k excluded
    feats = [f for f in list(cfg.design_space.names) + engineered if f in df.columns]
    X = df[feats].copy()
    X["corner"] = X["corner"].astype("category")
    y = (pd.to_numeric(df["retention_time_s"]) > 0).astype(int)   # non-zero retention
    dev = df["split"].isin(["train", "val"]).to_numpy()
    test = (df["split"] == "test").to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                         categorical_features="from_dtype",
                                         random_state=derive_seed(MASTER_SEED, "tvlsi_feasibility"))
    clf.fit(X[dev], y[dev])
    prob = clf.predict_proba(X[test])[:, 1]
    pred = (prob >= 0.5).astype(int)
    out = {"n_dev": int(dev.sum()), "n_test": int(test.sum()),
           "positive_fraction_test": float(y[test].mean()),
           "auc": float(roc_auc_score(y[test], prob)),
           "average_precision": float(average_precision_score(y[test], prob)),
           "accuracy": float(accuracy_score(y[test], pred)), "features": feats}

    pr = pd.read_parquet(RES / "surrogate" / "predictions_main.parquet")
    pr = pr[pr["target"] == "log10_retention_time_s"]
    floor = math.log10(1e-12)
    feas = pr["y_true"] > floor + 1e-6
    for name, m in (("feasible", feas), ("infeasible", ~feas), ("all", feas | ~feas)):
        yt, yp = pr.loc[m, "y_true"].to_numpy(), pr.loc[m, "y_pred"].to_numpy()
        e = np.abs(yp - yt)
        out[f"twin_{name}"] = {"n": int(m.sum()), "r2": float(r2_score(yt, yp)),
                               "rmse_dec": float(np.sqrt(np.mean((yp - yt) ** 2))),
                               "median_abs_err_dec": float(np.median(e)),
                               "p90_abs_err_dec": float(np.percentile(e, 90))}
    (DATA / "feasibility_summary.json").write_text(json.dumps(out, indent=2))
    log("  classifier AUC %.4f AP %.4f acc %.4f | feasible-only twin R2 %.3f median %.3f dec" % (
        out["auc"], out["average_precision"], out["accuracy"],
        out["twin_feasible"]["r2"], out["twin_feasible"]["median_abs_err_dec"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["gmin", "longret", "mismatch", "feasibility", "all"])
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    todo = ["feasibility", "gmin", "longret", "mismatch"] if "all" in a.what else a.what
    t0 = time.perf_counter()
    for w in todo:
        log(f"===== {w} =====")
        if w == "gmin":
            run_gmin()
        elif w == "longret":
            run_longret(workers=min(a.workers, 15))
        elif w == "mismatch":
            run_mismatch(n_trials=a.trials, workers=a.workers)
        elif w == "feasibility":
            run_feasibility()
    log(f"done in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
