"""Shared machinery for the R1 (first-revision) experiments.

Every experiment re-simulates designs in NGSpice with the project's own deck
builder (``dramdt.models.cell``) and then applies one *variant* to the generated
netlist text:

* ``vbb``        body (back-gate) bias of the access device and of its replica
                 (the campaign ties the body to ground, i.e. ``vbb = 0``);
* ``l_scale``    multiplies the access-device channel length (long effective
                 channel of recessed / buried-channel DRAM devices);
* ``diel``       capacitor-dielectric leakage law: ``linear`` (the fixed shunt
                 ``rdiel`` of the campaign), ``none`` (ideal dielectric), or
                 ``pf`` (Poole-Frenkel emission: voltage- and temperature-
                 dependent, scaled by ``pf_scale`` for process spread);
* ``dc_gmin``    the GMIN of the dc leakage sweep and of the retention transient.

The same variant is applied to the characterization deck (write/read transient
and replica sweep) and to the direct retention transient, so the quasi-static
model and its reference always see identical devices.

``extract_cpar`` measures the voltage-dependent parasitic capacitance that the
access device adds to the storage node (junction, overlap, and intrinsic
charge) by ramping the replica's storage-node probe up and down; the leakage
current cancels between the two ramps.
"""
from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import ROOT, SRC, PROC, RES, REAN, MODELS              # noqa: E402
sys.path.insert(0, str(SRC))
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)

from dramdt.config import load_config                                   # noqa: E402
from dramdt.env import resolve_environment                               # noqa: E402
from dramdt.models import DramCellBuilder, Technology                    # noqa: E402
from dramdt.simulation import MetricExtractor, SpiceRunner               # noqa: E402
from dramdt.simulation.runner import parse_measurements                  # noqa: E402
from dramdt.simulation.retention import retention_fail_level             # noqa: E402

KB_EV = 8.617333262e-5
DESIGN_VARS = ["vdd", "vwl_boost", "vwl_low", "vblpre_ratio", "cs", "cbl_ratio", "wacc",
               "lacc", "wsan", "wsap_ratio", "wen_ratio", "t_write_pulse", "t_sense_delay"]
REFERENCE = {"vdd": 1.1, "vwl_boost": 0.95, "vwl_low": 0.0, "vblpre_ratio": 0.5,
             "cs": 20e-15, "cbl_ratio": 5.0, "corner": "TT"}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------------------
@dataclass
class Variant:
    name: str = "baseline"
    config: str = "dram_1t1c_45nm_lp.yaml"
    dc_gmin: float = 1e-15
    diel: str = "linear"            # linear | none | pf
    rdiel: float = 1e15
    pf_scale: float = 1.0
    pf_phi_ev: float = 0.85         # trap depth
    pf_eps_r: float = 4.5           # high-frequency (optical) permittivity
    pf_thick_m: float = 6e-9        # dielectric thickness
    pf_vref: float = 0.55           # normalization: equals the 1-POhm shunt at (vref, tref)
    pf_tref_c: float = 27.0
    vbb: float = 0.0
    l_scale: float = 1.0
    sweep_points: int = 51          # points of the 0..VDD leakage dc sweep (campaign: 51)


def pf_coefficients(v: Variant, temperature_c: float) -> tuple[float, float]:
    """Poole-Frenkel I = G * V * exp(beta*sqrt|V|), returns (G, beta) at T.

    J ~ E exp(-q(phi - sqrt(qE/(pi eps)))/kT) with E = V/d.  The prefactor is
    normalized so that, at (pf_vref, pf_tref) and pf_scale = 1, the current
    equals that of the campaign's 1-POhm linear shunt.
    """
    q, eps0 = 1.602176634e-19, 8.8541878128e-12
    a = math.sqrt(q / (math.pi * eps0 * v.pf_eps_r * v.pf_thick_m))     # V^0.5 (in eV per V^0.5)
    kt = lambda tc: KB_EV * (tc + 273.15)                                   # noqa: E731
    beta = a / kt(temperature_c)
    beta0 = a / kt(v.pf_tref_c)
    g_ref = 1.0 / 1e15
    log_g = (math.log(g_ref * v.pf_scale) - beta0 * math.sqrt(v.pf_vref)
             - v.pf_phi_ev / kt(temperature_c) + v.pf_phi_ev / kt(v.pf_tref_c))
    return math.exp(log_g), beta


def _diel_line(name: str, node: str, v: Variant, p) -> str:
    if v.diel == "none":
        return f"* {name}: ideal dielectric (no shunt)"
    if v.diel == "linear":
        return f"{name} {node} plate {v.rdiel:.9e}"
    if v.diel == "pf":
        g, beta = pf_coefficients(v, p.temperature_c)
        vv = f"v({node},plate)"
        return (f"B{name} {node} plate I={{{g:.9e}*{vv}*exp({beta:.9g}*sqrt(abs({vv})+1e-9))}}")
    raise ValueError(v.diel)


def patch_netlist(net: str, p, v: Variant, nmos: str = "nmos") -> str:
    """Apply a variant to a deck produced by DramCellBuilder."""
    out = []
    for line in net.split("\n"):
        s = line.strip()
        if s.startswith("Maccess ") or s.startswith("Mlk "):
            parts = line.split()
            if v.vbb != 0.0:
                parts[4] = "vbbn"
            line = " ".join(parts)
        elif s.startswith("Rdiel ") or s.startswith("Rdiel  "):
            line = _diel_line("Rdiel", "sn", v, p)
        elif s.startswith("Rdielp "):
            line = _diel_line("Rdielp", "snp", v, p)
        out.append(line)
        if s.startswith(".options") and v.vbb != 0.0:
            out.append(f"Vbb vbbn 0 DC {v.vbb:.9g}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
_STACKS: dict = {}


def stack(v: Variant):
    key = (v.config, v.dc_gmin, v.sweep_points)
    if key not in _STACKS:
        cfg = load_config(v.config)
        cfg["simulation"]["dc_gmin"] = v.dc_gmin
        cfg["simulation"]["leakage_sweep_points"] = int(v.sweep_points)
        env = resolve_environment(probe=False)
        tech = Technology.from_config(cfg, generate=True)
        _STACKS[key] = (cfg, env, tech, DramCellBuilder(cfg, tech), MetricExtractor(cfg))
    return _STACKS[key]


_RUNNER = None


def runner() -> SpiceRunner:
    global _RUNNER
    if _RUNNER is None:
        cfg, env, *_ = stack(Variant())
        _RUNNER = SpiceRunner(env, timeout_s=1800)
    return _RUNNER


def full_sample(cfg, design: dict, temperature_c: float, corner: str) -> dict:
    ds = cfg.design_space
    s = dict(ds.constants)
    s.update({k: float(design[k]) for k in DESIGN_VARS if k in design})
    s.update({"temperature_c": float(temperature_c), "corner": corner})
    return ds.apply_derived(s)


def reference_design() -> dict:
    cfg = stack(Variant())[0]
    ds = cfg.design_space
    s = ds.decode_row([0.5] * ds.n_dim)
    s.update(REFERENCE)
    return {k: s[k] for k in DESIGN_VARS}


# ---------------------------------------------------------------------------
def _cpar_deck(tech, p, v: Variant, t_ramp: float = 1e-6) -> str:
    acc_area = p.diffusion_geometry(p.wacc)
    a, per = acc_area
    card = Path(tech.card_for(p.corner)).as_posix()
    body = "vbbn" if v.vbb != 0.0 else "0"
    n = 2000
    return "\n".join([
        "* storage-node parasitic capacitance of the access device (up/down ramp)",
        f'.include "{card}"',
        f".options TEMP={p.temperature_c:.6g} TNOM=27",
        f"Mlk blref wloff snp {body} {tech.nmos_model} W={p.wacc:.6e} L={p.lacc:.6e} "
        f"AS={a:.6e} AD={a:.6e} PS={per:.6e} PD={per:.6e}",
        f"Vblref blref 0 DC {p.vblpre:.9g}",
        f"Vwloff wloff 0 DC {p.vwl_low:.9g}",
        (f"Vbb vbbn 0 DC {v.vbb:.9g}" if v.vbb != 0.0 else "* body grounded"),
        f"Vsnp snp 0 PWL(0 0 {t_ramp:.6e} {p.vdd:.9g} {2 * t_ramp:.6e} 0)",
        ".control",
        "set noaskquit",
        "set numdgt=10",
        "option abstol=1e-18 vntol=1e-9 gmin=1e-18 reltol=1e-6",
        f"tran {t_ramp / n:.6e} {2 * t_ramp:.6e} 0 {t_ramp / n:.6e}",
        "wrdata cpar.csv v(snp) i(vsnp)",
        "echo ---DRAMDT-MEAS-BEGIN---",
        "meas tran vpk MAX v(snp)",
        "echo ---DRAMDT-MEAS-END---",
        ".endc",
        ".end", ""])


def extract_cpar(tech, p, v: Variant, t_ramp: float = 1e-6):
    """Return (V grid, C_par(V)) in volts and farads."""
    r = runner()
    res = r.run(_cpar_deck(tech, p, v, t_ramp), leak_file="cpar.csv", tag="cpar")
    f = r._persistent / "cpar.csv"
    arr = np.loadtxt(f)
    t, vv, ii = arr[:, 0], arr[:, 1], arr[:, 3]
    slope = p.vdd / t_ramp
    up = t <= t_ramp
    dn = t > t_ramp
    grid = np.linspace(0.02 * p.vdd, 0.98 * p.vdd, 200)
    i_up = np.interp(grid, vv[up], ii[up])
    o = np.argsort(vv[dn])
    i_dn = np.interp(grid, vv[dn][o], ii[dn][o])
    cpar = np.abs(i_dn - i_up) / (2.0 * slope)
    return grid, cpar


def qs_retention(v_sn, i_leak, c_of_v, v_init, v_fail, n_grid=2001, i_floor=1e-21, interp="lin"):
    """Quasi-static retention with a (possibly voltage-dependent) node capacitance.

    ``c_of_v`` is a callable V -> C(V) in farads.  Returns (t_ret, status).
    """
    v = np.asarray(v_sn, float)
    i = np.asarray(i_leak, float)
    o = np.argsort(v)
    v, i = v[o], i[o]
    if not (v_init > v_fail):
        return 0.0, "write-failed"
    lo, hi = max(v_fail, v[0]), min(v_init, v[-1])
    if not hi > lo:
        return float("nan"), "range"
    g = np.linspace(lo, hi, n_grid)
    if interp == "log":                       # exact for piecewise-exponential I(V)
        ok = i > 0
        ig = np.exp(np.interp(g, v[ok], np.log(i[ok]))) if ok.sum() >= 2 else np.interp(g, v, i)
    else:
        ig = np.interp(g, v, i)
    if np.min(ig) <= i_floor:
        return float("inf"), "censored"
    return float(np.trapezoid(c_of_v(g) / ig, g)), "ok"


# ---------------------------------------------------------------------------
def simulate(task: dict) -> dict:
    """One design under one variant.  ``task`` keys:

    design (dict of DESIGN_VARS), temperature_c, corner, variant (dict),
    transient (bool), cpar (bool), tag (any), keep_curve (bool)
    """
    v = Variant(**task["variant"])
    cfg, env, tech, builder, extractor = stack(v)
    s = full_sample(cfg, task["design"], task["temperature_c"], task["corner"])
    p = builder.parameters_from_sample(s, sample_id=int(task.get("sample_id", -1)))
    if v.l_scale != 1.0:
        p.lacc = p.lacc * v.l_scale
    p.rdiel = v.rdiel
    out = {"tag": task.get("tag"), "sample_id": task.get("sample_id", -1), "variant": v.name,
           "temperature_c": p.temperature_c, "corner": p.corner, "cs_f": p.cs, "cbl_f": p.cbl,
           "vdd": p.vdd, "wacc": p.wacc, "lacc": p.lacc, "vblpre": p.vblpre, "vplate": p.vplate}
    net = patch_netlist(builder.build_characterization_netlist(p), p, v, tech.nmos_model)
    r = runner()
    res = r.run(net, tag="char")
    met = extractor.extract(res, p)
    rec = met.to_record()
    out.update({k: rec[k] for k in ("v_sn_written_v", "v_fail_v", "write_success", "read_success",
                                    "write_efficiency", "energy_per_access_fj",
                                    "read_margin_mv", "read_delay_ns", "total_power_nw",
                                    "retention_time_s", "retention_censored", "leakage_current_fa",
                                    "simulation_ok")})
    vw = rec["v_sn_written_v"]
    if res.has_leakage_curve and math.isfinite(vw):
        out["i_leak_written_fa"] = float(np.interp(vw, res.leakage_v, res.leakage_i)) * 1e15
        vfail = rec["v_fail_v"]
        t_cs, st = qs_retention(res.leakage_v, res.leakage_i, lambda g: np.full_like(g, p.cs), vw, vfail)
        out["ret_qs_cs_s"], out["ret_status"] = t_cs, st
        out["ret_qs_cs_log_s"] = qs_retention(res.leakage_v, res.leakage_i,
                                              lambda g: np.full_like(g, p.cs), vw, vfail, interp="log")[0]
        if task.get("keep_curve"):
            out["curve_v"] = res.leakage_v.tolist()
            out["curve_i"] = res.leakage_i.tolist()
        if task.get("cpar"):
            gv, cp = extract_cpar(tech, p, v)
            cfun = lambda g: p.cs + np.interp(g, gv, cp)                    # noqa: E731
            t_cn, _ = qs_retention(res.leakage_v, res.leakage_i, cfun, vw, vfail)
            out["ret_qs_cnode_s"] = t_cn
            out["ret_qs_cnode_log_s"] = qs_retention(res.leakage_v, res.leakage_i, cfun, vw, vfail,
                                                     interp="log")[0]
            sel = (gv >= vfail) & (gv <= vw)
            out["cpar_at_vinit_af"] = float(np.interp(vw, gv, cp)) * 1e18
            out["cpar_at_vfail_af"] = float(np.interp(vfail, gv, cp)) * 1e18
            out["cpar_mean_af"] = float(np.mean(cp[sel])) * 1e18 if sel.any() else float("nan")
        if task.get("transient") and st == "ok" and math.isfinite(t_cs) and t_cs > 0:
            deck = builder.build_retention_netlist(p, t_stop=t_cs * 2.5, v_fail=vfail,
                                                   n_points=4000, v_init=vw)
            deck = patch_netlist(deck, p, v, tech.nmos_model)
            rt = r.run(deck, tag="ret")
            vals, _ = parse_measurements(rt.log_excerpt)
            out["ret_transient_s"] = vals.get("t_ret_tran", float("nan"))
            out["transient_runtime_s"] = rt.runtime_s
    return out


def run_parallel(tasks: list[dict], workers: int = 18, label: str = "") -> pd.DataFrame:
    recs = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(simulate, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            try:
                recs.append(f.result())
            except Exception as exc:                                    # keep going, record it
                recs.append({"error": repr(exc)})
            if k % max(1, len(futs) // 10) == 0 or k == len(futs):
                log(f"  {label} {k}/{len(futs)} ({time.perf_counter() - t0:.0f} s)")
    return pd.DataFrame(recs)


def agreement(q, t) -> dict:
    q, t = np.asarray(q, float), np.asarray(t, float)
    m = np.isfinite(q) & np.isfinite(t) & (q > 0) & (t > 0)
    e = np.log10(q[m] / t[m])
    if m.sum() < 3:
        return {"n": int(m.sum())}
    return {"n": int(m.sum()),
            "r_log": float(np.corrcoef(np.log10(q[m]), np.log10(t[m]))[0, 1]),
            "median_err_dec": float(np.median(e)), "mean_err_dec": float(np.mean(e)),
            "p90_abs_err_dec": float(np.percentile(np.abs(e), 90)),
            "max_abs_err_dec": float(np.max(np.abs(e))),
            "within2x_pct": float(100 * np.mean(np.abs(e) <= math.log10(2))),
            "t_min_s": float(t[m].min()), "t_max_s": float(t[m].max())}


def campaign() -> pd.DataFrame:
    return pd.read_parquet(PROC)


def validation_designs() -> pd.DataFrame:
    """The 230 designs of Table I (200 short + 30 long), with their design rows."""
    df = campaign().set_index("sample_id")
    short = pd.read_csv(RES / "tables" / "retention_validation_main.csv")
    long_ = pd.read_csv(REAN / "retention_validation_long.csv")
    short["set"], long_["set"] = "short", "long"
    v = pd.concat([short, long_], ignore_index=True)
    rows = df.loc[v["sample_id"].to_numpy(), DESIGN_VARS + ["temperature_c", "corner"]].reset_index()
    rows["set"] = v["set"].to_numpy()
    rows["ret_transient_published_s"] = v["retention_transient_s"].to_numpy()
    rows["ret_qs_published_s"] = v["retention_quasistatic_s"].to_numpy()
    return rows


def tasks_from_rows(rows: pd.DataFrame, variant: Variant, **flags) -> list[dict]:
    out = []
    for _, r in rows.iterrows():
        out.append({"design": {k: float(r[k]) for k in DESIGN_VARS},
                    "temperature_c": float(r["temperature_c"]), "corner": str(r["corner"]),
                    "sample_id": int(r.get("sample_id", -1)), "variant": asdict(variant),
                    "tag": r.get("set", None), **flags})
    return out
