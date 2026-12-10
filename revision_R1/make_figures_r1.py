#!/usr/bin/env python
"""Figures for the IEEE TVLSI manuscript and its supplementary material.

Main-paper figures are drawn at their final printed size (single column 3.5 in,
double column 7.16 in) with 8-pt Times-style text, and written as vector PDF
(TrueType fonts embedded) plus a 600-dpi PNG preview.  Every panel is drawn from
saved data: results/ (the original campaign) and reanalysis/data/ (the re-run
studies in rerun_analyses.py).

    python make_figures.py            # main + supplementary
    python make_figures.py --main     # main-paper figures only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.colors import LogNorm               # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import ROOT, SRC, SCRIPTS, RES, PROC, REAN as DATA    # noqa: E402
R1 = Path(__file__).resolve().parent
R1DATA = R1 / "data"
OUT_MAIN = R1 / "figures" / "main"
OUT_SUPP = R1 / "figures" / "supplementary"
for d in (OUT_MAIN, OUT_SUPP):
    d.mkdir(parents=True, exist_ok=True)

SINGLE, DOUBLE = 3.5, 7.16
OKABE = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
         "orange": "#E69F00", "sky": "#56B4E9", "black": "#000000", "grey": "#7F7F7F"}
INK = "#222222"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linewidth": 0.35, "grid.color": "#DADADA",
    "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

TEMP_C = [-40.0, -10.0, 27.0, 55.0, 85.0, 125.0]
TEMP_COL = {t: plt.cm.plasma(x) for t, x in zip(TEMP_C, np.linspace(0.02, 0.85, len(TEMP_C)))}
TEMP_MRK = dict(zip(TEMP_C, ["o", "s", "^", "v", "D", "P"]))

ALGO = {  # key -> (label, colour, marker)
    "bayesian": ("Bayesian (TPE)", OKABE["vermillion"], "o"),
    "nsga2": ("NSGA-II", OKABE["blue"], "s"),
    "nsga3": ("NSGA-III", OKABE["sky"], "^"),
    "de": ("DE", OKABE["orange"], "v"),
    "pso": ("PSO", OKABE["green"], "D"),
    "moead": ("MOEA/D", OKABE["purple"], "P"),
}
LABEL2KEY = {"NSGA-II": "nsga2", "NSGA-III": "nsga3", "MOEA/D": "moead",
             "Differential evolution": "de", "Particle-swarm optimization": "pso",
             "Bayesian optimization (multi-objective TPE)": "bayesian"}


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=600)
    plt.close(fig)
    print(f"  wrote {out.name}/{name}.pdf")


def tag(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, fontweight="bold")


# =====================================================================
# Fig. 2 -- quasi-static retention model
# =====================================================================
def fig_retention(name="fig02_retention"):
    curves = pd.read_csv(DATA / "leakage_curves_by_gmin.csv")
    gm = pd.read_csv(DATA / "gmin_floor_study.csv")
    short = pd.read_csv(RES / "tables" / "retention_validation_main.csv")
    long_ = pd.read_csv(DATA / "retention_validation_long.csv")
    summ = json.loads((DATA / "retention_validation_summary.json").read_text())
    kB = 8.617333262e-5

    fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 1.9))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.21, top=0.9, wspace=0.46)

    # (a) measured characteristic at the campaign GMIN
    ax = axs[0]
    c15 = curves[np.isclose(curves["gmin_s"], 1e-15, rtol=1e-6, atol=0.0)]
    for t in TEMP_C:
        s = c15[np.isclose(c15["temperature_c"], t)]
        s = s[s["i_leak_fa"] > 0]
        ax.semilogy(s["v_sn_v"], s["i_leak_fa"], color=TEMP_COL[t], lw=0.9,
                    marker=TEMP_MRK[t], ms=2.2, markevery=8, label=f"{t:.0f}")
    ax.set_xlabel(r"$V_{SN}$ (V)")
    ax.set_ylabel(r"$I_{leak}$ (fA)")
    ax.set_xlim(0, 1.12)
    ax.set_ylim(1e-2, 3e6)
    ax.legend(title=r"$T$ ($^\circ$C)", ncol=3, fontsize=5.3, title_fontsize=5.3,
              loc="upper center", columnspacing=0.5, handlelength=1.1, borderaxespad=0.1,
              bbox_to_anchor=(0.5, 1.04))
    tag(ax, "a")

    # (b) written-level leakage: total at two GMIN settings and the device term
    ax = axs[1]
    x_of = lambda t: 1.0 / (kB * (np.asarray(t) + 273.15))          # noqa: E731
    for g, col, mk, lab in ((1e-15, OKABE["blue"], "o", r"total, $G_{min}{=}10^{-15}$ S"),
                            (1e-18, OKABE["vermillion"], "s", r"total, $G_{min}{=}10^{-18}$ S")):
        s = gm[np.isclose(gm["gmin_s"], g, rtol=1e-6, atol=0.0)].sort_values("temperature_c")
        ax.semilogy(x_of(s["temperature_c"]), s["i_leak_written_fa"], color=col, marker=mk,
                    ms=2.6, lw=0.9, label=lab)
    s = gm[np.isclose(gm["gmin_s"], 1e-18, rtol=1e-6, atol=0.0) & (gm["temperature_c"] >= 27)].sort_values("temperature_c")
    ax.semilogy(x_of(s["temperature_c"]), s["i_residual_fa"], color=OKABE["green"], marker="^",
                ms=2.8, lw=0.9, ls="--", label="access device only")
    shunt = float(gm["i_diel_fa"].median())
    ax.axhline(shunt, color=OKABE["grey"], lw=0.7, ls=":")
    ax.text(x_of(-40), shunt * 0.42, r"$R_{diel}$ shunt", fontsize=5.5, ha="left",
            va="center", color=OKABE["grey"])
    ax.invert_xaxis()
    ax.set_xlabel(r"$1/k_BT$ (eV$^{-1}$)")
    ax.set_ylabel(r"$I_{leak}(V_{\mathrm{init}})$ (fA)")
    hot = gm[np.isclose(gm["gmin_s"], 1e-18, rtol=1e-6, atol=0.0) & gm["temperature_c"].isin([85.0, 125.0])].sort_values("temperature_c")
    xh, yh = np.asarray(x_of(hot["temperature_c"])), np.log(hot["i_residual_fa"].to_numpy())
    ea = (yh[1] - yh[0]) / (xh[0] - xh[1])
    ax.text(0.98, 0.08, rf"$E_a\approx{ea:.2f}$ eV", transform=ax.transAxes, ha="right",
            fontsize=6, color=OKABE["green"])
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.4, bbox_to_anchor=(-0.02, 1.02))
    ax.set_ylim(1e-2, 2e4)
    tag(ax, "b")

    # (c) quasi-static model against direct transient simulation
    ax = axs[2]
    lo, hi = 3e-6, 80.0
    ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color="#E3E3E3", lw=0,
                    label=r"factor of 2")
    ax.loglog([lo, hi], [lo, hi], color=INK, lw=0.6, ls="--")
    ax.scatter(short["retention_transient_s"], short["retention_quasistatic_s"], s=4,
               color=OKABE["blue"], edgecolors="none", alpha=0.75, label=f"short ($n$={len(short)})",
               rasterized=True)
    ax.scatter(long_["retention_transient_s"], long_["retention_quasistatic_s"], s=7, marker="^",
               color=OKABE["vermillion"], edgecolors="none", label=f"long ($n$={len(long_)})")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("direct transient (s)")
    ax.set_ylabel("quasi-static model (s)")
    p = summ["pooled"]
    ax.text(0.04, 0.96, f"$r$ = {p['pearson_r_log10']:.5f}\n100% within 2$\\times$",
            transform=ax.transAxes, va="top", fontsize=5.8)
    ax.legend(loc="lower right", fontsize=5.3, handlelength=1.0, borderaxespad=0.2)
    ax.set_xticks([1e-5, 1e-3, 1e-1, 1e1])
    ax.set_yticks([1e-5, 1e-3, 1e-1, 1e1])
    tag(ax, "c")

    # (d) GMIN convergence of the written-level leakage
    ax = axs[3]
    for t in TEMP_C:
        s = gm[np.isclose(gm["temperature_c"], t)].sort_values("gmin_s")
        ax.loglog(s["gmin_s"], s["i_leak_written_fa"], color=TEMP_COL[t], marker=TEMP_MRK[t],
                  ms=2.4, lw=0.9)
    ax.axhline(shunt, color=OKABE["grey"], lw=0.7, ls=":")
    ax.text(1.2e-15, shunt * 0.62, r"$R_{diel}$ shunt", fontsize=5.5, ha="center", va="center",
            color=OKABE["grey"])
    ax.set_xlabel(r"DC $G_{min}$ (S)")
    ax.set_ylabel(r"$I_{leak}(V_{\mathrm{init}})$ (fA)")
    ax.set_xticks([1e-18, 1e-16, 1e-14])
    ax.set_ylim(0.2, 2.5e4)
    tag(ax, "d")
    save(fig, OUT_MAIN, name)


# =====================================================================
# Fig. 2 (R1) -- panels in the order the text discusses them:
#   (a) I_leak(V_SN) at the campaign GMIN, with I_leak(V_init) marked;
#   (b) written-level leakage against 1/kT;  (c) GMIN convergence;
#   (d) quasi-static error against the direct transient, C_node = C_s and C_node(V).
# =====================================================================
def fig_retention_r1(name="fig02_retention"):
    curves = pd.read_csv(DATA / "leakage_curves_by_gmin.csv")
    gm = pd.read_csv(DATA / "gmin_floor_study.csv")
    val = pd.read_csv(R1DATA / "exp1a_validation_cnode.csv")
    kB = 8.617333262e-5

    fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 1.95))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.21, top=0.88, wspace=0.5)
    g15 = gm[np.isclose(gm["gmin_s"], 1e-15, rtol=1e-6, atol=0.0)]

    # (a) characteristic at the campaign GMIN; open circles: I_leak at the written level
    ax = axs[0]
    c15 = curves[np.isclose(curves["gmin_s"], 1e-15, rtol=1e-6, atol=0.0)]
    vmk = np.array([0.35, 0.55, 0.75, 0.95])
    for t in TEMP_C:
        s = c15[np.isclose(c15["temperature_c"], t)].sort_values("v_sn_v")
        s = s[s["i_leak_fa"] > 0]
        ax.semilogy(s["v_sn_v"], s["i_leak_fa"], color=TEMP_COL[t], lw=0.9, label=f"{t:.0f}",
                    marker=TEMP_MRK[t], ms=2.2,
                    markevery=[int(np.argmin(np.abs(s["v_sn_v"].to_numpy() - v))) for v in vmk])
        w = g15[np.isclose(g15["temperature_c"], t)].iloc[0]
        ax.plot([w["v_written_v"]], [w["i_leak_written_fa"]], marker="o", ms=4.2, mfc="none",
                mec=TEMP_COL[t], mew=0.8, ls="none")
    ax.set_xlabel(r"$V_{SN}$ (V)")
    ax.set_ylabel(r"$I_{leak}$ (fA)")
    ax.set_xlim(0, 1.16)
    ax.set_ylim(1e-2, 3e6)
    ax.legend(title=r"$T$ ($^\circ$C)", ncol=3, fontsize=5.3, title_fontsize=5.3,
              loc="upper center", columnspacing=0.5, handlelength=1.1, borderaxespad=0.1,
              bbox_to_anchor=(0.5, 1.04))
    ax.text(0.80, 0.30, "$-$40, $-$10, 27 $^\\circ$C\ncoincide (floor)", fontsize=5.0,
            color=TEMP_COL[-10.0], ha="center", va="top", linespacing=1.0)
    tag(ax, "a", x=-0.06, y=1.08)

    # (b) written-level leakage: total at two GMIN settings and the device term
    ax = axs[1]
    x_of = lambda t: 1.0 / (kB * (np.asarray(t) + 273.15))          # noqa: E731
    for g, col, mk, lab in ((1e-15, OKABE["blue"], "o", r"total, $G_{min}{=}10^{-15}$ S"),
                            (1e-18, OKABE["vermillion"], "s", r"total, $G_{min}{=}10^{-18}$ S")):
        s = gm[np.isclose(gm["gmin_s"], g, rtol=1e-6, atol=0.0)].sort_values("temperature_c")
        ax.semilogy(x_of(s["temperature_c"]), s["i_leak_written_fa"], color=col, marker=mk,
                    ms=2.6, lw=0.9, label=lab)
    s = gm[np.isclose(gm["gmin_s"], 1e-18, rtol=1e-6, atol=0.0) & (gm["temperature_c"] >= 27)].sort_values("temperature_c")
    ax.semilogy(x_of(s["temperature_c"]), s["i_residual_fa"], color=OKABE["green"], marker="^",
                ms=2.8, lw=0.9, ls="--", label="access device only")
    shunt = float(gm["i_diel_fa"].median())
    ax.axhline(shunt, color=OKABE["grey"], lw=0.7, ls=":")
    ax.text(x_of(-40), shunt * 0.42, r"$R_{diel}$ shunt", fontsize=5.5, ha="left",
            va="center", color=OKABE["grey"])
    ax.invert_xaxis()
    ax.set_xlabel(r"$1/k_BT$ (eV$^{-1}$)")
    ax.set_ylabel(r"$I_{leak}(V_{\mathrm{init}})$ (fA)")
    hot = gm[np.isclose(gm["gmin_s"], 1e-18, rtol=1e-6, atol=0.0) & gm["temperature_c"].isin([85.0, 125.0])].sort_values("temperature_c")
    xh, yh = np.asarray(x_of(hot["temperature_c"])), np.log(hot["i_residual_fa"].to_numpy())
    ea = (yh[1] - yh[0]) / (xh[0] - xh[1])
    ax.text(0.98, 0.08, rf"$E_a\approx{ea:.2f}$ eV", transform=ax.transAxes, ha="right",
            fontsize=6, color=OKABE["green"])
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.4, bbox_to_anchor=(-0.02, 1.02))
    ax.set_ylim(1e-2, 2e4)
    tag(ax, "b", x=-0.06, y=1.08)

    # (c) GMIN convergence of the written-level leakage
    ax = axs[2]
    for t in TEMP_C:
        s = gm[np.isclose(gm["temperature_c"], t)].sort_values("gmin_s")
        ax.loglog(s["gmin_s"], s["i_leak_written_fa"], color=TEMP_COL[t], marker=TEMP_MRK[t],
                  ms=2.4, lw=0.9)
    ax.axvline(1e-15, color=INK, lw=0.6, ls="--")
    ax.text(1.25e-15, 4.0e2, "campaign", fontsize=5.3, rotation=90, va="center", ha="left")
    ax.axhline(shunt, color=OKABE["grey"], lw=0.7, ls=":")
    ax.text(1.5e-17, shunt * 0.62, r"$R_{diel}$ shunt", fontsize=5.5, ha="center", va="center",
            color=OKABE["grey"])
    ax.set_xlabel(r"dc GMIN (S)")
    ax.set_ylabel(r"$I_{leak}(V_{\mathrm{init}})$ (fA)")
    ax.set_xticks([1e-18, 1e-16, 1e-14])
    ax.set_ylim(0.2, 1e4)
    tag(ax, "c", x=-0.06, y=1.08)

    # (d) quasi-static error against the direct transient
    ax = axs[3]
    v = pd.read_csv(R1DATA / "exp1d_validation_sweep401.csv")
    v = v[np.isfinite(v["ret_transient_s"]) & (v["ret_transient_s"] > 0)]
    e_cs = np.log10(v["ret_qs_cs51_s"] / v["ret_transient_s"])
    e_cn = np.log10(v["ret_qs_cnode_log_s"] / v["ret_transient_s"])
    ax.axhline(0, color=INK, lw=0.6)
    ax.scatter(v["ret_transient_s"], e_cs, s=4, color=OKABE["blue"], edgecolors="none", alpha=0.85,
               label=r"campaign: $C_s$, 51 pts", rasterized=True)
    ax.scatter(v["ret_transient_s"], e_cn, s=6, marker="^", color=OKABE["vermillion"], edgecolors="none",
               label=r"$C_{node}(V)$, 401 pts", rasterized=True)
    ax.set_xscale("log")
    ax.set_xlim(3e-6, 80)
    ax.set_xticks([1e-5, 1e-3, 1e-1, 1e1])
    ax.set_ylim(-0.105, 0.02)
    ax.set_xlabel("direct transient (s)")
    ax.set_ylabel(r"$\log_{10}$(model/transient) (dec.)")
    ax.legend(loc="lower right", fontsize=5.2, handlelength=1.0, borderaxespad=0.2)
    ax.text(0.04, 0.05, f"$n$ = {len(v)}", transform=ax.transAxes, fontsize=5.6)
    tag(ax, "d", x=-0.06, y=1.08)
    save(fig, OUT_MAIN, name)


# =====================================================================
# Fig. 5 (R1) -- assist techniques, clipped values in dark text
# =====================================================================
def fig_assist_r1(name="fig05_assist"):
    rel = pd.read_csv(RES / "tables" / "assist_relative_effect_main.csv").set_index("assist_config")
    metrics = [("retention_time_s", "retention", OKABE["blue"]),
               ("read_margin_mv", "read margin", OKABE["green"]),
               ("read_delay_ns", "read delay", OKABE["orange"]),
               ("total_power_nw", "total power", OKABE["vermillion"]),
               ("leakage_current_fa", "SN leakage", OKABE["purple"])]
    order = ["wordline_boost", "bitline_precharge_opt", "sense_amp_upsize", "negative_wordline",
             "high_k_capacitor", "combined_low_power", "refresh_interval_opt"]
    nice = {"wordline_boost": "wordline boost", "bitline_precharge_opt": "lower BL precharge",
            "sense_amp_upsize": "SA upsizing", "negative_wordline": "negative wordline",
            "high_k_capacitor": "high-$k$ capacitor", "combined_low_power": "combined",
            "refresh_interval_opt": "refresh policy (control)"}
    fig, ax = plt.subplots(figsize=(3.22, 2.6))
    n = len(metrics)
    yb = np.arange(len(order))
    h = 0.84 / n
    CLIP = 400.0
    for i, (col, lab, color) in enumerate(metrics):
        raw = rel.loc[order, col].to_numpy(float)
        vals = np.clip(raw, -100, CLIP)
        yy = yb + (i - (n - 1) / 2) * h
        ax.barh(yy, vals, height=h, color=color, label=lab)
        for y, rv in zip(yy, raw):
            if rv > CLIP:
                ax.text(CLIP - 6, y, f"{rv:,.0f}%", va="center", ha="right", fontsize=5.6, color="black",
                        fontweight="bold", bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(yb)
    ax.set_yticklabels([nice[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlim(-100, CLIP)
    ax.set_xlabel("median change against the common baseline (%)")
    ax.legend(ncol=3, loc="lower center", fontsize=5.8, bbox_to_anchor=(0.45, 1.0),
              columnspacing=0.8, handlelength=1.2)
    save(fig, OUT_MAIN, name)


# =====================================================================
# Fig. 3 -- multi-objective optimization
# =====================================================================
def _cliques(rvals, cd):
    n, runs = len(rvals), []
    for i in range(n):
        j = i
        while j + 1 < n and (rvals[j + 1] - rvals[i]) <= cd + 1e-9:
            j += 1
        if j > i:
            runs.append((i, j))
    return [(i, j) for (i, j) in runs if not any(a <= i and j <= b and (a, b) != (i, j) for (a, b) in runs)]


def fig_optimization(name="fig03_optimization"):
    pf = pd.read_csv(RES / "optimization" / "pareto_main.csv")
    conv = pd.read_csv(RES / "optimization" / "convergence_main.csv")
    ranks = pd.read_csv(RES / "statistics" / "optimizer_hypervolume_ranks.csv").sort_values("mean_rank")
    cd = float(pd.read_csv(RES / "statistics" / "optimizer_hypervolume_posthoc.csv")["critical_difference"].iloc[0])

    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 1.95),
                            gridspec_kw={"width_ratios": [1.0, 0.95, 1.3]})
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.2, top=0.86, wspace=0.3)
    # (a) retention-delay projection of the four-objective front
    ax = axs[0]
    for key in ["moead", "pso", "de", "nsga3", "nsga2", "bayesian"]:
        lab, col, mk = ALGO[key]
        s = pf[pf["found_by"] == key]
        ax.scatter(s["retention_time_s"] * 1e3, s["read_delay_ns"], s=1.6, color=col, alpha=0.45,
                   edgecolors="none", rasterized=True)
    xy = pf[["retention_time_s", "read_delay_ns"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy()
    r, d = xy[:, 0], xy[:, 1]
    nd = np.array([not np.any((r >= r[i]) & (d <= d[i]) & ((r > r[i]) | (d < d[i]))) for i in range(len(xy))])
    f = xy[nd][np.argsort(xy[nd][:, 0])]
    ax.plot(f[:, 0] * 1e3, f[:, 1], color=INK, lw=0.9, label="2-D non-dominated")
    ax.set_xscale("log")
    ax.set_xlabel(r"worst-case retention (ms)")
    ax.set_ylabel(r"worst-case read delay (ns)")
    ax.legend(loc="upper left", fontsize=5.5)
    tag(ax, "a")

    # (b) convergence of the normalized hypervolume (median over 31 runs)
    ax = axs[1]
    for key in ["bayesian", "nsga2", "nsga3", "de", "pso", "moead"]:
        lab, col, mk = ALGO[key]
        s = conv[conv["algorithm"] == key]
        g = s.groupby("n_evaluations")["hypervolume"].median()
        ax.plot(g.index, g.values, color=col, lw=1.0, marker=mk, ms=2.2, markevery=2)
    ax.set_xlabel("design evaluations per run")
    ax.set_ylabel("normalized hypervolume (median)")
    ax.set_xlim(0, 1550)
    tag(ax, "b")

    # (c) critical-difference diagram on hypervolume (Demsar layout: the better
    # half is labelled on the left, the worse half on the right, and a thick bar
    # joins methods whose mean ranks differ by no more than the critical difference)
    ax = axs[2]
    keys = ranks["group"].tolist()
    rv = ranks["mean_rank"].tolist()
    n = len(keys)
    short = {"bayesian": "TPE", "nsga2": "NSGA-II", "nsga3": "NSGA-III", "de": "DE",
             "pso": "PSO", "moead": "MOEA/D"}
    ax.set_xlim(-1.9, n + 2.9)
    ax.axis("off")
    top = 0.0
    ax.plot([1, n], [top, top], color=INK, lw=0.8)
    for k in range(1, n + 1):
        ax.plot([k, k], [top, top + 0.12], color=INK, lw=0.7)
        ax.text(k, top + 0.2, str(k), ha="center", va="bottom", fontsize=6.3)
    ax.plot([1, 1 + cd], [top + 0.85, top + 0.85], color=INK, lw=1.3)
    ax.text(1 + cd / 2, top + 0.93, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.2)
    cliques = _cliques(rv, cd)
    for b, (i, j) in enumerate(cliques):
        yb = top - 0.28 - 0.2 * b
        ax.plot([rv[i] - 0.06, rv[j] + 0.06], [yb, yb], color=INK, lw=2.0, solid_capstyle="butt")
    y0 = top - 0.28 - 0.2 * len(cliques) - 0.25
    half = (n + 1) // 2
    for i, (key, r_) in enumerate(zip(keys, rv)):
        lab, col, mk = ALGO[key]
        if i < half:
            y = y0 - 0.42 * i
            ax.plot([r_, r_, 0.85], [top, y, y], color=col, lw=0.8)
            ax.text(0.78, y, f"{short[key]} ({r_:.2f})", ha="right", va="center", fontsize=6.2)
        else:
            y = y0 - 0.42 * (n - 1 - i)
            ax.plot([r_, r_, n + 0.15], [top, y, y], color=col, lw=0.8)
            ax.text(n + 0.22, y, f"{short[key]} ({r_:.2f})", ha="left", va="center", fontsize=6.2)
        ax.plot(r_, top, marker=mk, color=col, ms=3.2, zorder=5)
    ax.set_ylim(y0 - 0.42 * half - 0.1, top + 1.35)
    ax.text(0.02, 1.0, "(c)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            fontweight="bold")

    handles = [Line2D([], [], color=ALGO[k][1], marker=ALGO[k][2], lw=1.0, ms=3)
               for k in ["bayesian", "nsga2", "nsga3", "de", "pso", "moead"]]
    fig.legend(handles, [ALGO[k][0] for k in ["bayesian", "nsga2", "nsga3", "de", "pso", "moead"]],
               loc="upper center", ncol=6, fontsize=6.5, bbox_to_anchor=(0.36, 1.02),
               handlelength=1.6, columnspacing=1.2)
    save(fig, OUT_MAIN, name)


# =====================================================================
# Fig. 4 -- robustness: corners, sensitivity, mismatch
# =====================================================================
FEAT = {"vdd": r"$V_{DD}$", "vwl_boost": r"$V_{boost}$", "vwl_low": r"$V_{WL,low}$",
        "vblpre_ratio": r"$\rho$", "cs": r"$C_s$", "cbl_ratio": r"$\kappa$", "wacc": r"$W_{acc}$",
        "lacc": r"$L_{acc}$", "wsan": r"$W_{san}$", "wsap_ratio": r"$W_{sap}/W_{san}$",
        "wen_ratio": r"$W_{en}/W_{san}$", "t_write_pulse": r"$t_{wr}$", "t_sense_delay": r"$t_{sense}$"}


def fig_robustness(name="fig04_robustness"):
    cs = pd.read_parquet(RES / "robustness" / "corner_sweep_main.parquet")
    sob = pd.read_csv(RES / "robustness" / "sobol_main.csv")
    mm = pd.read_csv(DATA / "mismatch_trials_125C_SS.csv")
    ys = pd.read_csv(DATA / "mismatch_yield_125C_SS.csv")

    fig = plt.figure(figsize=(DOUBLE, 1.9))
    gsp = fig.add_gridspec(1, 6, width_ratios=[1.15, 0.05, 0.40, 0.95, 0.42, 1.0], wspace=0.08,
                           left=0.05, right=0.995, bottom=0.22, top=0.9)
    axs = [fig.add_subplot(gsp[0, 0]), fig.add_subplot(gsp[0, 3]), fig.add_subplot(gsp[0, 5])]
    cax = fig.add_subplot(gsp[0, 1])
    # (a) corner x temperature sweep of the knee design (twin-evaluated)
    ax = axs[0]
    k = cs[cs["design_id"] == "knee_0"].copy()
    piv = k.pivot_table(index="corner", columns="temperature_c", values="retention_time_s")
    piv = piv.reindex(["FF", "FS", "TT", "SF", "SS"])
    vals = np.clip(piv.values.astype(float), 1e-3, None)
    im = ax.imshow(vals, cmap="viridis", aspect="auto", norm=LogNorm(vmin=vals.min(), vmax=vals.max()))
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{c:.0f}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            txt = f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 1 else f"{v * 1e3:.0f}m")
            ax.text(c, r, txt, ha="center", va="center", fontsize=4.6,
                    color="white" if v < 0.2 else "black")
    ax.set_xlabel(r"temperature ($^\circ$C)")
    ax.set_ylabel("corner")
    ax.grid(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("retention (s)", fontsize=6.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.5)
    tag(ax, "a")

    # (b) Sobol indices for retention with bootstrap intervals
    ax = axs[1]
    s = sob[sob["response"] == "retention_time_s"].nlargest(6, "ST").reset_index(drop=True)
    yy = np.arange(len(s))
    st_err = [np.clip(s["ST"] - s["ST_ci_low"], 0, None), np.clip(s["ST_ci_high"] - s["ST"], 0, None)]
    s1_err = [np.clip(s["S1"] - s["S1_ci_low"], 0, None), np.clip(s["S1_ci_high"] - s["S1"], 0, None)]
    ax.barh(yy - 0.19, s["ST"], height=0.36, color=OKABE["blue"], xerr=st_err,
            error_kw=dict(ecolor=INK, lw=0.5, capsize=1.2), label=r"$S_T$")
    ax.barh(yy + 0.19, s["S1"], height=0.36, color=OKABE["orange"], xerr=s1_err,
            error_kw=dict(ecolor=INK, lw=0.5, capsize=1.2), label=r"$S_1$")
    ax.set_yticks(yy)
    ax.set_yticklabels([FEAT.get(v, v) for v in s["variable"]])
    ax.invert_yaxis()
    ax.set_xlabel("Sobol' index (retention)")
    ax.legend(loc="lower right", fontsize=6)
    ax.set_xlim(0, 0.45)
    tag(ax, "b")

    # (c) local-mismatch read margin at 125 C / SS (NGSpice, 1,000 trials each)
    ax = axs[2]
    order = ["best_read_margin_mv", "knee", "best_total_power_nw", "marginal"]
    short = {"best_read_margin_mv": "best margin", "knee": "knee",
             "best_total_power_nw": "best power", "marginal": "marginal"}
    data = [pd.to_numeric(mm.loc[(mm["design"] == d) & mm["simulation_ok"].astype(bool),
                                 "read_margin_mv"]).dropna().to_numpy() for d in order]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", ms=1.5, mec=INK, alpha=0.5),
                    medianprops=dict(color=INK, lw=0.8), whiskerprops=dict(lw=0.6),
                    capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
    for b, col in zip(bp["boxes"], [OKABE["blue"], OKABE["green"], OKABE["orange"], OKABE["vermillion"]]):
        b.set(facecolor=col, alpha=0.55)
    ax.axvline(25, color=OKABE["vermillion"], lw=0.7, ls="--")
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([short[d] for d in order])
    ax.invert_yaxis()
    ax.set_xlabel("read margin at 125 $^\\circ$C SS (mV)")
    ax.set_xlim(0, 420)
    ax.set_xticks([0, 100, 200, 300])
    for i, d in enumerate(order, start=1):
        y = float(ys.loc[ys["design"] == d, "electrical_yield_pct"].iloc[0])
        ax.text(418, i, f"{y:.1f}%", va="center", ha="right", fontsize=5.8)
    ax.text(418, 0.3, "yield", ha="right", va="center", fontsize=5.8, style="italic")
    tag(ax, "c")
    save(fig, OUT_MAIN, name)


# =====================================================================
# Fig. 5 -- assist techniques
# =====================================================================
def fig_assist(name="fig05_assist"):
    rel = pd.read_csv(RES / "tables" / "assist_relative_effect_main.csv").set_index("assist_config")
    metrics = [("retention_time_s", "retention", OKABE["blue"]),
               ("read_margin_mv", "read margin", OKABE["green"]),
               ("read_delay_ns", "read delay", OKABE["orange"]),
               ("total_power_nw", "total power", OKABE["vermillion"]),
               ("leakage_current_fa", "SN leakage", OKABE["purple"])]
    order = ["wordline_boost", "bitline_precharge_opt", "sense_amp_upsize", "negative_wordline",
             "high_k_capacitor", "combined_low_power", "refresh_interval_opt"]
    nice = {"wordline_boost": "wordline boost", "bitline_precharge_opt": "lower BL precharge",
            "sense_amp_upsize": "SA upsizing", "negative_wordline": "negative wordline",
            "high_k_capacitor": "high-$k$ capacitor", "combined_low_power": "combined",
            "refresh_interval_opt": "refresh policy (control)"}
    fig, ax = plt.subplots(figsize=(3.22, 2.6))
    n = len(metrics)
    yb = np.arange(len(order))
    h = 0.84 / n
    CLIP = 400.0
    for i, (col, lab, color) in enumerate(metrics):
        raw = rel.loc[order, col].to_numpy(float)
        vals = np.clip(raw, -100, CLIP)
        yy = yb + (i - (n - 1) / 2) * h
        ax.barh(yy, vals, height=h, color=color, label=lab)
        for y, rv in zip(yy, raw):
            if rv > CLIP:
                ax.text(CLIP - 4, y, f"{rv:,.0f}%", va="center", ha="right", fontsize=4.6, color="white",
                        fontweight="bold")
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(yb)
    ax.set_yticklabels([nice[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlim(-100, CLIP)
    ax.set_xlabel("median change against the common baseline (%)")
    ax.legend(ncol=3, loc="lower center", fontsize=5.8, bbox_to_anchor=(0.45, 1.0),
              columnspacing=0.8, handlelength=1.2)
    save(fig, OUT_MAIN, name)


# =====================================================================
# supplementary figures (drawn here so they match the re-run data)
# =====================================================================
def supp_retention(name="figS_retention_extra"):
    curves = pd.read_csv(DATA / "leakage_curves_by_gmin.csv")
    gm = pd.read_csv(DATA / "gmin_floor_study.csv")
    short = pd.read_csv(RES / "tables" / "retention_validation_main.csv")
    long_ = pd.read_csv(DATA / "retention_validation_long.csv")
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.1), gridspec_kw={"wspace": 0.38})
    ax = axs[0]
    for g, ls in ((1e-15, "-"), (1e-18, ":")):
        c = curves[np.isclose(curves["gmin_s"], g, rtol=1e-6, atol=0.0)]
        for t in TEMP_C:
            s = c[np.isclose(c["temperature_c"], t) & (c["i_leak_fa"] > 0)]
            ax.semilogy(s["v_sn_v"], s["i_leak_fa"], color=TEMP_COL[t], ls=ls, lw=0.9,
                        label=f"{t:.0f}" if g == 1e-15 else None)
    ax.set_xlabel(r"$V_{SN}$ (V)")
    ax.set_ylabel(r"$I_{leak}$ (fA)")
    ax.legend(title=r"$T$ ($^\circ$C); solid $10^{-15}$ S, dotted $10^{-18}$ S", ncol=3, fontsize=5.2,
              title_fontsize=5.2, loc="upper left")
    ax.set_ylim(1e-2, 1e7)
    tag(ax, "a")
    ax = axs[1]
    for t in TEMP_C:
        g = gm[np.isclose(gm["gmin_s"], 1e-15, rtol=1e-6, atol=0.0) & np.isclose(gm["temperature_c"], t)].iloc[0]
        c = curves[np.isclose(curves["gmin_s"], 1e-15, rtol=1e-6, atol=0.0) & np.isclose(curves["temperature_c"], t)]
        c = c[(c["v_sn_v"] >= g["v_fail_v"]) & (c["v_sn_v"] <= g["v_written_v"]) & (c["i_leak_fa"] > 0)]
        ax.semilogy(c["v_sn_v"], 20e-15 / (c["i_leak_fa"] * 1e-15), color=TEMP_COL[t], lw=0.9)
    ax.set_xlabel(r"$V_{SN}$ (V)")
    ax.set_ylabel(r"$C_{node}/I_{leak}$ (s V$^{-1}$)")
    tag(ax, "b")
    ax = axs[2]
    e_s = np.log10(short["retention_quasistatic_s"] / short["retention_transient_s"])
    e_l = np.log10(long_["retention_quasistatic_s"] / long_["retention_transient_s"])
    bins = np.linspace(min(e_s.min(), e_l.min()) - 0.005, 0.005, 36)
    ax.hist(e_s, bins=bins, color=OKABE["blue"], alpha=0.65, label="short")
    ax.hist(e_l, bins=bins, color=OKABE["vermillion"], alpha=0.8, label="long")
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel(r"$\log_{10}$(model / transient) (decades)")
    ax.set_ylabel("count")
    ax.legend(loc="upper left", fontsize=6)
    tag(ax, "c")
    save(fig, OUT_SUPP, name)


def supp_mismatch(name="figS_mismatch_distributions"):
    mm = pd.read_csv(DATA / "mismatch_trials_125C_SS.csv")
    order = ["best_read_margin_mv", "knee", "best_total_power_nw", "marginal"]
    title = {"best_read_margin_mv": "best read margin", "knee": "knee",
             "best_total_power_nw": "best total power", "marginal": "marginal (stress)"}
    fig, axs = plt.subplots(2, 4, figsize=(DOUBLE, 3.0), gridspec_kw={"wspace": 0.35, "hspace": 0.6})
    for j, d in enumerate(order):
        s = mm[(mm["design"] == d) & mm["simulation_ok"].astype(bool)]
        ok = s["read_success"].astype(bool) & s["write_success"].astype(bool)
        ax = axs[0, j]
        ax.hist(pd.to_numeric(s["read_margin_mv"]), bins=40, color=OKABE["blue"], alpha=0.7)
        ax.axvline(25, color=OKABE["vermillion"], lw=0.7, ls="--")
        ax.set_title(title[d], fontsize=7)
        ax.set_xlabel("read margin (mV)")
        ax = axs[1, j]
        rd = pd.to_numeric(s["read_delay_ns"])
        ax.hist(rd[ok].dropna(), bins=40, color=OKABE["green"], alpha=0.75)
        ax.axvline(30, color=OKABE["vermillion"], lw=0.7, ls="--")
        ax.set_xlabel("read delay (ns)")
    axs[0, 0].set_ylabel("trials")
    axs[1, 0].set_ylabel("trials")
    save(fig, OUT_SUPP, name)


def supp_legacy_figures() -> None:
    """Data-driven supplementary figures from the project's own figure code,
    redirected into the supplementary folder (no live re-simulation)."""
    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(SRC))
    import importlib.util
    spec = importlib.util.spec_from_file_location("mf13", SCRIPTS / "13_manuscript_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    for _name, _sub in (("XAI", "xai"), ("OPT", "optimization"), ("ROB", "robustness"),
                        ("STAT", "statistics"), ("SUR", "surrogate"), ("TAB", "tables")):
        setattr(mf, _name, RES / _sub)
    mf.PROC = PROC.parent
    mf.FIG = OUT_SUPP
    mf.FORMATS = ("pdf", "png")
    mf.fig_dataset("figS_dataset")
    mf.fig_parity("figS_parity")
    mf.fig_surrogate("figS_surrogate")
    mf.fig_xai("figS_explainability")
    mf.fig_optimization("figS_optimization_full")
    mf.fig_robustness("figS_robustness_twin")
    mf.fig_waveforms("figS_waveforms")
    plt.rcParams.update(matplotlib.rcParamsDefault)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", action="store_true", help="main-paper figures only")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main_figs = {"retention": fig_retention_r1, "optimization": fig_optimization,
                 "robustness": fig_robustness, "assist": fig_assist_r1}
    supp_figs = {"supp_retention": supp_retention, "supp_mismatch": supp_mismatch}
    for k, f in {**main_figs, **({} if a.main else supp_figs)}.items():
        if a.only and k not in a.only:
            continue
        f()
    if not a.main and (not a.only or "legacy" in a.only):
        supp_legacy_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
