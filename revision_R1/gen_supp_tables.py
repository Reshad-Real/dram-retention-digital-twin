"""Write the R1 supplementary tables (LaTeX) from the saved experiment outputs."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
OUT = HERE / "supplementary_tables"
OUT.mkdir(exist_ok=True)


def sci(x, nd=1):
    if x == 0 or not np.isfinite(x):
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    if -2 <= e <= 2:
        return f"${x:.{max(0, nd - e)}f}$" if e < 0 else f"{x:.{nd + 1}g}"
    return rf"${m:.{nd}f}\times10^{{{e}}}$"


def write(name, s):
    (OUT / f"{name}.tex").write_text(s, encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------- C_par / resolution
e = pd.read_csv(D / "exp1d_designspace_sweep401.csv")
f = e[(e.ret_qs_cs51_s > 0) & np.isfinite(e.ret_qs_cnode_log_s)].copy()
f["dcap"] = 100 * (f.ret_qs_cnode_s / f.ret_qs_cs_s - 1)   # pure C_par effect, same 401-point sweep
f["dtot"] = 100 * (f.ret_qs_cnode_log_s / f.ret_qs_cs51_s - 1)
f["cs_ff"] = f.cs_f * 1e15
rows = []
def addrow(label, m):
    g = f[m]
    rows.append(f"{label} & {len(g)} & {g.dcap.median():.2f} & {g.dcap.quantile(.9):.2f} & {g.dcap.max():.2f} & "
                f"{g.dtot.median():.2f} & {g.dtot.quantile(.99):.1f} & {g.dtot.max():.1f} \\\\")
addrow("All designs", np.ones(len(f), bool))
for lo, hi in [(5, 7), (7, 15), (15, 25), (25, 40.01)]:
    addrow(f"$C_s$ {lo}--{hi:.0f} fF", (f.cs_ff >= lo) & (f.cs_ff < hi))
for lo, hi in [(-40, 0), (0, 55), (55, 85), (85, 125.01)]:
    addrow(f"$T$ ${lo}$ to {hi:.0f} \\textdegree C", (f.temperature_c >= lo) & (f.temperature_c < hi))
s1 = json.load(open(D / "exp1_summary.json"))
near128 = (np.abs(np.log10(f.ret_qs_cs51_s / 0.128)) <= 0.3)
vin = f.v_sn_written_v - f.v_fail_v
addrow("Within $\\pm0.3$ dec.\\ of 128 ms", near128)
addrow("$V_{\\mathrm{init}}-V_{\\mathrm{fail}}\\le50$ mV", vin <= 0.05)
write("tab_cpar", r"""\begin{table}[!h]
\caption{Retention Lengthening Over 2\,572 Random Campaign Designs (Percent): The Effect of $C_{\mathrm{node}}(V)$ Versus $C_{\mathrm{node}}=C_s$ at a Fixed 401-Point Sweep, and the Refined Evaluation Versus the Campaign Evaluation\label{tab:cpar}}
\centering
\begin{tabular}{lrcccccc}
\hline
Group & $n$ & \multicolumn{3}{c}{$C_{\mathrm{node}}(V)$ vs.\ $C_s$} & \multicolumn{3}{c}{Refined vs.\ campaign} \\
 & & Median & P90 & Max & Median & P99 & Max \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")

# boundary transients
r = json.load(open(D / "r1_numbers.json"))["exp1c_post"]
br = []
for tag, lab in (("near_128ms", "60 designs nearest 128 ms"), ("near_fail", "59 designs nearest failure")):
    g = r[tag]
    for ev, key in (("campaign", "campaign"), ("refined", "refined")):
        a = g[key]
        br.append(f"{lab if ev == 'campaign' else ''} & {ev} & {sci(a['median_dec'])} & {sci(a['p90_abs_dec'])} & {sci(a['max_abs_dec'])} & "
                  f"{g['flips_campaign'] if ev == 'campaign' else g['flips_refined']} \\\\")
write("tab_boundary", r"""\begin{table}[!h]
\caption{Quasi-Static Retention Against Direct Transients at the Two Boundaries: $\log_{10}$(Model/Transient) and Misclassifications at 128 ms\label{tab:boundary}}
\centering
\begin{tabular}{llcccc}
\hline
Set & Evaluation & Median (dec.) & P90 $|$err.$|$ (dec.) & Max $|$err.$|$ (dec.) & Mislabeled at 128 ms \\
\hline
""" + "\n".join(br) + r"""
\hline
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- GMIN x dielectric grid
a = pd.read_csv(D / "exp2a_reference_grid.csv")
sel = [("R1e15", 1e-15, "Campaign: $R_{diel}=1$~P$\\Omega$, GMIN $10^{-15}$"),
       ("R1e15", 1e-12, "$R_{diel}=1$~P$\\Omega$, GMIN $10^{-12}$ (default)"),
       ("R1e15", 1e-13, "$R_{diel}=1$~P$\\Omega$, GMIN $10^{-13}$"),
       ("R1e15", 1e-18, "$R_{diel}=1$~P$\\Omega$, GMIN $10^{-18}$"),
       ("none", 1e-18, "Ideal dielectric, GMIN $10^{-18}$"),
       ("R1e14", 1e-15, "$R_{diel}=0.1$~P$\\Omega$"),
       ("R1e16", 1e-15, "$R_{diel}=10$~P$\\Omega$"),
       ("R1e17", 1e-15, "$R_{diel}=100$~P$\\Omega$"),
       ("PFx0.1", 1e-15, "Poole--Frenkel $\\times0.1$"),
       ("PFx1", 1e-15, "Poole--Frenkel $\\times1$"),
       ("PFx10", 1e-15, "Poole--Frenkel $\\times10$")]
temps = [-40.0, -10.0, 27.0, 55.0, 85.0, 125.0]
rows = []
for dn, g, lab in sel:
    vals = []
    for T in temps:
        v = a[(a.diel == dn) & np.isclose(a.gmin_s, g, rtol=1e-6, atol=0) & (a.temperature_c == T)].ret_qs_cs_s.iloc[0]
        vals.append(f"{v:,.0f}".replace(",", "\\,") if v >= 1000 else (f"{v:.3g}" if v >= 1e-3 else sci(v, 2)))
    rows.append(lab + " & " + " & ".join(vals) + r" \\")
write("tab_grid", r"""\begin{table}[!h]
\caption{Retention (s) of the Reference Design Under Alternative GMIN and Dielectric-Leakage Settings (TT; Unlisted GMIN Is $10^{-15}$~S)\label{tab:grid}}
\centering
\begin{tabular}{lcccccc}
\hline
Setting & $-40$~\textdegree C & $-10$~\textdegree C & 27~\textdegree C & 55~\textdegree C & 85~\textdegree C & 125~\textdegree C \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")

# per-band ratios, 800 designs
b = pd.read_csv(D / "exp2b_campaign_settings.csv")
piv = b.pivot_table(index="sample_id", columns="variant", values="ret_qs_cs_s", aggfunc="first")
T = b.groupby("sample_id")["temperature_c"].first()
base = "campaign (GMIN 1e-15, R 1e15)"
labs = {"floor-free (GMIN 1e-18, no shunt)": "GMIN $10^{-18}$~S, ideal dielectric", "leaky linear (R 1e14)": "$R_{diel}=0.1$~P$\\Omega$",
        "Poole-Frenkel x1": "Poole--Frenkel $\\times1$", "Poole-Frenkel x10": "Poole--Frenkel $\\times10$"}
e2 = json.load(open(D / "exp2e_summary.json"))
c3 = json.load(open(D / "exp3c_summary.json"))
c3k = {"floor-free (GMIN 1e-18, no shunt)": "GMIN 1e-18, no shunt", "leaky linear (R 1e14)": "R 1e14", "Poole-Frenkel x1": "PF x1",
       "Poole-Frenkel x10": "PF x10", base: "45-nm LP (campaign)"}
rows = []
for sn in [base] + list(labs):
    cells = []
    for lo, hi in [(-40, 0), (0, 55), (55, 85), (85, 125.01)]:
        if sn == base:
            cells.append("1")
            continue
        rr = (piv[sn] / piv[base])
        m = (T >= lo) & (T < hi) & np.isfinite(rr) & (rr > 0)
        q = rr[m]
        def g(x):
            return f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}")
        cells.append(f"{g(q.median())} ({g(q.quantile(.1))}--{g(q.quantile(.9))})")
    ag = e2[sn]["cnode_log"]
    rows.append(f"{labs.get(sn, 'Campaign')} & " + " & ".join(cells) + f" & {c3[c3k[sn]]['best_worstcase_ms']:.2f} & {sci(ag['max_abs_err_dec'])} \\\\")
write("tab_bands", r"""\begin{table}[!h]
\caption{Retention Under Each Leakage Setting Relative to the Campaign Setting: Median (10th--90th Percentile) Ratio Over 800 Random Designs per Temperature Band; Best Worst-Case Retention of the 12 Verified Designs (Refined Evaluation); and Maximum Error of the Refined Quasi-Static Model Against 60 Direct Transients\label{tab:bands}}
\centering
\begin{tabular}{lcccccc}
\hline
Setting & $-40$--0~\textdegree C & 0--55~\textdegree C & 55--85~\textdegree C & 85--125~\textdegree C & $t_{\mathrm{wc}}$ (ms) & Max err. (dec.) \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- device variants
d3 = json.load(open(D / "exp3_summary.json"))
names = {"45-nm LP (campaign)": "45-nm LP (campaign)", "VBB = -0.3 V": "$V_{BB}=-0.3$~V", "VBB = -0.6 V": "$V_{BB}=-0.6$~V",
         "L x 3": "$3L_{acc}$", "VBB = -0.6 V, L x 3": "$3L_{acc}$, $V_{BB}=-0.6$~V", "32-nm LP": "32-nm LP", "22-nm LP": "22-nm LP"}
rows = []
for k, lab in names.items():
    A, B = d3["a"][k], d3["b"][k]
    tw = c3.get(k)
    twc = f"{tw['best_worstcase_ms']:.2f} ({tw['n_feasible_designs']}/12)" if tw else "--"
    rows.append(f"{lab} & {A['n_retaining']}/80 & {A['write_success_pct']:.1f} & {A['cpar_af_median']:.0f} & {sci(A['cnode_log']['max_abs_err_dec'])} & "
                f"{B['I_27C_fA']:.3g} & {B['I_85C_fA']:.3g} & {B['I_125C_fA']:.4g} & {B['Ea_85_125_eV']:.2f} & {1e3 * B['ret_125C_s']:.2f} & {twc} \\\\")
write("tab_device", r"""\begin{table}[!h]
\caption{Access-Device Variants and Other Nodes: Random-Design Validation (80 Designs per Variant, Refined Evaluation Against Direct Transients), Device Leakage of the Reference Design at GMIN $10^{-18}$~S Without Dielectric Shunt, and Best Worst-Case Retention of the 12 Verified Designs (Number Still Meeting Every Constraint)\label{tab:device}}
\centering
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccccc}
\hline
Variant & Retain & Write & $C_{par}$ & Max err. & \multicolumn{3}{c}{$I_{leak}(V_{\mathrm{init}})$ (fA)} & $E_a$ & $t_{\mathrm{ret}}$, 125~\textdegree C & $t_{\mathrm{wc}}$ (ms) \\
 & & (\%) & (aF) & (dec.) & 27~\textdegree C & 85~\textdegree C & 125~\textdegree C & (eV) & (ms) & \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- iterative refinement
s4 = json.load(open(D / "exp4_summary.json"))
rows = []
for rec in s4["rounds"]:
    e_ = rec["errors"]
    tau = rec["kendall_tau_worst_case"]
    rows.append(f"{rec['round']} & {rec['front_size']} & {e_['read_margin_mv']['median_pct']:.2f} & {e_['total_power_nw']['median_pct']:.2f} & "
                f"{e_['read_delay_ns']['median_pct']:.2f} & {e_['retention_time_s']['median_pct']:.2f} & {e_['retention_time_s']['p90_pct']:.1f} & "
                f"{rec['spice_feasible_designs_pct']:.1f} & {rec['pareto_precision']:.3f} & {min(tau.values()):.3f}--{max(tau.values()):.3f} & "
                f"{rec['test_r2_before_update']['log10_retention_time_s']:.4f} \\\\")
write("tab_refine", r"""\begin{table}[!h]
\caption{Iterative SPICE Verification and Twin Refinement: Prospective Errors on Each Round's 40 New Designs at the Four Conditions (Percent), SPICE-Feasible Fraction of the Twin-Feasible Batch, Pareto Precision, Kendall $\tau$ of the Worst-Case Objectives, and Test-Partition $R^2$ of $\log_{10}t_{\mathrm{ret}}$\label{tab:refine}}
\centering
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrccccccccc}
\hline
Round & Front & Margin & Power & Delay & Retention & Ret.\ P90 & Feasible & Precision & Kendall $\tau$ & Test $R^2$ \\
 & size & med. & med. & med. & med. & & (\%) & & & \\
\hline
""" + "\n".join(rows) + r"""
\hline
\multicolumn{11}{l}{\footnotesize Round 0 evaluates the original twin; each later round evaluates the twin after fine-tuning on all earlier rounds' points.}
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- array effects
s5 = json.load(open(D / "exp5_summary.json"))
rows = []
for k, v in s5.items():
    R, eta = k.split("_eta")
    R = float(R[1:])
    rows.append(f"{R / 1e3:g} & {float(eta):g} & {v['margin_change_pct_median']:.1f} ({v['margin_change_pct_worst']:.1f}) & "
                f"{v['delay_change_pct_median']:.1f} ({v['delay_change_pct_worst']:.1f}) & {v['ret_change_pct_median']:.1f} ({v['ret_change_pct_worst']:.1f}) & "
                f"{v['feasible_points_pct']:.1f} & {v['best_worstcase_ret_ms']:.2f} \\\\")
write("tab_array", r"""\begin{table}[!h]
\caption{Array-Level Effects on the 12 Verified Designs at the Four Conditions: Median (Worst) Change Against the Lumped Bitline, Feasible Design--Condition Points, and Best Worst-Case Retention\label{tab:array}}
\centering
\begin{tabular}{rrccccc}
\hline
$R_{BL}$ (k$\Omega$) & $\eta$ & Margin (\%) & Read delay (\%) & Retention (\%) & Feasible (\%) & $t_{\mathrm{wc}}$ (ms) \\
\hline
""" + "\n".join(rows) + r"""
\hline
\multicolumn{7}{l}{\footnotesize One deck (best-power design, 85~\textdegree C, SS, $R_{BL}=0$, $\eta=0$) did not converge and is excluded.}
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- corrected verification per design
v = json.load(open(D / "verification_corrected.json"))
