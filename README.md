# Quasi-Static Retention Modeling From SPICE-Simulated Storage-Node Leakage

**Digital-Twin Simulation for Large-Scale DRAM Design-Space Exploration**

Code, data, and results of the paper above.

> **Summary.** Retention is the DRAM response a circuit simulator cannot afford to
> produce in quantity, because a faithful transient spans up to ten decades of time.
> Instead of simulating the discharge, the framework *simulates what causes it*: an
> in-deck leakage replica makes the storage-node leakage characteristic
> $I_\mathrm{leak}(V_\mathrm{SN})$ observable in a single DC sweep, and closed-form
> integration turns it into retention. A 50,000-point NGSpice campaign then trains a
> digital twin that makes worst-case-over-PVT multi-objective optimization,
> variance-based sensitivity analysis and mismatch-based yield estimation affordable,
> with every optimizer output returned to the simulator for verification.

## Contents

| Folder | Contents |
|---|---|
| `dataset/` | The released dataset: an Excel workbook (data dictionary, full table, design space, summary statistics, provenance, retention validation), a gzipped CSV, and Parquet files (`main_raw`, `main_processed`). |
| `results/` | Result data: optimization fronts, indicators, and SPICE verification (`optimization/`); surrogate leaderboard, fold scores, predictions, and twin benchmark (`surrogate/`); SHAP, PDP, and ALE outputs (`explainability/`); corner sweep, Monte Carlo, Sobol indices, and yield (`robustness/`); statistical tests (`statistics/`). |
| `tables/` | Tables of the results as CSV, LaTeX (`booktabs`), and Markdown. |
| `figures/` | Figures of the results as PNG (300 dpi), PDF, and SVG. |
| `models/` | The digital twin (`digital_twin_main.joblib`) and all 14 fitted surrogate families for each response, with the selected one marked (`surrogates_main.joblib`). |
| `manifests/` | Run records of the pipeline stages: seeds, configuration hash, inputs, outputs, package versions, and timings. |
| `code/` | The `dramdt` framework (`src/`), the pipeline stages (`scripts/`), the configuration files (`configs/`), and `requirements.txt` / `pyproject.toml`. |
| `reanalysis/` | Solver-floor study, long-retention validation, mismatch yield, feasibility classifier, and the values quoted in the tables, with their outputs in `data/`. |
| `revision_R1/` | The analyses added in the first revision, with their outputs in `data/`. |

## The dataset

`dataset/` holds 49,987 characterized 1T1C DRAM cell designs (13 design variables
and 2 operating conditions; 6 responses). Designs that fail to write or to sense are
kept and labeled (`write_success`, `read_success`, `design_feasible`), so the dataset
covers the infeasible region; 57.9 % of the points are feasible. The first sheets of
the workbook document the schema and the design space.

- `retention_censored = TRUE` marks designs whose storage node settles above the
  read-failure level; `retention_time_s` then holds the censoring cap and should be
  treated as right-censored.
- `retention_time_s = 0` is an observation, not a missing value: the write left the
  storage node at or below the level at which the read already fails.
- The device models are the public PTM BSIM4 cards of a low-power logic process, not
  a DRAM process, so absolute retention times are longer than in a production part.
  The SS, FF, SF, and FS cards are derived from the typical card by the `vth0`, `u0`,
  and `tox` shifts declared in `code/configs/dram_1t1c_45nm_lp.yaml`.

## Setup

```bash
cd code
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/00_setup_environment.py            # PTM model cards and, if none is installed, NGSpice 46
```

An existing NGSpice installation can be named with `DRAMDT_NGSPICE_EXE` and
`DRAMDT_NGSPICE_DLL`.

## Pipeline

The framework runs as a sequence of stages in `code/scripts/`:

```
01_validate_spice → 02_generate_dataset → 03_assist_study → 04_train_surrogates
   → 05_optimize → 06_explain → 07_robustness → 08_statistics → 09_figures_tables
```

`python scripts/run_all.py` runs them in order, together with the setup (00) and
the report (10); `--from` and `--to` select a range. The stages write to
`code/data/`, `code/results/`, and `code/models/`. NGSpice is needed by the
simulation stages 01–03 and by the SPICE checks of stages 05 and 07; to start from
the released dataset, copy `dataset/main_processed.parquet` to
`code/data/processed/`. Configuration lives in `code/configs/` (base, technology,
surrogate, optimization); no DRAM constant is hard-coded. All randomness derives from the master seed 20260723 through a pure
`(seed, label, index)` hash, so results do not depend on the number of worker
processes or on completion order.

## Analyses reported in the paper

The scripts in `reanalysis/` and `revision_R1/` are run from their own folder, for
example `cd revision_R1 && python exp1_cnode.py`. They find `code/src`, `dataset/`,
`results/`, `tables/`, `models/`, and `manifests/` through `repo_paths.py`; set
`DRAM_REPO_ROOT` to use another checkout. Their outputs are stored in `data/`, so
every number can be checked without re-running NGSpice. Table and section numbers
below refer to the paper and its supplementary material (S).

### `reanalysis/`

| Script | What it does | Outputs (`data/`) | Paper |
|---|---|---|---|
| `rerun_analyses.py` | GMIN floor study of the leakage replica; transient validation of 30 long-retention designs (1.1–24 s); Pelgrom-mismatch yield at 125 °C and SS (1,000 NGSpice trials for each of 4 designs); retention-feasibility classifier | `gmin_*`, `leakage_curves_by_gmin.csv`, `retention_validation_*`, `mismatch_*`, `feasibility_summary.json` | Table I, Tables S4, S11, S17 |
| `table_values.py` | Collects the values quoted in the tables (twin accuracy, optimizer comparison, representative designs, verification, robustness) | `table_values.json` | — |

### `revision_R1/`

| Script | What it does | Outputs (`data/`) | Paper |
|---|---|---|---|
| `r1_lib.py` | Shared library: deck variants (GMIN, linear and Poole–Frenkel dielectric, body bias, channel length, node), C_par extraction by a triangular probe ramp, quasi-static retention with C_node(V), parallel NGSpice runner | — | — |
| `exp1_cnode.py` | C_node(V) = C_s + C_par(V) on the 230 validation designs, 3,000 random designs, and the designs nearest the 128-ms and failure boundaries (direct transients) | `exp1a_*`, `exp1b_*`, `exp1c_*`, `exp1_summary.json` | Sec. III-B, Table I, Sec. S4, Table S6 |
| `exp1d_resolution.py` | 51- vs 401-point sweep and linear vs log-linear interpolation | `exp1d_*` | Table I, Table S5 |
| `exp1e_pareto_refined.py` | The 12 verified designs at the four conditions, simulated with the model card of each corner and evaluated with C_node(V) and the 401-point sweep (input to `verify_fix.py`) | `exp1e_*` | Table IV, Table S14 |
| `verify_fix.py` | SPICE verification of the 12 selected designs with the model card of each corner | `verification_corrected.*` | Table IV, Table S14 |
| `exp2_shunts.py` | GMIN × dielectric grid (reference design), 800 random designs × 5 leakage settings, the 12 designs, transient validation per setting | `exp2a_*` … `exp2d_*`, `exp2_summary.json` | Sec. III-C, Table II, Sec. S5 |
| `exp2e_validation401.py` | Transient validation per leakage setting with the refined evaluation | `exp2e_*` | Table II, Table S8 |
| `exp3_device.py` | Body bias −0.3/−0.6 V, threefold channel length, both, 32- and 22-nm cards: random-design validation and reference-design leakage | `exp3a_*`, `exp3b_*`, `exp3_summary.json` | Table II, Sec. S6 |
| `exp3c_pareto_device.py` | The 12 designs under each device variant and leakage law | `exp3c_*` | Table II, Table S9 |
| `exp4_active.py` | Four rounds of NSGA-II on the twin, SPICE verification of 20 spread and 20 near-constraint designs per round, and twin fine-tuning with replay | `exp4_*`, `digital_twin_r1_refined.joblib` | Sec. V-D, Table S15 |
| `exp5_array.py` | Eight-segment distributed bitline (R_BL = 0, 2, 10 kΩ) with coupling η = 0, 0.1, 0.25 to oppositely swinging neighbors | `exp5_*` | Sec. VI, Sec. S14 |
| `exp5_fix.py` | Re-simulates array decks that returned no result and rebuilds the summary | `exp5_*` | Table S20 |
| `analyze_r1.py` | Collects the summaries | `r1_numbers.json` | — |
| `gen_supp_tables.py` | Writes the supplementary tables from `data/` | `supplementary_tables/` | Tables S5–S9, S15, S20 |
| `make_figures_r1.py` | Figures of the paper and the supplementary material | `figures/` | Figs. 2–4, supplementary figures |

Run order:

```bash
cd revision_R1
python exp1_cnode.py && python exp1d_resolution.py && python exp1e_pareto_refined.py
python verify_fix.py
python exp2_shunts.py && python exp2e_validation401.py
python exp3_device.py && python exp3c_pareto_device.py
python exp4_active.py
python exp5_array.py && python exp5_fix.py
python analyze_r1.py && python gen_supp_tables.py && python make_figures_r1.py
```

The `exp*` scripts and the waveform panels of `make_figures_r1.py` call NGSpice;
`analyze_r1.py` and `gen_supp_tables.py` need only `data/`. The parallel runner uses
18 worker processes (`r1_lib.run_parallel(workers=...)`), and the seeds are fixed in
each script, so reruns reproduce the saved outputs. One array deck (best-power design,
85 °C, SS, without bitline resistance or coupling) does not converge in NGSpice; it is
excluded from the statistics, and no value is substituted.

## How to cite

Please cite the paper and this repository. `CITATION.cff` holds the citation, which
GitHub shows under **Cite this repository**.

## License

MIT (see `LICENSE`).
