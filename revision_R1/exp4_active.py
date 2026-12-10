"""R1 experiment 4 -- iterative SPICE verification and twin retraining.

Four rounds k = 0..3:
  1. Optimize with the current twin (NSGA-II, the paper's budget: population 100,
     15 generations, worst case over the four conditions), five seeds, pooled.
  2. Select 40 twin-feasible nondominated designs: 20 spread over the front
     (farthest-point sampling in normalized objective space) and 20 with the
     smallest predicted constraint slack (closest to a constraint boundary).
  3. Simulate them in NGSpice at the four conditions.  The twin's error on this
     batch is *prospective*: the batch has not been used for training.
  4. Add the batch to a SPICE-in-the-loop set and fine-tune every response
     network on it together with a replay sample of the original training data.
Reported per round: per-point errors (as Table V), false-feasible rate, Pareto
precision of the twin front on the batch, and the original test-split R^2 (to
show that refinement near the front does not degrade the global fit).
"""
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_lib as L                                                    # noqa: E402

from dramdt.config import load_config                                 # noqa: E402
from dramdt.digital_twin.twin import DigitalTwin                      # noqa: E402
from dramdt.optimization.problem import DramDesignProblem             # noqa: E402

from pymoo.config import Config as PymooConfig                       # noqa: E402
PymooConfig.warnings["not_compiled"] = False
from pymoo.algorithms.moo.nsga2 import NSGA2                          # noqa: E402
from pymoo.operators.crossover.sbx import SBX                         # noqa: E402
from pymoo.operators.mutation.pm import PM                            # noqa: E402
from pymoo.optimize import minimize                                   # noqa: E402
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting  # noqa: E402

SEED = 20261213
ROUNDS = 4
N_SEEDS = 5
BATCH_SPREAD, BATCH_EDGE = 20, 20
CONDS = [(27.0, "TT"), (85.0, "SS"), (125.0, "SS"), (85.0, "FF")]
TARGETS = {"log10_retention_time_s": "ret", "read_delay_ns": "delay", "log10_total_power_nw": "power",
           "read_margin_mv": "margin", "write_efficiency": "weff", "energy_per_access_fj": "energy"}
OBJ = ["retention_time_s", "read_delay_ns", "total_power_nw", "read_margin_mv"]
SIGN = {"retention_time_s": -1, "read_delay_ns": 1, "total_power_nw": 1, "read_margin_mv": -1}


def optimize(problem, seed):
    alg = NSGA2(pop_size=100, crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20), eliminate_duplicates=True)
    res = minimize(problem.build(), alg, ("n_gen", 15), seed=int(seed), verbose=False)
    pop = res.pop
    return pop.get("X"), pop.get("F"), pop.get("G")


def farthest_point(F, k, rng):
    F = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
    chosen = [int(rng.integers(len(F)))]
    d = np.linalg.norm(F - F[chosen[0]], axis=1)
    while len(chosen) < min(k, len(F)):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(F - F[j], axis=1))
    return chosen


def spice_batch(designs: pd.DataFrame, rnd: int) -> pd.DataFrame:
    tasks = []
    for i, r in designs.iterrows():
        for T, c in CONDS:
            tasks.append({"design": {k: float(r[k]) for k in L.DESIGN_VARS}, "temperature_c": T, "corner": c,
                          "variant": vars(L.Variant()), "sample_id": int(i), "tag": f"r{rnd}"})
    return L.run_parallel(tasks, label=f"round {rnd} SPICE")


def worst_case(frame: pd.DataFrame, key="sample_id") -> pd.DataFrame:
    g = frame.groupby(key)
    wc = pd.DataFrame({
        "retention_time_s": g["retention_time_s"].min(), "read_delay_ns": g["read_delay_ns"].max(),
        "total_power_nw": g["total_power_nw"].max(), "read_margin_mv": g["read_margin_mv"].min(),
        "write_efficiency": g["write_efficiency"].min()})
    return wc


def nd_mask(Fmin: np.ndarray) -> np.ndarray:
    fronts = NonDominatedSorting().do(Fmin, only_non_dominated_front=True)
    m = np.zeros(len(Fmin), bool)
    m[fronts] = True
    return m


def to_min(wc: pd.DataFrame) -> np.ndarray:
    F = np.column_stack([SIGN[o] * (np.log10(wc[o].clip(lower=1e-12)) if o in ("retention_time_s", "total_power_nw")
                                    else wc[o]) for o in OBJ])
    return F


def finetune(twin: DigitalTwin, replay_X: pd.DataFrame, replay_y: pd.DataFrame, loop_X: pd.DataFrame,
             loop_y: pd.DataFrame, seed: int, epochs=40, repeat=25):
    rng = np.random.default_rng(seed)
    for tgt, sur in twin.models.items():
        pre, mlp = sur.pipeline.named_steps["pre"], sur.pipeline.named_steps["model"]
        mlp.set_params(early_stopping=False, learning_rate_init=2e-4, warm_start=True)
        if hasattr(mlp, "_optimizer"):          # partial_fit would keep the original Adam state and step size
            del mlp._optimizer
        if getattr(mlp, "best_loss_", None) is None:   # trained with early stopping: no training-loss record
            mlp.best_loss_ = np.inf
        mlp._no_improvement_count = 0
        yl = loop_y[tgt].to_numpy(float)
        ok = np.isfinite(yl)
        Xl = pre.transform(loop_X.loc[ok, sur.features])
        yl = yl[ok]
        yr = replay_y[tgt].to_numpy(float)
        okr = np.isfinite(yr)
        Xr = pre.transform(replay_X.loc[okr, sur.features])
        yr = yr[okr]
        X = np.vstack([Xr] + [Xl] * repeat)
        y = np.concatenate([yr] + [yl] * repeat)
        for _ in range(epochs):
            p = rng.permutation(len(y))
            mlp.partial_fit(X[p], y[p])


def test_r2(twin, Xte, yte):
    from sklearn.metrics import r2_score
    out = {}
    for tgt, sur in twin.models.items():
        y = yte[tgt].to_numpy(float)
        ok = np.isfinite(y)
        out[tgt] = float(r2_score(y[ok], sur.predict(Xte.loc[ok])))
    return out


def main():
    cfg = load_config("dram_1t1c_45nm_lp.yaml", "surrogate.yaml", "optimization.yaml")
    twin = DigitalTwin.load(L.MODELS / "digital_twin_main.joblib", strict=False)
    rng = np.random.default_rng(SEED)

    df = L.campaign()
    feats = sorted({f for s in twin.models.values() for f in s.features})
    dev = df[df["split"].isin(["train", "val"])]
    test = df[df["split"] == "test"]
    replay = dev.sample(n=12000, random_state=SEED)
    tcols = list(TARGETS)
    Xrep, yrep = replay[feats].copy(), replay[tcols].copy()
    Xte, yte = test[feats].copy(), test[tcols].copy()
    loop_rows = []
    summary = {"rounds": []}
    all_batches = []

    for rnd in range(ROUNDS):
        t0 = time.perf_counter()
        problem = DramDesignProblem(cfg, twin)
        Xs, Fs, Gs = [], [], []
        for s in range(N_SEEDS):
            X, F, G = optimize(problem, SEED + 100 * rnd + s)
            Xs.append(X), Fs.append(F), Gs.append(G)
        X, F, G = np.vstack(Xs), np.vstack(Fs), np.vstack(Gs)
        feas = (G <= 0).all(1)
        X, F, G = X[feas], F[feas], G[feas]
        nd = nd_mask(F)
        X, F, G = X[nd], F[nd], G[nd]
        # deduplicate
        _, uniq = np.unique(np.round(X, 6), axis=0, return_index=True)
        X, F, G = X[uniq], F[uniq], G[uniq]
        L.log(f"round {rnd}: pooled twin front {len(X)} designs ({time.perf_counter() - t0:.0f} s)")
        # objectives as optimized: (-t_ret, delay, power, -margin); spread in log space
        Fn = F.copy()
        Fn[:, 0] = -np.log10(np.clip(-F[:, 0], 1e-12, None))
        Fn[:, 2] = np.log10(np.clip(F[:, 2], 1e-12, None))
        spread = farthest_point(Fn, BATCH_SPREAD, rng)
        slack = (-G / 1.0).min(1)                    # normalized constraint slack (>= 0 when feasible)
        rest = [i for i in np.argsort(slack) if i not in spread]
        edge = rest[:BATCH_EDGE]
        pick = list(spread) + list(edge)
        batch = pd.DataFrame(X[pick], columns=problem.var_names)
        batch["selected_as"] = ["spread"] * len(spread) + ["near-constraint"] * len(edge)
        batch["round"] = rnd
        batch["design_id"] = np.arange(len(batch)) + 1000 * rnd
        batch = batch.set_index("design_id")

        # twin predictions per condition, then SPICE at the same points
        rows = []
        for did, r in batch.iterrows():
            for T, c in CONDS:
                d = {k: float(r[k]) for k in L.DESIGN_VARS}
                d.update({"temperature_c": T, "corner": c, "design_id": did})
                rows.append(d)
        pred = twin.predict(rows).frame
        pred["design_id"] = [r["design_id"] for r in rows]
        sp = spice_batch(batch, rnd).rename(columns={"sample_id": "design_id"})
        m = sp.merge(pred[["design_id", "temperature_c", "corner"] + OBJ + ["write_efficiency"]],
                     on=["design_id", "temperature_c", "corner"], suffixes=("", "_twin"))
        m["round"] = rnd
        m = m.merge(batch[["selected_as"]], left_on="design_id", right_index=True)
        all_batches.append(m)

        # prospective errors at design-condition points
        err = {}
        for o in OBJ:
            a, b = m[o + "_twin"].to_numpy(float), m[o].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
            e = np.abs(a[ok] - b[ok]) / np.abs(b[ok]) * 100
            err[o] = {"median_pct": float(np.median(e)), "p90_pct": float(np.percentile(e, 90)), "n": int(ok.sum())}
            for grp in ("spread", "near-constraint"):
                g = (m["selected_as"] == grp).to_numpy() & ok
                eg = np.abs(a[g] - b[g]) / np.abs(b[g]) * 100
                err[o][f"median_pct_{grp}"] = float(np.median(eg)) if g.any() else float("nan")
        # feasibility under SPICE (all four conditions)
        spf = (m["read_success"].astype(bool) & m["write_success"].astype(bool)
               & (m["read_margin_mv"] >= 25) & (m["read_delay_ns"] <= 30) & (m["write_efficiency"] >= 0.85))
        feas_design = spf.groupby(m["design_id"]).all()
        # Pareto precision on the batch: twin-nondominated designs that SPICE also leaves nondominated
        wc_s = worst_case(m, key="design_id")
        wc_t = worst_case(m.drop(columns=OBJ + ["write_efficiency"]).rename(
            columns={o + "_twin": o for o in OBJ + ["write_efficiency"]}), key="design_id")
        ok_ids = wc_s.index[np.isfinite(to_min(wc_s)).all(1)]
        Fs_ = to_min(wc_s.loc[ok_ids])
        Ft_ = to_min(wc_t.loc[ok_ids])
        nds, ndt = nd_mask(Fs_), nd_mask(Ft_)
        prec = float((nds & ndt).sum() / max(ndt.sum(), 1))
        from scipy.stats import kendalltau
        taus = {o: float(kendalltau(wc_t.loc[ok_ids, o], wc_s.loc[ok_ids, o])[0]) for o in OBJ}
        r2 = test_r2(twin, Xte, yte)
        rec = {"round": rnd, "front_size": int(len(X)), "batch": int(len(batch)), "errors": err,
               "spice_feasible_designs_pct": float(100 * feas_design.mean()),
               "pareto_precision": prec, "n_twin_nd": int(ndt.sum()), "n_spice_nd": int(nds.sum()),
               "kendall_tau_worst_case": taus, "test_r2_before_update": r2,
               "n_loop_points_before_update": int(sum(len(x) for x in loop_rows))}
        summary["rounds"].append(rec)
        L.log(json.dumps(rec))

        # add to the loop set and fine-tune
        mm = m.drop(columns=[c for c in L.DESIGN_VARS if c in m.columns]).merge(
            batch[L.DESIGN_VARS], left_on="design_id", right_index=True)
        mm["log10_retention_time_s"] = np.log10(mm["retention_time_s"].clip(lower=1e-12))
        mm["log10_total_power_nw"] = np.log10(mm["total_power_nw"].clip(lower=1e-12))
        loop_rows.append(mm)
        loop = pd.concat(loop_rows, ignore_index=True)
        designs = loop[L.DESIGN_VARS + ["temperature_c", "corner"]].to_dict(orient="records")
        loopX = twin.prepare(designs)
        if rnd < ROUNDS - 1:
            finetune(twin, Xrep, yrep, loopX, loop[tcols], SEED + rnd)
    out = pd.concat(all_batches, ignore_index=True)
    out.to_csv(L.DATA / "exp4_active_learning_points.csv", index=False)
    summary["test_r2_final"] = test_r2(twin, Xte, yte)
    (L.DATA / "exp4_summary.json").write_text(json.dumps(summary, indent=2))
    twin.save(L.DATA / "digital_twin_r1_refined.joblib")
    L.log("done")


if __name__ == "__main__":
    main()

