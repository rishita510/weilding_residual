"""Run the full comparison (Steps 6-8).

Models
  B  Rosenthal alone (baseline, no training)
  A  pure ML: features -> temperature curve
  C  Rosenthal + ML: features -> residual (FD - Rosenthal), added to Rosenthal

Splits are made BY RUN (welding condition), never by curve, so no condition leaks
between train and test:
  extrapolation test : the EXTRAP_FRACTION runs with the highest heat input per thickness
  interpolation test : random INTERP_FRACTION of the remaining runs
  validation         : random VAL_FRACTION (early stopping only)
  train              : everything else (sub-sampled for the learning-curve study)

Usage:
    python -m evaluation.run_experiments
    python -m evaluation.run_experiments --seeds 5 --sizes 10 20 40 80
"""
import argparse
import os

import numpy as np
import pandas as pd

import config as cfg
from data.generate import heat_per_thickness
from evaluation import plots
from evaluation.metrics import evaluate, per_curve_rmse
from models.nets import CurveRegressor

DATA = os.path.join("data", "datasets", "welding_dataset.npz")
OUT = "results"


def load():
    d = np.load(DATA)
    params, T_fd, T_ros = d["params"], d["T_fd"].astype(float), d["T_ros"].astype(float)
    n_runs, n_probe, n_t = T_fd.shape
    run_idx = np.repeat(np.arange(n_runs), n_probe)
    X = np.column_stack([
        d["power_W"][run_idx] / 1e3,       # power [kW]
        params[run_idx, 3],                # travel speed [mm/s]
        params[run_idx, 4],                # thickness [mm]
        np.tile(d["probe_y_mm"], n_runs),  # probe distance [mm]
    ])
    return params, X, T_fd.reshape(-1, n_t), T_ros.reshape(-1, n_t), run_idx, d["tau"]


# def make_splits(params, seed=cfg.SEED):
#     n = len(params)
#     order = np.argsort(heat_per_thickness(params))
#     n_ex = int(round(cfg.EXTRAP_FRACTION * n))
#     extrap, rest = order[-n_ex:], order[:-n_ex]
#     rng = np.random.default_rng(seed)
#     rest = rng.permutation(rest)
#     n_int, n_val = int(round(cfg.INTERP_FRACTION * n)), int(round(cfg.VAL_FRACTION * n))
#     return {"extrapolation": extrap, "interpolation": rest[:n_int],
#             "val": rest[n_int:n_int + n_val], "train": rest[n_int + n_val:]}

def make_splits(params, seed=cfg.SEED):
    n = len(params)
    e = heat_per_thickness(params)
    extrap = np.flatnonzero(e > cfg.EXTRAP_THRESHOLD)
    rest = np.flatnonzero(e <= cfg.EXTRAP_THRESHOLD)
    rng = np.random.default_rng(seed)
    rest = rng.permutation(rest)
    n_int, n_val = int(round(cfg.INTERP_FRACTION * n)), int(round(cfg.VAL_FRACTION * n))
    return {"extrapolation": extrap, "interpolation": rest[:n_int],
            "val": rest[n_int:n_int + n_val], "train": rest[n_int + n_val:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="*", default=[10, 20, 40, 80])
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    params, X, Y_fd, Y_ros, run_idx, tau = load()
    sp = make_splits(params)
    rows_of = lambda runs: np.flatnonzero(np.isin(run_idx, runs))
    te = {k: rows_of(sp[k]) for k in ["interpolation", "extrapolation"]}
    va = rows_of(sp["val"])
    T0 = cfg.T_AMBIENT
    print(f"runs: train {len(sp['train'])}, val {len(sp['val'])}, "
          f"interp-test {len(sp['interpolation'])}, extrap-test {len(sp['extrapolation'])}")

    sizes = sorted({s for s in args.sizes if s < len(sp["train"])} | {len(sp["train"])})
    records, final_preds = [], {}

    # ---- B: Rosenthal baseline (no training)
    for name, rows in te.items():
        m = evaluate(Y_fd[rows], Y_ros[rows], tau)
        records.append(dict(model="B_rosenthal", n_train_runs=0, seed=-1, test_set=name, **m))

    # ---- A and C
    for n_tr in sizes:
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            runs = rng.permutation(sp["train"])[:n_tr]
            tr = rows_of(runs)
            # A: pure ML on (T - T0)
            A = CurveRegressor(seed=seed).fit(X[tr], Y_fd[tr] - T0, X[va], Y_fd[va] - T0)
            # C: ML on residual (FD - Rosenthal)
            C = CurveRegressor(seed=seed).fit(X[tr], Y_fd[tr] - Y_ros[tr], X[va], Y_fd[va] - Y_ros[va])
            for name, rows in te.items():
                pa = A.predict(X[rows]) + T0
                pc = Y_ros[rows] + C.predict(X[rows])
                for mname, pred in [("A_pure_ML", pa), ("C_residual", pc)]:
                    records.append(dict(model=mname, n_train_runs=n_tr, seed=seed, test_set=name,
                                        **evaluate(Y_fd[rows], pred, tau)))
                if n_tr == sizes[-1] and seed == 0:
                    final_preds[name] = (pa, pc)
            print(f"  n_train={n_tr:4d} seed={seed}: epochs A/C = {A.epochs_run}/{C.epochs_run}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT, "metrics_long.csv"), index=False)

    # ---- summary table at full training size
    full = df[(df["n_train_runs"] == sizes[-1]) | (df["model"] == "B_rosenthal")]
    cols = ["rmse", "peak_mae", "t85_mae", "t53_mae"]
    summ = full.groupby(["test_set", "model"])[cols].agg(["mean", "std"]).round(2)
    summ.to_csv(os.path.join(OUT, "summary_full_training.csv"))
    print("\n=== Summary at full training size (mean/std over seeds) ===")
    print(summ.to_string())

    # ---- small-data table
    small = df[(df["n_train_runs"] == sizes[0]) | (df["model"] == "B_rosenthal")]
    print(f"\n=== Summary with only {sizes[0]} training simulations ===")
    print(small.groupby(["test_set", "model"])[cols].mean().round(2).to_string())

    # ---- figures
    plots.learning_curves(df, os.path.join(OUT, "figures", "learning_curve_rmse.png"))
    plots.learning_curves(df, os.path.join(OUT, "figures", "learning_curve_peak.png"),
                          metric="peak_mae", ylabel="peak temperature error [K]")

    name = "extrapolation"
    rows = te[name]
    pa, pc = final_preds[name]
    err_c = per_curve_rmse(Y_fd[rows], pc)
    order = np.argsort(err_c)
    picks = [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])]
    cases = []
    for label, i in picks:
        r = rows[i]
        cases.append(dict(
            title=f"{label} (C RMSE {err_c[i]:.0f} K)\nq={X[r,0]:.1f} kW v={X[r,1]:.1f} mm/s d={X[r,2]:.1f} mm y={X[r,3]:.1f} mm",
            true=Y_fd[r], rosenthal=Y_ros[r], pure_ml=pa[i], residual=pc[i]))
    plots.overlays(tau, cases, os.path.join(OUT, "figures", "overlay_extrapolation.png"))
    print(f"\nsaved metrics and figures to {OUT}/")


if __name__ == "__main__":
    main()