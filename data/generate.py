"""Dataset generation (Step 5).

1. Latin-hypercube sample welding parameters (current, voltage, efficiency,
   travel speed, plate thickness).
2. For every sample run the finite-difference "ground truth" solver and the
   Rosenthal model; record temperature histories at the probe distances.
3. Save everything to one .npz (+ a human-readable runs.csv).

The script is RESUMABLE: results are checkpointed every few runs, so you can
stop it and run it again to continue.

Usage:
    python -m data.generate --n-runs 300
    python -m data.generate --n-runs 300 --max-seconds 250   # run in slices
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

import config as cfg
from physics.rosenthal import rosenthal_thin_plate
from sim.fd_solver import simulate

OUT_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def heat_per_thickness(params):
    """Heat input per length per thickness, E/d [kJ/m per mm]."""
    I, V, eta, v_mm, d_mm = params.T
    return (eta * V * I) / (v_mm * 1e-3) / 1e3 / d_mm


def sample_parameters(n_runs, seed=cfg.SEED, oversample=10):
    """Latin hypercube pool, filtered to the physical validity window."""
    sampler = qmc.LatinHypercube(d=len(cfg.PARAM_ORDER), seed=seed)
    u = sampler.random(n_runs * oversample)
    lo = np.array([cfg.PARAM_RANGES[k][0] for k in cfg.PARAM_ORDER])
    hi = np.array([cfg.PARAM_RANGES[k][1] for k in cfg.PARAM_ORDER])
    pool = lo + u * (hi - lo)
    e = heat_per_thickness(pool)
    keep = (e >= cfg.HEAT_PER_THICKNESS_WINDOW[0]) & (e <= cfg.HEAT_PER_THICKNESS_WINDOW[1])
    pool = pool[keep]
    if len(pool) < n_runs:
        raise RuntimeError(f"only {len(pool)} valid samples; increase oversample")
    return pool[:n_runs]


def run_one(params):
    I, V, eta, v_mm, d_mm = params
    power = eta * V * I
    v, d = v_mm * 1e-3, d_mm * 1e-3
    T_fd, _ = simulate(power, v, d)
    T_ros = np.vstack([rosenthal_thin_plate(cfg.TAU, power, v, d, yp) for yp in cfg.PROBE_Y])
    return T_fd, T_ros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs", type=int, default=300)
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop after this wall time (resume later)")
    ap.add_argument("--name", default="welding_dataset")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt = os.path.join(OUT_DIR, f"{args.name}_checkpoint.npz")
    final = os.path.join(OUT_DIR, f"{args.name}.npz")

    params = sample_parameters(args.n_runs)
    n_probe, n_t = len(cfg.PROBE_Y), len(cfg.TAU)
    T_fd = np.full((args.n_runs, n_probe, n_t), np.nan, dtype=np.float32)
    T_ros = np.full_like(T_fd, np.nan)
    done = 0
    if os.path.exists(ckpt):
        c = np.load(ckpt)
        if c["params"].shape == params.shape and np.allclose(c["params"], params):
            done = int(c["done"])
            T_fd[:done], T_ros[:done] = c["T_fd"][:done], c["T_ros"][:done]
            print(f"resuming from run {done}/{args.n_runs}")

    t_start = time.time()
    for i in range(done, args.n_runs):
        T_fd[i], T_ros[i] = run_one(params[i])
        done = i + 1
        if done % 10 == 0 or done == args.n_runs:
            np.savez(ckpt, params=params, T_fd=T_fd, T_ros=T_ros, done=done)
            el = time.time() - t_start
            print(f"  {done}/{args.n_runs} runs ({el:.0f} s this session)", flush=True)
        if time.time() - t_start > args.max_seconds and done < args.n_runs:
            np.savez(ckpt, params=params, T_fd=T_fd, T_ros=T_ros, done=done)
            print(f"time budget reached at {done}/{args.n_runs}; rerun the same command to continue")
            return

    power = params[:, 2] * params[:, 1] * params[:, 0]
    speed_m_s = params[:, 3] * 1e-3
    heat_input_kJ_m = power / speed_m_s / 1e3
    np.savez(final, params=params, param_names=np.array(cfg.PARAM_ORDER), power_W=power,
             heat_input_kJ_per_m=heat_input_kJ_m, probe_y_mm=np.array(cfg.PROBE_Y) * 1e3,
             tau=cfg.TAU, T_fd=T_fd, T_ros=T_ros)
    df = pd.DataFrame(params, columns=cfg.PARAM_ORDER)
    df["power_W"], df["heat_input_kJ_per_m"] = power, heat_input_kJ_m
    df["peak_fd_C_y5mm"] = T_fd[:, 0].max(axis=1)
    df["peak_rosenthal_C_y5mm"] = T_ros[:, 0].max(axis=1)
    df.to_csv(os.path.join(OUT_DIR, f"{args.name}_runs.csv"), index=False)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"saved {final}  ({args.n_runs} runs x {n_probe} probes x {n_t} time points)")


if __name__ == "__main__":
    main()