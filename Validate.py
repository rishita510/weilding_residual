"""Validation of the finite-difference solver (Step 4).

Checks
1. Energy balance: constant properties, no losses -> stored energy == input energy.
2. Rosenthal agreement: constant properties, no losses -> FD curve ~ Rosenthal curve.
3. Grid refinement: peak temperature at dx = 1 mm vs dx = 0.5 mm.
4. Physics trend: with real (T-dependent, lossy) model the FD solution departs from
   Rosenthal -- this gap is what the ML residual model must learn.

Run:  python -m sim.validate
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from physics.rosenthal import rosenthal_thin_plate, peak_temperature_estimate
from sim.fd_solver import simulate


def main(fig_path="results/figures/validation.png"):
    q, v, d = 0.8 * 24.0 * 180.0, 5.0e-3, 6.0e-3     # 3456 W, 5 mm/s, 6 mm
    print(f"Test case: q = {q:.0f} W, v = {v*1e3:.1f} mm/s, d = {d*1e3:.1f} mm "
          f"(heat input {q/v/1e3:.0f} kJ/m)")

    t0 = time.time()
    T_ideal, info = simulate(q, v, d, const_props=True, losses=False, return_field_energy=True)
    print(f"ideal FD run: {info['n_steps']} steps, dt = {info['dt']*1e3:.1f} ms, {time.time()-t0:.1f} s")

    # --- 1. energy balance
    e_err = abs(info["energy_stored"] - info["energy_in"]) / info["energy_in"]
    print(f"[1] energy balance: input {info['energy_in']/1e3:.1f} kJ, stored "
          f"{info['energy_stored']/1e3:.1f} kJ, relative error {e_err*100:.3f} %")

    # --- 2. agreement with Rosenthal in the ideal limit
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    worst_peak = 0.0
    for j, yp in enumerate(cfg.PROBE_Y):
        T_ros = rosenthal_thin_plate(cfg.TAU, q, v, d, yp)
        T_fd = T_ideal[j]
        peak_fd, peak_ros = T_fd.max() - cfg.T_AMBIENT, T_ros.max() - cfg.T_AMBIENT
        rel = abs(peak_fd - peak_ros) / peak_ros
        worst_peak = max(worst_peak, rel)
        rmse = np.sqrt(np.mean((T_fd - T_ros) ** 2))
        print(f"[2] y = {yp*1e3:4.1f} mm: peak FD {peak_fd+20:7.1f} C, Rosenthal {peak_ros+20:7.1f} C "
              f"({rel*100:4.1f} % diff), curve RMSE {rmse:6.1f} K")
        axes[0].plot(cfg.TAU, T_ros, "--", lw=1.2)
        axes[0].plot(cfg.TAU, T_fd, lw=1.2, label=f"y={yp*1e3:.1f} mm")
    axes[0].set(xlabel="time relative to source passing [s]", ylabel="T [C]",
                title="Ideal limit: FD (solid) vs Rosenthal (dashed)")
    axes[0].legend()
    print(f"    analytic peak estimate at y=5 mm: "
          f"{peak_temperature_estimate(q, v, d, 0.005):.0f} C")

    # --- 3. grid refinement
    t0 = time.time()
    T_fine, _ = simulate(q, v, d, dx=0.5e-3, const_props=True, losses=False)
    print(f"[3] grid refinement (dx 1.0 -> 0.5 mm, {time.time()-t0:.0f} s):")
    for j, yp in enumerate(cfg.PROBE_Y):
        pc, pf = T_ideal[j].max(), T_fine[j].max()
        print(f"    y = {yp*1e3:4.1f} mm: peak {pc:7.1f} C -> {pf:7.1f} C "
              f"({abs(pc-pf)/(pf-20)*100:.2f} % of rise)")

    # --- 4. realistic model vs Rosenthal
    T_real, _ = simulate(q, v, d)
    print("[4] realistic FD (T-dependent props + surface losses) vs Rosenthal:")
    for j, yp in enumerate(cfg.PROBE_Y):
        T_ros = rosenthal_thin_plate(cfg.TAU, q, v, d, yp)
        print(f"    y = {yp*1e3:4.1f} mm: peak FD {T_real[j].max():7.1f} C vs Rosenthal "
              f"{T_ros.max():7.1f} C, curve RMSE {np.sqrt(np.mean((T_real[j]-T_ros)**2)):6.1f} K")
        axes[1].plot(cfg.TAU, T_ros, "--", lw=1.2)
        axes[1].plot(cfg.TAU, T_real[j], lw=1.2, label=f"y={yp*1e3:.1f} mm")
    axes[1].set(xlabel="time relative to source passing [s]", ylabel="T [C]",
                title="Realistic FD (solid) vs Rosenthal (dashed)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    print(f"saved {fig_path}")
    return e_err, worst_peak


if __name__ == "__main__":
    main()