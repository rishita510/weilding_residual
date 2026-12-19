"""2-D transient finite-difference "ground truth" for a moving arc heat source.

Governs a thin plate (through-thickness uniform temperature) on a half-domain
(y >= 0, symmetry plane at y = 0):

    rho c(T) dT/dt = div( k(T) grad T ) + q_src(x, y, t) - 2 h_eff(T) (T - T0) / d

q_src : Gaussian power density, total power eta*V*I spread over thickness d
h_eff : convection + linearised radiation, applied on both plate faces
k(T), c(T) : temperature dependent (see config.py)

Explicit Euler in time, conservative 5-point scheme in space, adiabatic outer
boundaries (grid is cell-centred in y, so the y=0 symmetry plane is exact). dt is set from the explicit stability limit at the lowest
temperature (where diffusivity is largest).
"""
import numpy as np

import config as cfg


def _grid(dx):
    nx = int(round(cfg.LX / dx)) + 1
    ny = int(round(cfg.LY_HALF / dx)) + 1
    x = np.arange(nx) * dx
    y = (np.arange(ny) + 0.5) * dx          # cell-centred: symmetry plane y=0 is a cell face
    return nx, ny, x, y


def simulate(power_W, speed_m_s, thickness_m, dx=cfg.DX_DEFAULT,
             const_props=False, losses=True, return_field_energy=False):
    """Run one weld simulation; return temperature histories at probe points.

    Returns
    -------
    T_probe : (n_probe, len(cfg.TAU)) array, temperature [C] at cfg.PROBE_Y,
              expressed on the common tau grid.
    info    : dict with diagnostics (steps, dt, energy balance if requested).
    """
    nx, ny, x, y = _grid(dx)
    d = thickness_m
    sigma = cfg.SIGMA_SOURCE
    T0 = cfg.T_AMBIENT

    if const_props:
        k_fun = lambda T: np.full_like(T, cfg.K_REF)
        c_fun = lambda T: np.full_like(T, cfg.C_REF)
    else:
        k_fun, c_fun = cfg.k_of_T, cfg.c_of_T

    alpha_max = cfg.K0 / (cfg.RHO * cfg.C0) if not const_props else cfg.ALPHA_REF
    dt = cfg.DT_SAFETY * dx**2 / (4.0 * alpha_max)

    t_pass = (cfg.X_PROBE - cfg.X_START) / speed_m_s
    t_end = t_pass + cfg.TAU_MAX
    n_steps = int(np.ceil(t_end / dt))

    ix_probe = int(round(cfg.X_PROBE / dx))
    # probe lies on a cell face (y = j*dx): average the two neighbouring cell centres
    iy_lo = [int(round(yp / dx)) - 1 for yp in cfg.PROBE_Y]
    iy_hi = [i + 1 for i in iy_lo]

    T = np.full((ny, nx), T0)
    rec = np.zeros((n_steps + 1, len(iy_lo)))
    rec[0] = T0
    t_rec = np.arange(n_steps + 1) * dt

    gy = np.exp(-(y**2) / (2 * sigma**2))                  # (ny,)
    peak_density = (power_W / d) / (2 * np.pi * sigma**2)   # W/m^3
    energy_in = 0.0
    inv_dx2 = 1.0 / dx**2

    for n in range(n_steps):
        t = n * dt
        xs = cfg.X_START + speed_m_s * t
        on = xs <= cfg.X_STOP

        k = k_fun(T)
        kfx = 0.5 * (k[:, 1:] + k[:, :-1])
        kfy = 0.5 * (k[1:, :] + k[:-1, :])
        Fx = kfx * (T[:, 1:] - T[:, :-1])
        Fy = kfy * (T[1:, :] - T[:-1, :])
        div = np.zeros_like(T)
        div[:, :-1] += Fx
        div[:, 1:] -= Fx
        div[:-1, :] += Fy
        div[1:, :] -= Fy
        rhs = div * inv_dx2

        if on:
            gx = np.exp(-((x - xs) ** 2) / (2 * sigma**2))
            q = peak_density * np.outer(gy, gx)
            rhs += q
            if return_field_energy:
                energy_in += q.sum() * dx * dx * d * dt * 2.0   # x2: mirrored half

        if losses:
            Tk = T + 273.15
            Ta = T0 + 273.15
            h_rad = cfg.EMISSIVITY * cfg.SIGMA_SB * (Tk + Ta) * (Tk**2 + Ta**2)
            rhs -= 2.0 * (cfg.H_CONV + h_rad) * (T - T0) / d

        T = T + dt * rhs / (cfg.RHO * c_fun(T))
        rec[n + 1] = 0.5 * (T[iy_lo, ix_probe] + T[iy_hi, ix_probe])

    # resample onto the common tau grid
    t_grid = t_pass + cfg.TAU
    T_probe = np.vstack([np.interp(t_grid, t_rec, rec[:, j], left=T0)
                         for j in range(rec.shape[1])])
    info = {"n_steps": n_steps, "dt": dt, "t_pass": t_pass}
    if return_field_energy:
        # stored thermal energy relative to ambient (only meaningful if const_props, losses=False)
        stored = (cfg.RHO * cfg.C_REF * d * (T - T0).sum() * dx * dx * 2.0)
        info.update(energy_in=energy_in, energy_stored=stored)
    return T_probe, info