"""Rosenthal moving-heat-source solution for a THIN plate (2-D heat flow).

Quasi-steady temperature field around a point source of power q moving with
speed v along +x in a plate of thickness d (through-thickness uniform):

    T - T0 = q / (2 pi k d) * exp(-v xi / (2 a)) * K0( v R / (2 a) )

    xi = x - v t   (coordinate relative to the source),  R = sqrt(xi^2 + y^2)
    a  = k / (rho c) thermal diffusivity,  K0 = modified Bessel fn (2nd kind)

Assumptions (the known sources of error the ML correction should learn):
constant properties, point source, no surface heat loss, infinite plate,
quasi-steady state (source has been moving forever).
"""
import numpy as np
from scipy.special import k0e

import config as cfg


def rosenthal_thin_plate(tau, power_W, speed_m_s, thickness_m, y_m,
                         k=cfg.K_REF, rho=cfg.RHO, c=cfg.C_REF, T0=cfg.T_AMBIENT):
    """Temperature history [C] at lateral distance y_m from the weld line.

    tau = t - t_pass : time relative to the source passing the probe section.
    At tau = 0 the source is level with the probe, so xi = -v*tau.
    """
    alpha = k / (rho * c)
    tau = np.asarray(tau, dtype=float)
    xi = -speed_m_s * tau
    R = np.sqrt(xi**2 + y_m**2)
    z = speed_m_s * R / (2.0 * alpha)
    # exp(-v xi/2a) * K0(z) = exp(-v xi/2a - z) * k0e(z)   (numerically stable)
    expo = -speed_m_s * xi / (2.0 * alpha) - z
    dT = power_W / (2.0 * np.pi * k * thickness_m) * np.exp(expo) * k0e(z)
    return T0 + dT


def peak_temperature_estimate(power_W, speed_m_s, thickness_m, y_m,
                              rho=cfg.RHO, c=cfg.C_REF, T0=cfg.T_AMBIENT):
    """Classical thin-plate peak-temperature formula (used as a sanity check)."""
    return T0 + (power_W / speed_m_s) / (np.sqrt(2 * np.pi * np.e) * rho * c * thickness_m * y_m)