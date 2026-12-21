"""Central configuration: material properties, geometry, sampling ranges.

Every constant used by the physics model, the finite-difference solver, the
dataset generator and the ML models lives here, so nothing is hard-coded
elsewhere. All SI units unless stated; temperatures in degrees Celsius.

Material: generic mild / low-carbon structural steel. Values are textbook-level
approximations (see README for sources) and are deliberately simplified:
no latent heat, no phase transformation, no fluid flow in the weld pool.
"""
import numpy as np

# ----------------------------------------------------------------- material
RHO = 7800.0            # density [kg/m^3]
K0, K_SLOPE, K_MIN = 52.0, 0.025, 22.0       # k(T) = max(K_MIN, K0 - K_SLOPE*(T-20))  [W/m/K]
C0, C_SLOPE = 470.0, 0.45                    # c(T) = C0 + C_SLOPE*(T-20)              [J/kg/K]
T_AMBIENT = 20.0        # initial / ambient temperature [C]
H_CONV = 15.0           # convective loss coefficient [W/m^2/K]
EMISSIVITY = 0.8        # surface emissivity [-]
SIGMA_SB = 5.670374e-8  # Stefan-Boltzmann [W/m^2/K^4]

# Reference (constant) properties used by the Rosenthal model.
# Evaluated at a representative mean temperature of the heated region.
T_REF = 300.0


def k_of_T(T):
    return np.maximum(K_MIN, K0 - K_SLOPE * (T - 20.0))


def c_of_T(T):
    return C0 + C_SLOPE * (T - 20.0)


K_REF = float(k_of_T(T_REF))
C_REF = float(c_of_T(T_REF))
ALPHA_REF = K_REF / (RHO * C_REF)   # thermal diffusivity used by Rosenthal [m^2/s]

# ----------------------------------------------------------------- geometry
LX = 0.240              # plate length along weld direction [m]
LY_HALF = 0.060         # modelled half-width (symmetry plane at y = 0) [m]
X_START = 0.020         # source start position [m]
X_PROBE = 0.120         # probe cross-section (distance from plate start) [m]
X_STOP = 0.220          # source switched off beyond this x [m]
SIGMA_SOURCE = 0.0025   # Gaussian heat source std-dev (r_b ~ 2.5 mm) [m]
PROBE_Y = [0.005, 0.007, 0.009, 0.012]   # probe distances from weld line [m]

# ----------------------------------------------------------------- time grid
# All curves are expressed in tau = t - t_pass, where t_pass is the time at
# which the source is directly level with the probe cross-section.
TAU_MIN, TAU_MAX, D_TAU = -6.0, 50.0, 0.2
TAU = np.arange(TAU_MIN, TAU_MAX + 1e-9, D_TAU)

# ----------------------------------------------------------------- numerics
DX_DEFAULT = 1.0e-3     # grid spacing [m]
DT_SAFETY = 0.8         # fraction of the explicit stability limit

# ----------------------------------------------------------------- sampling
# Process-parameter ranges for Latin hypercube sampling.
PARAM_RANGES = {
    "current_A":      (120.0, 260.0),
    "voltage_V":      (18.0, 30.0),
    "efficiency":     (0.60, 0.90),
    "speed_mm_s":     (3.0, 8.0),
    "thickness_mm":   (4.0, 10.0),
}
PARAM_ORDER = list(PARAM_RANGES.keys())

# Validity window. For a thin plate the peak temperature scales as
# (heat input per length) / (thickness * distance). Samples whose heat input per
# unit thickness E/d [kJ/m per mm] is too high put the nearest probe (5 mm) inside
# the molten weld pool (>1500 C), where a solid-state heat-conduction model is not
# meaningful; samples that are too low barely heat the outer probes. We therefore keep
# only samples inside this window (rejection step on top of the Latin hypercube).
HEAT_PER_THICKNESS_WINDOW = (40.0, 150.0)
EXTRAP_THRESHOLD = 110.0
# ----------------------------------------------------------------- evaluation
T_HI, T_LO = 800.0, 500.0      # t8/5 cooling-time thresholds [C]
EXTRAP_FRACTION = 0.15         # highest heat-input-per-thickness runs held out as extrapolation test
INTERP_FRACTION = 0.12         # random runs held out as interpolation test
VAL_FRACTION = 0.12            # validation (early stopping)
SEED = 42