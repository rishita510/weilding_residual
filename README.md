# Residual learning for welding temperature histories

Predict the temperature-vs-time curve near an arc weld from process parameters,
comparing three approaches on **welding conditions not seen in training**:

| Model | Description |
|-------|-------------|
| B | Rosenthal analytic solution only (cheap physics, no training) |
| A | Pure ML (MLP): parameters -> temperature curve |
| C | Rosenthal + ML residual: MLP learns (FD simulation - Rosenthal) |

"Ground truth" is a finite-difference simulation with temperature-dependent
properties and surface heat loss. Everything is synthetic (simulation-to-simulation);
no real weld measurements are used.

## Setup and run order (Overleaf is not needed for this; run locally)

```bash
pip install -r requirements.txt
# create empty __init__.py in physics/ sim/ data/ models/ evaluation/  (if missing)

python -m sim.validate                          # 1. validate the solver (about 15 s)
python -m data.generate --n-runs 300            # 2. generate dataset (about 6 min, resumable)
python -m evaluation.run_experiments            # 3. train A and C, evaluate, make figures
```

Outputs: `data/datasets/*.npz`, `results/metrics_long.csv`,
`results/summary_full_training.csv`, `results/figures/*.png`.

## Model details

**Physics model (B):** thin-plate Rosenthal moving point source,
`T - T0 = q / (2 pi k d) * exp(-v xi / 2a) * K0(v R / 2a)`. Constant properties,
point source, no losses, infinite plate, quasi-steady state.

**Ground truth:** 2-D transient conduction on a half-plate (symmetry at the weld line),
Gaussian source (sigma = 2.5 mm), k(T), c(T), convection + linearised radiation
from both faces, explicit Euler on a cell-centred grid (dx = 1 mm).

**Validation (already run):** in the ideal limit (constant properties, no losses)
the solver conserves energy exactly and matches Rosenthal peak temperatures within
0.1 %, and halving the grid spacing changes peaks by at most 0.07 %.

**Sampling:** Latin hypercube over current, voltage, efficiency, speed, thickness,
filtered to a heat-input-per-thickness window so probes stay outside the molten pool.

**Splits:** by welding run. Extrapolation test set = the 15 % of runs with the
highest heat input per thickness.

**Metrics:** curve RMSE, peak temperature error, t8/5 and t5/3 cooling-time errors.

## Material properties (approximate, mild steel)

rho = 7800 kg/m3; k from 52 W/m/K (20 C) decreasing 0.025 per K (min 22);
c from 470 J/kg/K increasing 0.45 per K; h_conv = 15 W/m2/K; emissivity 0.8.
These are generic textbook-order values; check them against a welding handbook or
heat transfer text and cite your source in the report.

## Limitations

- Synthetic data from a simplified model; results show the method works on simulated
  physics, not on real weld measurements.
- No weld-pool fluid flow, latent heat, or phase transformation; probes are restricted
  to the solid-state region.
- Thin-plate (through-thickness uniform) assumption.