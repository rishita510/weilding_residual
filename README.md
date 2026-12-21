# Residual Learning for Arc-Welding Temperature History Prediction

Predict the temperature-versus-time curve near an arc weld from process parameters,
and test whether a physics model with a learned correction beats pure machine learning,
on welding conditions **not seen in training**.

> **Data note:** everything here is simulation-to-simulation. The "ground truth" is a
> simplified finite-difference model, not real weld measurements.

## Approaches compared

| Model | Description |
|-------|-------------|
| **B** | Rosenthal analytic moving-source solution only (no training) |
| **A** | Pure ML: an MLP maps (power, speed, thickness, probe distance) to the full temperature curve |
| **C** | Rosenthal + ML residual: the same MLP learns (finite-difference curve - Rosenthal curve) and is added back |

## Results (v2: 5 seeds, mean values)

Curve RMSE in kelvin on held-out welding conditions. Splits are made **by welding run**, never by curve.
The extrapolation set contains only runs with heat input per thickness E/d above 110 kJ/m per mm,
a range the models never saw during training (training and interpolation runs are at or below 110).

| Test set | B: Rosenthal | A: pure ML | C: Rosenthal + residual |
|---|---|---|---|
| Interpolation, 156 training runs | 22.2 | 0.66 | **0.17** |
| Extrapolation, 156 training runs | 63.3 | **4.72** | 5.27 |
| Interpolation, 10 training runs | 22.2 | 4.16 | **2.21** |
| Extrapolation, 10 training runs | 63.3 | 16.14 | 16.15 |

Peak-temperature error (K), 156 training runs: interpolation A 0.97 / C 0.24; extrapolation A 7.67 / C 9.42 (B: 60.5 and 167.6).

![learning curves](results/figures/learning_curve_rmse.png)

**Findings**
- Both ML models cut the Rosenthal error by about an order of magnitude or more.
- Inside the training range, the residual model is clearly better than pure ML (74% lower RMSE at 156 runs, and also better with only 10 runs).
- When extrapolating to higher heat input, the residual model gave **no advantage**: pure ML was slightly better on RMSE and peak error in this setup. This is one split with 5 seeds, so treat the small gap with caution.
- An earlier, milder extrapolation test (v1, window 40-120, hottest 15% held out) suggested the residual model also won when extrapolating. The stricter v2 test reversed that conclusion. Both are kept for transparency (see `results_v1/` and the git tag `v1-window-40-120`).

## Method summary

- **Physics model:** thin-plate Rosenthal solution, constant properties, point source, no surface loss, quasi-steady state.
- **Ground truth:** 2-D transient conduction on a half-plate with symmetry at the weld line, Gaussian source (sigma = 2.5 mm), temperature-dependent conductivity and specific heat, convection plus linearised radiation from both faces, explicit Euler on a cell-centred 1 mm grid.
- **Validation:** with constant properties and no losses, the solver conserves energy (138.2 kJ in, 138.2 kJ stored) and matches Rosenthal peak temperatures to within 0.1%; halving the grid spacing changes peaks by at most 0.07% of the temperature rise. With realistic physics the solver peaks 12-21% lower than Rosenthal in the validation case (for example 865 C versus 1101 C at the 5 mm probe). That gap is what the ML model learns.
- **Dataset:** 300 welds from Latin hypercube sampling (current 120-260 A, voltage 18-30 V, efficiency 0.6-0.9, speed 3-8 mm/s, thickness 4-10 mm), filtered to E/d between 40 and 150 so probes stay outside the molten pool. Four probes (5, 7, 9, 12 mm from the weld line), 281 time points each.
- **Split (by run):** 156 train, 36 validation, 36 interpolation test, 72 extrapolation test.
- **Network:** MLP, 3 hidden layers of 128 units, SiLU, Adam, early stopping on the validation set. Same architecture and settings for A and C.
- **Metrics:** curve RMSE, peak-temperature error, cooling-time errors (t8/5 and t5/3). Cooling times are only defined for curves that cross the thresholds, so see `metrics_long.csv` for how many curves each number covers.

## Run it

```bash
pip install -r requirements.txt
python -m sim.validate                          # solver checks and figure
python -m data.generate --n-runs 300            # dataset, about 6 minutes, resumable
python -m evaluation.run_experiments --seeds 5  # train, evaluate, figures
```

Outputs go to `data/datasets/` and `results/`. Run commands from the repository root.

Datasets are versioned with DVC. The remote may be local to the author's machine, so if `dvc pull` is not available to you,
regenerate the data with the command above (sampling is seeded, `SEED = 42`).
v1 (window 40-120) is the git tag `v1-window-40-120`; v2 (window 40-150, extrapolation above 110) is the current version.

## Material properties

Approximate, mild-steel-like values are set in `config.py`: density 7800 kg/m3; conductivity 52 W/m/K at 20 C decreasing
linearly with temperature (minimum 22); specific heat 470 J/kg/K at 20 C increasing linearly; convection 15 W/m2/K; emissivity 0.8.
The linear temperature laws are simple fits chosen by the author and omit the specific-heat peak at the magnetic/phase transition.
Rosenthal uses constant properties evaluated at 300 C, a modelling choice that affects how large the baseline error looks.

**Sources:** [TODO: add the textbook or handbook the values were checked against, for example a heat transfer text or the ASM Handbook.]

## Limitations

- Synthetic data from a simplified model: no weld-pool flow, latent heat, phase transformation, or real measurements.
- Thin-plate (through-thickness uniform) 2-D model; probes limited to the solid-state region.
- Noise-free data, so very small errors (a fraction of a kelvin) say little about performance on real data.
- One train/test split per version, 5 seeds, no hyperparameter tuning. The A versus C difference in extrapolation is small.
- The reason the residual model does not help when extrapolating has not been tested.

## Possible next steps

- Ablation: switch temperature-dependent properties and surface losses on one at a time to see which causes the Rosenthal gap.
- A multiplicative correction (scale factor applied to Rosenthal's temperature rise) as an alternative to the additive residual. This is an untested idea.
- Noise in the training data, wider parameter ranges, and validation against real thermocouple data.

## Project structure

```
config.py            constants, ranges, split settings
physics/rosenthal.py thin-plate moving-source solution
sim/fd_solver.py     finite-difference solver
sim/validate.py      solver validation
data/generate.py     dataset generation (resumable)
models/nets.py       MLP curve regressor
evaluation/          metrics, plots, experiment runner
results/             v2 figures and tables
results_v1/          archived v1 results
```

