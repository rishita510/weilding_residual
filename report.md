# Residual Learning for Arc-Welding Temperature History Prediction

**Author:** Rishita Kumari, IIT Jodhpur
**Scope:** simulation-based study; no real weld measurements

## Abstract

This report studies whether a machine-learning correction on top of a cheap analytic heat-flow model predicts arc-welding temperature histories better than a purely data-driven model. A thin-plate Rosenthal moving-source solution serves as the physics model. A two-dimensional finite-difference solver with temperature-dependent properties and surface heat loss serves as ground truth, and 300 simulated welds provide the dataset. A neural network is trained either to predict the temperature curve directly (pure ML) or to predict the residual between the finite-difference curve and the Rosenthal curve. On held-out conditions inside the training range, the residual model reduces curve RMSE from 22.2 K (Rosenthal alone) to 0.17 K, compared with 0.66 K for pure ML. On a stricter test in which heat input per unit thickness is higher than anything seen in training, both ML models reduce the error from 63.3 K to about 5 K, but the residual approach shows no advantage (5.27 K versus 4.72 K). An earlier, milder extrapolation test suggested the opposite, and the change in conclusion is discussed. All data are synthetic and come from a simplified model.

## 1. Introduction

The temperature history near a weld determines cooling rates and therefore microstructure and residual stress. Full numerical simulation is accurate but slow, while analytic solutions are fast but rest on strong assumptions. A learned surrogate can be fast, but data-driven models may extrapolate badly. This work tests a middle route: use the analytic solution as a base and learn only its error.

Research questions:
1. How much error does the simple physics model have against a richer simulation?
2. Does a learned residual outperform pure ML, especially with little data?
3. Does that advantage hold for welding conditions outside the training range?

## 2. Physics model (model B)

For a thin plate of thickness d, a point source of power q moving at speed v along x, the quasi-steady temperature rise is

T - T0 = q / (2 pi k d) * exp(-v xi / (2 a)) * K0(v R / (2 a)),

where xi = x - vt is the coordinate relative to the source, R = sqrt(xi^2 + y^2), a = k / (rho c) is the thermal diffusivity, and K0 is the modified Bessel function of the second kind. The assumptions are constant material properties, a point source, no surface heat loss, an infinite plate, and quasi-steady state. Constant properties are evaluated at 300 C, which is a modelling choice and affects how large the baseline error appears. The implementation is in `physics/rosenthal.py`.

## 3. Finite-difference ground truth

The solver integrates

rho c(T) dT/dt = div(k(T) grad T) + q_source - 2 h_eff (T - T0) / d

on a half-plate with a symmetry plane at the weld line. The source is Gaussian (sigma = 2.5 mm) with total power eta V I spread over the thickness. Conductivity decreases linearly with temperature from 52 W/m/K (minimum 22) and specific heat increases linearly from 470 J/kg/K. Surface loss combines convection (15 W/m2/K) and linearised radiation (emissivity 0.8) on both faces. Time stepping is explicit Euler with a step set from the stability limit, on a cell-centred 1 mm grid; the plate is 240 mm long and the modelled half-width is 60 mm. The properties are approximate, mild-steel-like values; the linear temperature laws are simple fits and omit the specific-heat peak at the phase transition. [TODO: cite the source used to check these values.]

### 3.1 Validation

1. **Energy balance** (constant properties, no losses): input energy 138.2 kJ, stored energy 138.2 kJ. An earlier version of the solver injected about 16% too much energy because the symmetry-plane row was treated as a full cell; the check exposed this and the grid was changed to be cell-centred.
2. **Agreement with Rosenthal** in the same ideal limit (3456 W, 5 mm/s, 6 mm plate): peak temperatures agree to 0.0% at all four probes (1101.6 C versus 1101.2 C at 5 mm). Curve RMSE is 8.7 to 26.5 K, which the author attributes to the finite source width and start-up effects (not separately tested).
3. **Grid refinement** (1 mm to 0.5 mm): peak change at most 0.07% of the temperature rise.
4. **Realistic physics versus Rosenthal** (same case): the solver peaks lower at every probe: 865 C versus 1101 C at 5 mm, 676 versus 826 at 7 mm, 561 versus 660 at 9 mm, and 450 versus 508 at 12 mm. This gap is what the learned model must capture.

The agreement in item 2 shows the solver and the formula are consistent with each other; it does not validate the material values or the model against real welds.

## 4. Dataset

Welding parameters were sampled with a Latin hypercube: current 120-260 A, voltage 18-30 V, efficiency 0.6-0.9, travel speed 3-8 mm/s, thickness 4-10 mm. Samples were filtered to a window of heat input per unit thickness E/d (kJ per metre per mm) so that the nearest probe stays outside the molten pool and the farthest probe still heats appreciably. Version v1 used the window 40-120; version v2 uses 40-150. For each of 300 samples, the solver and Rosenthal model were evaluated at four probe distances (5, 7, 9 and 12 mm from the weld line), at 281 time points relative to the moment the source passes the probe (-6 to 50 s). Sampling is seeded (SEED = 42).

## 5. Learning models

Inputs are power (kW), travel speed (mm/s), thickness (mm) and probe distance (mm). The output is the full 281-point curve.

- **Model A (pure ML):** target is T - T0.
- **Model C (residual):** target is T_FD - T_Rosenthal; the prediction is Rosenthal plus the network output.

Both use the same architecture: an MLP with three hidden layers of 128 units, SiLU activations, inputs standardised, outputs centred and scaled. Training uses Adam (learning rate 3e-3, weight decay 1e-5), full-batch updates, a reduce-on-plateau schedule, and early stopping on a validation set (patience 300 epochs; the epoch cap was raised above the original 3000, and one run used 7794 epochs). No hyperparameter tuning was performed.

## 6. Evaluation protocol

Splits are made by welding run, so the four probes of a run are never divided between train and test. In v2:
- **Extrapolation test (72 runs):** all runs with E/d above 110 kJ/m per mm, which never appear in training.
- **Interpolation test (36 runs):** random runs with E/d at or below 110.
- **Validation (36 runs):** early stopping only.
- **Training (156 runs):** the rest, sub-sampled to 10, 20, 40, 80 and 156 runs for the learning-curve study.

Five random seeds were used for each training size. Metrics are curve RMSE, absolute peak-temperature error, and cooling-time errors for t8/5 (800 to 500 C) and t5/3 (500 to 300 C). Cooling times are defined only where a curve crosses the thresholds, so each average covers a subset of curves (counts are stored in `results/metrics_long.csv`).

## 7. Results

### 7.1 Version 2 (strict extrapolation test)

Mean curve RMSE in K (standard deviation over 5 seeds in brackets where available):

| Test set | Training runs | B: Rosenthal | A: pure ML | C: residual |
|---|---|---|---|---|
| Interpolation | 156 | 22.22 | 0.66 (0.02) | 0.17 (0.01) |
| Extrapolation | 156 | 63.34 | 4.72 (0.22) | 5.27 (0.11) |
| Interpolation | 10 | 22.22 | 4.16 | 2.21 |
| Extrapolation | 10 | 63.34 | 16.14 | 16.15 |

Peak-temperature error (K) at 156 training runs: interpolation A 0.97 and C 0.24; extrapolation A 7.67 and C 9.42; Rosenthal 60.5 and 167.6. At 10 training runs in extrapolation, peak error is 20.4 K for A and 31.6 K for C. The t8/5 error at 156 runs is 0.05 s (A) versus 0.02 s (C) in interpolation, and 0.15 s versus 0.20 s in extrapolation.

Figures: `results/figures/learning_curve_rmse.png`, `learning_curve_peak.png`, `overlay_extrapolation.png`.

### 7.2 Version 1 (milder extrapolation test, archived)

In v1 the window was 40-120 and the extrapolation set was the hottest 15% of runs inside that window. At 183 training runs, RMSE was 0.20 K (C) versus 0.64 K (A) in interpolation, and 1.57 K (C) versus 2.12 K (A) in extrapolation, with Rosenthal at 20.6 K and 44.7 K. With 10 training runs, extrapolation RMSE was 8.61 K (C) versus 15.59 K (A). These numbers are in `results_v1/`.

## 8. Discussion

1. **Both ML approaches fix most of the physics error.** Rosenthal's error is large (22 to 63 K RMSE, up to 168 K on peak temperature) because it ignores temperature-dependent properties and surface losses. Either network removes more than 90% of it in the test regimes studied.
2. **A residual target helps inside the training range.** At 156 runs the residual model has 74% lower RMSE than pure ML, and it is also ahead with 10 runs. A plausible reason is that Rosenthal already captures the main scaling with heat input, speed and thickness, leaving a smoother function to learn. This explanation was not tested directly.
3. **The advantage did not carry over to the stricter extrapolation test.** In v2, pure ML was slightly better on RMSE (4.72 versus 5.27 K) and peak error. The gap is small, comes from one split, and is consistent across seeds only in the sense that the standard deviations are small; it should not be read as a general rule. A hypothesis for the cause is that Rosenthal's error grows with temperature, so the correction itself lies outside the range seen in training. A multiplicative correction might behave differently, but this has not been run.
4. **The v1-to-v2 change is itself a finding.** The first extrapolation set lay close to the training range, and the conclusion that the residual approach wins there did not survive a stricter test. Evaluation design can change conclusions, so the extrapolation range matters.
5. **Interpretation of small errors.** Errors of a fraction of a kelvin come from noise-free data generated by a smooth function of four inputs, so they indicate that the learning problem is easy, not that real welds would be predicted this accurately.

## 9. Limitations

- Synthetic, simplified data: thin-plate 2-D model, no weld-pool flow, latent heat or phase change, and no experimental validation.
- Material properties were chosen from general knowledge and simple fits, not tuned to a cited dataset. [TODO: add source.]
- A different Rosenthal reference temperature would change the baseline error.
- One train/test split per version, 5 seeds, and no hyperparameter search or significance testing.
- Cooling-time metrics cover only the curves that cross the thresholds.
- Training sizes of 20, 40 and 80 runs are plotted but not discussed in detail here.

## 10. Future work

1. Ablation of the solver (temperature-dependent properties and surface loss, one at a time) to see which effect causes the Rosenthal gap.
2. A multiplicative correction model and an error-versus-E/d plot to locate where each model starts to fail.
3. Noisy training data, wider parameter ranges, and a physics-informed loss.
4. Comparison against real thermocouple data from the literature.

## 11. Reproducibility

Code, configuration, and instructions are in the repository README. Sampling is seeded. Dataset versions are tracked with DVC and git tags (`v1-window-40-120`, `v2-window-40-150`). The commands are `python -m sim.validate`, `python -m data.generate --n-runs 300` and `python -m evaluation.run_experiments --seeds 5`.

## References

[TODO: fill in and verify each reference before submitting.]
- Rosenthal, D. The theory of moving sources of heat and its application to metal treatments. Trans. ASME, 1946. [verify volume and pages]
- A heat transfer textbook or handbook used to check the material properties.
- A welding metallurgy text used to define t8/5.

