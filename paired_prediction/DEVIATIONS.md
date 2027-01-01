# Clarifications and deviations from the analysis plan (v1.0)

Recorded 26 December 2026.

**Deviation made after the first results were seen**

1. *Neural network training.* The first run used early stopping. With only age and sex as inputs the network stopped before learning (AUC as low as 0.29, expected cases up to four times the observed). Early stopping was replaced by 40 fixed training epochs. No other model was changed. The first run is kept in `results/first_run_neural_early_stopping/`. Its primary results were 0.130 (0.097 to 0.154) for 2017 and -0.087 (-0.098 to -0.072) for 2021; after the correction they are 0.126 (0.091 to 0.156) and -0.122 (-0.126 to -0.118). The conclusions are the same.

**Details the plan did not specify (set before results)**

2. Simulated ratios use held-out development folds, so that no model is evaluated on its own training data.
3. Fitted models are held fixed in the bootstrap; intervals do not include model-fitting uncertainty.
4. CDC equations run from the new to the previous analyser and were inverted numerically to simulate the change.

**Property of the primary measure**

5. When the observed and simulated changes have opposite signs, the gain depends only on the simulated value. Its interval for 2021 is therefore artificially narrow. The simulation error, 0.213 (0.167 to 0.254), describes the uncertainty better.

6. Calibration plots are in `figures/FigureS1.png`.

## Secondary analysis 6 (FIB-4), completed 26 December 2026

Elastography files were obtained from CDC. Results: `results/fib4.csv`.

## Exploratory analysis added after the primary results

7. *Adjustment for population differences* (`exploratory_population_adjustment.py`). Validation participants were weighted to resemble the development participants in age, sex, race/ethnicity, diabetes, hypertension, fasting time and half-year of examination (largest standardised difference after weighting 0.024). Mean ln ratio, three outcomes and four models:

| Change | Simulated | Observed | Observed, adjusted | Simulation error, adjusted |
|---|---|---|---|---|
| 2017 | -0.182 | -0.171 (-0.200 to -0.144) | -0.184 (-0.206 to -0.163) | 0.030 (0.019 to 0.053) |
| 2021 | -0.122 | 0.090 (0.041 to 0.134) | 0.023 (-0.019 to 0.060) | 0.145 (0.103 to 0.184) |

   The unadjusted rise in 2021 is largely explained by population differences. The loss of calibration predicted by the simulation was still not observed. A first version included exam session, which is missing for the whole 2021-2023 cycle; it did not balance the periods (largest standardised difference 1.0) and was replaced. Body weight, income and education were added in item 8.

8. *Adjustment extended with body mass index, income and education* (`exploratory_population_adjustment.py full`; largest standardised difference after weighting 0.034). Observed ln ratio: 2017 -0.174 (-0.197 to -0.153); 2021 -0.004 (-0.044 to 0.032). Simulated: -0.182 and -0.122. Simulation error: 0.034 (0.020 to 0.056) and 0.118 (0.077 to 0.156). The 2021 error became smaller with each set of adjustments (0.213, 0.145, 0.118), so unmeasured population differences may explain part of what remains.

## Two further exploratory analyses, defined before they were run (26 December 2026)

9. *Source of the 2021 disagreement* (`exploratory_source.py`). The simulation is repeated with the adjusted population change of each analyte (item 8, Table 3 of the manuscript) in place of the paired-sample difference. If the result agrees with the adjusted observed ratio, the method of simulation is adequate and the disagreement comes from the paired-sample differences. Four model types, three primary outcomes, 200 bootstrap replicates (weights and analyte changes re-estimated in each). Because analyte changes and observed ratios come from the same participants, a second version estimates the changes in one half of the sampling units and the observed ratio in the other half (10 random splits, both directions). A quick look at logistic regression and boosting was made before this definition was written (mean simulated ratio with population changes 0.87 in 2017 and 0.98 in 2021), so the result was partly known.
10. *Ways to correct a model after the change* (`exploratory_correction.py`). In the validation period: (a) no correction; (b) results converted back to the previous analyser with the paired-sample differences; (c) the model intercept re-estimated in a random local sample of 100, 200, 500, 1,000 or 2,000 participants. Measure: absolute value of ln(O/E) of the laboratory model, for (c) in the participants not used for re-estimation, 500 random samples. Mean of three outcomes and four model types. Results were not known when this was written.

**Results of items 9 and 10**

- Item 9: with population changes the simulation error was 0.023 (0.015 to 0.042) for 2017 and 0.023 (0.010 to 0.042) for 2021, against 0.034 and 0.118 with paired-sample differences. In split halves, population changes were closer in 14 of 20 and 20 of 20 half-samples.
- Item 10: mean absolute ln(O/E) without correction, with paired-sample conversion and with 100, 500 and 1,000 local participants: 2017, 0.183, 0.103, 0.166, 0.074, 0.052; 2021, 0.079, 0.091, 0.169, 0.074, 0.056. The interval for the difference between no correction and paired-sample conversion was added after the first run: 2017, 0.081 (0.049 to 0.107); 2021, -0.012 (-0.046 to 0.030).

## Correction of the primary measure (defined 26 December 2026, after all results above)

11. *Error in the planned measure.* The plan divided O/E of the laboratory model by O/E of the age-sex model in the same participants. The number of observed cases is the same in both and cancels, so the planned "observed ratio" is the change in mean predicted risk of the laboratory model relative to the age-sex model. It does not measure calibration: replacing every outcome by random values leaves it unchanged. Items 7 and 9 have the same limitation, and the comparison in item 9 is close to circular.
    - **New main measure:** change in ln(O/E) of the laboratory model itself, validation period minus cross-validated development data (`corrected_measure.py`). Errors and gain are defined as in the plan. Unadjusted (1,000 replicates), survey-weighted (1,000) and weighted for population differences with the full set of variables (500), for both changes and both controls.
    - **The planned measure is still reported**, named "change in expected risk relative to an age-sex model".
    - **Item 9 is kept only as a description** and is repeated in the two control periods.
    - **Item 10 (corrections) uses O/E and is not affected.** It is extended with local samples drawn from few sampling units, the expected number of cases, the share of samples in which the error is smaller than without correction, re-estimation of intercept and slope, and conversion with the adjusted population change of each analyte (weights estimated without the outcome in question).
    - **Table 3** is extended with the change in the mean expected from the CDC equations, because a mean percentage difference and a change in the mean are not the same quantity.
    - When this was written, the unadjusted results of the new measure were known (gain 0.086 for 2017 and -0.019 for 2021), as were parts of the adjusted results and logistic-model checks of the extended corrections.

**Results of item 11** (mean of three outcomes and four model types, ln scale)

| Analysis | Gain 2017 | Gain 2021 |
|---|---|---|
| Unadjusted (main) | 0.086 (0.037 to 0.126) | -0.019 (-0.072 to 0.052) |
| Survey-weighted | 0.091 (0.047 to 0.127) | -0.050 (-0.109 to 0.004) |
| Adjusted for population differences | 0.095 (0.067 to 0.129) | -0.116 (-0.125 to -0.069) |

Mean absolute change in the controls: 0.073 and 0.063 (unadjusted). The 2021 change (0.080) is not clearly larger, so by section 9 of the plan it cannot be attributed to the analyser. The statement in item 9 that agreement would show the simulation method to be adequate is withdrawn.

12. *Sensitivity to each analyte* (`analyte_sensitivity.py`), exploratory, added 27 December 2026. A relative bias of +1% and -1% is applied to one analyte at a time in the held-out development folds and the change in O/E is recorded for every outcome and model type (mean of the two directions, expressed per +1%). For sodium and AST the change caused by the paired-sample difference of 2017 (+0.8% and -18.0%) is given as well. The idea and the direction of the result for a kidney function model were known from the earlier manuscript.
    - *Result.* A +1% sodium bias changed O/E by -2.2% to -7.5% in the 2011-2016 logistic and neural network models and by less than 0.5% in boosting and random forest. A 1% AST bias changed it by about 0.2% at most. The finding of the earlier manuscript therefore holds for smooth models and not for tree-based ones.

13. *Effect on decisions* (`decision_effect.py`), exploratory, defined 27 December 2026 before any of its results were seen; the results of items 1 to 12 were known.
    - **Threshold.** Main: the frequency of the outcome in the development data, one value per outcome and change. Sensitivity: 0.5 and 1.5 times this value. The outcomes are test cases, so no clinical threshold is claimed.
    - **Analyser effect alone.** Held-out development folds, same people before and after the paired-sample differences are applied: number per 1,000 whose classification changes, and in which direction.
    - **After the real change.** Validation period, per 1,000: people above the threshold, true and false positives, and net benefit (true positives minus false positives times t/(1 - t)), with (a) no correction, (b) results converted back with the paired-sample differences, (c) the intercept re-estimated in 500 random local participants (200 repeats, evaluated in the others).
    - **Summary.** Mean of three primary outcomes and four model types, and each outcome. Main comparison: net benefit of (b) minus (a), and of (c) minus (a). Rao-Wu bootstrap, 1,000 replicates, fitted models held fixed; for (c), the central 95% of repeats.
    - **Reading.** A correction improves decisions only if the interval of its difference in net benefit is above zero. The result is reported whatever it is.
    - *Result.* Class changed by the paired-sample differences alone: 72 (70 to 74) of 1,000 people in 2017 and 50 (48 to 51) in 2021. Conversion minus no correction, net benefit per 1,000: 2.8 (1.4 to 4.2) in 2017 and 0.0 (-1.3 to 1.2) in 2021. Intercept re-estimated in 500 participants: 2.7 (1.6 to 3.3) and 0.7 (-0.2 to 1.3). In 2017 conversion gave 55 fewer false positives and 11 fewer true positives per 1,000. The other two thresholds led to the same reading.

14. *Success of local re-estimation for single models* (`single_model_recalibration.py`), exploratory, added 1 January 2027 after all other results were known. Item 11 counted the samples in which the error averaged over 12 models fell. A laboratory updates one model, so the share is now also counted for each model and then averaged. With 500 random participants: 86% in 2017 and 64% in 2021 (averaged error: at least 99% and 61%). The manuscript reports the single-model shares.
