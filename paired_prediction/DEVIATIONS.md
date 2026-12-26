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

**Not done yet**

6. FIB-4 with liver stiffness (needs the NHANES elastography files); calibration plots.

## Exploratory analysis added after the primary results

7. *Adjustment for population differences* (`exploratory_population_adjustment.py`). Validation participants were weighted to resemble the development participants in age, sex, race/ethnicity, diabetes, hypertension, fasting time and half-year of examination (largest standardised difference after weighting 0.024). Mean ln ratio, three outcomes and four models:

| Change | Simulated | Observed | Observed, adjusted | Simulation error, adjusted |
|---|---|---|---|---|
| 2017 | -0.182 | -0.171 (-0.200 to -0.144) | -0.184 (-0.206 to -0.163) | 0.030 (0.019 to 0.053) |
| 2021 | -0.122 | 0.090 (0.041 to 0.134) | 0.023 (-0.019 to 0.060) | 0.145 (0.103 to 0.184) |

   The unadjusted rise in 2021 is largely explained by population differences. The loss of calibration predicted by the simulation was still not observed. A first version included exam session, which is missing for the whole 2021-2023 cycle; it did not balance the periods (largest standardised difference 1.0) and was replaced. Body weight, income and education are not in the data file and were not adjusted for.
