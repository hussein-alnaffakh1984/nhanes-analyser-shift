# Analysis plan

**Working title:** Can paired-sample comparison studies predict how an analyser change affects clinical prediction models?

**Investigator:** Hussein Ali Hussein Al-Naffakh, Al-Kafeel University, Najaf, Iraq
**Version:** 1.0, 26 December 2026. Fixed before any model in this plan was run.

## 1. Question

When a laboratory replaces an analyser, it measures the same samples on both instruments. The resulting differences can be applied to old data to simulate the effect on a prediction model. We ask whether this simulated effect agrees with the change in calibration seen after the real replacement.

**Hypothesis:** the simulated effect is closer to the observed change than the assumption that nothing changes.

## 2. What is already known to us

This plan is not blind. From our earlier work on one outcome (eGFR <60) we have seen the following T3/T0 ratios for a logistic model that included the blood count:

| Change | Simulated | Observed |
|---|---|---|
| 2017 | 0.840 | 0.780 |
| 2021, cumulative from the 2011-2016 model | 0.634 | 0.888 |

We also saw a quick check of a gradient boosting model. We have counted cases for the other outcomes but have fitted no models for them. The eGFR results will be labelled as previously seen, and the primary result will also be reported without eGFR.

## 3. Data

NHANES 2011-2023, adults aged 18 years or older, not pregnant, not on dialysis (29,706 participants). Laboratory changes:

- **Change 1 (2017):** Beckman DxC to Roche Cobas 6000; 248 paired samples published by CDC.
- **Change 2 (2021):** Cobas 6000 to Cobas 8000; 152 paired samples published by CDC.

| Comparison | Development | Validation |
|---|---|---|
| Change 1 | 2011-2016 | 2017-March 2020 |
| Change 2 | 2017-March 2020 | 2021-2023 |
| No-change control 1 | 2011-2012 | 2013-2014 |
| No-change control 2 | 2011-2014 | 2015-2016 |

Developing a new model on 2017-March 2020 separates change 2 from change 1. The cumulative comparison (2011-2016 to 2021-2023) is secondary.

## 4. Outcomes

| Outcome | Definition | Use |
|---|---|---|
| Diabetes | Self-reported diagnosis | Primary, both changes |
| Hypertension | Self-reported diagnosis | Primary, both changes |
| Reduced kidney function | eGFR <60, creatinine converted to one scale | Primary, both changes; previously seen |
| Albuminuria | Urine albumin/creatinine ratio of 30 mg/g or more | Change 1 only |
| Anaemia | Haemoglobin <130 g/L in men, <120 g/L in women | Secondary |

Albuminuria is not used for change 2 because CDC states that the urine albumin method was different in 2021-2023. Anaemia is secondary because the blood count analyser was replaced in 2013-2014. The first two outcomes do not depend on a laboratory analyser.

Cases available (unconverted creatinine for kidney function; about 5% fewer after conversion):

| Outcome | 2011-2016 | 2017-2020 | 2021-2023 |
|---|---|---|---|
| Diabetes | 2019 | 1200 | 758 |
| Hypertension | 5581 | 3018 | 2045 |
| Reduced kidney function | 1163 | 638 | 466 |
| Albuminuria | 1904 | 1079 | 631 |
| Anaemia | 1763 | 887 | 585 |

## 5. Predictors and models

**Laboratory model:** age, sex and 15 serum chemistry analytes (glucose, sodium, potassium, chloride, total CO2, albumin, total protein, calcium, phosphate, urate, cholesterol, triglycerides, ALT, AST, ALP).
**Reference model:** age and sex only, same model type.
The blood count, HbA1c, creatinine and urea are not used. The same predictors are used for every outcome.

**Model types:** (1) logistic regression with L2 penalty; (2) gradient boosting; (3) random forest; (4) neural network (multilayer perceptron).
Settings are chosen by five-fold cross-validation on log loss within the development data only. Random seeds are fixed; the neural network is averaged over five seeds. Missing values (at most 1.3% for any analyte and period) are replaced by the development median.

## 6. Measures

- **O/E:** observed cases divided by predicted cases, divided by the cross-validated O/E of the same model in its development data.
- **Observed ratio:** O/E of the laboratory model divided by O/E of the age-sex model in the validation period.
- **Simulated ratio:** the change in O/E when the mean relative differences of the CDC paired samples are applied to the development data and the model is left unchanged.
- **Error of the simulation:** absolute difference between the natural logarithms of the simulated and observed ratios.
- **Error of assuming no change:** absolute natural logarithm of the observed ratio.

**Primary result, one for each change:** the mean error of assuming no change minus the mean error of the simulation, averaged over the three primary outcomes and four model types. A value above zero means the simulation is better than assuming nothing changes.

## 7. Statistics

- 95% confidence intervals from 1,000 design-based bootstrap replicates (Rao-Wu, primary sampling units within strata). All outcomes and models are resampled together.
- Unweighted analysis is primary; survey-weighted analysis is secondary.
- The two primary results are interpreted separately. All other results are descriptive, without claims of significance.
- Expected precision: the 95% intervals of the ratio were about 4-5% either side for kidney function, the primary outcome with the fewest cases.

**Interpretation, fixed in advance**

| Result for a change | Conclusion |
|---|---|
| Interval above 0 and mean simulation error of 10% or less | Paired samples are useful for prediction |
| Interval above 0 and mean simulation error above 10% | Right direction, not accurate enough |
| Interval includes 0 | No evidence that the simulation helps |
| Interval below 0 | The simulation misleads |

The 10% limit is our choice. In our earlier check, deviations in the no-change controls reached 9%.

## 8. Secondary analyses

1. CDC regression equations instead of mean differences.
2. Comparison of the four model types: which loses least calibration.
3. Leaving out one analyte at a time, total CO2 in particular.
4. Survey-weighted results; results without kidney function; cumulative change to 2021-2023.
5. Discrimination (AUC), calibration slope and calibration plots.
6. **FIB-4:** change in referral category (cut-offs 1.3 and 2.67) when the same people's results are converted between analysers, with liver stiffness of 8 kPa or more as the reference. This needs the NHANES elastography files, and case counts must be checked first.

Any analysis added later will be labelled exploratory.

## 9. Stop rules

- If a primary outcome has fewer than 300 cases in a validation period, it is removed. If fewer than three primary outcomes remain, the study stops.
- If the no-change controls differ from 1 by as much as the real changes for most outcomes, the observed effect cannot be attributed to the analyser change, and the study stops or is reported as such.
- Results are reported whatever their direction.

## 10. Known limits

- In 2017 the laboratory, the analyser and some methods changed together. In 2021-2023 the sampling design also changed. NHANES cannot separate these causes.
- Self-reported diagnoses can change over time for reasons unrelated to the laboratory. The age-sex model removes only part of this.
- The published paired-sample differences are averages and are treated as fixed values.
- There are only two real changes, both in one national survey.

## 11. Reporting

TRIPOD+AI. Code and result files will be public. The choice of journal follows the results.

## Sources

- CDC biochemistry 2017-2018: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.htm
- CDC biochemistry 2021-2023: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BIOPRO_L.htm
- CDC urine albumin 2021-2023: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/ALB_CR_L.htm
- CDC blood count 2013-2014: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/CBC_H.htm
- CDC elastography 2021-2023: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/LUX_L.htm
