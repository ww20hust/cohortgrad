# Data sources

The four files in `data/raw/` are small, openly distributed clinical datasets. They are included
unmodified so that `scripts/run_real_demo.py` runs offline and every number in `demo_out/real/`
can be reproduced. Nothing here is patient-identifiable; all are teaching / benchmark datasets.

| file | dataset | original source | licence / terms | SHA-256 |
|---|---|---|---|---|
| `veteran.csv` | Veterans' Administration Lung Cancer trial (137 patients, 2 regimens) | R `survival` package, `veteran` data set (Kalbfleisch & Prentice, 1980); CSV via the Rdatasets archive | R `survival` package licence (GPL-2 / GPL-3 compatible); redistributed by Rdatasets | `3fba5cb9b15a10ab94d54e28b54d2c39d95c27b0fcff1c57aee0eb7edfd93950` |
| `gbsg.csv` | German Breast Cancer Study Group trial (686 node-positive patients, hormonal therapy) | R `survival` package, `gbsg` data set; CSV via the Rdatasets archive | same as above | `9fa0fef0575d04d3273869be28405307f1b02993751498e8a0c844541cccd5d9` |
| `pbc.csv` | Mayo Clinic primary biliary cholangitis trial (312 randomised patients) | R `survival` package, `pbc` data set; CSV via the Rdatasets archive | same as above | `797ea9b6abfec34297ef07f361a2e0bfdd90c3c2def180adf8547ea30e75b613` |
| `heart_cleveland.data` | UCI Heart Disease, Cleveland subset (303 patients) | UCI Machine Learning Repository, dataset 45 (Janosi, Steinbrunn, Pfisterer, Detrano, 1989), `https://doi.org/10.24432/C52P4X` | CC BY 4.0 | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |

URLs (fetched 2026-12-20):

```
https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/veteran.csv
https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/gbsg.csv
https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbc.csv
https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
```


## How each file is reshaped (all interpretation lives in `src/cohortgrad/datasets.py`)

- **veteran** → survival `Cohort`. Time = `time / 30.44` (days → months), event = `status`
  (1 = death), treated = `trt == 1` (standard regimen). Cell type one-hot encoded; `karno`,
  `diagtime`, `age` are adjustment covariates; `prior` (0/10) → binary `prior_therapy`.
- **gbsg** → survival `Cohort` (two arms). Time = `rfstime / 30.44` (days → months), event =
  `status` (1 = recurrence or death), treated = `hormon`. Adjustment covariates: `age`, `size`,
  `grade`, `nodes` (also available as features for the policy kind). Policy horizon τ = 60 months.
- **pbc** → binary `Table`. Randomised subset only (`trt` present: 312 patients). Label = death
  from any cause within 730 days (`status == 2` and `time ≤ 730`; no patient is censored before
  the horizon in this subset). Features: age, ascites, hepato, spiders, bili, chol, albumin,
  copper, alk.phos, ast, trig, platelet, protime (renamed `prot`).
- **heart** → binary `Table`. Label = `num > 0` (angiographic disease present). Features: the 13
  clinical columns; multi-level codes are kept numeric and treated as ordinal by the rule language.

## References for the datasets

- Kalbfleisch JD, Prentice RL. *The Statistical Analysis of Failure Time Data*. Wiley, 1980 (veteran).
- Royston P, Altman DG. External validation of a Cox prognostic model: principles and methods.
  *BMC Medical Research Methodology* 2013;13:33 (gbsg).
- Fleming TR, Harrington DP. *Counting Processes and Survival Analysis*. Wiley, 1991 (pbc; Mayo Clinic trial 1974–1984).
- Detrano R, et al. International application of a new probability algorithm for the diagnosis
  of coronary artery disease. *American Journal of Cardiology* 1989 (heart).
