# q35brand vs. GeoEyes vs. GE_BASELINE_OBL

This note compares the q35brand full XLRS-Bench result with the 650-sample
GeoEyes and GE_BASELINE_OBL runs. Category-weighted accuracy uses the official
XLRS-Bench category counts (3,080 samples in total):

| Category | XLRS weight |
|---|---:|
| Anomaly Detection and Interpretation (ADI) | 100 |
| Environmental condition reasoning (ECR) | 100 |
| Route planning (RP) | 100 |
| Counting with changing detection (CCD) | 60 |
| Counting with complex reasoning (CCR) | 100 |
| Overall counting (OC) | 60 |
| Regional counting (RC) | 100 |
| Overall Land use classification (OLUC) | 100 |
| Regional Land use classification (RLUC) | 200 |
| Object classification (OCL) | 800 |
| Object color (OCC) | 800 |
| Object motion state (OMS) | 60 |
| Object spatial relationship (OSR) | 500 |

## Full 13-category overview

| Pipeline | Result basis | Weighted correct equivalent | Weighted accuracy |
|---|---|---:|---:|
| q35brand | 3,080 full samples | 1,342.0 / 3,080 | **43.57%** |
| GE_BASELINE_OBL | 650 samples, category accuracy extrapolated | 1,306.4 / 3,080 | **42.42%** |
| GeoEyes (`rerun650`) | 650 samples, category accuracy extrapolated | 1,770.0 / 3,080 | **57.47%** |

## Ten-category comparison

`OCC`, `OCL`, and `OMS` are excluded. The remaining ten categories have a
combined XLRS weight of 1,420.

| Category | Weight | q35brand (full) | GE_BASELINE_OBL (650) | GeoEyes (650) |
|---|---:|---:|---:|---:|
| ADI | 100 | 76.00% | 64.00% | 70.00% |
| ECR | 100 | 76.00% | 80.00% | 86.00% |
| RP | 100 | 23.00% | 54.00% | 52.00% |
| CCD | 60 | 41.67% | 62.00% | 62.00% |
| CCR | 100 | 49.00% | 56.00% | 62.00% |
| OC | 60 | 26.67% | 36.00% | 34.00% |
| RC | 100 | 38.00% | 48.00% | 40.00% |
| OLUC | 100 | 32.00% | 4.00% | 2.00% |
| RLUC | 200 | 72.00% | 52.00% | 60.00% |
| OSR | 500 | 37.00% | 38.00% | 34.00% |

| Pipeline | Ten-category weighted correct equivalent | Ten-category weighted accuracy |
|---|---:|---:|
| q35brand (full 3,080) | 664.0 / 1,420 | **46.76%** |
| GE_BASELINE_OBL (650 extrapolated) | 658.8 / 1,420 | **46.39%** |
| GeoEyes (`rerun650`, extrapolated) | 659.6 / 1,420 | **46.45%** |

On these ten categories, q35brand is 0.31 percentage points above GeoEyes and
0.37 points above GE_BASELINE_OBL. GeoEyes is 0.06 points above
GE_BASELINE_OBL.

## Measurement notes

- q35brand uses the full 3,080-sample result in
  [`q35base/runs/xlrs-qwen35-full-combined.metrics.json`](xlrs-qwen35-full-combined.metrics.json).
  It has 1,342 correct predictions; one sample is unparsed and therefore
  counted incorrect in the 3,080 denominator.
- GE_BASELINE_OBL uses 50 samples per category (650 total). Its category
  accuracies are extrapolated to the official XLRS counts. Source artifact:
  `GeoEyes_no_tools_prompt/results_xlrs650_20260831/GeoEyes-no-tools-prompt-650/xlrs650_metrics.json`.
- GeoEyes uses the original tool-enabled `rerun650` 650-sample run. Its
  category accuracies are also extrapolated to the official XLRS counts.
  Source artifact:
  `GeoEyes/results_rerun650/GeoEyes-rerun650/xlrs650_metrics.json`.
- Consequently, q35brand is a full-dataset measurement, while the two GeoEyes
  columns are 650-sample category extrapolations and should not be interpreted
  as identical sampling estimators.
