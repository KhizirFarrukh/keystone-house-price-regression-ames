# Plan: Keystone (House Price Regression (Ames))

## Objective

**Given:** 79 attributes of a house in Ames, Iowa.

**Produce:** predicted sale price.

## Success criteria

- The targets under Evaluation below are met, or the shortfall is explained.
- A working deliverable: a prediction API that returns a price and the top contributing features.
- Another person can reproduce the results from a clean clone.

## Outcome

Complete. Results are in the [README](README.md). RMSLE was 0.1125 in cross-validation and 0.1263 on the held-out test (goal: below 0.13).

What changed from the original plan:

- **The original file replaced the Kaggle copy.** It has 2,930 priced sales instead of 1,460 and needs no account.
- **XGBoost replaced LightGBM,** because its standard Windows package can train on an NVIDIA GPU.
- **CatBoost splits on categories directly.** Its default category statistics took about a minute per fit. This was decided on speed, before looking at accuracy.
- **The stack was built but not chosen.** Its lead over XGBoost (0.0016) was smaller than one standard error (0.0021).
- **Added:** a held-out test used once, a likely range for each estimate, and a check that trains on 2006 to 2009 and predicts 2010. That check scored 0.1407, which misses the goal.

The very large houses named under Risks made no real difference: 0.1103 when trained with them and 0.1102 without.

## Phases

### Phase 0: Setup and data

- Create the environment and pin dependencies.
- Obtain the data from the sources in [info.md](info.md), read the licence terms and record versions.
- Note the known issues before modelling: 2,930 sales. Many "missing" values actually mean the feature is absent (no garage, no pool). The original Ames data is documented by De Cock (2011).
- Fix the evaluation split and random seeds before training anything.

### Phase 1: Audit the columns

Classify each feature as numeric, ordinal or nominal and decide what a missing value means for each one.

### Phase 2: Transform

Log-transform the target and skewed predictors, encode quality grades ordinally, and add total area, age-at-sale and remodel features.

### Phase 3: Model

Fit Ridge and Lasso, then XGBoost and CatBoost, all with the same folds.

### Phase 4: Stack

Blend out-of-fold predictions with a simple linear meta-model and check the gain is real.

### Phase 5: Package and write up

- Build the deliverable: a prediction API that returns a price and the top contributing features.
- Add tests for data processing and evaluation code.
- Write up results, failure cases and limitations, and update the README with run instructions.

## Models to compare

Median price, Ridge, Lasso, XGBoost, CatBoost, stacked ensemble.

Start with the simplest option and keep each added piece of complexity only if it measurably helps.

## Evaluation

Cross-validated RMSLE; target below 0.13. Inspect residuals by neighbourhood and price band.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| A few very large, cheap houses distort the fit | Identify them explicitly and report results with and without |
| Stacking leakage | Train the meta-model on out-of-fold predictions only |

## Tools

Python, pandas, scikit-learn, XGBoost, CatBoost, FastAPI, uv, pytest

## Progress

- [x] Phase 0: Setup and data
- [x] Phase 1: Audit the columns
- [x] Phase 2: Transform
- [x] Phase 3: Model
- [x] Phase 4: Stack
- [x] Phase 5: Package and write up
