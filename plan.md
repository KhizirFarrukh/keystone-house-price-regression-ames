# Plan: Keystone (House Price Regression (Ames))

## Objective

**Given:** 79 attributes of a house in Ames, Iowa.

**Produce:** predicted sale price.

## Success criteria

- The targets under Evaluation below are met, or the shortfall is explained.
- A working deliverable: a prediction API that returns a price and the top contributing features.
- Another person can reproduce the results from a clean clone.

## Phases

### Phase 0: Setup and data

- Create the environment and pin dependencies.
- Obtain the data from the sources in [info.md](info.md), read the licence terms and record versions.
- Note the known issues before modelling: About 1,460 training sales. Many "missing" values actually mean the feature is absent (no garage, no pool). The original Ames data is documented by De Cock (2011).
- Fix the evaluation split and random seeds before training anything.

### Phase 1: Audit the columns

Classify each feature as numeric, ordinal or nominal and decide what a missing value means for each one.

### Phase 2: Transform

Log-transform the target and skewed predictors, encode quality grades ordinally, and add total area, age-at-sale and remodel features.

### Phase 3: Model

Fit Ridge and Lasso, then LightGBM and CatBoost, all with the same folds.

### Phase 4: Stack

Blend out-of-fold predictions with a simple linear meta-model and check the gain is real.

### Phase 5: Package and write up

- Build the deliverable: a prediction API that returns a price and the top contributing features.
- Add tests for data processing and evaluation code.
- Write up results, failure cases and limitations, and update the README with run instructions.

## Models to compare

Median price, Ridge, Lasso, LightGBM, CatBoost, stacked ensemble.

Start with the simplest option and keep each added piece of complexity only if it measurably helps.

## Evaluation

Cross-validated RMSLE; target below 0.13. Inspect residuals by neighbourhood and price band.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| A few very large, cheap houses distort the fit | Identify them explicitly and report results with and without |
| Stacking leakage | Train the meta-model on out-of-fold predictions only |

## Tools

Python, pandas, scikit-learn, LightGBM, CatBoost, FastAPI

## Progress

- [ ] Phase 0: Setup and data
- [ ] Phase 1: Audit the columns
- [ ] Phase 2: Transform
- [ ] Phase 3: Model
- [ ] Phase 4: Stack
- [ ] Phase 5: Package and write up
