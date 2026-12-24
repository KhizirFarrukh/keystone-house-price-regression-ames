# House Price Regression (Ames)

**Project name:** Keystone
**Category:** Tabular Regression
**Difficulty:** Beginner

## Overview

Predict residential sale prices from 79 explanatory features. Focus on missing-value strategy, skew correction, ordinal vs one-hot encoding, and stacked regressors (Ridge + LightGBM + CatBoost) scored on RMSLE.

## Motivation

Price estimation is a classic regression problem where careful feature treatment matters more than model choice.

## Problem definition

- **Input:** 79 attributes of a house in Ames, Iowa
- **Output:** predicted sale price

## Data

About 1,460 training sales. Many "missing" values actually mean the feature is absent (no garage, no pool). The original Ames data is documented by De Cock (2011).

- <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data>
- <http://jse.amstat.org/v19n3/decock/AmesHousing.txt>

## Approach

- **Audit the columns:** Classify each feature as numeric, ordinal or nominal and decide what a missing value means for each one.
- **Transform:** Log-transform the target and skewed predictors, encode quality grades ordinally, and add total area, age-at-sale and remodel features.
- **Model:** Fit Ridge and Lasso, then LightGBM and CatBoost, all with the same folds.
- **Stack:** Blend out-of-fold predictions with a simple linear meta-model and check the gain is real.

**Models compared:** Median price, Ridge, Lasso, LightGBM, CatBoost, stacked ensemble.

## How success is measured

Cross-validated RMSLE; target below 0.13. Inspect residuals by neighbourhood and price band.

## Challenges

- A few very large, cheap houses distort the fit.
- Stacking leakage.

## Deliverable

A prediction API that returns a price and the top contributing features.

## Technology

Python, pandas, scikit-learn, LightGBM, CatBoost, FastAPI

## Possible extensions

- Add prediction intervals with conformalised quantile regression.
