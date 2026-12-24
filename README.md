# Keystone: House Price Regression (Ames)

Predict residential sale prices from 79 explanatory features. Focus on missing-value strategy, skew correction, ordinal vs one-hot encoding, and stacked regressors (Ridge + LightGBM + CatBoost) scored on RMSLE.

> **Status: planning.** This repository currently holds the project documentation. There is no code and there are no results yet.

## What it does

Price estimation is a classic regression problem where careful feature treatment matters more than model choice.

| | |
|---|---|
| **Input** | 79 attributes of a house in Ames, Iowa |
| **Output** | predicted sale price |
| **Category** | Tabular Regression |
| **Difficulty** | Beginner |

## Planned work

1. **Audit the columns**
2. **Transform**
3. **Model**
4. **Stack**

The end product: a prediction API that returns a price and the top contributing features.

## Data

About 1,460 training sales. Many "missing" values actually mean the feature is absent (no garage, no pool). The original Ames data is documented by De Cock (2011).

- <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data>
- <http://jse.amstat.org/v19n3/decock/AmesHousing.txt>

Data is not stored in this repository. Download it into `data/` (git-ignored) and follow each source's licence and terms.

## Getting started

```bash
git clone <this-repository-url>
cd keystone-house-price-regression-ames
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

Run instructions will be added as the code is written.

**Planned stack:** Python, pandas, scikit-learn, LightGBM, CatBoost, FastAPI

## Planned layout

```text
data/        raw and processed data (not committed)
notebooks/   exploration
src/         pipeline, training and evaluation code
tests/       unit tests
reports/     figures and written results
```

## Documentation

- [plan.md](plan.md): how the work will be done
- [info.md](info.md): full project description
