# Keystone: House Price Estimates

Estimates the sale price of a house in Ames, Iowa, and shows a likely range and the reasons behind the number. Runs as a small web service that needs only one fact about the house to start.

## Results

One final test on 586 sales the model had never seen:

| | Typical error | Average error | RMSLE |
|---|---|---|---|
| Always guess the median price | 24.5% | $55,231 | 0.408 |
| **XGBoost (chosen)** | **4.7%** | **$12,748** | **0.126** |

Half of the estimates were within 4.7% of the real price. RMSLE is the usual score for this dataset (lower is better); the goal was below 0.13.

The service also gives a range meant to contain the real price 90% of the time. In the test it did for 90.6% of houses.

![Predicted against actual prices](reports/predictions.png)

### Comparing models

Cross-validation on the 2,344 training sales:

| Model | Typical error | RMSLE |
|---|---|---|
| Median price | 24.3% | 0.4089 |
| Ridge | 5.8% | 0.1172 |
| Lasso | 5.8% | 0.1171 |
| **XGBoost (chosen)** | **5.1%** | **0.1125** |
| CatBoost | 5.7% | 0.1199 |
| Stack of all four | 5.1% | 0.1110 |

The stack scored best, but its lead over XGBoost is smaller than the noise between folds. The simpler model was kept, by a rule set before training.

### What I learned

- **An empty cell can mean two things.** In this file, 15,030 cells say the house has no such feature (no garage, no pool), and 719 are blank, mostly because the value is unknown. By default, pandas treats both as missing.
- **Simple models get close.** With the same prepared features, linear regression came within one percentage point of the best model.
- **One sale can move the score.** A house sold for $12,789 was estimated at $52,270. Without that single sale, the test RMSLE would be 0.112 and not 0.126.
- **A random split is kinder than real life.** Trained on 2006 to 2009 and tested on 2010, RMSLE rises to 0.141 and misses the goal.
- **A GPU does not always help.** With 2,344 rows, CatBoost took 9.4 seconds to train on the GPU and 1.4 on the CPU. XGBoost was about even.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). The data downloads automatically (no account needed).

```bash
git clone https://github.com/KhizirFarrukh/keystone-house-price-regression-ames.git
cd keystone-house-price-regression-ames
uv sync
uv run keystone train
```

Training compares every model and took about 13 minutes on an RTX 4060 laptop GPU. Without a GPU it uses the CPU; `--device cpu` forces that.

Start the service and ask for an estimate:

```bash
uv run keystone serve
curl -X POST http://127.0.0.1:8000/estimate -H "Content-Type: application/json" -d '{"first_floor_sf": 1200, "second_floor_sf": 800, "neighborhood": "CollgCr", "overall_quality": 7, "year_built": 2003, "garage_cars": 2}'
```

```json
{
  "price": 192800,
  "likely_low": 165400,
  "likely_high": 224800,
  "compared_with_average_price": 166200,
  "reasons": [
    {"topic": "House size", "effect_percent": 11.8},
    {"topic": "Overall quality", "effect_percent": 6.2},
    {"topic": "Kitchen and bathrooms", "effect_percent": -5.6},
    {"topic": "Age and remodeling", "effect_percent": 5.2},
    {"topic": "Basement", "effect_percent": -3.1},
    {"topic": "Exterior finish", "effect_percent": -2.0}
  ],
  "assumed": ["basement_sf", "bedrooms", "central_air", "..."]
}
```

Only `first_floor_sf` is required. Anything left out is filled in from a typical house and listed under `assumed`. All fields are described at `http://127.0.0.1:8000/docs`, and `GET /neighborhoods` lists the valid names.

## How it works

1. **Data:** all 2,930 sales from the [original Ames file](http://jse.amstat.org/v19n3/decock/AmesHousing.txt) (De Cock, 2011), checked against a fixed checksum. The Kaggle version has only half of them with prices.
2. **Features:** graded words such as "Good" and "Fair" become ordered numbers. Total area, age, time since remodeling and bathroom count are added.
3. **Target:** the logarithm of the price, so a 10% miss counts the same for a cheap and an expensive house.
4. **Selection:** the simplest model whose gap to the best, compared fold by fold, is within one standard error.
5. **Range:** the error that 90% of houses stayed within during cross-validation.
6. **Reasons:** each feature's share of the estimate (SHAP values), grouped into topics such as "House size".

![What moves the estimate](reports/reasons.png)

## Limitations

- One small city, 2006 to 2010. It says nothing about prices today or elsewhere.
- Weaker on cheap houses. Under $100,000 the typical error is 11.5%, and estimates tend to be too high.
- The range has the same width in percent for every house, which is too narrow for cheap ones. Under $100,000 it held for only 67% of the 46 test houses, against 93% of the rest.
- Reasons explain the model, not the market. Adding a bathroom will not necessarily add that much value.
- Accuracy was measured with full records. Estimates from only a few facts will be less accurate, and that was not measured.

## Project layout

```text
src/keystone/   data, features, models, experiment, web service, command line
tests/          tests on made-up houses (no download needed)
notebooks/      report.ipynb, the full write-up
reports/        saved metrics, column audit and charts
```

More detail: [report notebook](notebooks/report.ipynb), [project description](info.md), [plan and what changed](plan.md).
