"""Tests run on made-up houses, so they need no download and no GPU."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from keystone import data, experiment
from keystone.experiment import choose, paired_gaps, score
from keystone.features import (
    AREAS,
    CATEGORICAL,
    COUNTS,
    NUMERIC,
    ORDINAL,
    THEME_OF,
    HouseFeatures,
    column_audit,
)
from keystone.models import LinearPrice, StackedPrice, candidates, source_feature
from keystone.typical import complete, typical_house

MADE_LATER = {"total_sf", "porch_sf", "baths", "age", "years_since_remodel", "garage_age",
              "remodeled", "is_new"}  # fmt: skip


def make_houses(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    columns = {c: rng.uniform(0, 100, n).round() for c in AREAS if c not in MADE_LATER}
    columns |= {c: rng.integers(0, 3, n).astype(float) for c in COUNTS if c not in MADE_LATER}
    columns |= {c: rng.choice(list(order), n) for c, order in ORDINAL.items()}
    columns |= {c: rng.choice(["A", "B"], n) for c in CATEGORICAL}
    df = pd.DataFrame(columns)
    df["bldg_type"], df["sale_condition"] = "1Fam", "Normal"
    df["1st_flr_sf"] = rng.uniform(600, 2000, n).round()
    df["2nd_flr_sf"] = np.where(rng.random(n) < 0.5, 0, 700.0)
    df["low_qual_fin_sf"] = 0.0
    df["gr_liv_area"] = df["1st_flr_sf"] + df["2nd_flr_sf"]
    df["total_bsmt_sf"], df["bsmtfin_sf_1"] = df["1st_flr_sf"], df["1st_flr_sf"] / 2
    df["garage_area"], df["garage_cars"] = 480.0, 2.0
    df["overall_qual"] = rng.integers(3, 10, n).astype(float)
    df["year_built"] = rng.integers(1950, 2006, n).astype(float)
    df["year_remod_add"] = df["year_built"]
    df["garage_yr_blt"] = df["year_built"]
    df["yr_sold"] = 2008.0
    log_price = 10 + 0.12 * df["overall_qual"] + 0.0004 * df["gr_liv_area"]
    df["saleprice"] = np.exp(log_price + rng.normal(0, 0.05, n))
    return df


@pytest.fixture(scope="module")
def houses() -> pd.DataFrame:
    return make_houses()


def test_absent_and_unknown_are_kept_apart():
    text = "MS SubClass\tGarage Qual\tLot Frontage\n020\tNA\t60\n060\t\t\n"
    df = data.read(text)
    assert df["garage_qual"].tolist()[0] == data.ABSENT
    assert df["garage_qual"].isna().tolist() == [False, True]
    assert df["lot_frontage"].isna().tolist() == [False, True]
    assert df["ms_subclass"].tolist() == ["type_20", "type_60"]


def test_garage_from_the_future_is_corrected():
    df = pd.DataFrame({"garage_yr_blt": [2207.0, 1990.0], "yr_sold": 2007.0, "year_built": 2006.0})
    assert data.fix_errors(df)["garage_yr_blt"].tolist() == [2006.0, 1990.0]


def test_every_feature_has_one_theme_and_one_treatment():
    assert set(THEME_OF) == {*NUMERIC, *CATEGORICAL}
    assert len(NUMERIC) + len(CATEGORICAL) == len({*NUMERIC, *CATEGORICAL})


def test_features_have_no_gaps_and_use_only_fitted_values(houses):
    fitted = HouseFeatures().fit(houses)
    row = houses.head(1).copy()
    row[["lot_frontage", "mas_vnr_area", "garage_yr_blt"]] = np.nan
    row["electrical"] = None
    batch = pd.concat([row, houses.tail(20).assign(mas_vnr_area=9999.0)], ignore_index=True)
    alone, together = fitted.transform(row), fitted.transform(batch).head(1)
    assert not alone.isna().any().any()
    assert alone["mas_vnr_area"].iloc[0] == houses["mas_vnr_area"].median()
    assert together["mas_vnr_area"].iloc[0] == alone["mas_vnr_area"].iloc[0]


def test_price_never_reaches_the_features(houses):
    assert "saleprice" not in HouseFeatures().fit_transform(houses)
    changed = houses.assign(saleprice=1.0)
    model = LinearPrice().fit(houses, data.target(houses))
    np.testing.assert_array_equal(model.predict(houses), model.predict(changed))


def test_audit_counts_both_kinds_of_gap(houses):
    df = houses.copy()
    df["alley"] = [data.ABSENT] * 3 + [None] * 2 + ["Pave"] * (len(df) - 5)
    row = column_audit(df).set_index("column").loc["alley"]
    assert (row["feature_absent"], row["value_unknown"]) == (3, 2)


def test_source_feature_handles_similar_names():
    assert source_feature("cat__exterior_1st_VinylSd") == "exterior_1st"
    assert source_feature("cat__condition_2_Norm") == "condition_2"
    assert source_feature("num__age") == "age"


@pytest.mark.parametrize("name", ["ridge", "lasso", "xgboost", "catboost"])
def test_models_learn_and_reasons_add_up(houses, name):
    train, test = houses.iloc[:120], houses.iloc[120:]
    model = candidates("cpu")[name].fit(train, data.target(train))
    predicted = model.predict(test)
    guess = candidates("cpu")["median"].fit(train, data.target(train)).predict(test)
    truth = data.target(test)
    assert score(truth, predicted)["rmsle"] < 0.6 * score(truth, guess)["rmsle"]
    table, base = model.contributions(test)
    np.testing.assert_allclose(table.sum(axis=1) + base, predicted, atol=1e-3)


def test_stack_reasons_add_up_and_weights_are_not_negative(houses):
    model = StackedPrice({"ridge": LinearPrice("ridge"), "lasso": LinearPrice("lasso")})
    model.fit(houses, data.target(houses))
    table, base = model.contributions(houses.head(5))
    np.testing.assert_allclose(table.sum(axis=1) + base, model.predict(houses.head(5)), atol=1e-6)
    assert min(model.weights_.values()) >= 0


def test_choice_uses_paired_differences():
    # Fold difficulty varies a lot, but "good" beats "poor" on every single fold.
    good = [0.10, 0.20, 0.12, 0.18, 0.11]
    gaps = paired_gaps({"poor": [s + 0.01 for s in good], "good": good})
    assert choose(gaps) == "good"
    close = [s + d for s, d in zip(good, [0.004, -0.003, 0.002, -0.002, 0.001], strict=True)]
    assert choose(paired_gaps({"simple": close, "complex": good})) == "simple"


def test_completed_house_is_consistent(houses):
    typical = typical_house(houses)
    house = complete(typical, {"1st_flr_sf": 1000.0, "2nd_flr_sf": 500.0, "total_bsmt_sf": 0.0,
                               "garage_cars": 0.0, "year_built": 1960.0}).iloc[0]  # fmt: skip
    assert house["gr_liv_area"] == 1500
    assert house["bsmt_qual"] == house["garage_type"] == data.ABSENT
    assert house["bsmtfin_sf_1"] == house["garage_area"] == house["bsmt_full_bath"] == 0
    assert np.isnan(house["garage_yr_blt"]) and house["year_remod_add"] == 1960


@pytest.fixture(scope="module")
def client(tmp_path_factory, houses):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    model = LinearPrice().fit(houses, data.target(houses))
    joblib.dump({"model": model, "name": "ridge", "half_width": 0.2,
                 "typical": typical_house(houses), "neighborhoods": ["A", "B"]}, path)  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KEYSTONE_MODEL", str(path))
        from keystone.service import app

        with TestClient(app) as test_client:
            yield test_client


def test_service_estimates(client):
    small = client.post("/estimate", json={"first_floor_sf": 800}).json()
    large = client.post("/estimate", json={"first_floor_sf": 1900, "overall_quality": 9}).json()
    assert small["likely_low"] < small["price"] < small["likely_high"]
    assert large["price"] > small["price"]
    assert "neighborhood" in small["assumed"] and "overall_quality" not in large["assumed"]
    assert len(large["reasons"]) == 6


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"first_floor_sf": 10},
        {"first_floor_sf": 1000, "swimming_pools": 2},
        {"first_floor_sf": 1000, "neighborhood": "Atlantis"},
        {"first_floor_sf": 1000, "year_built": 2009, "year_sold": 2007},
        {"first_floor_sf": 1000, "year_built": 1990, "year_remodeled": 1980},
    ],
)
def test_service_rejects_bad_input(client, body):
    assert client.post("/estimate", json=body).status_code == 422


def test_largest_miss_reports_the_score_without_the_worst_sale():
    result = experiment.largest_miss(np.log([100.0, 200.0, 50.0]), np.log([100.0, 200.0, 100.0]))
    assert result["price"] == pytest.approx(50)
    assert result["estimate"] == pytest.approx(100)
    assert result["rmsle_without_it"] == pytest.approx(0)


def test_coverage_is_reported_separately_for_cheap_houses():
    y = np.log([50_000.0, 60_000.0, 200_000.0])
    result = experiment.coverage_by_price(y, y + [0.5, 0.0, 0.0], half_width=0.1)
    assert result["under $100k"] == {"houses": 2, "coverage": 0.5}
    assert result["$100k and over"] == {"houses": 1, "coverage": 1.0}
