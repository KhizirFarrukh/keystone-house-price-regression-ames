"""Build a full house record from the few facts a person is likely to know."""

import pandas as pd

from keystone.data import ABSENT


def typical_house(df: pd.DataFrame) -> dict:
    """The most ordinary single-family house in the training data."""
    usual = df[(df["bldg_type"] == "1Fam") & (df["sale_condition"] == "Normal")]
    usual = usual.drop(columns="saleprice")
    return {
        c: float(usual[c].median())
        if pd.api.types.is_numeric_dtype(usual[c])
        else usual[c].mode().iloc[0]
        for c in usual
    }


def complete(typical: dict, facts: dict) -> pd.DataFrame:
    """Start from a typical house, apply the given facts and keep the rest consistent."""
    house = typical | {k: v for k, v in facts.items() if v is not None}
    house["gr_liv_area"] = house["1st_flr_sf"] + house["2nd_flr_sf"] + house["low_qual_fin_sf"]
    if "house_style" not in facts:
        house["house_style"] = "2Story" if house["2nd_flr_sf"] > 0 else "1Story"
        house["ms_subclass"] = "type_60" if house["2nd_flr_sf"] > 0 else "type_20"
    # Rooms are not asked for, so they follow the size of the house.
    house["totrms_abvgrd"] = max(house["bedroom_abvgr"] + 2, round(house["gr_liv_area"] / 230))
    if facts.get("year_remod_add") is None:
        house["year_remod_add"] = max(house["year_built"], 1950.0)

    basement = house["total_bsmt_sf"]
    finished_share = typical["bsmtfin_sf_1"] / typical["total_bsmt_sf"]
    house["bsmtfin_sf_1"] = basement * finished_share
    house["bsmtfin_sf_2"] = 0.0
    house["bsmt_unf_sf"] = basement * (1 - finished_share)
    if basement == 0:
        for column in ("bsmt_qual", "bsmt_cond", "bsmt_exposure", "bsmtfin_type_1",
                       "bsmtfin_type_2"):  # fmt: skip
            house[column] = ABSENT
        house["bsmt_full_bath"] = house["bsmt_half_bath"] = 0.0

    house["garage_yr_blt"] = house["year_built"]
    house["garage_area"] = house["garage_cars"] * typical["garage_area"] / typical["garage_cars"]
    if house["garage_cars"] == 0:
        house["garage_yr_blt"] = None
        for column in ("garage_type", "garage_finish", "garage_qual", "garage_cond"):
            house[column] = ABSENT
    if house["fireplaces"] == 0:
        house["fireplace_qu"] = ABSENT
    elif house["fireplace_qu"] == ABSENT:
        house["fireplace_qu"] = "TA"
    row = pd.DataFrame([house])
    row["garage_yr_blt"] = row["garage_yr_blt"].astype(float)
    return row
