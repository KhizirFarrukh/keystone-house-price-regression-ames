"""Turn a cleaned sale record into model features."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from keystone.data import ABSENT

QUALITY = {ABSENT: 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
FINISH = {ABSENT: 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}

# Words with a natural order become numbers, so models can use that order.
ORDINAL = {
    **dict.fromkeys(
        ["exter_qual", "exter_cond", "bsmt_qual", "bsmt_cond", "heating_qc", "kitchen_qual",
         "fireplace_qu", "garage_qual", "garage_cond", "pool_qc"], QUALITY),
    **dict.fromkeys(["bsmtfin_type_1", "bsmtfin_type_2"], FINISH),
    "bsmt_exposure": {ABSENT: 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "garage_finish": {ABSENT: 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6,
                   "Typ": 7},
    "lot_shape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "land_slope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "paved_drive": {"N": 0, "P": 1, "Y": 2},
    "central_air": {"N": 0, "Y": 1},
}  # fmt: skip
CATEGORICAL = [
    "ms_subclass", "ms_zoning", "street", "alley", "land_contour", "utilities", "lot_config",
    "neighborhood", "condition_1", "condition_2", "bldg_type", "house_style", "roof_style",
    "roof_matl", "exterior_1st", "exterior_2nd", "mas_vnr_type", "foundation", "heating",
    "electrical", "garage_type", "fence", "misc_feature", "sale_type", "sale_condition",
]  # fmt: skip
AREAS = [
    "lot_frontage", "lot_area", "mas_vnr_area", "bsmtfin_sf_1", "bsmtfin_sf_2", "bsmt_unf_sf",
    "total_bsmt_sf", "1st_flr_sf", "2nd_flr_sf", "low_qual_fin_sf", "gr_liv_area", "garage_area",
    "wood_deck_sf", "open_porch_sf", "enclosed_porch", "3ssn_porch", "screen_porch", "pool_area",
    "misc_val", "total_sf", "porch_sf",
]  # fmt: skip
COUNTS = [
    "overall_qual", "overall_cond", "bsmt_full_bath", "bsmt_half_bath", "full_bath", "half_bath",
    "bedroom_abvgr", "kitchen_abvgr", "totrms_abvgrd", "fireplaces", "garage_cars", "year_built",
    "year_remod_add", "yr_sold", "mo_sold", "baths", "age", "years_since_remodel", "garage_age",
    "remodeled", "is_new",
]  # fmt: skip
NUMERIC = [*AREAS, *COUNTS, *ORDINAL]

# Related features are reported together, because "size" is a clearer reason than five areas.
THEMES = {
    "House size": ["1st_flr_sf", "2nd_flr_sf", "low_qual_fin_sf", "gr_liv_area", "total_sf",
                   "totrms_abvgrd", "bedroom_abvgr"],
    "Overall quality": ["overall_qual"],
    "Condition and upkeep": ["overall_cond", "functional", "exter_cond"],
    "Neighborhood and location": ["neighborhood", "ms_zoning", "condition_1", "condition_2",
                                  "street", "alley", "utilities"],
    "Age and remodeling": ["year_built", "year_remod_add", "age", "years_since_remodel",
                           "remodeled", "is_new"],
    "Lot": ["lot_frontage", "lot_area", "lot_shape", "land_contour", "lot_config", "land_slope"],
    "Basement": ["bsmtfin_sf_1", "bsmtfin_sf_2", "bsmt_unf_sf", "total_bsmt_sf", "bsmt_qual",
                 "bsmt_cond", "bsmt_exposure", "bsmtfin_type_1", "bsmtfin_type_2"],
    "Kitchen and bathrooms": ["kitchen_qual", "kitchen_abvgr", "bsmt_full_bath", "bsmt_half_bath",
                              "full_bath", "half_bath", "baths"],
    "Garage and driveway": ["garage_area", "garage_cars", "garage_age", "garage_qual",
                            "garage_cond", "garage_finish", "garage_type", "paved_drive"],
    "Building type and style": ["ms_subclass", "bldg_type", "house_style", "roof_style",
                                "roof_matl", "foundation"],
    "Exterior finish": ["exterior_1st", "exterior_2nd", "mas_vnr_type", "mas_vnr_area",
                        "exter_qual"],
    "Heating and cooling": ["heating", "heating_qc", "central_air", "electrical"],
    "Fireplace": ["fireplaces", "fireplace_qu"],
    "Porch, pool and extras": ["wood_deck_sf", "open_porch_sf", "enclosed_porch", "3ssn_porch",
                               "screen_porch", "porch_sf", "pool_area", "pool_qc", "fence",
                               "misc_feature", "misc_val"],
    "Sale timing and terms": ["yr_sold", "mo_sold", "sale_type", "sale_condition"],
}  # fmt: skip
THEME_OF = {feature: theme for theme, features in THEMES.items() for feature in features}


class HouseFeatures(TransformerMixin, BaseEstimator):
    """Fill unknown values, encode ordered words and add combined features.

    Fill-in values are learned in fit(), so inside cross-validation they only ever come from
    the training fold.
    """

    def fit(self, X: pd.DataFrame, y=None):
        numeric = [c for c in X if c not in ORDINAL and c not in CATEGORICAL and c != "saleprice"]
        self.medians_ = X[numeric].median()
        self.modes_ = {c: X[c].mode().iloc[0] for c in [*ORDINAL, *CATEGORICAL]}
        # Lots on one street tend to be alike, so frontage is filled by neighborhood.
        self.frontage_ = X.groupby("neighborhood")["lot_frontage"].median().dropna()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns="saleprice", errors="ignore").copy()
        df["lot_frontage"] = df["lot_frontage"].fillna(df["neighborhood"].map(self.frontage_))
        # A house without a garage has no garage year; its own year keeps the age neutral.
        df["garage_yr_blt"] = df["garage_yr_blt"].fillna(df["year_built"])
        df = df.fillna(self.medians_)
        for column, mode in self.modes_.items():
            df[column] = df[column].astype(object).where(df[column].notna(), mode)
        for column, order in ORDINAL.items():
            df[column] = df[column].map(order).astype(float)
        for column in CATEGORICAL:
            df[column] = df[column].astype(str)

        df["total_sf"] = df["total_bsmt_sf"] + df["1st_flr_sf"] + df["2nd_flr_sf"]
        df["porch_sf"] = df[["open_porch_sf", "enclosed_porch", "3ssn_porch", "screen_porch"]].sum(
            axis=1
        )
        df["baths"] = (
            df["full_bath"] + df["bsmt_full_bath"] + 0.5 * (df["half_bath"] + df["bsmt_half_bath"])
        )
        # A few houses were sold before they were finished, which would give a negative age.
        df["age"] = (df["yr_sold"] - df["year_built"]).clip(lower=0)
        df["years_since_remodel"] = (df["yr_sold"] - df["year_remod_add"]).clip(lower=0)
        df["garage_age"] = (df["yr_sold"] - df["garage_yr_blt"]).clip(lower=0)
        df["remodeled"] = (df["year_remod_add"] > df["year_built"]).astype(float)
        df["is_new"] = (df["yr_sold"] <= df["year_built"]).astype(float)
        return df[[*NUMERIC, *CATEGORICAL]]


def column_audit(df: pd.DataFrame) -> pd.DataFrame:
    """For each source column: how it is treated and what its gaps mean."""
    rows = []
    for column in df.columns.drop("saleprice"):
        kind = (
            "ordered words" if column in ORDINAL
            else "category" if column in CATEGORICAL
            else "number"
        )  # fmt: skip
        rows.append(
            {
                "column": column,
                "treated_as": kind,
                "feature_absent": int((df[column] == ABSENT).sum()),
                "value_unknown": int(df[column].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def log_areas(X):
    return np.log1p(X)
