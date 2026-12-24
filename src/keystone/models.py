"""Price models. All work on log prices and share one interface:

fit(houses, log_price), predict(houses) -> log price,
contributions(houses) -> (one column per theme, base value); they add up to the prediction.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from keystone.features import (
    AREAS,
    CATEGORICAL,
    COUNTS,
    NUMERIC,
    ORDINAL,
    THEME_OF,
    HouseFeatures,
    log_areas,
)


@lru_cache
def best_device() -> str:
    """Return 'cuda' if XGBoost can really train on a GPU here, otherwise 'cpu'."""
    if not xgb.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        # XGBoost falls back to the CPU with only a warning, so read back what it used.
        probe = xgb.XGBRegressor(n_estimators=1, device="cuda", verbosity=0)
        probe.fit(np.array([[0.0], [1.0]]), [0, 1])
        config = probe.get_booster().save_config()
        return "cuda" if '"device":"cuda' in config.replace(" ", "") else "cpu"
    except xgb.core.XGBoostError:
        return "cpu"


def source_feature(encoded: str) -> str:
    """'cat__neighborhood_NAmes' -> 'neighborhood', 'num__age' -> 'age'."""
    kind, rest = encoded.split("__", 1)
    if kind != "cat":
        return rest
    return max((c for c in CATEGORICAL if rest.startswith(f"{c}_")), key=len)


def by_theme(values: np.ndarray, features: list[str], index) -> pd.DataFrame:
    table = pd.DataFrame(values, columns=[THEME_OF[f] for f in features], index=index)
    return table.T.groupby(level=0).sum().T


class MedianPrice(BaseEstimator):
    """Baseline: the same typical price for every house."""

    def fit(self, X, y):
        self.value_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_)


class LinearPrice(BaseEstimator):
    """Ridge or Lasso on scaled features, with areas on a log scale."""

    def __init__(self, kind="ridge"):
        self.kind = kind

    def fit(self, X, y):
        areas = make_pipeline(
            FunctionTransformer(log_areas, feature_names_out="one-to-one"), StandardScaler()
        )
        one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                sparse_output=False)  # fmt: skip
        encode = ColumnTransformer(
            [
                ("area", areas, AREAS),
                ("num", StandardScaler(), [*COUNTS, *ORDINAL]),
                ("cat", one_hot, CATEGORICAL),
            ]
        )
        self.prepare_ = make_pipeline(HouseFeatures(), encode)
        Z = self.prepare_.fit_transform(X)
        if self.kind == "ridge":
            self.model_ = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(Z, y)
        else:
            self.model_ = LassoCV(alphas=np.logspace(-4, -1.5, 25), cv=5, max_iter=20000).fit(Z, y)
        self.center_ = Z.mean(axis=0)
        return self

    def predict(self, X):
        return self.model_.predict(self.prepare_.transform(X))

    def contributions(self, X):
        shift = (self.prepare_.transform(X) - self.center_) * self.model_.coef_
        names = [source_feature(n) for n in self.prepare_[-1].get_feature_names_out()]
        base = float(self.model_.intercept_ + self.center_ @ self.model_.coef_)
        return by_theme(shift, names, X.index), base


class XGBoostPrice(BaseEstimator):
    def __init__(self, device="cpu", seed=42):
        self.device = device
        self.seed = seed

    def fit(self, X, y):
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encode = ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", one_hot, CATEGORICAL)])
        self.prepare_ = make_pipeline(HouseFeatures(), encode)
        self.model_ = xgb.XGBRegressor(
            n_estimators=1200, learning_rate=0.03, max_depth=4, min_child_weight=3, subsample=0.7,
            colsample_bytree=0.4, reg_lambda=1.0, device=self.device, random_state=self.seed,
            verbosity=0, n_jobs=2,
        ).fit(self.prepare_.fit_transform(X), y)  # fmt: skip
        # Prediction is instant on a CPU, and a saved model must also load without a GPU.
        self.model_.set_params(device="cpu")
        return self

    def predict(self, X):
        return self.model_.predict(self.prepare_.transform(X)).astype(float)

    def contributions(self, X):
        matrix = xgb.DMatrix(self.prepare_.transform(X))
        values = self.model_.get_booster().predict(matrix, pred_contribs=True)
        names = [source_feature(n) for n in self.prepare_[-1].get_feature_names_out()]
        return by_theme(values[:, :-1], names, X.index), float(values[0, -1])


class CatBoostPrice(BaseEstimator):
    """CatBoost, with categories split on directly.

    Its default category statistics made each fit over ten times slower on this data, so
    one_hot_max_size is set above the largest category (28 neighborhoods) to skip them.
    """

    def __init__(self, device="cpu", seed=42):
        self.device = device
        self.seed = seed

    def fit(self, X, y):
        self.prepare_ = HouseFeatures().fit(X)
        self.model_ = CatBoostRegressor(
            iterations=1000, learning_rate=0.05, depth=5, l2_leaf_reg=3, one_hot_max_size=40,
            random_seed=self.seed,
            task_type="GPU" if self.device == "cuda" else "CPU", verbose=False,
            allow_writing_files=False,
        )  # fmt: skip
        self.model_.fit(self._pool(X, y))
        return self

    def _pool(self, X, y=None):
        return Pool(self.prepare_.transform(X), y, cat_features=CATEGORICAL)

    def predict(self, X):
        return self.model_.predict(self._pool(X))

    def contributions(self, X):
        values = self.model_.get_feature_importance(self._pool(X), type="ShapValues")
        return by_theme(values[:, :-1], [*NUMERIC, *CATEGORICAL], X.index), float(values[0, -1])


class StackedPrice(BaseEstimator):
    """A weighted blend. Weights are learned from predictions on houses each model never saw."""

    def __init__(self, members=None, seed=42):
        self.members = members
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        unseen = np.empty((len(X), len(self.members)))
        for train_idx, valid_idx in KFold(5, shuffle=True, random_state=self.seed).split(X):
            for j, member in enumerate(self.members.values()):
                fitted = clone(member).fit(X.iloc[train_idx], y[train_idx])
                unseen[valid_idx, j] = fitted.predict(X.iloc[valid_idx])
        blend = LinearRegression(positive=True).fit(unseen, y)
        self.weights_ = dict(zip(self.members, blend.coef_.tolist(), strict=True))
        self.intercept_ = float(blend.intercept_)
        self.fitted_ = {name: clone(m).fit(X, y) for name, m in self.members.items()}
        return self

    def predict(self, X):
        parts = [self.weights_[n] * m.predict(X) for n, m in self.fitted_.items()]
        return self.intercept_ + np.sum(parts, axis=0)

    def contributions(self, X):
        total, base = 0, self.intercept_
        for name, member in self.fitted_.items():
            table, member_base = member.contributions(X)
            total = total + self.weights_[name] * table
            base += self.weights_[name] * member_base
        return total, base


def candidates(device: str, seed: int = 42) -> dict[str, BaseEstimator]:
    """Ordered from simplest to most complex; the selection rule relies on this order."""
    single = {
        "ridge": LinearPrice("ridge"),
        "lasso": LinearPrice("lasso"),
        "xgboost": XGBoostPrice(device, seed),
        "catboost": CatBoostPrice(device, seed),
    }
    return {"median": MedianPrice(), **single, "stack": StackedPrice(single, seed)}
