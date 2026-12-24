"""Compare the models, choose one by a fixed rule, then test it once on held-out houses."""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from keystone import data
from keystone.features import column_audit
from keystone.models import best_device, candidates
from keystone.typical import typical_house

REPORTS = Path("reports")
MODEL_PATH = Path("models/keystone.joblib")
FOLDS = 5
REPEATS = 2
COVERAGE = 0.9


def score(y, predicted) -> dict[str, float]:
    """RMSLE plus two figures that are easier to picture. Inputs are log prices."""
    y, predicted = np.asarray(y), np.asarray(predicted)
    price, guess = np.exp(y), np.exp(predicted)
    return {
        "rmsle": float(np.sqrt(np.mean((y - predicted) ** 2))),
        "mean_error_dollars": float(np.abs(price - guess).mean()),
        "median_error_percent": float(np.median(np.abs(price - guess) / price) * 100),
    }


def make_folds(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        fold
        for repeat in range(REPEATS)
        for fold in KFold(FOLDS, shuffle=True, random_state=repeat).split(np.arange(count))
    ]


def out_of_fold(model, df: pd.DataFrame, folds) -> list[np.ndarray]:
    y = data.target(df)
    return [clone(model).fit(df.iloc[tr], y[tr]).predict(df.iloc[va]) for tr, va in folds]


def paired_gaps(fold_scores: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """How far each model is behind the best one, compared fold by fold.

    Some folds are harder than others for every model. Comparing on the same fold removes
    that shared noise. Repeats reuse the same houses, so the standard error uses the number
    of folds and not the number of fits.
    """
    best = min(fold_scores, key=lambda name: np.mean(fold_scores[name]))
    gaps = {}
    for name, values in fold_scores.items():
        difference = np.array(values) - np.array(fold_scores[best])
        gaps[name] = {
            "gap": float(difference.mean()),
            "standard_error": float(difference.std(ddof=1) / np.sqrt(FOLDS)),
        }
    return gaps


def choose(gaps: dict[str, dict[str, float]]) -> str:
    """Pick the first (simplest) model whose gap to the best is within one standard error."""
    return next(name for name, g in gaps.items() if g["gap"] <= g["standard_error"])


def error_table(df: pd.DataFrame, predicted: np.ndarray, key: pd.Series) -> list[dict]:
    price, guess = df["saleprice"].to_numpy(), np.exp(predicted)
    frame = pd.DataFrame({"key": key.to_numpy(), "error": (guess - price) / price * 100})
    rows = []
    for name, group in frame.groupby("key", observed=True)["error"]:
        rows.append(
            {
                "group": str(name),
                "houses": len(group),
                "median_error_percent": float(group.abs().median()),
                "median_bias_percent": float(group.median()),
            }
        )
    return rows


def largest_miss(y, predicted) -> dict[str, float]:
    """How much one sale can move the score. RMSLE punishes a single big miss heavily."""
    error = np.asarray(predicted) - np.asarray(y)
    worst = int(np.argmax(np.abs(error)))
    rest = np.delete(error, worst)
    return {
        "price": float(np.exp(y[worst])),
        "estimate": float(np.exp(predicted[worst])),
        "rmsle_without_it": float(np.sqrt(np.mean(rest**2))),
    }


def coverage_by_price(y, predicted, half_width: float) -> dict[str, dict[str, float]]:
    """The range is meant to hold for 90% of all houses. Does it hold for cheap ones too?"""
    inside = np.abs(np.asarray(y) - predicted) <= half_width
    cheap = np.exp(y) < 100_000
    return {
        name: {"houses": int(part.sum()), "coverage": float(inside[part].mean())}
        for name, part in (("under $100k", cheap), ("$100k and over", ~cheap))
    }


def without_very_large(model, df: pd.DataFrame) -> dict:
    """The dataset's author advises removing houses over 4,000 sq ft. Does it matter?"""
    normal = (df["gr_liv_area"] <= data.VERY_LARGE).to_numpy()
    y = data.target(df)
    rows = {"trained_with": [], "trained_without": []}
    for tr, va in make_folds(len(df)):
        va = va[normal[va]]  # both versions are judged on the same ordinary houses
        for name, idx in (("trained_with", tr), ("trained_without", tr[normal[tr]])):
            fitted = clone(model).fit(df.iloc[idx], y[idx])
            rows[name].append(score(y[va], fitted.predict(df.iloc[va]))["rmsle"])
    return {
        "very_large_houses": int((~normal).sum()),
        **{name: float(np.mean(values)) for name, values in rows.items()},
    }


def predict_the_future(model, df: pd.DataFrame) -> dict:
    """Train on sales up to 2009 and predict 2010, as a real user would have to."""
    past, future = df[df["yr_sold"] < 2010], df[df["yr_sold"] == 2010]
    fitted = clone(model).fit(past, data.target(past))
    return {"train": len(past), "test": len(future)} | score(
        data.target(future), fitted.predict(future)
    )


def device_seconds(df: pd.DataFrame, device: str) -> dict[str, dict[str, float]]:
    y, result = data.target(df), {}
    for name in ("xgboost", "catboost"):
        result[name] = {}
        for option in dict.fromkeys(["cpu", device]):
            model = candidates(option)[name].fit(df, y)  # warm-up
            start = time.perf_counter()
            clone(model).fit(df, y)
            result[name][option] = time.perf_counter() - start
    return result


def plot_predictions(y, predicted, half_width: float) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    price, guess = np.exp(y) / 1000, np.exp(predicted) / 1000
    ends = np.array([price.min() * 0.9, price.max() * 1.1])
    ax.fill_between(ends, ends * np.exp(-half_width), ends * np.exp(half_width),
                    color="#2f6690", alpha=0.12, label="Likely range")  # fmt: skip
    ax.plot(ends, ends, color="black", lw=1)
    ax.scatter(price, guess, s=10, color="#2f6690", alpha=0.6)
    ax.set(xscale="log", yscale="log", xlabel="Actual price ($1,000)",
           ylabel="Predicted price ($1,000)", title="Held-out houses")  # fmt: skip
    ticks = [50, 100, 200, 400, 700]
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(ticks, ticks)
    ax.minorticks_off()
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS / "predictions.png", dpi=130)
    plt.close(fig)


def plot_reasons(contributions: pd.DataFrame) -> dict[str, float]:
    effect = (np.exp(contributions.abs().mean()) - 1) * 100
    effect = effect.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    effect.plot.barh(ax=ax, color="#588157")
    ax.set(xlabel="Average effect on price (%)", ylabel="", title="What moves the estimate")
    fig.tight_layout()
    fig.savefig(REPORTS / "reasons.png", dpi=130)
    plt.close(fig)
    return {k: float(v) for k, v in effect[::-1].items()}


def run(device: str | None = None) -> dict:
    device = device or best_device()
    print(f"Device for XGBoost and CatBoost: {device}")
    REPORTS.mkdir(exist_ok=True)
    df = data.load()
    column_audit(df).to_csv(REPORTS / "column_audit.csv", index=False, lineterminator="\n")
    train, test = data.split(df)
    y, y_test = data.target(train), data.target(test)

    folds = make_folds(len(train))
    models = candidates(device)
    summary, fold_scores, first_repeat = {}, {}, {}
    for name, model in models.items():
        predictions = out_of_fold(model, train, folds)
        rows = [score(y[va], p) for (_, va), p in zip(folds, predictions, strict=True)]
        fold_scores[name] = [r["rmsle"] for r in rows]
        summary[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[name]["rmsle_std"] = float(np.std(fold_scores[name], ddof=1))
        unseen = np.empty(len(train))
        for (_, va), p in list(zip(folds, predictions, strict=True))[:FOLDS]:
            unseen[va] = p
        first_repeat[name] = unseen
        s = summary[name]
        print(
            f"{name:9s} RMSLE {s['rmsle']:.4f}  typical error {s['median_error_percent']:.1f}%",
            flush=True,
        )
    gaps = paired_gaps(fold_scores)
    chosen = choose(gaps)
    print(f"Chosen: {chosen}")

    unseen = first_repeat[chosen]
    # Range that held for 90% of houses the model had not seen.
    half_width = float(np.quantile(np.abs(y - unseen), COVERAGE))
    bands = pd.cut(
        train["saleprice"], [0, 100_000, 150_000, 200_000, 300_000, 1_000_000],
        labels=["under $100k", "$100k-150k", "$150k-200k", "$200k-300k", "over $300k"],
    )  # fmt: skip

    final = clone(models[chosen]).fit(train, y)
    predicted = final.predict(test)
    normal = (test["gr_liv_area"] <= data.VERY_LARGE).to_numpy()
    plot_predictions(y_test, predicted, half_width)
    reasons = plot_reasons(final.contributions(test)[0])
    report = {
        "data": {
            "sales": len(df), "train": len(train), "test": len(test),
            "median_price": float(df["saleprice"].median()),
            "cells_feature_absent": int((df == data.ABSENT).sum().sum()),
            "cells_unknown": int(df.isna().sum().sum()),
        },
        "device": device,
        "cross_validation": summary,
        "gap_to_best": gaps,
        "chosen": chosen,
        "stack_weights": getattr(final, "weights_", None),
        "test": {
            **score(y_test, predicted),
            "median_model": score(y_test, models["median"].fit(train, y).predict(test)),
            "without_very_large": {"houses": int(normal.sum())}
            | score(y_test[normal], predicted[normal]),
            "range_half_width_percent": float((np.exp(half_width) - 1) * 100),
            "range_target_coverage": COVERAGE,
            "range_coverage": float((np.abs(y_test - predicted) <= half_width).mean()),
            "range_coverage_by_price": coverage_by_price(y_test, predicted, half_width),
            "largest_miss": largest_miss(y_test, predicted),
        },
        "errors_by_price": error_table(train, unseen, bands),
        "errors_by_neighborhood": error_table(train, unseen, train["neighborhood"]),
        "very_large_houses": without_very_large(models[chosen], train),
        "sold_in_2010": predict_the_future(models[chosen], df),
        "average_effect_percent": reasons,
        "fit_seconds": device_seconds(train, device),
    }  # fmt: skip
    (REPORTS / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": final, "name": chosen, "half_width": half_width,
            "typical": typical_house(train),
            "neighborhoods": sorted(train["neighborhood"].unique()),
        },
        MODEL_PATH,
    )  # fmt: skip
    t = report["test"]
    print(
        f"Held-out test: RMSLE {t['rmsle']:.4f}  typical error {t['median_error_percent']:.1f}%  "
        f"range covered {t['range_coverage']:.0%}"
    )
    return report
