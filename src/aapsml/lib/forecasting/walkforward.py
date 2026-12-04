"""Walk-forward evaluation: retrain and test week by week instead of on one split.

The first days are training only. After that, each fold is a test window, scored by models trained on everything before
it (an expanding window), with a gap of the longest horizon so no training target falls inside the fold. Per fold:
point forecasts (persistence, AAPS, ridge on CGM, gradient boosting on everything) and low-glucose classification
(AAPS's curve minimum, the classifier, the onset classifier), the latter on all origins and on "not low now" origins.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import feature_groups, features_from_tables
from aapsml.lib.forecasting.lows import SETTINGS as LOWS
from aapsml.lib.forecasting.lows import add_window_targets, fit_classifier, model_inputs
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import fit_change_model, make_gbm, naive_forecasts
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import LOW


class WalkForwardSettings(BaseModel):
    """How long the first training span is and how long each test fold is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_train_days: int = Field(gt=0)
    fold_days: int = Field(gt=0)


SETTINGS = config_for(__name__, WalkForwardSettings)


@dataclass(frozen=True)
class Fold:
    """One test window."""

    number: int
    start: pd.Timestamp
    stop: pd.Timestamp


@dataclass(frozen=True)
class WalkForward:
    """Metrics per fold, their summary, and every out-of-fold forecast."""

    per_fold: pd.DataFrame
    summary: pd.DataFrame
    forecasts: pd.DataFrame


def make_folds(t0: pd.Series) -> list[Fold]:
    """Consecutive test windows after the first training span; a leftover under half a fold joins the last one."""
    start = t0.min().normalize() + pd.Timedelta(days=SETTINGS.first_train_days)
    end = t0.max() + pd.Timedelta(seconds=1)
    step = pd.Timedelta(days=SETTINGS.fold_days)
    folds: list[Fold] = []
    while start < end:
        stop = start + step if end - (start + step) >= step / 2 else end
        folds.append(Fold(len(folds), start, stop))
        start = stop
    return folds


def forecast_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    inputs: list[str],
    fold: Fold,
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    """Point forecasts for one fold: metric rows and the forecasts themselves."""
    cgm_columns = feature_groups(train).cgm_only
    rows: list[dict[str, object]] = []
    tables = []
    for horizon in MODELS.horizons:
        target = f"target_{horizon}"
        fit_rows = train.dropna(subset=[target])
        test_rows = test.dropna(subset=[target, f"aaps_selected_{horizon}"])
        if test_rows.empty:
            continue
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=MODELS.ridge_alpha))
        forecasts = {
            "persistence": naive_forecasts(test_rows, horizon)["persistence"],
            "AAPS:selected": test_rows[f"aaps_selected_{horizon}"].to_numpy(),
            "ridge_cgm": fit_change_model(ridge, fit_rows, test_rows, cgm_columns, target),
            "gbm_full": fit_change_model(make_gbm(), fit_rows, test_rows, inputs, target),
        }
        actual = test_rows[target].to_numpy()
        for method, forecast in forecasts.items():
            error = forecast - actual
            low = actual < LOW
            rows.append(
                {
                    "fold": fold.number,
                    "fold_start": f"{fold.start:%m-%d}",
                    "task": f"forecast {horizon} min",
                    "method": method,
                    "n": len(error),
                    "MAE": np.abs(error).mean(),
                    "bias": error.mean(),
                    f"MAE_<{LOW}": np.abs(error[low]).mean() if low.any() else np.nan,
                },
            )
        tables.append(
            pd.DataFrame(
                {"t0": test_rows["t0"].to_numpy(), "fold": fold.number, "horizon_min": horizon, "actual": actual}
                | forecasts,
            ),
        )
    return rows, tables


def classify_fold(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str], fold: Fold) -> list[dict[str, object]]:
    """Low-glucose warning scores for one fold, on all origins and on origins that are not low yet."""
    rows: list[dict[str, object]] = []
    for window in LOWS.windows_min:
        target, aaps_min = f"min_{window}", f"aaps_sel_min_{window}"
        fit_rows = train.dropna(subset=[target])
        test_rows = test.dropna(subset=[target, aaps_min])
        scores = {
            "AAPS selected curve": -test_rows[aaps_min].to_numpy(),
            "classifier": fit_classifier(fit_rows, inputs, target).predict_proba(test_rows[inputs])[:, 1],
            "onset classifier": fit_classifier(fit_rows[fit_rows["lag_0"] >= LOW], inputs, target).predict_proba(
                test_rows[inputs],
            )[:, 1],
        }
        for subset, mask in (
            ("all", np.ones(len(test_rows), bool)),
            ("not low now", test_rows["lag_0"].to_numpy() >= LOW),
        ):
            is_low = (test_rows[target].to_numpy() < LOW)[mask]
            if is_low.sum() == 0 or is_low.all():
                continue
            for method, score in scores.items():
                if method == "onset classifier" and subset == "all":
                    continue
                rows.append(
                    {
                        "fold": fold.number,
                        "fold_start": f"{fold.start:%m-%d}",
                        "task": f"low within {window} min ({subset})",
                        "method": method,
                        "n": int(mask.sum()),
                        "lows": int(is_low.sum()),
                        "ROC_AUC": roc_auc_score(is_low, score[mask]),
                        "PR_AUC": average_precision_score(is_low, score[mask]),
                    },
                )
    return rows


def summarize_folds(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over folds, and how many folds each method beats AAPS."""
    rows = []
    for task, group in per_fold.groupby("task", sort=False):
        metric = "MAE" if str(task).startswith("forecast") else "PR_AUC"
        reference_name = "AAPS:selected" if metric == "MAE" else "AAPS selected curve"
        reference = group[group["method"] == reference_name].set_index("fold")[metric]
        for method, rows_of_method in group.groupby("method", sort=False):
            values = rows_of_method.set_index("fold")[metric]
            aligned = reference.reindex(values.index)
            better = values < aligned if metric == "MAE" else values > aligned
            rows.append(
                {
                    "task": task,
                    "method": method,
                    "metric": metric,
                    "folds": len(values),
                    "mean": values.mean(),
                    "std": values.std(),
                    "min": values.min(),
                    "max": values.max(),
                    "folds_better_than_AAPS": int(better.sum()) if method != reference_name else np.nan,
                },
            )
    return pd.DataFrame(rows).set_index(["task", "method"]).round(3)


def walk_forward(features: pd.DataFrame) -> WalkForward:
    """Retrain and test fold by fold."""
    inputs = model_inputs(features)
    gap = pd.Timedelta(minutes=max(MODELS.horizons))
    rows: list[dict[str, object]] = []
    forecasts: list[pd.DataFrame] = []
    for fold in make_folds(features["t0"]):
        train = features[features["t0"] < fold.start - gap]
        test = features[(features["t0"] >= fold.start) & (features["t0"] < fold.stop)]
        if test.empty:
            continue
        fold_rows, fold_forecasts = forecast_fold(train, test, inputs, fold)
        rows += fold_rows + classify_fold(train, test, inputs, fold)
        forecasts += fold_forecasts
    per_fold = pd.DataFrame(rows)
    return WalkForward(per_fold.round(4), summarize_folds(per_fold), pd.concat(forecasts, ignore_index=True))


def run_walkforward(processed_dir: Path, reports_dir: Path, episodes: bool = False) -> WalkForward:
    """Read the tables, run the walk-forward evaluation and save the reports."""
    tables = read_tables(processed_dir)
    features = add_window_targets(features_from_tables(tables, MODELS.horizons, episodes), tables)
    results = walk_forward(features)
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.per_fold.to_csv(reports_dir / "walkforward_folds.csv", index=False)
    results.summary.to_csv(reports_dir / "walkforward_summary.csv")
    results.forecasts.to_parquet(reports_dir / "walkforward_predictions.parquet", index=False)
    return results
