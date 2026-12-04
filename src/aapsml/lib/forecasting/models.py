"""Train forecasting models and compare them with AAPS and naive forecasts on a chronological split.

Models train on the earliest share of the forecast origins and are scored on the rest, with a gap of the longest
horizon between, so no training target falls inside the test period. Every method is scored on the same (t0, horizon)
pairs: loop runs in the test period with a complete CGM history, an observed target and an AAPS forecast.

- persistence     glucose stays at the latest reading
- linear          least-squares trend over the last 15 minutes, extrapolated
- AAPS:selected   oref's selected curve (see aapsml.lib.forecasting.oref)
- AAPS:IOB        oref's insulin-only curve
- ridge_cgm       linear regression on CGM history and time of day
- gbm_cgm         gradient boosting on the same inputs
- gbm_full        plus insulin, carbs and AAPS's IOB/COB/autosens state
- gbm_hybrid      plus AAPS's own forecast at that horizon

The learned models predict the change from the latest reading. Glucose is in mmol/L.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import feature_groups, features_from_tables
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.units import HIGH, LOW


class GbmSettings(BaseModel):
    """Gradient boosting hyperparameters, shared by every gradient-boosted model in the project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_iter: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    max_leaf_nodes: int = Field(gt=1)
    min_samples_leaf: int = Field(gt=0)
    l2_regularization: float = Field(ge=0)
    validation_fraction: float = Field(gt=0, lt=1)


class ModelSettings(BaseModel):
    """Horizons, the split, and the models' settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizons: list[int]
    test_fraction: float = Field(gt=0, lt=1)
    trend_minutes: list[int]
    ridge_alpha: float = Field(gt=0)
    gbm: GbmSettings


SETTINGS = config_for(__name__, ModelSettings)


@dataclass(frozen=True)
class ModelComparison:
    """Scores per horizon and method, every test forecast, and the periods used."""

    scores: pd.DataFrame
    forecasts: pd.DataFrame
    low_warnings: pd.DataFrame
    train_period: str
    test_period: str


def chronological_split(df: pd.DataFrame, test_fraction: float, gap_min: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Earlier rows for training and later rows for testing, with a gap so no training target is in the test."""
    # pandas-stubs types the quantile of any Series as a float; for a datetime column it is a Timestamp.
    cut = cast(pd.Timestamp, df["t0"].quantile(1 - test_fraction))
    return df[df["t0"] < cut - pd.Timedelta(minutes=gap_min)], df[df["t0"] >= cut]


def naive_forecasts(df: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    """Persistence, and a least-squares trend over the recent readings extrapolated to the horizon."""
    minutes = np.array([-m for m in SETTINGS.trend_minutes], dtype=float)
    centred = minutes - minutes.mean()
    recent = df[[f"lag_{m}" for m in SETTINGS.trend_minutes]].to_numpy()
    slope = ((recent - recent.mean(axis=1, keepdims=True)) * centred).sum(axis=1) / (centred**2).sum()
    lead = df["lag0_age_min"].to_numpy() if "lag0_age_min" in df else 0.0
    latest = df["lag_0"].to_numpy()
    return {"persistence": latest, "linear": latest + slope * (horizon + lead)}


def score_forecast(forecast: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """MAE and RMSE overall, and MAE where the outcome was low or high."""
    error = forecast - actual
    low, high = actual < LOW, actual > HIGH
    return {
        "n": float(len(error)),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        f"MAE_<{LOW}": float(np.abs(error[low]).mean()) if low.any() else np.nan,
        f"MAE_>{HIGH}": float(np.abs(error[high]).mean()) if high.any() else np.nan,
    }


def make_gbm(loss: str = "squared_error", quantile: float | None = None) -> HistGradientBoostingRegressor:
    """A gradient-boosted regressor with the project's hyperparameters."""
    settings = SETTINGS.gbm
    return HistGradientBoostingRegressor(
        loss=loss,
        quantile=quantile,
        max_iter=settings.max_iter,
        learning_rate=settings.learning_rate,
        max_leaf_nodes=settings.max_leaf_nodes,
        min_samples_leaf=settings.min_samples_leaf,
        l2_regularization=settings.l2_regularization,
        early_stopping=True,
        validation_fraction=settings.validation_fraction,
        random_state=0,
    )


class Regressor(Protocol):
    """Anything with scikit-learn's fit and predict."""

    def fit(self, x: pd.DataFrame, y: pd.Series) -> object:
        """Learn from the training rows."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict for new rows."""


def fit_change_model(
    model: Regressor,
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    target: str,
) -> np.ndarray:
    """Fit a model on the change from the latest reading and return its test forecasts as glucose levels."""
    model.fit(train[columns], train[target] - train["lag_0"])
    forecast: np.ndarray = test["lag_0"].to_numpy() + model.predict(test[columns])
    return forecast


def forecasts_for_horizon(train: pd.DataFrame, test: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    """Every method's forecast for one horizon, on the same test rows."""
    groups = feature_groups(train)
    target = f"target_{horizon}"
    full = groups.base + groups.aaps_state
    hybrid = [*full, f"aaps_selected_{horizon}", f"aaps_iob_{horizon}", "aaps_eventual_bg"]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=SETTINGS.ridge_alpha))
    forecasts = naive_forecasts(test, horizon)
    forecasts["AAPS:selected"] = test[f"aaps_selected_{horizon}"].to_numpy()
    if test[f"aaps_iob_{horizon}"].notna().all():
        forecasts["AAPS:IOB"] = test[f"aaps_iob_{horizon}"].to_numpy()
    forecasts["ridge_cgm"] = fit_change_model(ridge, train, test, groups.cgm_only, target)
    forecasts["gbm_cgm"] = fit_change_model(make_gbm(), train, test, groups.cgm_only, target)
    forecasts["gbm_full"] = fit_change_model(make_gbm(), train, test, full, target)
    forecasts["gbm_hybrid"] = fit_change_model(make_gbm(), train, test, hybrid, target)
    return forecasts


def low_warning_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Bias, and how well each method's forecast warns of glucose below the low threshold.

    recall: share of actual lows that were forecast as lows. precision: share of forecast lows that were lows.
    """
    methods = [c for c in forecasts.columns if c not in ("t0", "horizon_min", "actual")]
    rows = []
    for horizon, group in forecasts.groupby("horizon_min"):
        actual_low = group["actual"] < LOW
        for method in methods:
            forecast_low = group[method] < LOW
            hits = (forecast_low & actual_low).sum()
            rows.append(
                {
                    "horizon_min": horizon,
                    "method": method,
                    "bias": (group[method] - group["actual"]).mean(),
                    "lows": int(actual_low.sum()),
                    "warnings": int(forecast_low.sum()),
                    "recall": hits / max(actual_low.sum(), 1),
                    "precision": hits / max(forecast_low.sum(), 1),
                },
            )
    return pd.DataFrame(rows).set_index(["horizon_min", "method"]).round(2)


def _period(df: pd.DataFrame) -> str:
    return f"{df['t0'].min():%Y-%m-%d} -> {df['t0'].max():%Y-%m-%d} ({len(df)} origins)"


def compare_models(features: pd.DataFrame) -> ModelComparison:
    """Train on the earlier period and score every method on the later one, horizon by horizon."""
    train, test = chronological_split(features, SETTINGS.test_fraction, max(SETTINGS.horizons))
    scores, all_forecasts = [], []
    for horizon in SETTINGS.horizons:
        target = f"target_{horizon}"
        fit_rows = train.dropna(subset=[target])
        test_rows = test.dropna(subset=[target, f"aaps_selected_{horizon}"])
        forecasts = forecasts_for_horizon(fit_rows, test_rows, horizon)
        actual = test_rows[target].to_numpy()
        scores += [{"horizon_min": horizon, "method": m, **score_forecast(f, actual)} for m, f in forecasts.items()]
        all_forecasts.append(
            pd.DataFrame({"t0": test_rows["t0"].to_numpy(), "horizon_min": horizon, "actual": actual} | forecasts),
        )
    forecast_table = pd.concat(all_forecasts, ignore_index=True)
    return ModelComparison(
        scores=pd.DataFrame(scores).set_index(["horizon_min", "method"]).round(2),
        forecasts=forecast_table,
        low_warnings=low_warning_table(forecast_table),
        train_period=_period(train),
        test_period=_period(test),
    )


def run_model_comparison(processed_dir: Path, reports_dir: Path) -> ModelComparison:
    """Read the tables, compare every model on the chronological split and save the reports."""
    features = features_from_tables(read_tables(processed_dir), SETTINGS.horizons)
    comparison = compare_models(features)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison.scores.to_csv(reports_dir / "model_comparison.csv")
    comparison.low_warnings.to_csv(reports_dir / "low_warnings.csv")
    comparison.forecasts.to_parquet(reports_dir / "test_predictions.parquet", index=False)
    return comparison
