"""Low glucose as its own problem: a hypo classifier and quantile forecasts, against AAPS.

1. Classifier: P(any CGM reading below the low threshold in (t0, t0 + window]). AAPS's equivalent warning is its
   selected curve dipping below the threshold within the window; its score is that curve's minimum. Scored by ROC AUC
   and average precision (PR AUC), plus the classifier's precision at AAPS's recall and its recall at AAPS's number of
   warnings. The "not low now" rows keep only origins whose latest reading is not low: predicting the start of a low.
   There the onset classifier, trained only on such origins, is also scored.
2. Quantile forecasts: gradient boosting with pinball loss for low, middle and high percentiles of glucose at t0 + h.
   Raw quantile models under-cover on later data, so a conformalized version (CQR) is also reported: fitted on the
   earlier part of the training period, its range is widened by the amount needed to reach the target coverage on the
   later part.

Same chronological split and test origins as aapsml.lib.forecasting.models. Glucose in mmol/L.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from aapsml.lib.data.tables import Tables, read_tables
from aapsml.lib.forecasting.features import SETTINGS as FEATURES
from aapsml.lib.forecasting.features import TOLERANCE, feature_groups, features_from_tables
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import chronological_split, make_gbm
from aapsml.lib.forecasting.oref import selected_minimum
from aapsml.lib.shared.config import config_for
from aapsml.lib.shared.timeseries import values_at
from aapsml.lib.shared.units import LOW


class LowSettings(BaseModel):
    """Warning windows and the quantile forecasts' percentiles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    windows_min: list[int]
    min_window_coverage: float = Field(gt=0, le=1)
    quantiles: tuple[float, float, float]
    target_coverage: float = Field(gt=0, lt=1)
    calibration_fraction: float = Field(gt=0, lt=1)


SETTINGS = config_for(__name__, LowSettings)
WINDOW_COLUMN_PREFIXES = ("min_", "aaps_sel_min_", "aaps_all_min_")


@dataclass(frozen=True)
class LowResults:
    """Classifier scores, every test probability, and the quantile forecasts' scores."""

    classifier: pd.DataFrame
    probabilities: pd.DataFrame
    quantiles: pd.DataFrame


def window_minimum(t0: pd.Series, cgm: pd.DataFrame, window_min: int) -> np.ndarray:
    """Lowest CGM reading in (t0, t0 + window]; NaN when too few readings exist to tell."""
    steps = window_min // FEATURES.cadence_min
    readings = np.column_stack(
        [values_at(t0 + pd.Timedelta(minutes=FEATURES.cadence_min * k), cgm, TOLERANCE) for k in range(1, steps + 1)],
    )
    enough = np.isfinite(readings).sum(axis=1) >= max(1, int(steps * SETTINGS.min_window_coverage))
    lowest = np.where(np.isfinite(readings), readings, np.inf).min(axis=1)
    return np.where(enough, lowest, np.nan)


def add_window_targets(features: pd.DataFrame, tables: Tables) -> pd.DataFrame:
    """Add each window's lowest reading and AAPS's lowest forecast within it."""
    out = features.copy()
    for window in SETTINGS.windows_min:
        out[f"min_{window}"] = window_minimum(out["t0"], tables.cgm, window)
        aaps = selected_minimum(tables.predictions, tables.loops, window, FEATURES.cadence_min)
        names = {"selected_min": f"aaps_sel_min_{window}", "any_curve_min": f"aaps_all_min_{window}"}
        out = out.merge(aaps.rename(columns=names), on="t0", how="left")
    return out


def model_inputs(features: pd.DataFrame) -> list[str]:
    """The classifier's and quantile models' inputs: base features and AAPS state, never a window column."""
    window_columns = [c for c in features.columns if str(c).startswith(WINDOW_COLUMN_PREFIXES)]
    groups = feature_groups(features.drop(columns=window_columns))
    return groups.base + groups.aaps_state


def fit_classifier(train: pd.DataFrame, inputs: list[str], target: str) -> HistGradientBoostingClassifier:
    """A gradient-boosted classifier for train[target] below the low threshold, with the project's settings."""
    gbm = MODELS.gbm
    classifier = HistGradientBoostingClassifier(
        max_iter=gbm.max_iter,
        learning_rate=gbm.learning_rate,
        max_leaf_nodes=gbm.max_leaf_nodes,
        min_samples_leaf=gbm.min_samples_leaf,
        l2_regularization=gbm.l2_regularization,
        early_stopping=True,
        validation_fraction=gbm.validation_fraction,
        random_state=0,
    )
    return classifier.fit(train[inputs], train[target] < LOW)


def operating_point(is_low: np.ndarray, warned: np.ndarray) -> tuple[float, float, int]:
    """Recall, precision and number of warnings of a yes/no warning."""
    hits = int((warned & is_low).sum())
    return hits / max(int(is_low.sum()), 1), hits / max(int(warned.sum()), 1), int(warned.sum())


def precision_at_recall(is_low: np.ndarray, score: np.ndarray, recall: float) -> float:
    """Precision of the score's warnings when its threshold is set to reach a given recall."""
    true_positives = np.cumsum(is_low[np.argsort(-score)])
    k = min(int(np.searchsorted(true_positives, np.ceil(recall * is_low.sum()))), len(true_positives) - 1)
    return float(true_positives[k] / (k + 1))


def recall_at_warnings(is_low: np.ndarray, score: np.ndarray, warnings: int) -> float:
    """Recall of the score's top `warnings` moments."""
    return int(is_low[np.argsort(-score)[:warnings]].sum()) / max(int(is_low.sum()), 1)


def score_methods(
    is_low: np.ndarray,
    methods: dict[str, np.ndarray],
    aaps_warned: np.ndarray,
) -> list[dict[str, object]]:
    """Threshold-free scores for every method, and matched operating points against AAPS's own warning."""
    aaps_recall, aaps_precision, aaps_warnings = operating_point(is_low, aaps_warned)
    rows: list[dict[str, object]] = []
    for name, score in methods.items():
        row: dict[str, object] = {
            "method": name,
            "n": len(is_low),
            "lows": int(is_low.sum()),
            "ROC_AUC": roc_auc_score(is_low, score),
            "PR_AUC": average_precision_score(is_low, score),
        }
        if "classifier" in name:
            row["Brier"] = brier_score_loss(is_low, score)
            row["precision@AAPS_recall"] = precision_at_recall(is_low, score, aaps_recall)
            row["recall@AAPS_warnings"] = recall_at_warnings(is_low, score, aaps_warnings)
        elif name == "AAPS selected curve":
            row["precision@AAPS_recall"], row["recall@AAPS_warnings"] = aaps_precision, aaps_recall
        rows.append(row)
    return rows


def classify_window(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str], window: int) -> pd.DataFrame:
    """Every model's probability of a low within the window, beside AAPS's lowest forecast, for the test rows."""
    target, aaps_selected, aaps_any = f"min_{window}", f"aaps_sel_min_{window}", f"aaps_all_min_{window}"
    fit_rows = train.dropna(subset=[target])
    with_aaps = [*inputs, aaps_selected, aaps_any]
    return pd.DataFrame(
        {
            "t0": test["t0"].to_numpy(),
            "window_min": window,
            "low": (test[target] < LOW).to_numpy(),
            "lag_0": test["lag_0"].to_numpy(),
            "p_gbm": fit_classifier(fit_rows, inputs, target).predict_proba(test[inputs])[:, 1],
            "p_hybrid": fit_classifier(fit_rows, with_aaps, target).predict_proba(test[with_aaps])[:, 1],
            "p_onset": fit_classifier(fit_rows[fit_rows["lag_0"] >= LOW], inputs, target).predict_proba(test[inputs])[
                :,
                1,
            ],
            "aaps_sel_min": test[aaps_selected].to_numpy(),
            "aaps_all_min": test[aaps_any].to_numpy(),
        },
    )


def classifier_scores(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Scores per window, for all origins and for origins that are not low yet."""
    rows = []
    for window, group in probabilities.groupby("window_min"):
        for subset, rows_in_subset in (("all", group), ("not low now", group[group["lag_0"] >= LOW])):
            methods = {
                "AAPS selected curve": -rows_in_subset["aaps_sel_min"].to_numpy(),
                "AAPS any curve": -rows_in_subset["aaps_all_min"].to_numpy(),
                "classifier": rows_in_subset["p_gbm"].to_numpy(),
                "classifier + AAPS curves": rows_in_subset["p_hybrid"].to_numpy(),
            }
            if subset == "not low now":
                methods["onset classifier"] = rows_in_subset["p_onset"].to_numpy()
            aaps_warned = rows_in_subset["aaps_sel_min"].to_numpy() < LOW
            scored = score_methods(rows_in_subset["low"].to_numpy(), methods, aaps_warned)
            rows += [{"window_min": window, "subset": subset} | row for row in scored]
    return pd.DataFrame(rows).set_index(["window_min", "subset", "method"]).round(3)


def fit_quantiles(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str], target: str) -> tuple[np.ndarray, ...]:
    """Low, middle and high percentile forecasts for the test rows, kept in order."""
    forecasts = []
    for quantile in SETTINGS.quantiles:
        model = make_gbm(loss="quantile", quantile=quantile).fit(train[inputs], train[target] - train["lag_0"])
        forecasts.append(test["lag_0"].to_numpy() + model.predict(test[inputs]))
    low, middle, high = forecasts
    return np.minimum(low, middle), middle, np.maximum(high, middle)


def conformal_margin(low: np.ndarray, high: np.ndarray, actual: np.ndarray) -> float:
    """How much to widen a range so it covers the target share of the calibration outcomes."""
    outside_by = np.maximum(low - actual, actual - high)
    n = len(outside_by)
    return float(np.quantile(outside_by, min(1.0, np.ceil((n + 1) * SETTINGS.target_coverage) / n)))


def quantile_row(name: str, ranges: tuple[np.ndarray, ...], actual: np.ndarray, aaps: np.ndarray) -> dict[str, object]:
    """Accuracy and coverage of one set of ranges, and its lower bound used as a low warning."""
    low, middle, high = ranges
    is_low = actual < LOW
    recall, precision, warnings = operating_point(is_low, low < LOW)
    aaps_recall, aaps_precision, aaps_warnings = operating_point(is_low, aaps < LOW)
    return {
        "method": name,
        "n": len(actual),
        "median_MAE": np.abs(middle - actual).mean(),
        "AAPS_MAE": np.abs(aaps - actual).mean(),
        "coverage_10_90": np.mean((actual >= low) & (actual <= high)),
        "width_10_90": np.mean(high - low),
        "below_p10": np.mean(actual < low),
        "above_p90": np.mean(actual > high),
        "lows": int(is_low.sum()),
        "p10_recall": recall,
        "p10_precision": precision,
        "p10_warnings": warnings,
        "AAPS_recall": aaps_recall,
        "AAPS_precision": aaps_precision,
        "AAPS_warnings": aaps_warnings,
    }


def quantile_scores(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """Raw and conformalized quantile forecasts per horizon."""
    proper, calibration = chronological_split(train, SETTINGS.calibration_fraction, max(MODELS.horizons))
    rows = []
    for horizon in MODELS.horizons:
        target = f"target_{horizon}"
        test_rows = test.dropna(subset=[target, f"aaps_selected_{horizon}"])
        calibration_rows = calibration.dropna(subset=[target])
        raw = fit_quantiles(train.dropna(subset=[target]), test_rows, inputs, target)
        low_cal, _, high_cal = fit_quantiles(proper.dropna(subset=[target]), calibration_rows, inputs, target)
        low, middle, high = fit_quantiles(proper.dropna(subset=[target]), test_rows, inputs, target)
        margin = conformal_margin(low_cal, high_cal, calibration_rows[target].to_numpy())
        actual, aaps = test_rows[target].to_numpy(), test_rows[f"aaps_selected_{horizon}"].to_numpy()
        rows += [
            {"horizon_min": horizon} | quantile_row("quantile GBM", raw, actual, aaps),
            {"horizon_min": horizon}
            | quantile_row("conformalized", (low - margin, middle, high + margin), actual, aaps),
        ]
    return pd.DataFrame(rows).set_index(["horizon_min", "method"]).round(3)


def evaluate_lows(features: pd.DataFrame) -> LowResults:
    """Train and score the low classifiers and the quantile forecasts on the chronological split."""
    inputs = model_inputs(features)
    train, test = chronological_split(features, MODELS.test_fraction, max(MODELS.horizons))
    probabilities = pd.concat(
        [
            classify_window(train, test.dropna(subset=[f"min_{w}", f"aaps_sel_min_{w}"]), inputs, w)
            for w in SETTINGS.windows_min
        ],
        ignore_index=True,
    )
    return LowResults(classifier_scores(probabilities), probabilities, quantile_scores(train, test, inputs))


def run_lows(processed_dir: Path, reports_dir: Path) -> LowResults:
    """Read the tables, evaluate the low-glucose models and save the reports."""
    tables = read_tables(processed_dir)
    features = add_window_targets(features_from_tables(tables, MODELS.horizons), tables)
    results = evaluate_lows(features)
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.classifier.to_csv(reports_dir / "lows_classifier.csv")
    results.quantiles.to_csv(reports_dir / "quantiles.csv")
    results.probabilities.to_parquet(reports_dir / "lows_scores.parquet", index=False)
    return results
