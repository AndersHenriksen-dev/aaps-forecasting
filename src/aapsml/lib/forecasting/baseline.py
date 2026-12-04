"""Score AAPS's own forecast and the naive forecasts over every loop run, with no training involved.

This is the full-period view of how good oref is as a forecaster: oref's selected curve and its insulin-only curve
against persistence and a linear trend, all scored on the same (t0, horizon) pairs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from aapsml.lib.data.tables import read_tables
from aapsml.lib.forecasting.features import features_from_tables
from aapsml.lib.forecasting.models import SETTINGS as MODELS
from aapsml.lib.forecasting.models import naive_forecasts, score_forecast


def score_baseline(features: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE of AAPS and the naive forecasts per horizon, on every loop run with a target and AAPS forecast."""
    rows = []
    for horizon in MODELS.horizons:
        scored = features.dropna(subset=[f"target_{horizon}", f"aaps_selected_{horizon}"])
        actual = scored[f"target_{horizon}"].to_numpy()
        forecasts = naive_forecasts(scored, horizon) | {"AAPS:selected": scored[f"aaps_selected_{horizon}"].to_numpy()}
        with_iob = scored[f"aaps_iob_{horizon}"].notna().to_numpy()
        rows.append(
            {"horizon_min": horizon, "method": "AAPS:IOB"}
            | score_forecast(
                scored[f"aaps_iob_{horizon}"].to_numpy()[with_iob],
                actual[with_iob],
            ),
        )
        rows += [{"horizon_min": horizon, "method": m} | score_forecast(f, actual) for m, f in forecasts.items()]
    return pd.DataFrame(rows).set_index(["horizon_min", "method"]).sort_index().round(2)


def run_baseline(processed_dir: Path, reports_dir: Path) -> pd.DataFrame:
    """Read the tables, score the baseline over the whole period and save it."""
    scores = score_baseline(features_from_tables(read_tables(processed_dir), MODELS.horizons))
    reports_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(reports_dir / "aaps_baseline.csv")
    return scores
