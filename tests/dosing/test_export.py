"""Model export: the JSON trees give exactly the predictions scikit-learn gives, missing values included."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aapsml.lib.dosing.export import none_if_nan, tree_json, walk
from aapsml.lib.forecasting.models import make_gbm


def test_walking_the_exported_trees_reproduces_predict() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    x.loc[rng.random(400) < 0.1, "b"] = np.nan
    y = x["a"] * 2 - x["c"] + x["b"].fillna(0) + rng.normal(scale=0.1, size=400)
    model = make_gbm().fit(x, y)
    exported = json.loads(json.dumps(tree_json(model)))  # through JSON, as the phone reads it
    assert np.allclose(walk(exported, x.to_numpy()), model.predict(x), atol=1e-9, rtol=0)


def test_golden_values_are_json_safe() -> None:
    assert none_if_nan(np.float64("nan")) is None
    assert none_if_nan(np.bool_(True)) is True
    assert none_if_nan("learned") == "learned"
