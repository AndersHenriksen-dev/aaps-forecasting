"""Read a module's YAML config from the config folder that mirrors the module's own path.

`aapsml.lib.forecasting.models` reads `aapsml/config/forecasting/models.yaml`, so the code, its config and its
tests always share a name and a subfolder.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"

Model = TypeVar("Model", bound=BaseModel)


def config_path(module_name: str) -> Path:
    """Path of the YAML file for a module under `aapsml.lib`."""
    parts = module_name.split(".")
    area = parts[parts.index("lib") + 1 : -1]
    return CONFIG_ROOT.joinpath(*area, f"{parts[-1]}.yaml")


def config_for(module_name: str, model: type[Model]) -> Model:
    """Load and validate a module's config, so a wrong value stops the program as it starts."""
    raw = yaml.safe_load(config_path(module_name).read_text(encoding="utf-8"))
    return model.model_validate(raw)
