"""Every module finds its config by its own name, and every config file belongs to a module."""

from __future__ import annotations

import importlib

from aapsml.lib.shared.config import CONFIG_ROOT, config_path


def test_a_module_reads_the_yaml_with_its_own_path() -> None:
    assert config_path("aapsml.lib.forecasting.models") == CONFIG_ROOT / "forecasting" / "models.yaml"


def test_every_config_file_belongs_to_a_module_and_validates() -> None:
    for yaml_file in CONFIG_ROOT.rglob("*.yaml"):
        area = yaml_file.parent.relative_to(CONFIG_ROOT).as_posix().replace("/", ".")
        # Importing the module loads and validates its config; a wrong value fails here.
        importlib.import_module(f"aapsml.lib.{area}.{yaml_file.stem}")
