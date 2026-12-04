"""The sequence-model tests need the optional PyTorch (`uv sync --extra sequence`); without it they are skipped."""

from __future__ import annotations

import importlib.util

collect_ignore = [] if importlib.util.find_spec("torch") else ["test_sequence.py"]
