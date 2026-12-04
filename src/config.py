"""Shared research settings from config/research.toml (research cutoff, ML study cutoff, index list)."""
from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "research.toml"


def load(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as handle:
        settings = tomllib.load(handle)
    if not isinstance(settings.get("research_cutoff"), date):
        raise ValueError(f"{path}: research_cutoff must be a date like 2026-11-23")
    study = settings.get("ml_study_cutoff")
    if not isinstance(study, date) or study > settings["research_cutoff"]:
        raise ValueError(f"{path}: ml_study_cutoff must be a date on or before research_cutoff")
    return settings


_SETTINGS = load()
RESEARCH_CUTOFF: date = _SETTINGS["research_cutoff"]
ML_STUDY_CUTOFF: date = _SETTINGS["ml_study_cutoff"]   # ML study: rows and label windows end on or before this
INDEX_SYMBOLS: list[str] = list(_SETTINGS["indices"]["symbols"])


def research_only(frame: pd.DataFrame, column: str = "date", cutoff: date = RESEARCH_CUTOFF) -> pd.DataFrame:
    """Drop rows dated after the research cutoff (the holdout). Use for all research inputs."""
    dates = pd.to_datetime(frame[column])
    return frame[dates.dt.date <= cutoff]
