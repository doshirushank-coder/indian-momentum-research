"""Shared test settings.

A few tests check the pipeline against the full real-data build (data/processed, data/raw). Market data is not part of
this repository (users download their own), so those tests are skipped when the data folders are absent.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / "data" / "processed" / "universe.parquet"
NEEDS_REAL_DATA = {
    "test_adjusted_tr.py::test_two_archive_formats_point_in_time_mapping_and_bc_dates",
    "test_fixed_refit.py::test_fixed_2024_predictions",
    "test_holdout_model.py::test_loader_matches_frozen_study_on_real_stocks",
    "test_holdout_model.py::test_sample_publication_includes_model_and_input_hashes",
    "test_ml_holdout.py::test_fresh_inputs_and_scores_match_2024",
    "test_ml_holdout.py::test_last_close_has_signal_before_next_open",
    "test_ml_holdout.py::test_single_gate_replaces_yearly_thresholds",
}


def pytest_collection_modifyitems(config, items):
    if REAL_DATA.exists():
        return
    skip = pytest.mark.skip(reason="needs the full market-data build in data/ (not distributed)")
    for item in items:
        if f"{Path(item.fspath).name}::{item.name.split('[')[0]}" in NEEDS_REAL_DATA:
            item.add_marker(skip)
