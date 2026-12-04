import tomllib
from datetime import date
from pathlib import Path

from src.config import ML_STUDY_CUTOFF, RESEARCH_CUTOFF

CFG = Path(__file__).resolve().parents[1] / "config/ml_study.toml"


def test_study_cutoff_is_before_the_research_cutoff():
    assert ML_STUDY_CUTOFF == date(2025, 11, 23) and ML_STUDY_CUTOFF <= RESEARCH_CUTOFF


def test_ml_study_config_matches_the_user_answers():
    c = tomllib.loads(CFG.read_text())
    assert c["fixed"]["max_loss"] == 0.08 and c["fixed"]["min_reward_risk"] == 2.0
    pairs = (len(c["labels"]["stops_atr"]) + c["labels"]["stop_next_average"]) * \
        (len(c["labels"]["targets_atr"]) + len(c["labels"]["targets_pivot"]))
    assert pairs == 35
    blocks = c["validation"]["blocks"] + [ML_STUDY_CUTOFF]
    assert len(blocks) == 6 and blocks == sorted(blocks)
    lengths = [(b - a).days for a, b in zip(blocks, blocks[1:])]
    assert max(lengths) - min(lengths) <= 1                  # even blocks
    assert max(c["validation"]["walk_forward_years"]) == ML_STUDY_CUTOFF.year
    assert c["stage2"]["max_from_52w_high"] == 0.25
