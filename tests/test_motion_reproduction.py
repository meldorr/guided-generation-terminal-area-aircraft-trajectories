"""Portable numerical checks must retain sensitivity to changed motion."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from model import config as C
from model.motion import KIN

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "unconditional_evaluation", ROOT / "stages/1_unconditional/evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    cfg, _ = C.load()
    stats = {key: {"median": .001, "p5": -1., "p95": 1.}
             for key, _, _ in KIN}
    stored = {"kinematic_statistics_smoothed": {
        key: {"recorded": values, "generated": values} for key, values in stats.items()},
        "n_real_resampled": 10, "n_generated_resampled": 10}
    path = tmp_path / "motion.json"
    path.write_text(json.dumps(stored))
    monkeypatch.setattr(E.C, "reference_path", lambda *_args, **_kwargs: path)
    summaries = {name: {"statistics": copy.deepcopy(stats), "n_flights_resampled": 10}
                 for name in ("recorded validation", "generated")}
    return cfg, summaries


def test_observed_cross_platform_turn_difference_is_recorded_and_accepted(baseline):
    cfg, summaries = baseline
    summaries["generated"]["statistics"]["turn_rate_dps"]["p95"] += 2.4e-5
    rows = E.check_motion_against_existing(cfg, "eham", summaries)
    assert all(row["agrees"] for row in rows)
    row = next(r for r in rows if r["population"] == "generated"
               and r["quantity"] == "turn_rate_dps" and r["statistic"] == "p95")
    assert row["absolute_difference"] == pytest.approx(2.4e-5)
    assert row["absolute_tolerance"] == 1e-4


@pytest.mark.parametrize("quantity,change", [
    ("turn_rate_dps", 2e-4), ("speed_mps", 2.4e-5),
    ("accel_mps2", 2.4e-5), ("vertical_rate_fpm", 2.4e-5)])
def test_changed_motion_is_still_rejected(baseline, quantity, change):
    cfg, summaries = baseline
    summaries["generated"]["statistics"][quantity]["p95"] += change
    rows = E.check_motion_against_existing(cfg, "eham", summaries)
    assert any(not row["agrees"] for row in rows)


def test_flight_counts_still_require_an_exact_match(baseline):
    cfg, summaries = baseline
    summaries["generated"]["n_flights_resampled"] = 9
    rows = E.check_motion_against_existing(cfg, "eham", summaries)
    assert not next(r for r in rows if r["population"] == "generated"
                    and r["quantity"] == "n_resampled")["agrees"]
