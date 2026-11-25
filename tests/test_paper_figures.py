"""Figure rebuilding must use evaluated samples and the requested run mode."""
import json
import numpy as np
import pytest

from model import config as C
from scripts.make_paper_figures import checked_report, checked_sample


def test_changed_samples_are_rejected(tmp_path):
    p = tmp_path / "samples.npz"
    np.savez(p, X=np.zeros((2, 200, 4)))
    digest = C.sha256(p)
    assert checked_sample(p, digest).shape == (2, 200, 4)
    np.savez(p, X=np.ones((2, 200, 4)))
    with pytest.raises(SystemExit, match="changed after evaluation"):
        checked_sample(p, digest)


def test_new_run_cannot_be_presented_as_paper_reference(tmp_path):
    p = tmp_path / "evaluation.json"
    p.write_text(json.dumps({"is_the_paper_result": False}))
    assert checked_report(p, False)["is_the_paper_result"] is False
    with pytest.raises(SystemExit, match="mode does not match"):
        checked_report(p, True)


def test_failed_evaluation_cannot_be_drawn_as_success(tmp_path):
    p = tmp_path / "evaluation.json"
    p.write_text(json.dumps({"is_the_paper_result": True,
                             "reference_checks": {"failures": ["sample mismatch"]}}))
    with pytest.raises(SystemExit, match="Evaluation failed"):
        checked_report(p, True)


def test_combined_motion_reads_each_new_population(monkeypatch):
    from paper import motion as M
    seen = []
    def resample(x):
        seen.append(x)
        return x
    monkeypatch.setattr(M, "resample_1hz", resample)
    monkeypatch.setattr(M, "kinematics_1hz", lambda x: {"speed_mps": x})
    monkeypatch.setattr(M, "as_the_model_sees_it", lambda x, _: x + 0.25)
    data = {"parts": {"val": np.array([1.]), "test": np.array([2.])}, "scaler": None}
    samples = {s: np.array([s + 10.]) for s in M.LSZH_SCALES}
    pops = M.populations("lszh", data, samples)
    assert len(pops) == 7
    np.testing.assert_array_equal(seen[0], [1.25])
    np.testing.assert_array_equal(seen[1], [2.])
    for got, scale in zip(seen[2:], M.LSZH_SCALES):
        np.testing.assert_array_equal(got, samples[scale])


def test_holding_figure_uses_the_supplied_evaluator_threshold(tmp_path, monkeypatch):
    from paper import holding as H
    samples = {f"scale_{s:g}": np.zeros((4, 200, 4)) for s in H.PAPER_SCALES}
    probabilities = {k: np.array([.1, .4, .8, .99]) for k in samples}
    data = {"parts": {"val": np.zeros((4, 200, 4))},
            "holding": {"val": np.array([False, False, False, True])}}
    monkeypatch.setattr(H, "save", lambda *_: [])
    H.build(tmp_path, samples, probabilities, .7, data)
    result = json.loads((tmp_path / "holding_sweep_classifier_lszh.json").read_text())
    assert result["evaluator_threshold"] == .7
    assert set(result["generated_condition_rates"].values()) == {.5}


def _flights(rng, n, start_ft, end_ft, minutes):
    """Descending synthetic arrivals with strictly increasing time."""
    x = np.empty((n, 200, 4))
    for i in range(n):
        duration = 60.0 * rng.uniform(*minutes)
        x[i, :, 3] = np.linspace(0.0, duration, 200)
        x[i, :, 2] = np.linspace(rng.uniform(*start_ft), end_ft, 200)
        x[i, :, :2] = np.cumsum(rng.normal(0.0, 200.0, (200, 2)), axis=0)
    return x


def test_altitude_profile_is_aligned_on_the_final_point():
    from paper import altitude as A
    x = np.zeros((3, 200, 4))
    x[0, :, 3] = np.linspace(0.0, 120.0, 200)
    x[0, :, 2] = np.linspace(9000.0, 1000.0, 200)
    x[1, :, 3] = np.linspace(0.0, 60.0, 200)
    x[1, :, 2] = np.linspace(5000.0, 2000.0, 200)
    x[2, :, 3] = np.linspace(0.0, 60.0, 200)[::-1]       # time runs backwards
    grid, values, dropped = A.time_to_go_altitudes(x, step_s=30.0)
    assert dropped == 1 and values.shape == (2, grid.size)
    np.testing.assert_allclose(values[:, 0], [1000.0, 2000.0])
    np.testing.assert_allclose(values[0, grid == 120.0], [9000.0])
    assert np.isnan(values[1, grid == 90.0]).all()
    assert A.horizon({"a": values}, min_fraction=0.75) == int(np.sum(grid <= 60.0))


def test_altitude_figure_prints_the_table_distances(tmp_path, monkeypatch):
    from model.metrics import MetricSpace, distances
    from paper import altitude as A
    rng = np.random.default_rng(0)
    cfg = {"evaluation": {"occupancy_bins": 120, "hist_bins": 80,
                          "edge_percentiles": [0.5, 99.5],
                          "edge_pad_fraction": 0.05}}
    populations = {}
    for airport in ("eham", "lszh"):
        populations[airport] = {
            "train": _flights(rng, 60, (11000, 17000), 300.0, (10, 20)),
            "validation": _flights(rng, 40, (11000, 17000), 300.0, (10, 20)),
            "test": _flights(rng, 40, (11000, 17000), 300.0, (10, 20)),
            "generated": _flights(rng, 40, (12000, 18000), 400.0, (9, 21))}
    monkeypatch.setattr(A, "save", lambda *_: [])
    record = A.build(tmp_path, populations, cfg, reference=False)
    written = json.loads((tmp_path / f"{A.STEM}.json").read_text())
    for airport, pops in populations.items():
        ev = cfg["evaluation"]
        space = MetricSpace(pops["train"], occupancy_bins=ev["occupancy_bins"],
                            hist_bins=ev["hist_bins"],
                            percentiles=tuple(ev["edge_percentiles"]),
                            pad_fraction=ev["edge_pad_fraction"])
        table = distances({k: pops[k] for k in A.KEYS}, space)["altitude"]
        assert record["airports"][airport]["altitude"] == table
        assert written["airports"][airport]["altitude"] == table
    assert A.measure(populations, cfg, reference=False) == {
        a: record["airports"][a]["altitude"] for a in populations}


def test_altitude_figure_must_agree_with_the_evaluation_report():
    from scripts.make_paper_figures import checked_altitude
    pairs = {"generated_vs_validation": {"js": .042, "tv": .029},
             "generated_vs_test": {"js": .040, "tv": .029},
             "validation_vs_test": {"js": .013, "tv": .011}}
    report = {"airports": {"eham": {"measures": {"altitude": pairs}}}}
    checked_altitude({"eham": pairs}, report)
    changed = {k: dict(v) for k, v in pairs.items()}
    changed["generated_vs_test"]["js"] = .041
    with pytest.raises(SystemExit, match="differs from the evaluation report"):
        checked_altitude({"eham": changed}, report)
