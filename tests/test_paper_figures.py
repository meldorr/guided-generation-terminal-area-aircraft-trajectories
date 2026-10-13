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
