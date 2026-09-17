"""Essential checks on classifier guidance.

    pytest tests/test_holding.py -q

The load-bearing ones are that guidance at scale zero is ordinary sampling, so
the sweep is a paired comparison; that the two classifiers are genuinely
different models, so the guide cannot mark its own work; and that the scoring
functions handle ties, because a classifier that returns one constant score
should report chance rather than whatever the row order implies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from model import config as C                                       # noqa: E402
from model.classifier import (CleanTrajectoryClassifier, HOLDING_CLASS,  # noqa: E402
                              TrajectoryClassifier, auprc, auroc,
                              build_clean, build_noisy, metrics, n_parameters)
from model.data import load                                         # noqa: E402
from model.ddpm import DDPM                                         # noqa: E402
from model.guidance import classifier_grad_fn, guided_sample        # noqa: E402
from model.seeding import torch_generator                           # noqa: E402

CFG, MACHINE = C.load(root=ROOT)
H = CFG["holding"]


def tiny_ddpm(timesteps: int = 12):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x, t):
            return self.conv(x) * (1.0 + 0.001 * t.float()[:, None, None])

    torch.manual_seed(0)
    return DDPM(Tiny(), timesteps=timesteps)


# ------------------------------------------------------- the two models ----
def test_guidance_classifier_is_the_paper_model():
    clf = TrajectoryClassifier(channels=4, width=H["guidance_classifier"]["width"],
                               time_dim=H["guidance_classifier"]["time_dim"],
                               n_layers=H["guidance_classifier"]["n_layers"])
    assert n_parameters(clf) == H["guidance_classifier"]["parameters"] == 200_066


def test_clean_evaluator_is_the_paper_model():
    clf = CleanTrajectoryClassifier(channels=4, width=H["clean_evaluator"]["width"],
                                    n_layers=H["clean_evaluator"]["n_layers"])
    assert n_parameters(clf) == H["clean_evaluator"]["parameters"] == 178_370


def test_the_evaluator_has_no_timestep_path_at_all():
    """Not merely unused: absent. It cannot be conditioned on noise level."""
    clf = CleanTrajectoryClassifier(channels=4)
    names = " ".join(dict(clf.named_parameters())).lower()
    assert "temb" not in names and "time" not in names
    with pytest.raises(TypeError):
        clf(torch.randn(2, 4, 32), torch.zeros(2, dtype=torch.long))


def test_the_guidance_classifier_does_take_a_timestep():
    clf = TrajectoryClassifier(channels=4)
    x = torch.randn(2, 4, 32)
    a = clf(x, torch.zeros(2, dtype=torch.long))
    b = clf(x, torch.full((2,), 900, dtype=torch.long))
    assert not torch.allclose(a, b), "the timestep makes no difference"


def test_an_evaluator_checkpoint_claiming_a_timestep_is_refused():
    with pytest.raises(ValueError):
        build_clean({"channels": 4, "width": 96, "n_layers": 6,
                     "n_classes": 2, "timestep_conditioned": True})


def test_the_positive_class_is_explicit():
    assert HOLDING_CLASS == 1


# ---------------------------------------------------------- the sampler ----
def test_guidance_at_scale_zero_is_ordinary_sampling():
    """The baseline the whole sweep is read against."""
    ddpm = tiny_ddpm()
    clf = TrajectoryClassifier(channels=4, width=8, time_dim=8, n_layers=2)
    grad_fn = classifier_grad_fn(clf)

    plain = ddpm.sample(3, (4, 32), generator=torch.Generator().manual_seed(5))
    zero = guided_sample(ddpm, 3, (4, 32),
                         generator=torch.Generator().manual_seed(5),
                         grad_fn=grad_fn, scale=0.0)
    assert torch.equal(plain, zero)


def test_every_scale_starts_from_the_same_noise():
    """Matched noise: conditions differ by the guidance term and nothing else."""
    ddpm = tiny_ddpm()
    clf = TrajectoryClassifier(channels=4, width=8, time_dim=8, n_layers=2)
    grad_fn = classifier_grad_fn(clf)
    out = {}
    for scale in (0.0, 1.0, 8.0):
        out[scale] = guided_sample(ddpm, 2, (4, 32),
                                   generator=torch.Generator().manual_seed(9),
                                   grad_fn=grad_fn, scale=scale)
    assert not torch.equal(out[0.0], out[1.0])
    assert not torch.equal(out[1.0], out[8.0])
    again = guided_sample(ddpm, 2, (4, 32),
                          generator=torch.Generator().manual_seed(9),
                          grad_fn=grad_fn, scale=8.0)
    assert torch.equal(out[8.0], again)


def test_a_stronger_scale_moves_further_in_the_same_direction():
    ddpm = tiny_ddpm()
    clf = TrajectoryClassifier(channels=4, width=8, time_dim=8, n_layers=2)
    grad_fn = classifier_grad_fn(clf)
    out = {}
    for scale in (0.0, 1.0, 3.0):
        out[scale] = guided_sample(ddpm, 2, (4, 32),
                                   generator=torch.Generator().manual_seed(4),
                                   grad_fn=grad_fn, scale=scale)
    d1 = (out[1.0] - out[0.0]).flatten()
    d3 = (out[3.0] - out[0.0]).flatten()
    assert d3.norm() > d1.norm()
    assert torch.dot(d1, d3) > 0


def test_guidance_leaves_both_models_untouched():
    ddpm = tiny_ddpm()
    clf = TrajectoryClassifier(channels=4, width=8, time_dim=8, n_layers=2)
    before_d = {k: v.clone() for k, v in ddpm.state_dict().items()}
    before_c = {k: v.clone() for k, v in clf.state_dict().items()}
    guided_sample(ddpm, 2, (4, 32), generator=torch.Generator().manual_seed(1),
                  grad_fn=classifier_grad_fn(clf), scale=5.0)
    for k, v in ddpm.state_dict().items():
        assert torch.equal(before_d[k], v)
    for k, v in clf.state_dict().items():
        assert torch.equal(before_c[k], v)
    assert all(p.grad is None for p in clf.parameters())


# --------------------------------------------------------------- scoring ---
def test_auroc_on_a_perfect_and_a_reversed_ranking():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_a_constant_score_reports_chance_not_row_order():
    """The tie-handling defect this code exists to avoid."""
    y = np.array([1] + [0] * 9)                      # prevalence 0.1
    p = np.full(10, 0.42)
    assert auroc(y, p) == pytest.approx(0.5)
    assert auprc(y, p) == pytest.approx(0.1)
    # and it must not depend on how the rows happen to be ordered
    assert auprc(y[::-1], p) == pytest.approx(0.1)


def test_auprc_of_a_perfect_ranking_is_one():
    y = np.array([0, 1, 0, 1])
    assert auprc(y, np.array([0.1, 0.9, 0.2, 0.8])) == pytest.approx(1.0)


def test_metrics_confusion_counts():
    y = np.array([1, 1, 0, 0])
    m = metrics(y, np.array([0.9, 0.4, 0.6, 0.1]), threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


# ------------------------------------------------------------- the data ----
def test_the_unsure_flight_is_excluded_from_classifier_work():
    d = load(CFG, H["airport"], ROOT, parts=("train", "val", "test"),
             with_labels=True)
    total_unknown = sum(int((~d["holding_known"][p]).sum())
                        for p in ("train", "val", "test"))
    assert total_unknown == 1, "the one unsure flight should still be there"
    # it is never counted as holding
    for part in ("train", "val", "test"):
        unknown = ~d["holding_known"][part]
        assert not d["holding"][part][unknown].any()


def test_split_label_counts_are_the_paper_counts():
    d = load(CFG, H["airport"], ROOT, parts=("val", "test"), with_labels=True)
    assert (len(d["holding"]["val"]), int(d["holding"]["val"].sum())) == (1394, 122)
    assert (len(d["holding"]["test"]), int(d["holding"]["test"].sum())) == (1393, 123)


# -------------------------------------------------------- the reference ----
def _reference_present() -> bool:
    return (ROOT / CFG["reference"]["root"] / "holding").is_dir()


@pytest.mark.skipif(not _reference_present(), reason="reference not present")
def test_the_sweep_has_the_paper_scales_and_count():
    samples = np.load(ROOT / CFG["reference"]["root"] / "holding/sweep_samples.npz")
    for scale in H["sweep"]["scales"]:
        key = f"scale_{scale:g}"
        assert key in samples.files, key
        assert samples[key].shape == (H["sweep"]["n_per_scale"], 200, 4)


@pytest.mark.skipif(not _reference_present(), reason="reference not present")
def test_saved_probabilities_reproduce_the_reported_rates():
    """The published rates are these probabilities thresholded at 0.991."""
    root = ROOT / CFG["reference"]["root"] / "holding"
    probs = np.load(root / "evaluator_probabilities.npz")
    threshold = float(H["clean_evaluator"]["threshold"])
    reported = CFG["holding_paper_results"]["holding_rates"]
    for scale in H["sweep"]["scales"]:
        key = f"scale_{scale:g}"
        rate = float((np.asarray(probs[key]) >= threshold).mean())
        assert rate == pytest.approx(reported[f"{scale:g}"], abs=1e-12)


@pytest.mark.skipif(not _reference_present(), reason="reference not present")
def test_the_evaluator_checkpoint_says_it_never_guided():
    ck = torch.load(ROOT / CFG["reference"]["root"] / "holding/evaluator_clean.pt",
                    map_location="cpu", weights_only=False)
    assert ck["used_for_guidance"] is False


# ----------------------------------------------- procedure and thresholds --
def test_the_forward_schedule_needs_no_trained_weights():
    """Classifier training must not wait on unconditional training."""
    from model.ddpm import ForwardSchedule

    schedule = ForwardSchedule.from_config(CFG)
    d = CFG["diffusion"]
    assert schedule.timesteps == d["timesteps"]
    assert float(schedule.betas[0]) == pytest.approx(d["beta_start"])
    assert float(schedule.betas[-1]) == pytest.approx(d["beta_end"])


def test_the_schedule_noises_exactly_as_the_ddpm_does():
    from model.ddpm import ForwardSchedule

    ddpm = tiny_ddpm(timesteps=1000)
    ddpm.betas = torch.linspace(CFG["diffusion"]["beta_start"],
                                CFG["diffusion"]["beta_end"], 1000)
    ddpm.alphas = 1.0 - ddpm.betas
    ddpm.abar = torch.cumprod(ddpm.alphas, 0)
    schedule = ForwardSchedule.from_config(CFG)
    assert torch.equal(schedule.abar, ddpm.abar)

    x0 = torch.randn(3, 4, 16)
    t = torch.tensor([0, 500, 999])
    noise = torch.randn(3, 4, 16)
    ab = ddpm._gather(ddpm.abar, t, x0)
    assert torch.equal(schedule.noised(x0, t, noise),
                       ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise)


def test_both_classifiers_check_validation_every_500_steps():
    """The interval the original training records actually used."""
    assert CFG["holding"]["guidance_classifier"]["eval_every"] == 500
    assert CFG["holding"]["clean_evaluator"]["eval_every"] == 500


def test_the_recorded_threshold_belongs_to_the_paper_evaluator():
    assert CFG["holding"]["clean_evaluator"]["threshold"] == 0.991
    if _reference_present():
        ck = torch.load(
            ROOT / CFG["reference"]["root"] / "holding/evaluator_clean.pt",
            map_location="cpu", weights_only=False)
        assert ck["used_for_guidance"] is False


def test_a_threshold_is_chosen_on_validation_by_maximum_f1():
    sys.path.insert(0, str(ROOT / "stages" / "2_classifier_guidance"))
    from classifier import choose_threshold

    # a perfect separator: any cut between the groups gives F1 1
    y = np.array([0] * 20 + [1] * 5)
    p = np.concatenate([np.full(20, 0.10), np.full(5, 0.90)])
    chosen = choose_threshold(y, p)
    assert chosen["validation_f1"] == pytest.approx(1.0)
    assert 0.10 < chosen["threshold"] <= 0.90
    assert chosen["selected_on"] == "validation"
    assert metrics(y, p, chosen["threshold"])["f1"] == pytest.approx(1.0)


def test_the_chosen_threshold_beats_the_default_when_scores_are_skewed():
    """Why the rule exists: 0.5 is not the right cut for a rare positive."""
    sys.path.insert(0, str(ROOT / "stages" / "2_classifier_guidance"))
    from classifier import choose_threshold

    rng = np.random.default_rng(0)
    y = np.zeros(400, bool)
    y[:30] = True
    p = np.where(y, rng.uniform(0.93, 0.999, 400),
                 rng.uniform(0.0, 0.96, 400))
    chosen = choose_threshold(y, p)
    assert chosen["validation_f1"] >= metrics(y, p, 0.5)["f1"]
