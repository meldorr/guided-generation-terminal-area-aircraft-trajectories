"""Two holding classifiers, kept deliberately apart.

**The noisy guidance classifier** reads a *noised* trajectory together with its
diffusion timestep and returns ``p(holding | x_t, t)``. Its gradient with
respect to ``x_t`` is the guidance signal. It must see every noise level:
guidance queries it at each of the 1000 reverse steps, so one trained only on
clean trajectories would be asked, 999 times out of 1000, about inputs unlike
anything it had seen. It is the thing that *steers*.

**The clean holding evaluator** reads a finished trajectory and nothing else --
no timestep input exists anywhere in it. It is the thing that *measures*.

They are separate because a classifier asked whether its own gradient worked
will always say yes. The evaluator never supplies guidance and the guidance
classifier never scores a generated sample, and the two sit in different
classes here so the confusion cannot be made silently.

Exponentially growing dilations give both stacks a receptive field spanning
the whole 200-sample track, so a holding pattern -- a closed loop occupying a
minute or two of a twenty-minute arrival -- reaches the pooled head as one
global shape rather than as unrelated local wiggles.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: The positive class. Explicit rather than implied by index order: a silent
#: flip would invert the guidance direction and still look plausible.
HOLDING_CLASS = 1


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the diffusion timestep, as the denoiser uses."""
    half = max(1, dim // 2)
    freqs = torch.exp(-math.log(10000.0)
                      * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


class TrajectoryClassifier(nn.Module):
    """``p(y | x_t, t)``. The guidance classifier."""

    def __init__(self, channels: int, width: int = 96, time_dim: int = 128,
                 n_layers: int = 6, n_classes: int = 2):
        super().__init__()
        self.channels, self.width = int(channels), int(width)
        self.time_dim, self.n_layers = int(time_dim), int(n_layers)
        self.n_classes = int(n_classes)
        self.temb = nn.Sequential(nn.Linear(time_dim, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.inp = nn.Conv1d(channels, width, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=2 ** i, dilation=2 ** i)
            for i in range(n_layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, width)
                                    for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, n_classes))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.temb(timestep_embedding(t, self.time_dim)).unsqueeze(-1)
        h = self.inp(x)
        for blk, nrm in zip(self.blocks, self.norms):
            h = h + F.silu(nrm(blk(h) + te))
        return self.head(h.mean(-1))

    def log_prob(self, x: torch.Tensor, t: torch.Tensor,
                 cls: int = HOLDING_CLASS) -> torch.Tensor:
        """``log p(cls | x, t)`` per example, as a ``(B,)`` tensor."""
        return F.log_softmax(self.forward(x, t), dim=1)[:, cls]

    def config(self) -> dict:
        return {"channels": self.channels, "width": self.width,
                "time_dim": self.time_dim, "n_layers": self.n_layers,
                "n_classes": self.n_classes}


class CleanTrajectoryClassifier(nn.Module):
    """``p(y | x_0)``. The evaluator: no timestep input anywhere.

    Structurally the guidance classifier with every noise-level path removed,
    keeping width, depth and dilations so the capacity is comparable.
    """

    def __init__(self, channels: int, width: int = 96, n_layers: int = 6,
                 n_classes: int = 2):
        super().__init__()
        self.channels, self.width = int(channels), int(width)
        self.n_layers, self.n_classes = int(n_layers), int(n_classes)
        self.inp = nn.Conv1d(channels, width, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=2 ** i, dilation=2 ** i)
            for i in range(n_layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, width)
                                    for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk, nrm in zip(self.blocks, self.norms):
            h = h + F.silu(nrm(blk(h)))
        return self.head(h.mean(-1))

    def config(self) -> dict:
        return {"channels": self.channels, "width": self.width,
                "n_layers": self.n_layers, "n_classes": self.n_classes,
                "timestep_conditioned": False}


def build_noisy(config: dict) -> TrajectoryClassifier:
    """Rebuild the guidance classifier from a recorded config."""
    return TrajectoryClassifier(**config)


def build_clean(config: dict) -> CleanTrajectoryClassifier:
    """Rebuild the evaluator, checking the declaration it carries.

    ``timestep_conditioned`` is a statement about the model, not a constructor
    argument: the evaluator has no timestep path at all. A checkpoint claiming
    otherwise is not this model, so it is refused rather than quietly stripped.
    """
    spec = dict(config)
    declared = spec.pop("timestep_conditioned", False)
    if declared:
        raise ValueError(
            "this checkpoint declares timestep_conditioned=True; the clean "
            "evaluator has no timestep input, so it is not this model")
    return CleanTrajectoryClassifier(**spec)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def compare_holding_probabilities(prob, reference, threshold: float) -> dict:
    """Check the paper's decisions while recording numerical score drift.

    Different inference backends can shift float32 probabilities without
    changing any decision. The paper reports the thresholded holding rate;
    every flight's decision must still agree, including when rates alone match.
    """
    p, r = np.asarray(prob, np.float64), np.asarray(reference, np.float64)
    if p.shape != r.shape or p.ndim != 1 or not p.size:
        raise ValueError("holding probability arrays must be nonempty and aligned")
    for values in (p, r):
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("holding probabilities must be finite and in [0, 1]")
    return {
        "max_difference_from_saved_probabilities": float(np.abs(p - r).max()),
        "mean_difference_from_saved_probabilities": float(np.abs(p - r).mean()),
        "decision_mismatches": int(((p >= threshold) != (r >= threshold)).sum()),
        "n_decisions_checked": int(p.size),
    }


# ------------------------------------------------------------- scoring -----
def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve, by the rank identity, with ties averaged."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, np.float64)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision, accumulated at each **distinct** score.

    One operating point per threshold rather than per sample. Ranking tied
    scores by array index instead would make an uninformative constant score
    report anything between the prevalence and almost zero, depending only on
    how the rows happened to be ordered.
    """
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp, fp = np.cumsum(ys), np.cumsum(~ys)
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    precision = tp[last] / (tp[last] + fp[last])
    recall = tp[last] / n_pos
    return float((np.diff(np.r_[0.0, recall]) * precision).sum())


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Precision, recall, balanced accuracy, F1, AUROC and AUPRC.

    Written out rather than imported, so the stage carries no scikit-learn
    dependency; each is the textbook definition and each is covered by a test.
    """
    y = np.asarray(y).astype(bool)
    p = np.asarray(prob, np.float64)
    pred = p >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "n": int(len(y)), "n_positive": int(y.sum()),
        "prevalence": float(y.mean()), "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision), "recall": float(recall),
        "specificity": float(specificity),
        "balanced_accuracy": float((recall + specificity) / 2),
        "f1": (float(2 * precision * recall / (precision + recall))
               if precision + recall > 0 else float("nan")),
        "auroc": auroc(y, p), "auprc": auprc(y, p),
    }
