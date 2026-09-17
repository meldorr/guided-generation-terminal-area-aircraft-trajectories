"""One shared scale for x and y, separate scales for z and t.

x and y share **one** scale rather than being standardised separately. Traffic
spreads further in one direction than the other, so per-axis standardisation
would stretch the map along an axis and distort every angle, turn radius and
distance the model sees. z and t are physically different quantities and get
their own scales.

The scalers are read from the data folder, where they were fitted on each
airport's training split alone. Nothing here fits one.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Scaler:
    xy_mean: float
    xy_std: float
    z_mean: float
    z_std: float
    t_mean: float
    t_std: float

    @classmethod
    def read(cls, path) -> "Scaler":
        meta = json.loads(Path(path).read_text())
        if meta.get("fitted_on") != "train split only":
            raise AssertionError(
                f"{path} says it was fitted on {meta.get('fitted_on')!r}; the "
                "paper's scalers are fitted on the training split only")
        p = meta["params"]
        return cls(**{k: float(p[k]) for k in
                      ("xy_mean", "xy_std", "z_mean", "z_std", "t_mean", "t_std")})

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X, np.float32).copy()
        out[:, :, :2] = (out[:, :, :2] - self.xy_mean) / self.xy_std
        out[:, :, 2] = (out[:, :, 2] - self.z_mean) / self.z_std
        out[:, :, 3] = (out[:, :, 3] - self.t_mean) / self.t_std
        return out

    def inverse(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X, np.float32).copy()
        out[:, :, :2] = out[:, :, :2] * self.xy_std + self.xy_mean
        out[:, :, 2] = out[:, :, 2] * self.z_std + self.z_mean
        out[:, :, 3] = out[:, :, 3] * self.t_std + self.t_mean
        return out

    def metres_per_unit(self) -> float:
        """Metres per model-space unit in x and y. One number, because x and y
        share a scale."""
        return float(self.xy_std)

    def to_dict(self) -> dict:
        return asdict(self)
