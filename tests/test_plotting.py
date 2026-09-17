"""The motion figure must keep labels and legends inside its unchanged canvas."""
import numpy as np


def test_motion_labels_are_not_clipped(tmp_path, monkeypatch):
    from model import plotting as P
    rng = np.random.default_rng(42)
    values = {
        "speed_mps": rng.normal(128, 25, 1000),
        "accel_mps2": rng.normal(0, 2, 1000),
        "turn_rate_dps": rng.normal(0, .8, 1000),
        "vertical_rate_fpm": rng.normal(-1000, 500, 1000),
    }
    pooled = {name: {"smoothed": values, "raw": values}
              for name in ("recorded validation", "recorded test", "generated")}

    def inspect(fig, *_args, **_kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            for text in (ax.xaxis.label, ax.yaxis.label, ax.get_legend()):
                box = text.get_window_extent(renderer)
                assert box.x0 >= 0 and box.y0 >= 0
                assert box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
        return []

    monkeypatch.setattr(P, "save", inspect)
    P.motion_figure({}, pooled, tmp_path, "lszh")
