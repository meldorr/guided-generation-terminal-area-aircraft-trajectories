"""Checks on the training step, run protection and the reference payload.

    pytest tests/test_training.py -q

The equivalence check is the important one. Micro-batching exists so a small
GPU can hold the paper's effective batch; if it changed the gradient, every
result from such a machine would be a different experiment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from model import config as C                                       # noqa: E402
from model.ddpm import DDPM                                         # noqa: E402
from model.training import (backward_effective_batch, lr_at,        # noqa: E402
                            steps_per_epoch)

CFG, MACHINE = C.load(root=ROOT)


def tiny_ddpm(seed: int = 0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential()
    net.add_module("c", torch.nn.Conv1d(4, 4, 3, padding=1))

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, t):
            return self.inner(x) * (1.0 + 0.001 * t.float()[:, None, None])

    return DDPM(Wrap(net), timesteps=20)


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()}


# ------------------------------------------------------- batch composition --
def test_an_epoch_drops_the_short_final_batch():
    """215 steps at EHAM and 87 at LSZH, as the original run used."""
    batch = CFG["training"]["batch_size"]
    assert steps_per_epoch(27_592, batch) == 215
    assert steps_per_epoch(11_152, batch) == 87
    # the arithmetic that would be wrong: rounding up
    assert -(-27_592 // batch) == 216 and -(-11_152 // batch) == 88


def test_learning_rate_follows_the_paper_schedule():
    t = CFG["training"]
    total = 215 * t["epochs"]
    warmup = round(t["warmup_fraction"] * total)
    assert lr_at(0, total, t) == pytest.approx(t["lr_start"])
    assert lr_at(warmup, total, t) == pytest.approx(t["lr_peak"])
    assert lr_at(total, total, t) == pytest.approx(t["lr_end"])
    rising = [lr_at(s, total, t) for s in range(0, warmup, max(1, warmup // 8))]
    assert rising == sorted(rising)
    falling = [lr_at(s, total, t)
               for s in range(warmup, total, max(1, (total - warmup) // 8))]
    assert falling == sorted(falling, reverse=True)


def test_dropping_a_step_per_epoch_would_move_the_schedule():
    """Why the batch count matters at all, stated as a check."""
    t = CFG["training"]
    correct = lr_at(1000, 215 * t["epochs"], t)
    if_kept = lr_at(1000, 216 * t["epochs"], t)
    assert correct != if_kept


# ---------------------------------------------------- micro-batch equivalence
@pytest.mark.parametrize("micro", [128, 64, 32, 16, 5])
def test_micro_batching_gives_the_same_gradients(micro):
    """Fixed examples, timesteps and noise: splitting must change nothing.

    5 does not divide 128, so the final micro-batch is short. That is the case
    a naive 1/n_micro weighting gets wrong.
    """
    n = 128
    torch.manual_seed(3)
    x0 = torch.randn(n, 4, 32)
    t = torch.randint(0, 20, (n,))
    noise = torch.randn(n, 4, 32)

    full = tiny_ddpm()
    full.zero_grad(set_to_none=True)
    loss_full = backward_effective_batch(full, x0, None, t=t, noise=noise)
    g_full = grads(full)

    split = tiny_ddpm()
    split.zero_grad(set_to_none=True)
    loss_split = backward_effective_batch(split, x0, micro, t=t, noise=noise)
    g_split = grads(split)

    assert loss_split == pytest.approx(loss_full, rel=1e-6)
    for name in g_full:
        assert torch.allclose(g_split[name], g_full[name], atol=1e-6), name


def test_a_short_final_micro_batch_is_weighted_by_its_size():
    """The specific defect: the last 16 of 144 must count as 16/144."""
    n = 144
    torch.manual_seed(5)
    x0 = torch.randn(n, 4, 16)
    t = torch.randint(0, 20, (n,))
    noise = torch.randn(n, 4, 16)

    full = tiny_ddpm()
    full.zero_grad(set_to_none=True)
    backward_effective_batch(full, x0, None, t=t, noise=noise)
    g_full = grads(full)

    split = tiny_ddpm()
    split.zero_grad(set_to_none=True)
    backward_effective_batch(split, x0, 32, t=t, noise=noise)
    for name, g in grads(split).items():
        assert torch.allclose(g, g_full[name], atol=1e-6), name


def test_the_loss_accepts_fixed_noise():
    ddpm = tiny_ddpm()
    x0 = torch.randn(4, 4, 16)
    t = torch.randint(0, 20, (4,))
    noise = torch.randn(4, 4, 16)
    a = ddpm.loss(x0, t=t, noise=noise)
    b = ddpm.loss(x0, t=t, noise=noise)
    assert torch.equal(a, b)


# --------------------------------------------------------- run protection ---
@pytest.mark.parametrize("name", ["/tmp/escape", "../reference", "..", ".",
                                  "a/b", "", "x" * 70, "-leading"])
def test_a_run_name_cannot_escape_the_runs_directory(name):
    with pytest.raises(SystemExit):
        C.check_run_name(name)


@pytest.mark.parametrize("name", ["rtx3070-run", "a100_run.2", "smoke", "R1"])
def test_ordinary_run_names_are_accepted(name):
    assert C.check_run_name(name) == name


def test_run_directories_resolve_inside_runs():
    d = C.run_dir(CFG, "some-run", ROOT)
    assert d.parent == (ROOT / CFG["runs_root"]).resolve()


def test_an_existing_result_file_is_never_overwritten(tmp_path):
    p = tmp_path / "result.json"
    assert C.new_output(p) == p
    p.write_text("{}")
    with pytest.raises(SystemExit):
        C.new_output(p)


def test_successive_stages_share_one_named_run(tmp_path):
    """Training, generation and evaluation write into the same directory."""
    cfg = dict(CFG, runs_root=str(tmp_path / "runs"))
    first = C.stage_dir(cfg, "one-run", ROOT)
    second = C.stage_dir(cfg, "one-run", ROOT)
    assert first == second and first.is_dir()


# ------------------------------------------------------ reference payload ---
def test_the_reference_manifest_is_outside_the_ignored_payload():
    manifest = ROOT / CFG["reference"]["manifest"]
    payload = (ROOT / CFG["reference"]["root"]).resolve()
    assert manifest.is_file()
    assert payload not in manifest.resolve().parents


def test_reference_payload_matches_its_manifest():
    """Every file the configuration names must be listed and must verify.

    A count would need bumping whenever a stage adds an artifact, and would
    then say nothing about whether the right ones are there.
    """
    if not (ROOT / CFG["reference"]["root"]).is_dir():
        pytest.skip("reference payload not present")
    manifest = C.verify_reference(CFG, ROOT)
    listed = {e["path"] for e in manifest["files"]}
    assert listed, "the manifest lists nothing"

    named = set()
    for airport in CFG["airports"]:
        for key in ("checkpoint", "samples", "motion_summary"):
            named.add(CFG["reference"][key].format(airport=airport))
    missing = named - listed
    assert not missing, f"not listed in the manifest: {sorted(missing)}"


def test_a_corrupted_reference_is_refused(tmp_path):
    """Verification must fail loudly rather than evaluate the wrong bytes."""
    payload = tmp_path / "reference"
    (payload / "unconditional").mkdir(parents=True)
    (payload / "unconditional" / "x.bin").write_bytes(b"good")
    manifest = tmp_path / "reference_manifest.json"
    manifest.write_text(json.dumps({"files": [
        {"path": "unconditional/x.bin", "sha256": C.sha256(
            payload / "unconditional" / "x.bin")}]}))
    cfg = {"reference": {"root": "reference", "manifest": "reference_manifest.json"}}
    C.verify_reference(cfg, tmp_path)                     # passes while intact

    (payload / "unconditional" / "x.bin").write_bytes(b"tampered")
    with pytest.raises(SystemExit):
        C.verify_reference(cfg, tmp_path)


# ------------------------------------------------- interrupted training ----
def _small_setup(seed: int = 11):
    """A tiny model and dataset, so the resume check runs in seconds."""
    torch.manual_seed(seed)
    net = torch.nn.Conv1d(4, 4, 3, padding=1)

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, t):
            return self.inner(x) * (1.0 + 0.001 * t.float()[:, None, None])

    from model.ddpm import EMA
    wrapped = Wrap(net)
    ddpm = DDPM(wrapped, timesteps=20)
    ema = EMA(wrapped, decay=0.9)
    opt = torch.optim.AdamW(wrapped.parameters(), lr=1e-4, weight_decay=1e-4)
    return wrapped, ddpm, ema, opt


def _run_epochs(state, data, first, last, total_steps, t_cfg, batch, step,
                noise_gen):
    """The step sequence train.py uses, on a tiny problem."""
    from torch.utils.data import DataLoader, TensorDataset

    from model.seeding import torch_generator
    net, ddpm, ema, opt = state
    for epoch in range(first, last):
        loader = DataLoader(TensorDataset(data), batch_size=batch, shuffle=True,
                            drop_last=True,
                            generator=torch_generator(7, f"dl/epoch_{epoch}"))
        for (xb,) in loader:
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total_steps, t_cfg)
            opt.zero_grad(set_to_none=True)
            backward_effective_batch(ddpm, xb, None, generator=noise_gen)
            torch.nn.utils.clip_grad_norm_(net.parameters(),
                                           t_cfg["gradient_clip_norm"])
            opt.step()
            ema.update(net)
            step += 1
    return step


def test_interrupted_training_continues_where_it_stopped(tmp_path):
    """Interrupting and resuming must land on the same weights, EMA and step.

    A continuous history proves only that the epochs were numbered
    consecutively. This compares what the epochs actually produced.
    """
    from model.seeding import torch_generator
    from model.training import load_resume, save_resume

    t_cfg = dict(CFG["training"])
    epochs, batch, n = 6, 8, 64
    torch.manual_seed(0)
    data = torch.randn(n, 4, 16)
    per_epoch = steps_per_epoch(n, batch)
    total = per_epoch * epochs
    settings = {k: 0 for k in ()}          # this test checks continuation only

    # --- straight through -------------------------------------------------
    torch.manual_seed(99)
    whole = _small_setup()
    gen_a = torch_generator(7, "noise")
    step_a = _run_epochs(whole, data, 0, epochs, total, t_cfg, batch, 0, gen_a)

    # --- interrupted after epoch 2, then resumed --------------------------
    torch.manual_seed(99)
    part = _small_setup()
    gen_b = torch_generator(7, "noise")
    step_b = _run_epochs(part, data, 0, 3, total, t_cfg, batch, 0, gen_b)

    ckpt = tmp_path / "resume.pt"
    save_resume({"model": part[0].state_dict(), "ema": part[2].state_dict(),
                 "optimizer": part[3].state_dict(), "epoch": 2,
                 "global_step": step_b,
                 "noise_generator_state": gen_b.get_state(),
                 "torch_rng_state": torch.get_rng_state(),
                 "settings": settings}, ckpt)

    torch.manual_seed(12345)               # a different process would differ
    revived = _small_setup(seed=777)       # and start from other weights
    ck = load_resume(ckpt, settings)
    revived[0].load_state_dict(ck["model"])
    revived[2].shadow = {k: v.clone() for k, v in ck["ema"].items()}
    revived[3].load_state_dict(ck["optimizer"])
    gen_c = torch_generator(7, "noise")
    gen_c.set_state(ck["noise_generator_state"])
    torch.set_rng_state(ck["torch_rng_state"])
    step_c = _run_epochs(revived, data, ck["epoch"] + 1, epochs, total, t_cfg,
                         batch, ck["global_step"], gen_c)

    assert step_c == step_a == per_epoch * epochs
    for name, value in whole[0].state_dict().items():
        assert torch.allclose(revived[0].state_dict()[name], value, atol=1e-7), \
            f"weights differ at {name}"
    for name, value in whole[2].state_dict().items():
        assert torch.allclose(revived[2].state_dict()[name], value, atol=1e-7), \
            f"EMA differs at {name}"


def test_a_resume_under_different_settings_is_refused(tmp_path):
    from model.training import load_resume, save_resume

    ckpt = tmp_path / "resume.pt"
    save_resume({"settings": {"epochs": 2000, "total_steps": 430_000}}, ckpt)
    load_resume(ckpt, {"epochs": 2000, "total_steps": 430_000})   # matching
    with pytest.raises(SystemExit):
        load_resume(ckpt, {"epochs": 500, "total_steps": 107_500})


def test_a_checkpoint_without_settings_is_refused(tmp_path):
    from model.training import load_resume
    ckpt = tmp_path / "old.pt"
    torch.save({"model": {}}, ckpt)
    with pytest.raises(SystemExit):
        load_resume(ckpt, {"epochs": 1})


def test_a_failed_write_leaves_the_previous_checkpoint_intact(tmp_path):
    """The point of the temporary file: interruption must not destroy recovery."""
    from model.training import save_resume

    ckpt = tmp_path / "resume.pt"
    save_resume({"settings": {"epochs": 1}, "marker": "first"}, ckpt)
    good = ckpt.read_bytes()

    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("interrupted mid-save")

    with pytest.raises(RuntimeError):
        save_resume({"settings": {"epochs": 1}, "bad": Unpicklable()}, ckpt)

    assert ckpt.read_bytes() == good, "the previous checkpoint was damaged"
    assert torch.load(ckpt, map_location="cpu",
                      weights_only=False)["marker"] == "first"
    assert not list(tmp_path.glob("*.tmp")), "a temporary file was left behind"
