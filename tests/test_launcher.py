"""Checks on run.sh: the paths that decide what gets written or destroyed.

    pytest tests/test_launcher.py -q

None of these trains a model or submits a job. They exercise the branches that
run before either happens -- name validation, the resume decisions, and the
text of the generated job script -- because those are what can quietly lose a
day of GPU time or write outside the run directory.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_SH = ROOT / "run.sh"


def run(*args, cwd=None):
    return subprocess.run(["bash", str(RUN_SH), *args], cwd=cwd or ROOT,
                          capture_output=True, text=True)


@pytest.fixture
def run_dir(tmp_path):
    """A throwaway run directory under runs/, removed afterwards."""
    name = f"pytest-{os.getpid()}-{tmp_path.name[-6:]}"
    d = ROOT / "runs" / name
    d.mkdir(parents=True)
    yield name, d
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(ROOT / "runs" / f"{name}-eval", ignore_errors=True)


# --------------------------------------------------------- name checking ---
@pytest.mark.parametrize("bad", ["../escape", "/tmp/x", "a/b", "..", "-lead"])
@pytest.mark.parametrize("action", ["train", "reproduce"])
def test_local_rejects_a_name_that_could_escape_runs(bad, action):
    out = run("local", action, "--name", bad)
    assert out.returncode != 0
    assert "invalid run name" in out.stdout + out.stderr


@pytest.mark.parametrize("bad", ["../escape", "/tmp/x", "a/b"])
def test_sbatch_rejects_the_same_names(bad):
    """The branch that writes a file, so it must check before writing one."""
    out = run("sbatch", "train", "--name", bad)
    assert out.returncode != 0
    assert "invalid run name" in out.stdout + out.stderr
    assert not (ROOT / "runs" / bad).exists()


def test_a_missing_name_is_refused_before_anything_is_written():
    for action in ("train",):
        out = run("local", action)
        assert out.returncode != 0
        assert "--name is required" in out.stdout + out.stderr


# ------------------------------------------------------------- no deletes --
def test_the_launcher_deletes_nothing():
    """A launcher that quietly removes results is the wrong habit."""
    text = RUN_SH.read_text()
    assert "rm -rf" not in text
    assert "rm -f" not in text
    assert re.search(r"\brm\b", text) is None


def test_smoke_names_a_fresh_run_each_time():
    text = RUN_SH.read_text()
    assert 'stamp="$(date -u +%Y%m%dT%H%M%SZ)"' in text
    assert 'tag="smoke-$stamp"' in text


# ---------------------------------------------------------------- resume ---
def completed_pipeline(name, d):
    import hashlib
    import json
    from scripts.make_paper_figures import DIAGRAMS, RESULTS
    for airport in ("eham", "lszh"):
        (d / f"generate_{airport}.json").write_text("{}")
    for filename in ("classifier.json", "sweep.json"):
        (d / filename).write_text("{}")
    for filename in ("classifier_noisy.pt", "evaluator_clean.pt", "classifier_table.tex", "sweep_samples.npz"):
        (d / filename).touch()
    for scale in (0, 100, 300, 800):
        (d / f"runway_scale_{scale}.npz").touch()
        (d / f"runway_scale_{scale}.json").write_text("{}")
    ev = ROOT / "runs" / f"{name}-eval"
    for filename in ("sweep_evaluation.json", "runway_evaluation.json"):
        (ev / filename).write_text("{}")
    for filename in ("unconditional_table.tex", "holding_sweep_table.tex", "runway_sweep_table.tex", "evaluator_probabilities.npz"):
        (ev / filename).touch()
    figures = ev / "paper_figures"
    figures.mkdir()
    files = []
    for stem in DIAGRAMS + RESULTS:
        for ext in ("pdf", "png"):
            p = figures / f"{stem}.{ext}"
            p.touch()
            files.append({"path": p.name, "sha256": hashlib.sha256(b"").hexdigest()})
    (figures / "figure_manifest.json").write_text(json.dumps({
        "mode": f"run {name}", "figure_stems": list(DIAGRAMS + RESULTS), "files": files}))


def test_a_finished_airport_is_not_retrained(run_dir):
    name, d = run_dir
    for airport in ("eham", "lszh"):
        (d / f"ddpm_{airport}.pt").touch()
        (d / f"samples_{airport}.npz").touch()
    (ROOT / "runs" / f"{name}-eval").mkdir()
    (ROOT / "runs" / f"{name}-eval" / "evaluation.json").write_text("{}")
    completed_pipeline(name, d)

    out = run("local", "train", "--name", name)
    assert out.returncode == 0, out.stderr
    assert "eham already trained" in out.stdout and "lszh already trained" in out.stdout
    assert "eham already sampled" in out.stdout and "lszh already sampled" in out.stdout
    assert "already evaluated" in out.stdout
    # and nothing was touched
    for airport in ("eham", "lszh"):
        assert (d / f"ddpm_{airport}.pt").stat().st_size == 0


def test_an_interrupted_airport_requires_resume(run_dir):
    name, d = run_dir
    (d / "ddpm_eham_resume.pt").touch()
    out = run("local", "train", "--name", name)
    assert out.returncode != 0
    assert "was interrupted" in out.stderr
    assert "--resume" in out.stderr
    assert (d / "ddpm_eham_resume.pt").exists(), "the recovery file was removed"


def test_resume_continues_past_a_finished_airport(run_dir):
    """With --resume, a finished airport is still left alone."""
    name, d = run_dir
    (d / "ddpm_eham.pt").touch()
    (d / "samples_eham.npz").touch()
    (d / "ddpm_lszh.pt").touch()
    (d / "samples_lszh.npz").touch()
    (ROOT / "runs" / f"{name}-eval").mkdir()
    (ROOT / "runs" / f"{name}-eval" / "evaluation.json").write_text("{}")
    completed_pipeline(name, d)
    out = run("local", "train", "--name", name, "--resume")
    assert out.returncode == 0, out.stderr
    assert "eham already trained" in out.stdout and "lszh already trained" in out.stdout


# ---------------------------------------------------------- the job script --
def test_sbatch_writes_a_script_and_does_not_submit(run_dir):
    name, d = run_dir
    out = run("sbatch", "train", "--name", name)
    assert out.returncode == 0, out.stderr
    job = d / "pipeline.sbatch"
    assert job.is_file()
    assert "Not submitted" in out.stdout
    assert "submitting" not in out.stdout


def test_the_job_script_refuses_to_overwrite_itself(run_dir):
    name, d = run_dir
    assert run("sbatch", "train", "--name", name).returncode == 0
    second = run("sbatch", "train", "--name", name)
    assert second.returncode != 0
    assert "exists" in second.stderr


def test_the_job_script_reads_resume_as_zero_or_one(run_dir):
    name, d = run_dir
    run("sbatch", "train", "--name", name)
    text = (d / "pipeline.sbatch").read_text()
    assert 'GG_RESUME=${GG_RESUME:-0}' in text
    assert "must be 0 or 1" in text
    assert "${GG_RESUME:+" not in text, "a bare nonempty value must not mean yes"

    # exercise the branch itself, without Slurm
    script = text[text.index("GG_RESUME=${GG_RESUME:-0}"):].split("esac", 1)[0] + "esac"
    for value, expected in (("0", 0), ("1", 0), ("yes", 2), ("", 0)):
        proc = subprocess.run(["bash", "-c", script], text=True,
                              capture_output=True,
                              env={**os.environ, "GG_RESUME": value})
        assert proc.returncode == expected, (value, proc.stderr)


def test_the_job_script_requires_the_cluster_path(run_dir):
    name, d = run_dir
    run("sbatch", "train", "--name", name)
    text = (d / "pipeline.sbatch").read_text()
    assert ': "${GG_ROOT:?' in text, "an unset path must fail, not be guessed"

    proc = subprocess.run(
        ["bash", "-c", ': "${GG_ROOT:?set GG_ROOT to the repository path}"'],
        capture_output=True, text=True,
        env={k: v for k, v in os.environ.items() if k != "GG_ROOT"})
    assert proc.returncode != 0


def test_sbatch_uses_verified_site_settings_and_same_pipeline(run_dir):
    name, d = run_dir
    run("sbatch", "train", "--name", name)
    text = (d / "pipeline.sbatch").read_text()
    for setting in ("--account=innovation", "--partition=gpu-a100", "--mem-per-cpu=8000M",
                    "module load miniconda3", "bash run.sh local train"):
        assert setting in text
    assert "--array" not in text
    assert subprocess.run(["bash", "-n", str(d / "pipeline.sbatch")]).returncode == 0


def test_evaluation_is_not_suggested_on_a_login_node(run_dir):
    name, d = run_dir
    out = run("sbatch", "train", "--name", name)
    assert "not on a login node" in out.stdout


@pytest.mark.parametrize("source", [None, "fresh-run"])
def test_reproduce_dispatches_all_stages_without_training(tmp_path, source):
    """Record commands instead of running models; reference and new paths stay separate."""
    import json
    fake = tmp_path / "python"
    log = tmp_path / "calls.jsonl"
    fake.write_text(f'''#!{sys.executable}
import json,subprocess,sys
if sys.argv[1] == "-c":
    raise SystemExit(subprocess.call([{sys.executable!r}]+sys.argv[1:]))
with open({str(log)!r},"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")
''')
    fake.chmod(0o755)
    name = f"pytest-dispatch-{os.getpid()}-{tmp_path.name[-8:]}"
    args = ["bash", str(RUN_SH), "local", "reproduce", "--name", name]
    if source:
        args += ["--run", source]
    p = subprocess.run(args, capture_output=True, text=True, env={**os.environ, "PYTHON": str(fake)})
    assert p.returncode == 0, p.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [c[0] for c in calls] == [
        "stages/1_unconditional/evaluate.py", "stages/2_classifier_guidance/classifier.py",
        "stages/2_classifier_guidance/evaluate.py", "stages/3_runway_guidance/evaluate.py",
        "scripts/make_paper_figures.py"]
    assert all("--train" not in c for c in calls)
    assert all(("--run" in c) == bool(source) for c in calls)
    assert "--test" in calls[1]
    assert ("--evaluator" in calls[2]) == bool(source)


def test_training_dispatches_new_models_through_all_stages(tmp_path):
    import json
    fake, log = tmp_path / "python", tmp_path / "calls.jsonl"
    fake.write_text(f'''#!{sys.executable}
import json,subprocess,sys
if sys.argv[1] == "-c":
    raise SystemExit(subprocess.call([{sys.executable!r}]+sys.argv[1:]))
with open({str(log)!r},"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")
''')
    fake.chmod(0o755)
    name = f"pytest-train-dispatch-{os.getpid()}"
    p = subprocess.run(["bash", str(RUN_SH), "local", "train", "--name", name],
                       capture_output=True, text=True, env={**os.environ, "PYTHON": str(fake)})
    assert p.returncode == 0, p.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 11
    assert sum(c[0].endswith("train.py") for c in calls) == 2
    assert sum(c[0].endswith("classifier.py") and "--train" in c for c in calls) == 1
    generators = [c for c in calls if c[0].endswith("generate.py")]
    assert len(generators) == 4
    assert all("--reference" not in c and c[c.index("--run")+1] == name for c in generators)
    assert [c[0] for c in calls[-4:]] == ["stages/1_unconditional/evaluate.py",
        "stages/2_classifier_guidance/evaluate.py", "stages/3_runway_guidance/evaluate.py",
        "scripts/make_paper_figures.py"]


def test_a_partial_generation_is_not_silently_skipped(run_dir):
    name, d = run_dir
    (d / "ddpm_eham.pt").touch()
    (d / "samples_eham.npz").touch()
    p = run("local", "train", "--name", name)
    assert p.returncode != 0
    assert "Incomplete output" in p.stderr
