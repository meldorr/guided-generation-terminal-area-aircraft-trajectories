# Guided Generation of Terminal-Area Aircraft Trajectories with Unconditional Diffusion Models

Companion code for the paper by Mohammed El Dor, Junzi Sun, Marta Ribeiro and
Jacco M. Hoekstra. The pipeline has three stages:

1. Train unconditional DDPMs for Amsterdam Schiphol (EHAM) and Zurich (LSZH).
2. Guide Zurich samples towards holding patterns with a noisy classifier.
   A separate clean classifier measures the generated holding rate.
3. Guide Amsterdam samples towards runway 18C with a differentiable passage loss.

**Release status:** all three stages have been tested locally and on RTX 3060
and A100 GPUs. The 4TU artifact deposit and download links are not available
yet. A checkout alone therefore cannot run the complete pipeline. The code
licence and licences for our own artifacts must be decided before public
release. Dataset terms are listed separately below.

## Layout

```text
configs/                scientific settings and machine settings
data/                   prepared data, splits, labels and scalers
model/                  shared models, sampling, metrics and plotting
stages/
  1_unconditional/      train.py, generate.py, evaluate.py
  2_classifier_guidance/ classifier.py, generate.py, evaluate.py
  3_runway_guidance/    generate.py, evaluate.py
paper/                  original figure drawing code and small illustration assets
  figures/              exact figure PDFs from the submitted manuscript
run.sh                  one entry point for local or Slurm execution
pyproject.toml          locked uv environment definition
uv.lock                 exact resolved dependency versions
requirements.txt        compatibility list of the runtime packages
tests/                  automated checks
reference_manifest.json checksums for the fixed paper artifacts
reference/              downloaded paper checkpoints and samples; not in Git
runs/                   new outputs; not in Git
```

Only manifests, documentation and licence notices under `data/` are tracked.
The datasets, `reference/` and `runs/` are excluded from Git.

## Submitted paper figures

[`paper/figures/`](paper/figures/) contains the exact PDF figures used in the
submitted manuscript. They are included so that the paper can be viewed from a
plain GitHub checkout without downloading research artifacts. The data-driven
results and all three method diagrams are rebuilt with `run.sh local reproduce`.
The seven manuscript PDFs and PNG previews go to `runs/NAME/paper_figures/`,
using the original drawing code, layout, colours, and sample selection.
The altitude-distribution and vertical-profile figure added in revision,
`unconditional_altitude_paper`, is drawn there too by
[`paper/altitude.py`](paper/altitude.py). It is built only after its JS/TV
distances match the altitude entries of the unconditional evaluation.

## Setup

The supported reproducibility environment is Python 3.13 with
[uv](https://docs.astral.sh/uv/). The locked environment was tested locally.
Full GPU runs also completed in separate Python 3.10 and 3.11 environments;
this does not mean that those Python versions are part of the supported release.

```sh
uv sync --locked
```

Use the PyTorch build appropriate for the target GPU and driver, then check
that `uv run python -c "import torch; print(torch.cuda.is_available())"`
prints `True`. A dependency lockfile cannot supply an NVIDIA driver or make an
incompatible CUDA build work. The tested A100 and RTX environments are recorded
above, but fresh training can still vary across hardware and software.

Download the 4TU archives you need, then install them by local file path. The
installer verifies every archive before copying it into `data/` or `reference/`.
It never overwrites a different local file:

```sh
uv run python scripts/artifacts.py install /path/to/paper-reproduction-artifacts-v2-4tu.zip
uv run python scripts/artifacts.py status
```

The paper-artifacts archive alone is enough for `reproduce`. Install the two
prepared-data archives as well only when training or independently auditing all
training-derived metrics:

```sh
uv run python scripts/artifacts.py install /path/to/eham-prepared-v1-4tu.zip \
  /path/to/lszh-prepared-v1-4tu.zip
```

Do not substitute a fresh split or a retrained model when reproducing the paper.

Use `configs/machine.yaml` for device and memory settings. On the tested
12 GB RTX 3060, training used `micro_batch: 32` and sampling used `batch: 64`.
The tested A100 used sampling batch 256. Keep `configs/paper.yaml` unchanged.
Micro-batching keeps the effective training batch size of 128, but changes
floating-point operation order. Sampling batch size can also change the noise
allocation in a fresh run.

## Run the pipeline

```sh
uv run bash run.sh local reproduce                         # rebuild fixed paper results
uv run bash run.sh local generate --name checkpoint-run    # generate from paper models, then evaluate
uv run bash run.sh local status                            # say what is installed and runnable
uv run bash run.sh local train --name my-run               # train, generate and evaluate
uv run bash run.sh local train --name my-run --resume       # continue an interrupted run
uv run bash run.sh local reproduce --run my-run            # evaluate a new complete run
uv run bash run.sh local smoke                             # short integration check
```

`reproduce` does not retrain or generate new trajectories. It rebuilds the
stage measurements, LaTeX tables and result figures from the fixed samples,
classifiers, compact validation/test references, and frozen training-derived
histogram edges in the paper-artifacts archive. It also rebuilds all seven
submitted manuscript figures, including the method diagrams and the combined
guided motion panel, and the altitude figure added in revision. It does not
compile the manuscript. It reports the paper's nearest-neighbour values from the frozen record: recalculating those
values needs the full training data. Outputs go to a new timestamped folder
under `runs/`; use `--name` to choose an output name.

`train` runs the stages sequentially. Models and samples go to `runs/NAME/`;
evaluation outputs go to `runs/NAME-eval/`. Classifier performance is also
saved alongside its checkpoints. A new run uses its own models and clean
evaluator threshold, and its results are labelled as new experiments.
Its manuscript-format result figures use the new samples and measured rates;
the method diagrams keep the fixed illustrations shown in the paper.

`generate` uses the paper's existing DDPMs and guidance classifier to create
new unconditional samples and both guidance sweeps, then evaluates them using
the paper's clean evaluator and its threshold. It performs no training.
Samples go to `runs/NAME/`, and results and manuscript figures go to
`runs/NAME-eval/`. Full prepared data are needed for the fresh-sample evaluation.
Existing completed samples are kept if the command is repeated with the same
name. Sampling can vary across machines and batch sizes, so this checks the
generation procedure rather than requiring exact copies of the stored samples.

To rebuild only the method diagrams without downloading any data, use:

```sh
uv run python scripts/make_paper_figures.py --name diagrams --diagrams-only
```

To add the manuscript figures to an existing completed evaluation, use
`uv run python scripts/make_paper_figures.py --name EVALUATION_NAME`.
Add `--run RUN_NAME` when that evaluation used new samples. PDF file hashes
may differ across rendering environments even when the plotted content agrees.

`--resume` restores interrupted DDPM training and keeps completed outputs.
Completed classifier checkpoints are reused; an interrupted classifier with
no saved checkpoint starts again. Partly written outputs are refused, not
silently treated as complete. Reference files are never overwritten and
existing results are not deleted automatically.

`smoke` runs the tests, trains each DDPM for one epoch and each classifier for
50 steps, then checks generation and evaluation with four samples per scale.
Sampling uses the reference models because a one-epoch model is not ready to
generate useful trajectories. This checks integration, not scientific quality.

## Clean-machine acceptance test

Before public release, test the repository from a separate machine and a fresh
user environment. Do not copy a Python or Conda environment from the development
machine. The exact procedure is:

```sh
git clone <repository URL>
cd guided-generation-terminal-area-aircraft-trajectories
uv sync --locked
# Download the released archives, then give their local paths to the installer.
uv run python scripts/artifacts.py install /path/to/paper-reproduction-artifacts-v2-4tu.zip
uv run python scripts/artifacts.py status
uv run pytest
uv run bash run.sh local reproduce
```

The final command must finish without training or sampling and must rebuild the
reported tables and figures. On a separate GPU machine, also run
`uv run bash run.sh local smoke`; this tests a short training, generation and
resume-safe pipeline without repeating the full 2000-epoch experiments.

### Slurm / DelftBlue

```sh
./run.sh sbatch train --name a100-run             # write a job; do not submit
GG_ROOT="$PWD" ./run.sh sbatch train --name a100-run --submit
```

The generated job runs the same sequential pipeline. It uses the tested
DelftBlue settings: partition `gpu-a100`, account `innovation`, one GPU, eight
CPUs, 8 GB per CPU and a 24-hour allowance. Check these against your allocation
before submitting. Other clusters need their own scheduler/environment settings.

`GG_ROOT` must point to the checkout on the cluster. `GG_CONDA_ENV` selects
the environment (default `trajrep`); optional `GG_VENV` points to an additional
virtual environment. The script is saved as `runs/NAME/pipeline.sbatch`.
To resume, submit that existing script with `GG_RESUME=1` in the environment.
Run training and evaluation on a compute node, not a login node.

## Individual stages

These commands reproduce the fixed paper results in distinct new folders:

```sh
python stages/1_unconditional/evaluate.py --name unconditional-paper
python stages/2_classifier_guidance/classifier.py --name holding-paper --test
python stages/2_classifier_guidance/evaluate.py --name holding-paper
python stages/3_runway_guidance/evaluate.py --name runway-paper
```

Each script has `--help`. Generation accepts `--reference` for paper models
or `--run NAME` for new models. Sampling again from the paper models produces
a new sample set; it is not the fixed-sample reproduction route.

For an interrupted runway sweep, keep completed scales and generate only the
missing ones with `--scales`. Full evaluation expects scales 0, 100, 300 and
800, with matching checkpoint, seed, batch size and sample count.

## Reproducibility and interpretation

The fixed artifacts reproduce the stored numerical analyses: all 48
unconditional table values, the clean classifier scores, all six holding rates and
101 runway comparison values. Two manuscript entries use double rounding:
the EHAM start JS 0.214491 and LSZH start TV 0.181492 were printed as .215 and
.182 after rounding first to four decimals. The exported table rounds directly
to .214 and .181; these differences are reported explicitly.

Signed turn-rate summaries can differ slightly between Mac and Linux even with
identical input files and library versions. Tiny smoothing differences can
change the sign chosen at an almost exact 180-degree heading reversal. In the
separate-machine check, one or two intervals among millions switched sign;
the largest change was 0.000024 deg/s on the RTX machine and 0.000169 deg/s
on the A100 host. These summaries use an absolute tolerance of 0.0001 deg/s,
alongside the existing relative tolerance. Differences beyond that tolerance
but no larger than 0.001 deg/s are warnings and do not stop reproduction.
The actual values and differences remain in `evaluation.json`, with these
warnings listed separately. Larger differences, other motion summaries,
and resampled-flight counts keep their existing checks.

Classifier scores for the low, medium and high noise bands use newly drawn
noise. PyTorch draws differ between CPU, CUDA and MPS even with the same seed,
so these scores are a new noise evaluation. The exported classifier table uses
the scores actually measured on the current machine, and its noisy rows can
differ from the published table. These differences are saved separately in
`classifier.json`; the original published values remain in `configs/paper.yaml`.
Clean classifier scores are still checked against their recorded values.

The holding-sweep check requires every generated flight's holding decision to
match the saved reference, as well as all six published rates. Raw float32
probabilities can differ between inference backends; their maximum and mean
differences are retained as diagnostics. On the independent Linux machine,
all 8,364 decisions matched, with a maximum probability difference of 0.00129.

Fresh training is not guaranteed to reproduce the same weights or values
across devices, software versions or batching choices. Full runs completed
on RTX 3060 and A100. At runway scale 800:

| Result | Fixed paper | New RTX 3060 run | New A100 run |
| --- | ---: | ---: | ---: |
| Ordered passage | 70.4% | 69.0% | 69.4% |
| Endpoint compliance | 76.9% | 74.8% | 76.0% |
| Strictly increasing time | 100% | 100% | 100% |

These are practical retraining checks, not a controlled comparison of GPU
hardware alone. Software and batching also differed. The RTX run's acceleration
distribution is narrower than the A100 run's even before guidance.

Important details retained from the original experiments:

- DDPM generation uses the checkpoint's `ema` weights, not its raw `model` weights.
- Training drops the incomplete final batch: 215 steps per EHAM epoch and 87
  per LSZH epoch. Accumulation weights each micro-batch by its actual size.
- The noisy holding classifier guides sampling. The separate clean evaluator
  measures compliance. The paper evaluator uses threshold 0.991; a newly
  trained evaluator selects its own threshold using validation F1 only.
- Guidance scales in a sweep share their noise streams. Scale zero reproduces
  ordinary sampling under the same numerical environment.
- Motion uses 1 Hz interpolation, an 11 s third-order Savitzky-Golay filter,
  differentiation and a 1 m/s gate for turn rate. Recorded motion uses the
  original float32 scale-and-unscale convention; histogram comparisons read
  prepared arrays directly. Older direct-difference metrics are retained
  separately as sealed diagnostics, not substituted for the motion plots.
- The runway loss uses circular gates and overlapping windows within the
  final 30 points. Ordered-passage evaluation uses rectangular gates over all
  stored points: 250 m either side along the centreline and 50 m across it.
  Endpoint compliance is separate. Nearest-runway assignment has no distance
  cutoff and does not establish landing success.
- Runway occupancy retains its original 128-by-128 recorded-extent grid with
  an outside bin, not the unconditional 120-by-120 training-derived grid.
  Guidance changes the target population, so whole-airport occupancy and
  diversity changes are descriptive, not automatic failures. Empirical motion
  ranges are not aircraft safety limits.
- A low nearest-training-neighbour median can indicate copying. A comparable
  or larger median does not rule out copied subsets or route collapse.

## Tests

With the data and reference artifacts installed:

```sh
uv run pytest
```

The 197 tests cover data hashes and alignment, splits and scalers, model
structure, metrics, guidance, accumulation, interruption/resume, output
protection, launcher behaviour and plot layout. Fixed-reference reproduction
and short all-stage execution have also been checked; full stages completed
on both GPUs.

## Data sources and licences

The recorded trajectories come from earlier work, not from this project.
Processed EHAM data carry CC BY-NC-SA 3.0 terms; the LSZH source data are CC0
1.0. Do not apply one blanket code licence to both datasets.

See [data/README.md](data/README.md), the airport-specific notices, and
[DATA_SOURCES_AND_4TU.md](DATA_SOURCES_AND_4TU.md) for attribution, processing
and artifact-release details. Data and reference checksums remain in Git so
downloaded files can be verified. No 4TU DOI or download URL has been assigned
to this release yet.
