#!/usr/bin/env bash
# One entry point for the three stages. Run from the repository or elsewhere.
#
#   ./run.sh local reproduce                         fixed paper results
#   ./run.sh local generate --name checkpoint-run    sample paper models, then evaluate
#   ./run.sh local status                            inspect installed artifacts
#   ./run.sh local reproduce --run new-run            evaluate a new full run
#   ./run.sh local train --name new-run               all three stages
#   ./run.sh local train --name new-run --resume       continue safely
#   ./run.sh local smoke                             short integration check
#   ./run.sh sbatch train --name a100-run             write, do not submit
#   ./run.sh sbatch train --name a100-run --submit     explicitly submit
#
# Results go to runs/NAME and runs/NAME-eval. Reference files are read-only.
# Reproduce accepts an optional --name; otherwise it creates a timestamped one.

set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }
die() { echo "$*" >&2; exit 1; }
[ "$#" -ge 2 ] || usage
mode="$1"; action="$2"; shift 2
name=""; source_run=""; submit=0; resume=0; smoke_mode=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --name|--run)
      [ "$#" -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"
      if [ "$1" = --name ]; then name="$2"; else source_run="$2"; fi
      shift 2 ;;
    --submit) submit=1; shift ;;
    --resume) resume=1; shift ;;
    -h|--help) usage 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[ "$submit" -eq 0 ] || [ "$mode:$action" = sbatch:train ] || die "--submit requires sbatch train"
[ "$resume" -eq 0 ] || [ "$action" = train ] || die "--resume requires train"
[ -z "$source_run" ] || [ "$mode:$action" = local:reproduce ] || die "--run is for local reproduce"

check_name() {
  [ -n "${1:-}" ] || die "--name is required for '$action'"
  "$PY" -c 'import sys; from model import config as C; cfg,_=C.load(); C.run_dir(cfg,sys.argv[1])' "$1"
}
check_outputs() {
  # A partial result must not be mistaken for a completed one.
  local p
  for p in "$@"; do [ -f "$p" ] || die "Incomplete output: $p is missing. Keep existing files and use a new output name."; done
}
check_report() {
  "$PY" -c 'import json,sys
r=json.load(open(sys.argv[1]))
bad=r.get("disagreements",[])+r.get("paper_table_disagreements",[])+r.get("reference_checks",{}).get("failures",[])
if bad: raise SystemExit("Existing evaluation failed: "+str(bad))' "$1"
}

evaluate_all() {
  local output="$1" source="${2:-}" paper_models="${3:-0}"
  local args=() clf_args=() holding_args=()
  if [ -n "$source" ]; then
    args=(--run "$source")
    clf_args=(--run "$source")
    holding_args=(--run "$source" --evaluator "$source")
    if [ "$paper_models" -eq 1 ]; then
      clf_args=()
      holding_args=(--run "$source")
    fi
  fi
  if [ -f "runs/$output/evaluation.json" ]; then
    check_report "runs/$output/evaluation.json"
    check_outputs "runs/$output/unconditional_table.tex"
    echo "== unconditional already evaluated"
  else
    "$PY" stages/1_unconditional/evaluate.py --name "$output" ${args[@]+"${args[@]}"}
  fi
  # Training already writes classifier scores; paper reproduction builds them
  # once.  If a later stage is interrupted, keep this completed result.
  if [ -f "runs/$output/classifier.json" ]; then
    check_report "runs/$output/classifier.json"
    check_outputs "runs/$output/classifier_table.tex"
    echo "== classifier already evaluated"
  elif [ -z "$source" ] || [ "$action" = reproduce ] || [ "$paper_models" -eq 1 ]; then
    "$PY" stages/2_classifier_guidance/classifier.py --name "$output" --test ${clf_args[@]+"${clf_args[@]}"}
  fi
  if [ -f "runs/$output/sweep_evaluation.json" ]; then
    check_report "runs/$output/sweep_evaluation.json"
    check_outputs "runs/$output/holding_sweep_table.tex" "runs/$output/evaluator_probabilities.npz"
    echo "== holding already evaluated"
  else
    "$PY" stages/2_classifier_guidance/evaluate.py --name "$output" ${holding_args[@]+"${holding_args[@]}"}
  fi
  if [ -f "runs/$output/runway_evaluation.json" ]; then
    check_report "runs/$output/runway_evaluation.json"
    check_outputs "runs/$output/runway_sweep_table.tex"
    echo "== runway already evaluated"
  else
    "$PY" stages/3_runway_guidance/evaluate.py --name "$output" ${args[@]+"${args[@]}"}
  fi
  "$PY" scripts/make_paper_figures.py --name "$output" ${args[@]+"${args[@]}"}
}

generate_local() {
  check_name "$name"; check_name "$name-eval"
  local dir="runs/$name" a scale missing_scales=""
  for a in eham lszh; do
    if [ -f "$dir/samples_$a.npz" ]; then
      check_outputs "$dir/generate_$a.json"
      echo "== $a already sampled"
    else
      "$PY" stages/1_unconditional/generate.py --airport "$a" --name "$name" --reference
    fi
  done
  if [ -f "$dir/sweep_samples.npz" ]; then
    check_outputs "$dir/sweep.json"
    echo "== holding already sampled"
  else
    "$PY" stages/2_classifier_guidance/generate.py --name "$name" --reference
  fi
  for scale in 0 100 300 800; do
    if [ -f "$dir/runway_scale_$scale.npz" ]; then
      check_outputs "$dir/runway_scale_$scale.json"
      echo "== runway scale $scale already sampled"
    else
      missing_scales="$missing_scales $scale"
    fi
  done
  if [ -n "$missing_scales" ]; then
    "$PY" stages/3_runway_guidance/generate.py --name "$name" --reference --scales $missing_scales
  fi
  # Samples are new; both classifiers still come from the paper artifacts.
  evaluate_all "$name-eval" "$name" 1
  echo "GENERATION_COMPLETE: runs/$name and runs/$name-eval"
}

train_local() {
  check_name "$name"; check_name "$name-eval"
  local dir="runs/$name" a scale missing_scales=""
  local resume_args=() train_args=() classifier_args=() sample_args=()
  local sample_source=(--run "$name")
  [ "$resume" -eq 0 ] || resume_args=(--resume)
  if [ "$smoke_mode" -eq 1 ]; then
    train_args=(--epochs 1)
    classifier_args=(--steps 50)
    sample_args=(--n 4)
    # One epoch is not a usable prior. Test sampling with reference models;
    # full train always uses this run's own models.
    sample_source=(--reference)
    echo "SMOKE: one epoch, 50 classifier steps, four samples per scale."
    echo "Sampling uses reference models; evaluation uses the new clean evaluator."
  fi
  for a in eham lszh; do
    if [ -f "$dir/ddpm_$a.pt" ]; then
      echo "== $a already trained"
    else
      if [ -f "$dir/ddpm_${a}_resume.pt" ] && [ "$resume" -eq 0 ]; then
        die "$a was interrupted: use --resume or a new --name"
      fi
      "$PY" stages/1_unconditional/train.py --airport "$a" --name "$name" ${resume_args[@]+"${resume_args[@]}"} ${train_args[@]+"${train_args[@]}"}
    fi
    if [ -f "$dir/samples_$a.npz" ]; then
      check_outputs "$dir/generate_$a.json"
      echo "== $a already sampled"
    else
      "$PY" stages/1_unconditional/generate.py --airport "$a" --name "$name" "${sample_source[@]}" ${sample_args[@]+"${sample_args[@]}"}
    fi
  done
  if [ -f "$dir/classifier.json" ]; then
    check_report "$dir/classifier.json"
    check_outputs "$dir/classifier_noisy.pt" "$dir/evaluator_clean.pt" "$dir/classifier_table.tex"
    echo "== classifiers already trained and evaluated"
  else
    "$PY" stages/2_classifier_guidance/classifier.py --train --test --name "$name" ${resume_args[@]+"${resume_args[@]}"} ${classifier_args[@]+"${classifier_args[@]}"}
  fi
  if [ -f "$dir/sweep_samples.npz" ]; then
    check_outputs "$dir/sweep.json"
    echo "== holding already sampled"
  else
    "$PY" stages/2_classifier_guidance/generate.py --name "$name" "${sample_source[@]}" ${sample_args[@]+"${sample_args[@]}"}
  fi
  for scale in 0 100 300 800; do
    if [ -f "$dir/runway_scale_$scale.npz" ]; then
      check_outputs "$dir/runway_scale_$scale.json"
      echo "== runway scale $scale already sampled"
    else
      missing_scales="$missing_scales $scale"
    fi
  done
  if [ -n "$missing_scales" ]; then
    # These are fixed numeric scales, intentionally passed as separate words.
    "$PY" stages/3_runway_guidance/generate.py --name "$name" --scales $missing_scales "${sample_source[@]}" ${sample_args[@]+"${sample_args[@]}"}
  fi
  evaluate_all "$name-eval" "$name"
  echo "PIPELINE_COMPLETE: runs/$name and runs/$name-eval"
}

reproduce() {
  name="${name:-reproduce-$(date -u +%Y%m%dT%H%M%SZ)}"
  check_name "$name"
  [ -z "$source_run" ] || check_name "$source_run"
  if [ -e "runs/$name" ]; then
    if [ -f "runs/$name/evaluation.json" ] &&
       [ -f "runs/$name/classifier.json" ] &&
       [ -f "runs/$name/sweep_evaluation.json" ] &&
       [ -f "runs/$name/runway_evaluation.json" ] &&
       [ -f "runs/$name/paper_figures/figure_manifest.json" ]; then
      die "runs/$name is already complete; use a new --name"
    fi
    echo "== resuming incomplete reproduction in runs/$name"
  fi
  evaluate_all "$name" "$source_run"
  echo "REPRODUCTION_COMPLETE: runs/$name"
}

smoke() {
  local stamp tag
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  tag="smoke-$stamp"
  [ -z "$name" ] || die "smoke assigns its own fresh name"
  name="$tag"; smoke_mode=1
  "$PY" -c 'import torch; from model import config as C; cfg,m=C.load(); print("Device:",C.device_for(m)); C.verify_reference(cfg)'
  "$PY" -m pytest tests/ -q
  train_local
}

status() {
  "$PY" scripts/artifacts.py status
}

write_sbatch() {
  check_name "$name"; check_name "$name-eval"
  mkdir -p "runs/$name"
  local job="runs/$name/pipeline.sbatch"
  [ ! -e "$job" ] || die "$job exists; use it or choose another --name"
  # Site settings verified on DelftBlue in September 2026. Users of another
  # account/environment should edit the generated script before submitting.
  (set -o noclobber; cat > "$job" <<EOF
#!/bin/bash
#SBATCH --job-name=gg-pipeline-$name
#SBATCH --account=innovation
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8000M
#SBATCH --time=24:00:00
#SBATCH --output=runs/$name/slurm-%j.out
set -eo pipefail
: "\${GG_ROOT:?set GG_ROOT to the repository path on the cluster}"
GG_RESUME=\${GG_RESUME:-$resume}
case "\$GG_RESUME" in
  0) RESUME=() ;;
  1) RESUME=(--resume) ;;
  *) echo "GG_RESUME must be 0 or 1" >&2; exit 2 ;;
esac
module purge
module load 2026 gpu
module load miniconda3
conda activate "\${GG_CONDA_ENV:-trajrep}"
if [ -n "\${GG_VENV:-}" ]; then source "\$GG_VENV/bin/activate"; fi
cd "\$GG_ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash run.sh local train --name "$name" "\${RESUME[@]}"
EOF
  )
  echo "wrote $job"
  if [ "$submit" -eq 1 ]; then
    : "${GG_ROOT:?set GG_ROOT before submitting}"
    # Slurm resolves relative output paths from the submission directory.
    [ "$(cd "$GG_ROOT" && pwd -P)" = "$(pwd -P)" ] || die "GG_ROOT must be this repository on the cluster"
    sbatch "$job"
  else
    echo "Not submitted. Check account/environment, then submit from the repo:"
    echo "  GG_ROOT=/scratch/<netid>/repo sbatch $job"
    echo "Optional: GG_CONDA_ENV, GG_VENV, GG_RESUME=1."
  fi
  echo "All training and evaluation run inside the compute job, not on a login node."
}

case "$mode:$action" in
  local:smoke) smoke ;;
  local:status) status ;;
  local:train) train_local ;;
  local:reproduce) reproduce ;;
  local:generate) generate_local ;;
  sbatch:train) write_sbatch ;;
  *) usage ;;
esac
