#!/usr/bin/env bash
# The flow-matching A/B on BBA: EDM weighting against velocity weighting, both
# from random initialization, paired by seed. Protocol, endpoints and decision
# rules: docs/flow_ab_protocol.md -- fixed before any of this ran.
#
#   GPUS="1 3 4" examples/flow_ab.sh pilot      # edm seed 0 only: the Stage 1 gate
#   GPUS="1 3 4" examples/flow_ab.sh train      # every arm x seed not yet trained
#   GPUS="1 3 4" examples/flow_ab.sh eval       # every trained run without an eval.json
#                examples/flow_ab.sh compare    # the paired report
#
# STEPS=40000 retrains at that budget under runs/flowab_40000/.
#
# ARMS="edm velocity min_snr" adds the optional third arm; flow_full is the
# full flow-matching recipe (Stage 2b). SEEDS defaults to
# "0 1 2". Jobs are spread over GPUS round-robin, one per GPU at a time; the
# script waits for every job it started. Re-running a stage skips finished work,
# so an interrupted stage resumes rather than restarts.
#
# Why from scratch: every earlier BBA run was warm-started from an ESMFold2
# checkpoint that no longer exists, so none of them is a valid comparator.
# The pilot (edm seed 0) is also that arm's seed-0 run, not an extra one.
set -euo pipefail
cd "$(dirname "$0")/.."

STAGE=${1:?usage: flow_ab.sh pilot|train|eval|compare}
GPUS=(${GPUS:-0})
ARMS=(${ARMS:-edm velocity})
SEEDS=(${SEEDS:-0 1 2})
# STEPS=40000 is the protocol's fallback when the 20k pilot fails the gate; it
# gets its own run and log directories so the two budgets never mix.
STEPS=${STEPS:-}
ROOT=${ROOT:-runs/flowab${STEPS:+_${STEPS}}}
LOGS=${LOGS:-logs/training/flowab${STEPS:+_${STEPS}}}
BIN=.venv/bin

config_for() {
  case $1 in
    edm) echo examples/train_bba_1fme.yaml ;;
    velocity) echo examples/train_bba_1fme_flow.yaml ;;
    min_snr) echo examples/train_bba_1fme_minsnr.yaml ;;
    flow_full) echo examples/train_bba_1fme_flow_full.yaml ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}

# run "<label>" <command...>, one job per GPU, round-robin
slot=0
pids=()
launch() {
  local label=$1; shift
  local gpu=${GPUS[$((slot % ${#GPUS[@]}))]}
  if (( slot >= ${#GPUS[@]} )); then
    wait "${pids[$((slot - ${#GPUS[@]}))]}"
  fi
  mkdir -p "$LOGS"
  echo "[flow_ab] $label on GPU $gpu -> $LOGS/$label.log"
  CUDA_VISIBLE_DEVICES=$gpu "$@" >"$LOGS/$label.log" 2>&1 &
  pids+=($!)
  slot=$((slot + 1))
}

train_one() {
  local arm=$1 seed=$2 out=$ROOT/${1}_s$2
  [[ -f $out/final.pt ]] && { echo "[flow_ab] $out done, skipping"; return; }
  launch "train_${arm}_s${seed}" "$BIN/md-operator" train "$(config_for "$arm")" \
    --from-scratch --seed "$seed" --out-dir "$out" ${STEPS:+--steps "$STEPS"}
}

eval_one() {
  local dir=$1
  [[ -f $dir/final.pt ]] || { echo "[flow_ab] $dir not trained, skipping"; return; }
  [[ -f $dir/eval.json ]] && { echo "[flow_ab] $dir evaluated, skipping"; return; }
  # 192 lag starts: at 48 the response interval was ~40 points wide, more than
  # any effect worth detecting. The rest are raised so every guardrail has an
  # interval of its own.
  launch "eval_$(basename "$dir")" "$BIN/python" examples/eval_bba.py "$dir/final.pt" \
    --lag-starts 192 --bond-starts 48 --clash-starts 48 --mobility-starts 96 \
    --out "$dir/eval.json"
}

case $STAGE in
  pilot) train_one edm 0 ;;
  train) for seed in "${SEEDS[@]}"; do for arm in "${ARMS[@]}"; do train_one "$arm" "$seed"; done; done ;;
  eval) for seed in "${SEEDS[@]}"; do for arm in "${ARMS[@]}"; do eval_one "$ROOT/${arm}_s${seed}"; done; done ;;
  compare)
    args=()
    for arm in "${ARMS[@]}"; do
      args+=(--arm "$arm")
      for seed in "${SEEDS[@]}"; do args+=("$ROOT/${arm}_s${seed}"); done
    done
    exec "$BIN/python" examples/compare_arms.py "${args[@]}" --out "$ROOT/comparison.json"
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
wait
echo "[flow_ab] $STAGE finished"
