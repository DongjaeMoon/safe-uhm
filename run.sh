#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES=0

SEEDS=(0 1000 2000 3000 4000)

# Standard tasks

declare -A ENV_ARGS=(
  [antmaze-large-navigate-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [antmaze-giant-navigate-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [humanoidmaze-medium-navigate-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [humanoidmaze-large-navigate-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [antsoccer-arena-navigate-singletask-task4-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [cube-single-play-singletask-task2-v0]="--agent.alpha_actor=1.0 --agent.agg=mean"
  [cube-double-play-singletask-task2-v0]="--agent.alpha_actor=0.1 --agent.agg=mean"
  [scene-play-singletask-task2-v0]="--agent.alpha_actor=0.1 --agent.agg=mean"
  [puzzle-3x3-play-singletask-task4-v0]="--agent.alpha_actor=0.3 --agent.agg=mean"
  [puzzle-4x4-play-singletask-task4-v0]="--agent.alpha_actor=0.1 --agent.agg=mean"
)

COMMON_ARGS=(
  --agent=agents/uhm.py
  --run_group=uhm_stnadard
  --agent.discount=0.999
  --agent.bm_ratio=0.3
)

for seed in "${SEEDS[@]}"; do
  for env in "${!ENV_ARGS[@]}"; do
    # shellcheck disable=SC2086
    python main.py "${COMMON_ARGS[@]}" \
      --env_name="$env" \
      --seed="$seed" \
      ${ENV_ARGS[$env]}
  done
done

# Noisy tasks

declare -A ENV_ARGS=(
  [cube-double-noisy-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=mean"
  [scene-noisy-singletask-task1-v0]="--agent.alpha_actor=0.03 --agent.agg=mean"
  [puzzle-4x4-noisy-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=mean"
  [antmaze-medium-explore-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
  [antmaze-large-explore-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min"
)

COMMON_ARGS=(
  --agent=agents/uhm.py
  --run_group=uhm_noise
  --agent.discount=0.999
  --agent.bm_ratio=0.3
)

for seed in "${SEEDS[@]}"; do
  for env in "${!ENV_ARGS[@]}"; do
    # shellcheck disable=SC2086
    python main.py "${COMMON_ARGS[@]}" \
      --env_name="$env" \
      --seed="$seed" \
      ${ENV_ARGS[$env]}
  done
done

# Long-horizon reasoning tasks
DATA_DIR={your_ogbench_dataset_dir}
declare -A ENV_ARGS=(
  [cube-triple-play-singletask-task2-v0]="--agent.alpha_actor=0.1 --agent.agg=mean --dataset_dir="$DATA_DIR"/cube-triple-play-100m-v0"
  [cube-quadruple-play-singletask-task2-v0]="--agent.alpha_actor=0.03 --agent.agg=mean --dataset_dir="$DATA_DIR"/cube-quadruple-play-100m-v0"
  [cube-octuple-play-singletask-task2-v0]="--agent.alpha_actor=0.01 --agent.agg=mean --dataset_dir="$DATA_DIR"/cube-octuple-play-100m-v0"
  [puzzle-4x5-play-singletask-task4-v0]="--agent.alpha_actor=0.03 --agent.agg=mean --dataset_dir="$DATA_DIR"/puzzle-4x5-play-100m-v0"
  [puzzle-4x6-play-singletask-task4-v0]="--agent.alpha_actor=0.03 --agent.agg=mean --dataset_dir="$DATA_DIR"/puzzle-4x6-play-100m-v0"
  [humanoidmaze-giant-navigate-singletask-task1-v0]="--agent.alpha_actor=0.01 --agent.agg=min --dataset_dir="$DATA_DIR"/humanoidmaze-giant-navigate-100m-v0"
)


COMMON_ARGS=(
  --agent=agents/uhm.py
  --run_group=uhm_long
  --agent.discount=0.999
  --agent.bm_ratio=0.3
  --agent.tdlambda_final=0.9
)

for seed in "${SEEDS[@]}"; do
  for env in "${!ENV_ARGS[@]}"; do
    # shellcheck disable=SC2086
    python main.py "${COMMON_ARGS[@]}" \
      --env_name="$env" \
      --seed="$seed" \
      ${ENV_ARGS[$env]}
  done
done