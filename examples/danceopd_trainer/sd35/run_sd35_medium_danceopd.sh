#!/usr/bin/env bash
# DanceOPD with the data, teachers and rewards of the DiffusionOPD multi-teacher recipe.
#
# Every optimizer step distills one task (RouteSampler) at one late state per image
# (sde_window_size=1) with the velocity MSE (distill_fm_mse).
#
# Run from the repository root and set the teacher paths of the base recipe.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

exec bash "$SCRIPT_DIR/../../diffusionopd_trainer/sd35/run_sd35_medium_mopd_distill.sh" \
    data.sampler.class_path=examples/danceopd_trainer/sd35/route_sampler.py \
    data.sampler.class_name=RouteSampler \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_fm_mse \
    actor_rollout_ref.rollout.algo.sde_window_size=1 \
    actor_rollout_ref.rollout.algo.sde_window_range="[5,9]" \
    trainer.project_name=danceopd \
    trainer.experiment_name=sd35_medium_danceopd \
    "$@"
