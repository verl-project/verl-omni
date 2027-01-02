#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/run_fish_realtime1_grpo_audiomcq.sh" \
    trainer.project_name=verl-omni-temporal \
    trainer.experiment_name=fish-realtime1-mini-temporal-grpo \
    trainer.total_epochs=2 \
    "$@"
