#!/usr/bin/env bash
set -euo pipefail

e2e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$e2e${PYTHONPATH:+:$PYTHONPATH}"
smoke_id=$("${PYTHON:-python}" -c 'import uuid; print(uuid.uuid4().hex)')

exec bash "$e2e/../../examples/grpo_trainer/prompt_enhancer/run_sd35.sh" \
    "trainer.experiment_name=smoke_$smoke_id" \
    trainer.resume_mode=disable \
    trainer.total_training_steps=2 \
    trainer.test_freq=1 \
    data.val_max_samples=1 \
    data.train_batch_size=2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    generator.sampling.size=384x384 \
    generator.sampling.num_inference_steps=12 \
    '+generator.sampling.seed=${actor_rollout_ref.rollout.seed}' \
    "+ray_kwargs.ray_init.runtime_env.py_modules=[\"$e2e/pe_smoke\"]" \
    trainer.task_runner_class=pe_smoke.SmokeTaskRunner \
    actor_rollout_ref.rollout.agent.agent_loop_manager_class=pe_smoke.SmokeAgentLoopManager \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=pe_smoke.adapter.PromptEnhancerSmokeExtension' \
    "$@"
