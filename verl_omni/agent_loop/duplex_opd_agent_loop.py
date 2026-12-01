# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Agent-loop plumbing for duplex on-policy distillation.

Duplex actions are scored under the engine's two-stage measure — the
``chunk_eos`` boundary probability joined with the forbidden-set masked
content softmax — which an engine-side ``prompt_logprobs`` pass cannot
reproduce: it returns the plain full-vocabulary log-probability of one token.
The duplex teacher therefore runs training-side: a frozen ``teacher``-role
worker replays the episode (the same ``duplex_replay`` payloads the actor
consumes) and ``prepare_model_outputs`` converts the teacher's logits with the
same two-stage transform, so student and teacher are measured under one
probability-processing convention.

This module keeps the rollout loop honest about that: it never requests an
engine teacher score. The trainer computes ``teacher_logprobs`` before the
actor update (``OmniPPOTrainerSync._compute_duplex_teacher_logprobs``).

Wire-up (recipe / hydra override):

    actor_rollout_ref.rollout.agent.agent_loop_manager_class=\
verl_omni.agent_loop.duplex_opd_agent_loop.DuplexOPDAgentLoopManagerTQ
"""

import logging
import os

import ray
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ

# ``@ray.remote`` replaces the class with an ``ActorClass`` wrapper, which cannot
# be subclassed; ``__ray_actor_class__`` returns the original plain class.
AgentLoopWorkerTQBase = AgentLoopWorkerTQ.__ray_actor_class__

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

__all__ = ["DuplexOPDAgentLoopWorker", "DuplexOPDAgentLoopManagerTQ"]


class DuplexOPDAgentLoopWorker(AgentLoopWorkerTQBase):
    """TQ agent-loop worker that skips engine-side teacher scoring.

    The inherited fire-and-forget generation loop is unchanged; only the
    teacher hook differs. verl's base worker builds an engine
    ``AsyncTeacherLLMServerManager`` whenever distillation is enabled — for a
    duplex run the trainer hands out ``{key: None}`` clients (the base only
    checks the key set at construction), and this subclass replaces that
    manager with a fail-closed stub before any generation can reach it.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.distillation_enabled:
            self.teacher_server_manager = _NoEngineTeacherManager()

    async def _compute_teacher_logprobs(
        self,
        output,
        prompt_ids,
        response_ids,
        validate: bool,
        sample_kwargs=None,
    ) -> None:
        """Never request an engine teacher score for a duplex run.

        The two-stage measure needs the teacher's full logits row; the frozen
        teacher scores the replay training-side and the
        ``teacher_logprobs`` columns reach the loss through the trainer
        (``OmniPPOTrainerSync._compute_duplex_teacher_logprobs``), not through
        the rollout's ``extra_fields``. Selecting this worker class is what
        routes the signal correctly, so the hook is a deliberate no-op on
        every path — the stub manager behind it fails loudly if anything
        else ever reaches for an engine teacher.
        """
        return


class _NoEngineTeacherManager:
    """Stand-in that fails loudly if anything ever routes a request to it."""

    def __getattr__(self, name):
        raise NotImplementedError(
            "The duplex distillation teacher is training-side; the agent loop holds no engine teacher. "
            f"(_NoEngineTeacherManager.{name} requested)"
        )


class DuplexOPDAgentLoopManagerTQ(AgentLoopManagerTQ):
    """TQ agent-loop manager spawning DuplexOPDAgentLoopWorker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ray.remote(DuplexOPDAgentLoopWorker)
