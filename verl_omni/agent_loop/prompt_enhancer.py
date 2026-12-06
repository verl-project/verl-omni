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
"""Single-turn text policy with a frozen image rollout and per-image feedback."""

import asyncio
import base64
import io
import math
import random
import traceback
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import aiohttp
import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from PIL import Image
from tensordict import TensorDict
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.protocol import DataProto
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ
from verl.utils.profiler import simple_timer

from verl_omni.pipelines.rollout_media import MediaArtifact, MediaSpec, artifact_fields
from verl_omni.utils.prompt_rewrite import extract_pe_prompt

_IMAGE = "prompt_enhancer_image"
# The V1 TQ worker merges input metadata over these sampled fields before writing the trajectory.
_TRAJECTORY_FIELDS = {
    "prompts",
    "responses",
    "response_mask",
    "rollout_log_probs",
    "rm_scores",
    "extra_fields",
    "routed_experts",
    "metrics",
    "num_turns",
}


def _original_reward_model(sample: Mapping) -> Mapping:
    if "data_source" not in sample:
        raise ValueError("Prompt enhancement requires data_source")
    if "reward_model" not in sample or not isinstance(sample["reward_model"], Mapping):
        raise ValueError("Prompt enhancement requires reward_model metadata")
    model = sample["reward_model"]
    caption = model.get("ground_truth")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Prompt enhancement requires a non-empty original caption in reward_model.ground_truth")
    return model


def validate_prompt_batch(prompts: TensorDict) -> None:
    """Check the original captions and protect sampled fields before dispatching any rewrites."""
    conflicts = _TRAJECTORY_FIELDS.intersection(prompts.keys())
    if conflicts:
        raise ValueError(f"Dataset fields conflict with sampled trajectory fields: {sorted(conflicts)}")
    for sample in prompts.select("data_source", "reward_model", strict=False):
        _original_reward_model(sample)


def _decode_image(encoded: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        pixels = np.array(image.convert("RGB"))
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()


async def _generate(url: str, prompt: str, sampling: dict, timeout: float) -> torch.Tensor:
    payload = {**sampling, "prompt": prompt, "n": 1, "response_format": "b64_json"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as client:
        async with client.post(f"{url}/v1/images/generations", json=payload) as response:
            if response.status >= 400:
                detail = (await response.content.read(1024)).decode(errors="replace")
                raise RuntimeError(f"Image generator returned HTTP {response.status}: {detail}")
            body = await response.json()
    images = body.get("data") if isinstance(body, dict) else None
    if not isinstance(images, list) or len(images) != 1:
        raise ValueError("Generator response must contain exactly one image in data")
    encoded = images[0].get("b64_json") if isinstance(images[0], dict) else None
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Generator response must contain a non-empty data[0].b64_json")
    return await asyncio.to_thread(_decode_image, encoded)


@register("prompt_enhancer")
class PromptEnhancerAgentLoop(SingleTurnAgentLoop):
    """Preserve the sampled policy tokens and use only the parsed text for generation."""

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        output = await super().run(sampling_params, **kwargs)
        if not output.response_ids or not any(output.response_mask):
            raise ValueError("Cannot score an empty policy response")
        text = self.tokenizer.decode(output.response_ids, skip_special_tokens=True)
        prompt = extract_pe_prompt(text)
        if not prompt:
            raise ValueError("The sampled rewrite contains no image description")
        generator = self.config.generator
        params = OmegaConf.to_container(generator.sampling, resolve=True)
        if generator.service_url:
            image = await _generate(generator.service_url, prompt, params, generator.timeout)
        else:
            router = self.server_manager.generator_router
            request_id = uuid4().hex
            address, _ = await router.acquire_server.remote(request_id)
            try:
                image = await _generate("http://" + address, prompt, params, generator.timeout)
            finally:
                await router.release_server.remote(address, request_id)
        output.extra_fields[_IMAGE] = image
        return output


def _visual_request(image: torch.Tensor, sample: dict) -> DataProto:
    artifact = MediaArtifact(MediaSpec("image", "decoded", "CHW"), image)
    fields = artifact_fields({"image": artifact}, primary="image", preview="image")
    tensors = {"responses": image.unsqueeze(0)}
    reward_model = _original_reward_model(sample)
    metadata = {"data_source": sample["data_source"], "reward_model": reward_model}
    for key, value in fields.items():
        if isinstance(value, torch.Tensor):
            tensors[key] = value.unsqueeze(0)
        else:
            metadata[key] = value
    return DataProto.from_dict(
        tensors=tensors, non_tensors={k: np.array([v], dtype=object) for k, v in metadata.items()}
    )


class _PromptEnhancerWorker(AgentLoopWorkerTQ.__ray_actor_class__):
    def __init__(self, *args, **kwargs):
        # Ray wraps the actor constructor for transport. Resolve the decorated upstream
        # class on the worker so its zero-argument super() sees the local class hierarchy.
        super().__init__(*args, **kwargs)

    async def generate_sequences(self, batch: TensorDict) -> None:
        # V1 schedules all prompt tasks before returning to the event loop. Keep the
        # sync manager's Ray RPC open until they publish their terminal states, so
        # a failed write or dead worker reaches the trainer before ReplayBuffer polls.
        partition = "val" if "validate" in batch and batch["validate"] else "train"
        timeout = self.config.prompt_enhancer.batch_timeout
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                await super().generate_sequences(batch)
                await asyncio.gather(*self.background_tasks)
        except TimeoutError as error:
            if not deadline.expired():
                raise
            # Ray transports the outer exception but can drop the cancelled await chain.
            blocked = "".join(traceback.format_exception(error))
            raise TimeoutError(
                f"PE {partition} sampling exceeded {timeout}s for {len(batch)} prompts. Blocked operation:\n{blocked}"
            ) from error

    async def _compute_score(self, outputs: list[AgentLoopOutput], kwargs: dict) -> None:
        (output,) = outputs
        # Consume pixels before the parent serializes extra_fields into the AR partition.
        image = output.extra_fields.pop(_IMAGE)
        worker = random.choice(self.reward_loop_worker_handles)
        timing = {}
        with simple_timer("compute_score", timing):
            result = await worker.compute_score.remote(_visual_request(image, kwargs))
        score = float(result["reward_score"])
        if not math.isfinite(score):
            raise ValueError("Visual reward must be finite")
        output.reward_score = score
        output.extra_fields["reward_extra_info"] = result["reward_extra_info"]
        output.metrics.compute_score = timing["compute_score"]


class PromptEnhancerAgentLoopManager(AgentLoopManagerTQ):
    """Use visual scoring while retaining upstream group dispatch and trajectory writes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ray.remote(_PromptEnhancerWorker)

    def generate_sequences(self, prompts: TensorDict) -> None:
        validate_prompt_batch(prompts)
        try:
            super().generate_sequences(prompts)
        except BaseException as error:
            # A sibling RPC can still be writing when ray.get raises. Stop it before
            # TaskRunnerV1 closes the queue, and never issue another RPC to a dead worker.
            self._close_after_error(error)
            raise

    def close(self) -> None:
        errors = []
        while self.agent_loop_workers:
            try:
                ray.kill(self.agent_loop_workers.pop())
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Failed to stop prompt enhancement workers", errors)

    def _close_after_error(self, error: BaseException) -> None:
        try:
            self.close()
        except Exception as cleanup_error:
            error.add_note("Worker cleanup also failed:\n" + "".join(traceback.format_exception(cleanup_error)))

    async def _init_agent_loop_workers(self):
        try:
            await super()._init_agent_loop_workers()
        except BaseException as error:
            # The runner only receives this manager after every worker has been submitted.
            self._close_after_error(error)
            raise
