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

"""Replay one captured text AR PPO mini-batch with the pinned verl FSDP2 actor."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from tune_microbatch import WorkloadIdentity, _keys, _read, _write

BATCH_KEYS = {
    "prompts",
    "responses",
    "input_ids",
    "attention_mask",
    "position_ids",
    "response_mask",
    "old_log_probs",
    "advantages",
}
REQUEST_KEYS = {"trial_id", "token_budget", "effective_batch", "steps", "workload", "workload_digest"}
MAX_PARAMS = 500_000
SEED = 1234


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(model: Path, batch: Path) -> WorkloadIdentity:
    config = _read(model / "config.json")
    if not isinstance(config, dict) or config.get("model_type") != "qwen2" or config.get("attention_dropout", 0) != 0:
        raise ValueError("expected a local Qwen2 checkpoint with attention dropout disabled")
    weights = model / "model.safetensors"
    if weights.stat().st_size > 4 * MAX_PARAMS + 65_536:
        raise ValueError("worker requires one bounded, unsharded model.safetensors")
    if (model / "model.safetensors.index.json").exists():
        raise ValueError("sharded model checkpoints are not supported")
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("install the verl revision pinned by verl-omni")
    package = Path(spec.origin).parent
    files = {
        "batch": batch,
        "model_config": model / "config.json",
        "weights": weights,
        "worker": Path(__file__),
        **{
            path: package / path
            for path in (
                "workers/engine/base.py",
                "workers/engine/fsdp/transformer_impl.py",
                "workers/engine/utils.py",
                "workers/utils/padding.py",
                "workers/utils/losses.py",
                "trainer/ppo/core_algos.py",
                "utils/seqlen_balancing.py",
            )
        },
    }
    if (model / "generation_config.json").is_file():
        files["generation_config"] = model / "generation_config.json"
    return WorkloadIdentity.parse(
        {
            **{name: _sha256(path) for name, path in files.items()},
            "recipe": "qwen2-fsdp2-sdpa-fp32-token-mean-vanilla-ppo-cold-adamw-v1",
            **{package: importlib.metadata.version(package) for package in ("torch", "transformers", "tensordict")},
        }
    )


def _validate_request(request: Any, workload: WorkloadIdentity) -> dict[str, Any]:
    request = _keys(request, REQUEST_KEYS)
    for key in ("trial_id", "effective_batch", "token_budget", "steps"):
        if type(request[key]) is not int or request[key] < (0 if key == "trial_id" else 1):
            raise ValueError(f"invalid {key}")
    if (
        request["steps"] != 1
        or request["workload"] != workload.mapping()
        or request["workload_digest"] != workload.digest()
    ):
        raise ValueError("expected one update with the locally verified workload identity")
    return request


def _validate_batch(payload: Any, effective_batch: int, vocab_size: int) -> dict[str, Any]:
    import torch

    payload = _keys(payload, BATCH_KEYS)
    for key, tensor in payload.items():
        if type(tensor) is not torch.Tensor or tensor.device.type != "cpu" or tensor.ndim != 2:
            raise ValueError(f"{key} must be a plain rank-two CPU tensor")
        if tensor.shape[0] != effective_batch or tensor.shape[1] < 1:
            raise ValueError(f"invalid {key} batch dimensions")
        if key in ("old_log_probs", "advantages"):
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"{key} must contain finite fp32 values")
        elif key in ("attention_mask", "response_mask"):
            if tensor.dtype not in (torch.bool, torch.long) or not ((tensor == 0) | (tensor == 1)).all():
                raise ValueError(f"{key} must be a binary bool or int64 mask")
        elif tensor.dtype != torch.long or (tensor < 0).any():
            raise ValueError(f"{key} must contain nonnegative int64 values")

    prompts, responses = payload["prompts"], payload["responses"]
    input_ids, positions = payload["input_ids"], payload["position_ids"]
    attention, action = payload["attention_mask"].bool(), payload["response_mask"].bool()
    if not torch.equal(input_ids, torch.cat((prompts, responses), dim=1)) or (input_ids >= vocab_size).any():
        raise ValueError("input_ids must concatenate the captured prompt and response IDs inside the vocabulary")
    if positions.shape != input_ids.shape or attention.shape != input_ids.shape:
        raise ValueError("input, attention and position tensors must have the same shape")
    if any(payload[key].shape != responses.shape for key in ("response_mask", "old_log_probs", "advantages")):
        raise ValueError("response fields must share the captured response shape")
    prompt_attention, response_attention = attention.split((prompts.shape[1], responses.shape[1]), dim=1)
    if (
        not prompt_attention[:, -1].all()
        or (prompt_attention[:, :-1] & ~prompt_attention[:, 1:]).any()
        or (~response_attention[:, :-1] & response_attention[:, 1:]).any()
        or (action & ~response_attention).any()
        or not action.any(dim=1).all()
    ):
        raise ValueError("expected left-padded prompts, right-padded responses and valid actions in every row")
    if not (positions[attention] == (attention.long().cumsum(dim=1) - 1)[attention]).all():
        raise ValueError("each attended row must have contiguous zero-based position IDs")
    if not payload["advantages"][action].ne(0).any():
        raise ValueError("captured batch has no nonzero advantage on an action token")
    if attention.sum(dim=1).unique().numel() < 2:
        raise ValueError("captured batch must have variable attended lengths")
    return payload


def _verify_packs(packs: list[Any], payload: dict[str, Any], budget: int) -> list[int]:
    import torch

    counts, rows = [], []
    for pack in packs:
        row_ids = pack["replay_row_id"].tolist()
        ids, positions = pack["input_ids"], pack["position_ids"]
        token_count = ids.values().numel()
        if not 0 < token_count <= budget:
            raise ValueError(f"pack has {token_count} attended tokens, outside budget {budget}")
        counts.append(token_count)
        rows.extend(row_ids)
        for index, (source, token_row, position_row) in enumerate(
            zip(row_ids, ids.unbind(), positions.unbind(), strict=True)
        ):
            if not 0 <= source < len(payload["input_ids"]):
                raise ValueError("invalid replay row identity in pack")
            attention = payload["attention_mask"][source].bool()
            if (
                not torch.equal(token_row, payload["input_ids"][source][attention])
                or not torch.equal(position_row, payload["position_ids"][source][attention])
                or not torch.equal(pack["loss_mask"][index], payload["response_mask"][source])
                or any(
                    not torch.equal(pack[key][index], payload[key][source])
                    for key in (
                        "prompts",
                        "responses",
                        "attention_mask",
                        "response_mask",
                        "old_log_probs",
                        "advantages",
                    )
                )
            ):
                raise ValueError(f"captured tensors changed in packed replay row {source}")
    if sorted(rows) != list(range(len(payload["input_ids"]))):
        raise ValueError("packs must cover every captured row exactly once")
    return counts


def _local(tensor: Any) -> Any:
    from torch.distributed.tensor import DTensor

    return (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().cpu().contiguous()


def _initial_digest(engine: Any, params: dict[str, Any], workload: WorkloadIdentity) -> str:
    import torch

    optimizer, scheduler = engine.optimizer.state_dict(), engine.lr_scheduler.state_dict()
    if optimizer["state"]:
        raise RuntimeError("expected a fresh AdamW optimizer with no moments")
    digest = hashlib.sha256(workload.digest().encode())
    digest.update(repr((optimizer, scheduler)).encode())
    for name, tensor in sorted(params.items()):
        value = _local(tensor)
        digest.update(repr((name, value.shape, value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    digest.update(torch.get_rng_state().numpy().tobytes())
    digest.update(torch.cuda.get_rng_state().numpy().tobytes())
    return digest.hexdigest()


def _training_data(payload: dict[str, Any], budget: int) -> Any:
    import torch
    from tensordict import TensorDict
    from verl.utils.tensor import tensordict_utils as tu
    from verl.utils.tensor.padding import left_right_2_no_padding

    batch_size = len(payload["input_ids"])
    data = left_right_2_no_padding(
        TensorDict({**payload, "replay_row_id": torch.arange(batch_size)}, batch_size=[batch_size])
    )
    tu.assign_non_tensor(
        data,
        temperature=1.0,
        use_remove_padding=False,
        use_dynamic_bsz=True,
        use_fused_kernels=False,
        max_token_len_per_gpu=budget,
        global_batch_size=batch_size,
        pad_token_id=0,
    )
    return data


def _run_trial(
    model_path: Path, payload: dict[str, Any], request: dict[str, Any], workload: WorkloadIdentity
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from verl.workers.config.actor import FSDPActorConfig
    from verl.workers.config.engine import FSDPEngineConfig
    from verl.workers.config.model import HFModelConfig
    from verl.workers.config.optimizer import FSDPOptimizerConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.utils.losses import ppo_loss

    budget, batch_size = request["token_budget"], request["effective_batch"]
    if payload["attention_mask"].sum(dim=1).max().item() > budget:
        raise ValueError("token budget cannot fit the longest captured row")
    if os.environ.get("WORLD_SIZE", "1") != "1" or torch.cuda.device_count() != 1 or dist.is_initialized():
        raise RuntimeError("worker requires one visible CUDA device, world size one and no existing process group")

    action_tokens = int(payload["response_mask"].sum().item())
    packs = []

    class AuditedEngine(FSDPEngineWithLMHead):
        def forward_step(self, micro_batch: Any, loss_function: Any, forward_only: bool) -> Any:
            if micro_batch["input_ids"].values().numel() > budget:
                raise ValueError(f"actual actor pack exceeds token budget {budget}")
            packs.append(micro_batch)
            return super().forward_step(micro_batch, loss_function, forward_only)

    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    model = HFModelConfig(
        path=str(model_path),
        load_tokenizer=False,
        enable_gradient_checkpointing=False,
        use_remove_padding=False,
        override_config={"attn_implementation": "sdpa"},
    )
    if model.hf_config.model_type != "qwen2" or model.hf_config.attention_dropout != 0:
        raise ValueError("resolved actor model must be Qwen2 without attention dropout")
    actor = FSDPActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_mini_batch_size=batch_size,
        use_dynamic_bsz=True,
        ppo_max_token_len_per_gpu=budget,
        loss_agg_mode="token-mean",
        model_config=model,
        fsdp_config=FSDPEngineConfig(
            strategy="fsdp2",
            use_dynamic_bsz=True,
            max_token_len_per_gpu=budget,
            use_torch_compile=False,
            model_dtype="fp32",
            mixed_precision={"param_dtype": "fp32", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
        ),
        optim=FSDPOptimizerConfig(lr=1e-4, weight_decay=0, clip_grad=1e6, total_training_steps=1, lr_warmup_steps=0),
    )
    data = _training_data(payload, actor.ppo_max_token_len_per_gpu)

    def audited_loss(model_output: Any, data: Any, dp_group: Any = None) -> Any:
        if data["batch_num_tokens"] != action_tokens or data["dp_size"] != 1 or data["global_batch_size"] != batch_size:
            raise ValueError("the actor loss did not use the full mini-batch action-token denominator")
        return ppo_loss(config=actor, model_output=model_output, data=data, dp_group=dp_group)

    with tempfile.TemporaryDirectory(prefix="ar-token-budget-") as directory:
        dist.init_process_group("nccl", init_method=f"file://{directory}/group", rank=0, world_size=1)
        try:
            engine = AuditedEngine(model, actor.engine, actor.optim, actor.checkpoint)
            engine.initialize()
            params = dict(
                sorted((name, param) for name, param in engine.module.named_parameters() if param.requires_grad)
            )
            if not params or sum(param.numel() for param in params.values()) > MAX_PARAMS:
                raise ValueError(f"worker is limited to {MAX_PARAMS} trainable parameters for full numerical witnesses")
            initial = torch.cat([_local(param).reshape(-1) for param in params.values()])
            digest = _initial_digest(engine, params, workload)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with engine.train_mode():
                output = engine.train_batch(data=data, loss_function=audited_loss)
                gradients = [param.grad for param in params.values()]
            engine.lr_scheduler_step()
            torch.cuda.synchronize()
            elapsed, peak = time.perf_counter() - start, torch.cuda.max_memory_allocated()
            packed = _verify_packs(packs, payload, budget)
            losses = output["loss"]
            grad_norm = float(output["metrics"]["grad_norm"])
            if len(losses) != len(packed) or not 0 < grad_norm < actor.optim.clip_grad:
                raise ValueError("loss count or unclipped accumulated gradient norm is invalid")
            if any(grad is None for grad in gradients):
                raise ValueError("a trainable parameter has no accumulated gradient")
            optimizer_states = engine.optimizer.state.values()
            if len(optimizer_states) != len(params) or any(
                int(state["step"].item()) != 1 for state in optimizer_states
            ):
                raise ValueError("expected exactly one AdamW step for every trainable parameter")
            grads = torch.cat([_local(grad).reshape(-1) for grad in gradients])
            updated = torch.cat([_local(param).reshape(-1) for param in params.values()])
            if not torch.isfinite(grads).all() or not torch.isfinite(updated).all() or torch.equal(initial, updated):
                raise ValueError("nonfinite gradients or parameters, or no parameter update")
            loss = math.fsum(losses)
            if not math.isfinite(loss):
                raise ValueError("nonfinite replay loss")
            return {
                "initial_state_digest": digest,
                "update_seconds": [elapsed],
                "witnesses": [{"loss": [loss], "grads": grads.tolist(), "params": updated.tolist()}],
                "evidence": {
                    "packed_token_counts": packed,
                    "action_tokens": action_tokens,
                    "batch_digest": workload.mapping()["batch"],
                    "peak_memory_bytes": peak,
                },
            }
        finally:
            dist.destroy_process_group()


def main() -> None:
    """Emit the workload identity or run one controller-specified actor replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("identity", "run"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "identity":
        if args.request is not None:
            parser.error("identity does not accept --request")
        _write(args.result, _identity(args.model, args.batch).mapping())
        return
    if args.request is None:
        parser.error("run requires --request")
    os.environ["VERL_DISABLE_FLASH_ATTN_CE"] = "1"
    import torch

    request = _keys(_read(args.request), REQUEST_KEYS)
    try:
        workload = _identity(args.model, args.batch)
        _validate_request(request, workload)
        payload = _validate_batch(
            torch.load(args.batch, map_location="cpu", weights_only=True),
            request["effective_batch"],
            _read(args.model / "config.json")["vocab_size"],
        )
        result = {"status": "ok", "reason": "", **_run_trial(args.model, payload, request, workload)}
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        result = {
            "status": "oom" if isinstance(error, torch.OutOfMemoryError) else "failure",
            "reason": str(error) or type(error).__name__,
            "initial_state_digest": None,
            "update_seconds": [],
            "witnesses": [],
            "evidence": None,
        }
    _write(args.result, {**request, **result})


if __name__ == "__main__":
    main()
