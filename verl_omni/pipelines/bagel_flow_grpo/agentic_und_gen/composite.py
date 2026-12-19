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
"""Bagel Co-RL (Joint-Training) composite actor: UND token path + GEN diffusion path on one FSDP module.

RFC: one ``update_actor`` / one ``optimizer.step``. Outer owner is
``verl.trainer.main_ppo.TaskRunnerV1`` via ``OmniBagelCoRLTrainerSync``. GEN reuses
diffusion V1 engine math (``PPODiffusersFSDPEngine`` timestep loop + ``diffusion_loss``)
and bound ``PolicyGradientDiffusionTrainerV1`` hooks, not ``fit()``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.utils.py_functional import append_to_dict
from verl.workers.engine.utils import prepare_micro_batches

logger = logging.getLogger(__name__)

_UND_SELECT = (
    "bagel_episode_id",
    "input_ids",
    "attention_mask",
    "response_mask",
    "old_log_probs",
    "advantages",
    "responses",
    "prompts",
    "position_ids",
    "ref_log_prob",
    "rollout_is_weights",
)


def is_bagel_corl_composite(model_config) -> bool:
    if model_config is None:
        return False
    return model_config.get("composite_mode") == "bagel_corl"


def unwrap_bagel_module(module: torch.nn.Module) -> torch.nn.Module:
    """Peel FSDP / PEFT wrappers until ``compute_und_log_prob`` is reachable."""
    current = module
    for _ in range(8):
        if hasattr(current, "compute_und_log_prob"):
            return current
        nxt = getattr(current, "_fsdp_wrapped_module", None)
        if nxt is None:
            nxt = getattr(current, "module", None)
        if nxt is None:
            nxt = getattr(current, "base_model", None)
            if nxt is not None and hasattr(nxt, "model"):
                nxt = nxt.model
        if nxt is None or nxt is current:
            break
        current = nxt
    raise AttributeError(
        "Bagel Co-RL (Joint-Training) composite UND path requires BagelForCoRL.compute_und_log_prob; "
        f"got {type(module).__name__}"
    )


def register_und_forward_method(engine: Any, module: torch.nn.Module) -> torch.nn.Module:
    """Make FSDP2 treat ``compute_und_log_prob`` like ``forward`` and return the callable target."""
    engine_module = getattr(engine, "module", None)
    callable_target = (
        engine_module if engine_module is not None and hasattr(engine_module, "compute_und_log_prob") else module
    )
    try:
        from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method
    except ImportError:  # pragma: no cover - torch without the FSDP2 registration API
        return callable_target

    for candidate in (engine_module, module):
        if candidate is None or not isinstance(candidate, FSDPModule):
            continue
        if not hasattr(candidate, "compute_und_log_prob"):
            continue
        if not getattr(candidate, "_bagel_corl_und_forward_registered", False):
            register_fsdp_forward_method(candidate, "compute_und_log_prob")
            candidate._bagel_corl_und_forward_registered = True
        return candidate
    return callable_target


def composite_forward_mode(data: TensorDict, *, forward_only: bool) -> str:
    """Select UND infer / GEN-only diffusion / composite train / empty.

    GEN-only (``all_latents``, no ``input_ids``) is the diffusion V1
    ``infer_actor_batch`` old-logprob path and must use the vanilla timestep loop.
    """
    has_und = "input_ids" in data.keys()
    has_latents = "all_latents" in data.keys() and ("all_timesteps" in data.keys() or "timesteps" in data.keys())
    gen_view = tu.get_non_tensor_data(data, "bagel_corl_gen", default=None)
    has_complete = bool(tu.get_non_tensor_data(data, "has_complete_gen_groups", default=False))
    skip_gen = bool(tu.get_non_tensor_data(data, "skip_gen", default=not has_complete))
    run_gen_view = (not skip_gen) and has_complete and gen_view_has_traj(gen_view)

    if has_latents and not has_und:
        return "gen_only_diffusion"
    if forward_only and has_und and not run_gen_view:
        return "und_infer"
    if has_und or run_gen_view:
        return "composite_train"
    return "empty"


def gen_view_has_traj(gen_view) -> bool:
    if gen_view is None:
        return False
    keys = getattr(gen_view, "keys", None)
    if keys is None:
        return False
    keyset = set(keys()) if callable(keys) else set(keys)
    return "all_latents" in keyset and ("all_timesteps" in keyset or "timesteps" in keyset)


def materialize_gen_train_batch(gen_view: TensorDict, flags: dict[str, Any]) -> TensorDict:
    """Build a diffusion train TensorDict from ``bagel_corl_gen`` (FlowGRPO + traj)."""
    if isinstance(gen_view, TensorDict):
        gen_data = gen_view.clone()
    else:
        gen_data = TensorDict(dict(gen_view), batch_size=getattr(gen_view, "batch_size", []))

    if "all_timesteps" not in gen_data.keys() and "timesteps" in gen_data.keys():
        gen_data["all_timesteps"] = gen_data["timesteps"]

    for key, val in flags.items():
        if val is not None:
            tu.assign_non_tensor(gen_data, **{key: val})
    # After ingress all GEN fields are row-aligned tensors, sliced by normal microbatching.
    # Reattaching the full view here silently broadcasts one row's forward over all rewards.
    gen_data.pop("bagel_corl_gen", None)
    tu.assign_non_tensor(gen_data, bagel_corl_lane="gen")
    tu.assign_non_tensor(gen_data, skip_gen=False)
    tu.assign_non_tensor(gen_data, has_complete_gen_groups=True)
    return gen_data


def _pad_left_response_mask(
    response_mask: torch.Tensor,
    seq_len: int,
    *,
    attention_mask: torch.Tensor | None = None,
    response_lengths: list[int] | None = None,
) -> torch.Tensor:
    """Align per-row response masks to ``[seq_len_i - resp_len_i : seq_len_i]`` in a padded grid."""
    if response_mask.shape[-1] > seq_len:
        raise ValueError(f"response_mask length {response_mask.shape[-1]} > seq_len {seq_len}")
    if attention_mask is None and response_lengths is None:
        if response_mask.shape[-1] == seq_len:
            return response_mask
        return F.pad(response_mask, (seq_len - response_mask.shape[-1], 0))

    batch_size = response_mask.shape[0]
    out = response_mask.new_zeros((batch_size, seq_len))
    seq_lens = (
        attention_mask.to(dtype=torch.long).sum(dim=-1).tolist()
        if attention_mask is not None
        else [seq_len] * batch_size
    )
    resp_lens = response_lengths if response_lengths is not None else [int(response_mask.shape[-1])] * batch_size
    for i in range(batch_size):
        row_seq_len = int(seq_lens[i])
        row_resp_len = int(resp_lens[i])
        if row_resp_len > row_seq_len or row_seq_len > seq_len:
            raise ValueError(
                f"row {i}: response_len {row_resp_len} / seq_len {row_seq_len} incompatible with width {seq_len}"
            )
        if row_resp_len > 0:
            out[i, row_seq_len - row_resp_len : row_seq_len] = response_mask[i, :row_resp_len]
    return out


def und_jagged_rows(values: torch.Tensor, attention_mask: torch.Tensor) -> list[torch.Tensor]:
    """Pad a ``(B, L-1)`` UND grid to ``prompt + response`` rows for the trainer's nested contract."""
    lengths = attention_mask.to(dtype=torch.long).sum(dim=-1).tolist()
    rows: list[torch.Tensor] = []
    for i, length in enumerate(lengths):
        if length < 1:
            raise ValueError("Bagel Co-RL UND pass: attention_mask reports an empty sequence")
        # ``values`` was built on the padded width; a valid row always exceeds its response, since a
        # scored row has at least one prompt token (``response_len == L`` would make
        # ``response_from_nested`` reach back into the previous row).
        rows.append(torch.cat([values[i, : length - 1], values.new_zeros(1)]))
    return rows


def postprocess_und_batch(
    output_lst: list[dict],
    indices: Any,
    data: TensorDict,
    *,
    forward_only: bool,
) -> dict | TensorDict:
    """Merge UND micro-batch blobs *without* the diffusion postprocessor's step dimension."""
    if tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=False):
        raise NotImplementedError(
            "Bagel Co-RL UND postprocess cannot reorder micro-batches for dynamic bsz; the UND "
            "pass pins use_dynamic_bsz=False. Drop the override or reorder before publishing."
        )

    losses: list = []
    aggregated_metrics: dict = {}
    nested_log_probs: list[torch.Tensor] = []
    nested_entropy: list[torch.Tensor] = []
    for output in output_lst:
        losses.extend(output.get("loss") or [])
        for metrics in output.get("metrics") or []:
            append_to_dict(aggregated_metrics, metrics)
        nested = output.get("und_nested") or {}
        nested_log_probs.extend(nested.get("log_probs") or [])
        nested_entropy.extend(nested.get("entropy") or [])

    if not forward_only:
        return {"model_output": {}, "loss": losses, "metrics": aggregated_metrics}

    if not nested_log_probs:
        raise RuntimeError(
            "Bagel Co-RL UND infer pass produced no per-row log-probs; nothing to publish to the "
            "TransferQueue for the trainer's old_log_probs."
        )
    # Same outer shape every other engine's postprocess returns -- ``_postprocess_output`` pops ``metrics`` and
    # ``loss`` and then folds the leftover ``model_output`` into the published TensorDict
    # (``engine_workers.py:243,249,298``, reaching ``tu.get_tensordict`` at :300), and ``infer_actor_batch`` calls
    # ``.cpu()`` on that result.
    return {
        "model_output": {
            "log_probs": torch.nested.as_nested_tensor(nested_log_probs, layout=torch.jagged),
            "entropy": torch.nested.as_nested_tensor(nested_entropy, layout=torch.jagged),
        },
        "loss": losses,
        "metrics": aggregated_metrics,
    }


def _prepare_und_micro_batch_tensors(
    micro_batch: TensorDict,
) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    raw_response_mask = micro_batch["response_mask"]
    response_lengths = (
        [int(row.shape[-1]) for row in raw_response_mask.unbind()]
        if getattr(raw_response_mask, "is_nested", False)
        else None
    )
    padded = micro_batch
    pad_keys = [
        k
        for k in (
            "input_ids",
            "attention_mask",
            "response_mask",
            "old_log_probs",
            "advantages",
            "ref_log_prob",
            "rollout_is_weights",
        )
        if k in micro_batch.keys()
    ]
    if hasattr(micro_batch, "to_padded_tensor"):
        padded = micro_batch.select(*pad_keys).to_padded_tensor()

    input_ids = padded["input_ids"]
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    attention_mask = padded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    response_mask = padded["response_mask"]
    if response_mask.ndim == 1:
        response_mask = response_mask.unsqueeze(0)
    full_response_mask = _pad_left_response_mask(
        response_mask,
        input_ids.shape[1],
        attention_mask=attention_mask,
        response_lengths=response_lengths,
    )
    resp_len = (
        int(padded["old_log_probs"].shape[-1]) if "old_log_probs" in padded.keys() else int(response_mask.shape[-1])
    )
    return padded, input_ids, attention_mask, response_mask, full_response_mask, resp_len


def _build_und_loss_data(
    micro_batch: TensorDict,
    padded: TensorDict,
    response_mask: torch.Tensor,
    resp_len: int,
    *,
    und_episode_normalizer: float | None,
    dp_size: int,
    gradient_accumulation_steps: int,
) -> TensorDict:
    resp_mask_loss = response_mask if response_mask.shape[-1] == resp_len else response_mask[:, -resp_len:]
    loss_data = TensorDict(
        {
            "response_mask": resp_mask_loss,
            "old_log_probs": padded["old_log_probs"],
            "advantages": padded["advantages"],
        },
        batch_size=padded["old_log_probs"].shape[:1],
    )
    for key in ("prompts", "responses"):
        if key not in micro_batch.keys():
            raise KeyError(
                f"Bagel Co-RL UND train loss needs '{key}' on the micro-batch: ppo_loss "
                "locates each response inside the full-sequence log-prob grid with it."
            )
        value = micro_batch[key]
        if value.is_nested is False and micro_batch.batch_size[0] > 1:
            raise ValueError(
                f"Bagel Co-RL UND train loss: '{key}' arrived padded (shape {tuple(value.shape)}) "
                f"for a {micro_batch.batch_size[0]}-row micro-batch; keep '{key}' nested."
            )
        loss_data[key] = value
    tu.assign_non_tensor(loss_data, max_response_len=resp_len)
    for opt in ("ref_log_prob", "rollout_is_weights"):
        if opt in padded.keys():
            loss_data[opt] = padded[opt]
    tu.assign_non_tensor(loss_data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    tu.assign_non_tensor(loss_data, und_episode_normalizer=und_episode_normalizer, corl_dp_size=dp_size)
    tu.assign_non_tensor(loss_data, bagel_corl_und=loss_data)
    tu.assign_non_tensor(loss_data, skip_gen=True, has_complete_gen_groups=False, num_gen_rows=0)
    tu.assign_non_tensor(
        loss_data,
        gradient_accumulation_steps=tu.get_non_tensor_data(
            micro_batch, "gradient_accumulation_steps", default=gradient_accumulation_steps
        ),
        sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=1),
    )
    return loss_data


def run_und_token_forward_backward(
    engine,
    data: TensorDict,
    loss_function: Callable,
    forward_only: bool,
) -> dict:
    """AR-style UND pass on Bagel MoT text path; one backward per micro-batch when training."""
    from contextlib import nullcontext

    und = data.select(*[k for k in _UND_SELECT if k in data.keys()], strict=False)
    if "input_ids" not in und.keys():
        raise KeyError("Bagel Co-RL (Joint-Training) UND phase requires input_ids on the actor batch")
    if not forward_only and ("old_log_probs" not in und.keys() or "advantages" not in und.keys()):
        raise KeyError(
            "Bagel Co-RL (Joint-Training) UND train phase requires old_log_probs and advantages (token GRPO)"
        )

    tu.assign_non_tensor(und, sp_size=engine.ulysses_sequence_parallel_size)
    tu.assign_non_tensor(und, use_dynamic_bsz=False)

    # ``data.select`` above drops non-tensor metadata, but on the ``use_dynamic_bsz=False`` branch
    # ``prepare_micro_batches`` reads ``micro_batch_size_per_gpu`` straight off the batch
    # (verl/verl/workers/engine/utils.py:89).
    micro_batch_size_per_gpu = tu.get_non_tensor_data(data=data, key="micro_batch_size_per_gpu", default=None)
    if micro_batch_size_per_gpu is None:
        config_key = "infer_micro_batch_size_per_gpu" if forward_only else "micro_batch_size_per_gpu"
        micro_batch_size_per_gpu = getattr(getattr(engine, "engine_config", None), config_key, None)
    if micro_batch_size_per_gpu is None:
        raise KeyError(
            "Bagel Co-RL (Joint-Training) UND pass requires micro_batch_size_per_gpu: this composite "
            "forces use_dynamic_bsz=False, so prepare_micro_batches reads it from the batch. Set "
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu for the train pass, and "
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu (or "
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu) for the infer pass."
        )
    tu.assign_non_tensor(und, micro_batch_size_per_gpu=int(micro_batch_size_per_gpu))

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    dp_size = torch.distributed.get_world_size(engine.get_data_parallel_group()) if distributed else 1
    und_episode_normalizer = None
    if not forward_only:
        masks = list(und["response_mask"].unbind())
        ids = und.get("bagel_episode_id", None)
        if ids is not None:
            masks = [mask * (int(ids[i]) >= 0) for i, mask in enumerate(masks)]
            und["response_mask"] = (
                torch.nested.as_nested_tensor(masks, layout=torch.jagged)
                if und["response_mask"].is_nested
                else torch.stack(masks)
            )
        count = torch.tensor(float(sum(bool(mask.any()) for mask in masks)), device=get_device_id())
        if distributed:
            torch.distributed.all_reduce(count, group=engine.get_data_parallel_group())
        und_episode_normalizer = max(float(count.item()), 1.0) / dp_size
    micro_batches, indices = prepare_micro_batches(
        data=und, dp_group=engine.get_data_parallel_group(), same_micro_num_in_dp=True
    )
    gradient_accumulation_steps = max(len(micro_batches), 1)
    # Train mode drops ``model_output`` after the per-micro-batch token loss has run (same policy as
    # the transformer engine); only the infer path keeps it, since that is what its postprocessor
    # turns into the published ``log_probs``/``entropy``.
    return_model_output = forward_only or bool(
        tu.get_non_tensor_data(data=data, key="return_model_output", default=False)
    )
    output_lst = []
    ctx = torch.no_grad() if forward_only else nullcontext()
    module = unwrap_bagel_module(engine.module)
    und_callable = register_und_forward_method(engine, module)

    for micro_batch in micro_batches:
        micro_batch = micro_batch.to(get_device_id())
        tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
        tu.assign_non_tensor(micro_batch, skip_gen=True)
        tu.assign_non_tensor(micro_batch, has_complete_gen_groups=False)
        tu.assign_non_tensor(micro_batch, num_gen_rows=0)

        padded, input_ids, attention_mask, response_mask, full_response_mask, resp_len = (
            _prepare_und_micro_batch_tensors(micro_batch)
        )

        with ctx:
            # Entropy is only needed on the infer pass: ``_compute_old_log_prob`` reads it off the
            # TransferQueue alongside ``log_probs`` (``trainer_base.py:1506,1513``). The train pass
            # deliberately leaves it out so ``ppo_loss`` keeps skipping the entropy term, and so
            # the log-prob grid is not duplicated on the hot path.
            want_entropy = forward_only or bool(tu.get_non_tensor_data(data, "calculate_entropy", default=False))
            if want_entropy:
                token_logp, token_entropy = und_callable.compute_und_log_prob(
                    input_ids, attention_mask, full_response_mask, with_entropy=True
                )
                und_rows = und_jagged_rows(token_logp, attention_mask)
                und_nested = {
                    "log_probs": und_rows,
                    "entropy": und_jagged_rows(token_entropy, attention_mask),
                }
            else:
                token_logp = und_callable.compute_und_log_prob(input_ids, attention_mask, full_response_mask)
                und_rows = und_jagged_rows(token_logp, attention_mask)
                und_nested = None
            # ``model_output["log_probs"]`` must be the *full-sequence* grid, not the response-only slice:
            # ``ppo_loss`` re-derives the response slice itself by calling ``no_padding_2_padding`` first
            # (``verl/workers/utils/losses.py:59`` -> ``workers/utils/padding.py:99``), which walks ``values[offset -
            # resp_len - 1 : offset - 1]`` per row and therefore needs each row to span ``prompt + response``.
            und_grid = torch.nested.as_nested_tensor(und_rows, layout=torch.jagged)
            model_output = {"und": {"log_probs": und_grid}, "modality": "und", "log_probs": und_grid}
            if want_entropy and not forward_only:
                model_output["und"]["entropy"] = torch.nested.as_nested_tensor(
                    und_jagged_rows(token_entropy, attention_mask), layout=torch.jagged
                )
                und_nested = None

            # Infer (old log-prob): no token-GRPO fields yet — return log_probs only.
            infer_only = forward_only and ("old_log_probs" not in padded.keys() or "advantages" not in padded.keys())
            if infer_only or loss_function is None:
                loss = torch.tensor(1.0, device=get_device_id())
                metrics = {}
            else:
                loss_data = _build_und_loss_data(
                    micro_batch,
                    padded,
                    response_mask,
                    resp_len,
                    und_episode_normalizer=und_episode_normalizer,
                    dp_size=dp_size,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                )
                loss, metrics = loss_function(
                    model_output=model_output,
                    data=loss_data,
                    dp_group=engine.get_data_parallel_group(),
                )

            if not forward_only and not engine.model_config.get("corl_freeze_und", False):
                loss.backward()

        # ``model_output`` only survives on the lanes that need it: the transformer engine drops it
        # for plain training (``transformer_impl.py:710``), and the diffusion postprocessor has no
        # equivalent pop, so carrying the nested UND blob through train-mode postprocessing is what
        # fed a dict to ``torch.stack``. On infer the payload is not ``model_output`` at all but the
        # jagged rows the trainer's ``response_from_nested`` consumes.
        meta_info_lst = {
            "model_output": [model_output] if return_model_output else [],
            "loss": [loss.detach().item()],
            "metrics": [metrics],
        }
        if und_nested is not None:
            meta_info_lst["und_nested"] = und_nested
        output_lst.append(meta_info_lst)

    return postprocess_und_batch(output_lst=output_lst, indices=indices, data=und, forward_only=forward_only)


def _flatten_losses(value) -> list[float]:
    """Flatten one lane's ``loss`` blob into a flat list of scalars."""
    flat: list[float] = []
    for item in value if isinstance(value, list | tuple) else [value]:
        if isinstance(item, list | tuple):
            flat.extend(_flatten_losses(item))
        elif item is not None:
            flat.append(float(item))
    return flat


def merge_composite_outputs(parts: list[dict]) -> dict:
    """Merge UND + GEN ``postprocess_batch_func`` dicts for one train_batch metrics blob.

    A single part is returned untouched, which is what carries the UND infer pass's published
    ``log_probs``/``entropy`` up to ``infer_actor_batch``. Merging is only valid for the two
    train-mode dicts, because the merge keeps just ``parts[-1]``'s ``model_output``.
    """
    if not parts:
        return {"model_output": {}, "loss": [], "metrics": {}}
    if len(parts) == 1:
        return parts[0]
    shadowed = [part.get("model_output") for part in parts[:-1] if part.get("model_output")]
    if shadowed:
        raise RuntimeError(
            "Bagel Co-RL: a non-final lane produced model_output "
            f"({[sorted(blob) for blob in shadowed]}) that merge_composite_outputs would drop by "
            "keeping only the last part's. Refusing rather than silently losing log-probs."
        )

    merged_loss: list = []
    merged_metrics: dict = {}
    for part in parts:
        # Per-lane ``loss`` shapes differ (see ``_flatten_losses``); normalize before merging or the
        # worker's ``torch.tensor(...)`` reduction dies on "must be real number, not list".
        merged_loss.extend(_flatten_losses(part.get("loss") or []))
        # Metrics must go through ``append_to_dict``, which is ``Metric``-aware: the UND part publishes ``Metric``
        # objects and the GEN part (via ``diffusion_loss`` → ``Metric.from_dict``) does too, but a hand-rolled merge
        # wraps each lane's single ``Metric`` in a **list**, so the key ends up as ``[Metric, Metric]`` and the
        # driver's legacy reducer does ``np.mean`` over it (``TypeError: unsupported operand type(s) for +: 'Metric'
        # and 'Metric'`` in ``reduce_metrics``).
        append_to_dict(merged_metrics, part.get("metrics") or {})
    return {
        "model_output": parts[-1].get("model_output") or {},
        "loss": merged_loss,
        "metrics": merged_metrics,
    }


def _configure_corl_trainability_hook(module: torch.nn.Module, model_config: Any) -> None:
    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.batch import configure_corl_trainability

    configure_corl_trainability(
        module,
        freeze_und=model_config.get("corl_freeze_und", False),
        freeze_gen=model_config.get("corl_freeze_gen", False),
    )


def _skip_corl_optimizer_step(model_config: Any) -> bool:
    return bool(model_config.get("corl_no_optimizer_step", False))


def run_composite_forward_backward(
    engine: Any,
    data: TensorDict,
    loss_function: Any,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Dispatch Bagel Co-RL composite UND/GEN forward/backward through ``engine``."""
    from verl.utils.metric import AggregationType, Metric

    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.batch import (
        gradient_delta_norm,
        gradient_snapshot,
        prepare_gen_shard,
    )

    mode = composite_forward_mode(data, forward_only=forward_only)
    if mode == "gen_only_diffusion":
        if "all_timesteps" not in data.keys():
            data = data.clone(recurse=False)
            data["all_timesteps"] = data["timesteps"]
        return engine._run_forward_backward_batch(data, loss_function, forward_only, timesteps_key="all_timesteps")
    parts: list[dict] = []
    before_gen = {}
    has_und = "input_ids" in data.keys()
    gen_view = tu.get_non_tensor_data(data, "bagel_corl_gen", default=None)
    has_complete = bool(tu.get_non_tensor_data(data, "has_complete_gen_groups", default=False))
    skip_gen = bool(tu.get_non_tensor_data(data, "skip_gen", default=not has_complete))
    freeze_gen = bool(engine.model_config.get("corl_freeze_gen", False))
    run_gen = (not skip_gen) and (not freeze_gen) and has_complete and gen_view_has_traj(gen_view)

    if has_complete and not skip_gen and not freeze_gen and not gen_view_has_traj(gen_view):
        raise RuntimeError(
            "bagel_corl: has_complete_gen_groups but bagel_corl_gen lacks all_latents/timesteps; "
            "refuse soft-skip of GEN diffusion_loss — fix live GEN traj stash from vLLM-Omni."
        )
    if mode == "und_infer":
        return run_und_token_forward_backward(engine, data, loss_function, forward_only=True)
    if mode == "empty":
        return {"model_output": {}, "loss": [], "metrics": {"gen/skipped_no_groups": [1.0]}}

    if has_und and (forward_only or ("old_log_probs" in data.keys() and "advantages" in data.keys())):
        parts.append(run_und_token_forward_backward(engine, data, loss_function, forward_only))
        if not forward_only:
            parts[-1]["metrics"]["actor/und/grad_norm"] = Metric(
                value=gradient_delta_norm(
                    engine.module,
                    {},
                    dp_group=engine.get_data_parallel_group(),
                    collective_device=torch.device(get_device_id()),
                ),
                aggregation=AggregationType.MEAN,
            )
            before_gen = gradient_snapshot(engine.module)

    if run_gen:
        flags = {
            "has_complete_gen_groups": True,
            "skip_gen": False,
            "num_gen_rows": tu.get_non_tensor_data(data, "num_gen_rows", default=None),
            "gradient_accumulation_steps": tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=None),
        }
        if "bagel_episode_id" not in data.keys():
            raise ValueError("Co-RL update requires bagel_episode_id for unique GEN ownership")
        micro_size = int(
            tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None)
            or engine.engine_config.micro_batch_size_per_gpu
        )
        owned = prepare_gen_shard(
            gen_view,
            data["bagel_episode_id"],
            dp_group=engine.get_data_parallel_group(),
            micro_size=micro_size,
            collective_device=torch.device(get_device_id()),
        )
        if owned is None:
            return merge_composite_outputs(parts)
        flags["micro_batch_size_per_gpu"] = micro_size
        gen_data = materialize_gen_train_batch(owned, flags)
        parts.append(
            engine._run_forward_backward_batch(gen_data, loss_function, forward_only, timesteps_key="all_timesteps")
        )

    if not parts:
        return {"model_output": {}, "loss": [], "metrics": {"gen/skipped_no_groups": [1.0]}}
    if run_gen and not forward_only:
        parts[-1]["metrics"]["actor/gen/grad_norm"] = Metric(
            value=gradient_delta_norm(
                engine.module,
                before_gen,
                dp_group=engine.get_data_parallel_group(),
                collective_device=torch.device(get_device_id()),
            ),
            aggregation=AggregationType.MEAN,
        )
    return merge_composite_outputs(parts)


def prepare_corl_step_loss_inputs(engine: Any, micro_batch: TensorDict, step: int) -> TensorDict:
    """Build per-step GEN loss inputs with lane tags and normalizer metadata."""
    del engine
    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.advantages import select_gen_advantages_for_step

    has_complete = bool(tu.get_non_tensor_data(micro_batch, "has_complete_gen_groups", default=False))
    skip_gen = bool(tu.get_non_tensor_data(micro_batch, "skip_gen", default=not has_complete))
    require_gen = has_complete and not skip_gen
    advantages = select_gen_advantages_for_step(micro_batch, step, require_bagel_corl_gen=require_gen)
    loss_inputs = {"advantages": advantages}
    if micro_batch.get("old_log_probs", None) is not None:
        loss_inputs["old_log_probs"] = micro_batch["old_log_probs"][:, step]

    data = tu.get_tensordict(loss_inputs)
    tu.assign_non_tensor(
        data,
        gradient_accumulation_steps=tu.get_non_tensor_data(micro_batch, "gradient_accumulation_steps", default=None),
        sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=None),
    )
    if require_gen:
        tu.assign_non_tensor(
            data,
            bagel_corl_lane="gen",
            has_complete_gen_groups=True,
            skip_gen=False,
            num_gen_rows=len(micro_batch),
        )
        if "gen_transition_valid" in micro_batch.keys():
            data["loss_unit_weight"] = micro_batch["gen_valid"] * micro_batch["gen_transition_valid"][:, step]
        for key in ("loss_normalizer", "corl_loss_normalized", "corl_dp_size"):
            value = tu.get_non_tensor_data(micro_batch, key, default=None)
            if value is not None:
                tu.assign_non_tensor(data, **{key: value})
    return data


def _bagel_composite_loss_hook(*args: Any, **kwargs: Any):
    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.losses import bagel_composite_loss

    return bagel_composite_loss(*args, **kwargs)


def _route_bagel_weight_hook(name: str) -> str:
    from verl_omni.pipelines.bagel_flow_grpo.bagel_corl import route_actor_weight_for_und_ar

    return route_actor_weight_for_und_ar(name)


def _bounded_sender(deadline, **kwargs):
    import uuid

    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender, create_shared_memory

    class BoundedSender(BucketedWeightSender):
        def _init_buffer(self):
            if not self.use_shm:
                return super()._init_buffer()
            name = f"verl_weights_{uuid.uuid4().hex}"
            self.shm = create_shared_memory(self.bucket_size, name)
            self.buffer = torch.frombuffer(self.shm.buf, dtype=torch.uint8)
            self._request({"name": name, "size": self.bucket_size})

        def _init_socket(self):
            super()._init_socket()
            self.socket.linger = 0

        def _request(self, message, *, is_last=False):
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise TimeoutError("UND weight transfer deadline exceeded")
            self.socket.sndtimeo = remaining_ms
            self.socket.rcvtimeo = remaining_ms
            super()._request(message, is_last=is_last)

    return BoundedSender(**kwargs)


async def _finish_weight_transfer(weights, transfer):
    failed = torch.ones((), dtype=torch.int32, device=get_device_id())
    try:
        if transfer is not None:
            await transfer()
        else:
            for _ in weights:
                pass
        failed.zero_()
    finally:
        # All ranks must finish the FSDP gather even if a sender lost its receiver.
        try:
            for _ in weights:
                pass
        finally:
            torch.distributed.all_reduce(failed)
    if failed.item():
        raise RuntimeError("UND weight publication failed on another rank")


async def update_bagel_und_ar_weights(
    self,
    server_handle,
    und_replica_rank: int,
    receiver_ranks: list[int],
    checksum_name: str | None = None,
    checksum_names: list[str] | None = None,
    global_steps: int | None = None,
) -> dict | None:
    """Push merged actor weights to the Bagel Co-RL UND AR (Thinker) replica.

    The naive ``update_weights`` only reaches this rank's own colocated GEN server; the
    UND AR replica is a separate colocated server that nothing else publishes to. Every
    rank must call this, because the export gathers each FSDP shard collectively: ranks
    in ``receiver_ranks`` stream the weights over CUDA IPC to the replica's worker at the
    same replica-local device index, the rest drain the export.

    The replica must hold its weights awake, and the trainer must carve it out of the
    first ``len(UND pool)`` bundles of the actor pool, so actor rank ``i`` shares a GPU
    with replica device ``i``.

    Returns:
        On the first receiver rank, tensor count and fingerprints keyed by parameter
        name in ``checksums``; ``checksum`` retains the single-name compatibility
        value. Every other rank returns ``None``.
    """
    from verl.utils.device import is_support_ipc, set_expandable_segments
    from verl.utils.tracking import RLInsightLogger

    from verl_omni.workers.rollout.vllm_rollout.weight_fingerprint import weight_fingerprint
    from verl_omni.workers.rollout.vllm_rollout.zmq_utils import (
        colocate_zmq_handle,
        make_update_zmq_handle,
        make_update_zmq_id,
    )

    if global_steps is None:
        raise ValueError("UND weight publication requires global_steps")
    timeout_s = 300
    deadline = time.monotonic() + timeout_s

    route_weight = _route_bagel_weight_hook

    set_expandable_segments(False)
    try:
        per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
            layered_summon=self.layered_summon,
            base_sync_done=True,
            adapter_name=self.rollout_adapter,
        )
        if peft_config is not None:
            raise ValueError(
                "Composite UND AR weight sync needs merged full weights (model.lora.merge=True); "
                "the AR replica is launched without LoRA support."
            )

        rank = torch.distributed.get_rank()
        stats = {"num_tensors": 0, "checksum": None, "checksums": {}}
        check_names = set(checksum_names or [])
        if checksum_name is not None:
            check_names.add(checksum_name)

        def _routed():
            for name, tensor in per_tensor_param:
                routed = route_weight(name)
                if routed in check_names:
                    stats["checksums"][routed] = weight_fingerprint(tensor)
                if routed == checksum_name:
                    stats["checksum"] = stats["checksums"][routed]
                stats["num_tensors"] += 1
                yield routed, tensor

        is_lead = rank == receiver_ranks[0]
        self._und_ar_update_seq = getattr(self, "_und_ar_update_seq", 0) + 1
        zmq_update_id = "und-ar-" + make_update_zmq_id(global_steps, self._und_ar_update_seq)
        weights = _routed()

        async def transfer():
            import ray

            use_shm = not is_support_ipc()
            local_rank = receiver_ranks.index(rank)
            future = None
            if is_lead:
                future = server_handle.publish_ipc_weights.remote(
                    use_shm=use_shm, zmq_update_id=zmq_update_id, timeout_s=timeout_s
                )
            job_id = ray.get_runtime_context().get_job_id()
            sender = _bounded_sender(
                deadline,
                zmq_handle=make_update_zmq_handle(
                    colocate_zmq_handle(job_id, und_replica_rank, local_rank), zmq_update_id
                ),
                bucket_size_mb=self.config.rollout.checkpoint_engine.update_weights_bucket_megabytes,
                use_shm=use_shm,
            )
            with RLInsightLogger.trace_state("update_und_ar_weights", state_lane_id=f"rank_{self.rank}"):
                await sender.async_send_weights(weights)
                if future is not None:
                    await asyncio.wait_for(future, timeout=max(0.0, deadline - time.monotonic()))

        await _finish_weight_transfer(weights, transfer if rank in receiver_ranks else None)
        if is_lead:
            await asyncio.wait_for(
                server_handle.commit_ipc_weights.remote(zmq_update_id, global_steps),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        return stats if is_lead else None

    finally:
        self._offload_actor_and_empty_cache()
        set_expandable_segments(True)


def _register_bagel_corl_hooks() -> None:
    from verl_omni.workers.utils.composite_hooks import CompositeModeHooks, register_composite_mode_hooks

    register_composite_mode_hooks(
        "bagel_corl",
        CompositeModeHooks(
            configure_trainability=_configure_corl_trainability_hook,
            skip_optimizer_step=_skip_corl_optimizer_step,
            forward_backward_batch=run_composite_forward_backward,
            prepare_step_loss_inputs=prepare_corl_step_loss_inputs,
            loss_fn=_bagel_composite_loss_hook,
            publish_weights=update_bagel_und_ar_weights,
        ),
    )


_register_bagel_corl_hooks()
