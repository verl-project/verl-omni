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
"""The one LoRA export contract shared by the FSDP engines.

verl-omni keeps the policy decisions (which adapter, which mode, when to sync);
this module owns the export mechanics both engines used to duplicate with
silently different dtype handling. ``get_per_tensor_param(base_sync_done=...)``
stays the frozen public entry on each engine; it delegates here.

Wire contract returned to the sync orchestrator:
- ``merge`` mode: merged full weights, ``peft_config=None`` — the rollout gets a
  plain full-weight update.
- adapter mode: ``base_sync_done=True`` yields adapter-only A/B tensors (training
  dtype preserved) plus a ``peft_config`` dict; ``base_sync_done=False`` yields
  full base weights (``replace_lora_wrapper`` names on the AR path) plus the dict.
- no LoRA: full weights, ``peft_config=None``.
"""

from __future__ import annotations

import functools
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch
from torch.distributed.tensor import DTensor
from verl.utils.distributed.device import get_device_id
from verl.utils.tensor.model import convert_weight_keys
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    fsdp_version,
    merged_lora_context,
    normalize_peft_param_name,
    replace_lora_wrapper,
)

from verl_omni.utils.config import resolve_lora_config
from verl_omni.utils.fsdp_utils import collect_lora_params


def _cast_for_sync(tensor: torch.Tensor, full_weight_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Gather full-weight DTensors and cast floating gathers to the requested dtype.

    Adapter-only exports preserve training dtype; plain tensors pass through.
    """
    if isinstance(tensor, DTensor):
        tensor = tensor.to(get_device_id(), non_blocking=True).full_tensor()
        if tensor.is_floating_point() and tensor.dtype != full_weight_dtype:
            tensor = tensor.to(full_weight_dtype, non_blocking=True)
    return tensor


def _merged_lora_stream(
    module,
    *,
    key_prefix: str = "",
    offload_fn: Callable[[], None] | None = None,
    full_weight_dtype: torch.dtype = torch.bfloat16,
    merge_in_full_weight_dtype: bool = False,
):
    """Stream merged (base + LoRA) weights for rollout weight sync.

    FSDP2 modules whose LoRA layers are all vanilla ``lora.Linear`` compute each
    merged weight per tensor while streaming; everything else goes through
    ``merged_lora_context``, which cannot merge in ``full_weight_dtype``.
    """
    lora_merges = _vanilla_lora_linears(module) if fsdp_version(module) == 2 else None
    if lora_merges is not None and lora_merges.keys() <= module.state_dict().keys():
        return _merged_lora_stream_per_tensor(
            module,
            lora_merges,
            key_prefix=key_prefix,
            offload_fn=offload_fn,
            full_weight_dtype=full_weight_dtype,
            merge_dtype=full_weight_dtype if merge_in_full_weight_dtype else None,
        )
    if merge_in_full_weight_dtype:
        raise NotImplementedError("Merging LoRA in the forward dtype needs FSDP2 and plain LoRA linear layers.")
    return _merged_lora_stream_in_place(
        module, key_prefix=key_prefix, offload_fn=offload_fn, full_weight_dtype=full_weight_dtype
    )


def _full(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``tensor`` gathered from its shards, on ``device`` in ``dtype``."""
    if isinstance(tensor, DTensor):
        tensor = tensor.to(device).full_tensor()
    return tensor.to(device).to(dtype)


def _lora_delta(layer, adapter: str, weight: torch.Tensor) -> torch.Tensor:
    """LoRA delta as a forward on ``weight`` computes it: one matmul of the whole factors in its dtype, on its device.

    A mixed-precision forward sees the factors in that dtype, and a bf16 matmul rounds differently on CPU, where
    offloaded shards live, than on GPU, so the export gathers the factors onto the training device first.
    """
    from peft.utils import transpose

    lora_a = _full(layer.lora_A[adapter].weight, weight.device, weight.dtype)
    lora_b = _full(layer.lora_B[adapter].weight, weight.device, weight.dtype)
    return transpose(lora_b @ lora_a, layer.fan_in_fan_out) * layer.scaling[adapter]


def use_merged_lora_forward(module: torch.nn.Module) -> None:
    """Make every LoRA linear forward with the merged weight that ``merge_in_full_weight_dtype`` exports.

    PEFT computes ``base(x) + B(A(x)) * scaling``, while a rollout that received merged weights computes
    ``(W + B @ A * scaling)(x)``. Running the base layer on the merged weight makes both sides run the same
    linear on the same weight, and the gradient still reaches ``A`` and ``B``.

    Raises:
        NotImplementedError: If a LoRA layer is not a plain ``lora.Linear``.
    """
    from peft.tuners.lora import LoraLayer

    if _vanilla_lora_linears(module) is None:
        raise NotImplementedError("The merged LoRA forward supports plain LoRA linear layers only.")
    for layer in module.modules():
        if isinstance(layer, LoraLayer):
            layer.forward = functools.partial(_merged_lora_forward, layer, layer.forward)


def _merged_lora_forward(layer, peft_forward, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if layer.disable_adapters:
        return peft_forward(x, *args, **kwargs)
    base_layer = layer.get_base_layer()
    weight = base_layer.weight
    for adapter in layer.active_adapters:
        if adapter in layer.lora_A:
            weight = weight + _lora_delta(layer, adapter, weight)
    return torch.func.functional_call(base_layer, {"weight": weight}, (x,))


@dataclass(eq=False)
class _LoraMerge:
    """One LoRA base weight and every ``(LoRA layer, adapters)`` that merges into
    it, in module order. A tied base weight has several layers and several keys."""

    weight: torch.nn.Parameter
    layers: list[tuple[torch.nn.Module, list[str]]] = field(default_factory=list)

    def merge(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Merged weight as PEFT merges it, or the whole weight merged in ``dtype`` as the forward does."""
        weight = self.weight.data.clone()
        if dtype is not None:
            weight = _full(weight, get_device_id(), dtype)
        for layer, adapters in self.layers:
            for adapter in adapters:
                weight += layer.get_delta_weight(adapter) if dtype is None else _lora_delta(layer, adapter, weight)
        return weight


def _vanilla_lora_linears(module) -> dict[str, _LoraMerge] | None:
    """``{state_dict key: merge}`` for every key that references a LoRA base weight,
    including keys of other modules tied to it.

    ``None`` if any LoRA layer is not a plain ``lora.Linear`` that PEFT merges as
    ``weight += get_delta_weight(adapter)`` (LoRA variants such as DoRA,
    ``lora_bias``, other layer types, or an already merged layer).
    """
    from peft.tuners.lora import Linear as LoraLinear
    from peft.tuners.lora import LoraLayer

    merges = {}
    for submodule in module.modules():
        if not isinstance(submodule, LoraLayer):
            continue
        if type(submodule) is not LoraLinear or submodule.merged:
            return None
        adapters = [adapter for adapter in submodule.active_adapters if adapter in submodule.lora_A]
        if any(adapter in submodule.lora_variant or submodule.lora_bias[adapter] for adapter in adapters):
            return None
        weight = submodule.get_base_layer().weight
        merges.setdefault(id(weight), _LoraMerge(weight)).layers.append((submodule, adapters))
    return {
        name: merges[id(param)]
        for name, param in module.named_parameters(remove_duplicate=False)
        if id(param) in merges
    }


def _merged_lora_stream_per_tensor(
    module,
    lora_merges: dict[str, _LoraMerge],
    *,
    key_prefix: str = "",
    offload_fn: Callable[[], None] | None = None,
    full_weight_dtype: torch.dtype = torch.bfloat16,
    merge_dtype: torch.dtype | None = None,
):
    """Merged weights without touching the module: no CPU backup of the base
    weights, no in-place merge and no restore. Each LoRA base weight is cloned
    and receives the same ``+= get_delta_weight(adapter)`` that PEFT's in-place
    merge applies, on the same (sharded) tensors and in the same layer order, so
    the bits match ``_merged_lora_stream_in_place``. A tied base weight is merged
    once and streamed under each of its keys.
    """
    try:
        state_dict = module.state_dict()
        state_dict.update(lora_merges)
        params = normalize_peft_param_name(state_dict)
        params = convert_weight_keys(params, getattr(module, "_fsdp_wrapped_module", module))
        pending = Counter(entry for entry in params.values() if isinstance(entry, _LoraMerge))
        merged = {}
        with torch.no_grad():
            for name, entry in params.items():
                if isinstance(entry, _LoraMerge):
                    if entry not in merged:
                        merged[entry] = entry.merge(merge_dtype)
                    pending[entry] -= 1
                    weight = merged[entry] if pending[entry] else merged.pop(entry)
                    tensor = _cast_for_sync(weight, full_weight_dtype) if isinstance(weight, DTensor) else weight
                else:
                    if isinstance(entry, DTensor):
                        tensor = _cast_for_sync(entry, full_weight_dtype)
                    else:
                        tensor = entry.detach().clone()
                yield f"{key_prefix}{name}", tensor
    finally:
        if offload_fn is not None:
            offload_fn()


def _merged_lora_stream_in_place(
    module,
    *,
    key_prefix: str = "",
    offload_fn: Callable[[], None] | None = None,
    full_weight_dtype: torch.dtype = torch.bfloat16,
):
    """Merge LoRA into the module, stream, then restore the base weights.

    ``state_dict()`` returns tensors that alias the live FSDP parameter storage,
    and ``merged_lora_context`` restores the un-merged base weights when it
    exits. The context therefore must stay open until the consumer has
    materialized every tensor: DTensor gathers and the plain-tensor ``.clone()``
    produce copies, so yielded tensors remain valid after the restore. Consuming
    a state_dict captured inside the context after the context has exited would
    silently send base weights without the adapters.
    """
    try:
        with merged_lora_context(module, backup_adapters=True):
            params = normalize_peft_param_name(module.state_dict())
            params = convert_weight_keys(params, getattr(module, "_fsdp_wrapped_module", module))
            for name, param in params.items():
                # clone: plain tensors also alias module storage, and bucketed
                # senders may flush after the restore has already run
                if isinstance(param, DTensor):
                    tensor = _cast_for_sync(param, full_weight_dtype)
                else:
                    tensor = param.detach().clone()
                yield f"{key_prefix}{name}", tensor
    finally:
        if offload_fn is not None:
            offload_fn()


def export_lora_for_sync(
    module: torch.nn.Module,
    *,
    model_config,
    base_sync_done: bool,
    adapter_name: str | None = None,
    layered_summon: bool = False,
    is_diffusers: bool,
    key_prefix: str = "",
    adapter_context: Callable[[], object] | None = None,
    offload_fn: Callable[[], None] | None = None,
    stream_transform: Callable[[Iterator], Iterator] | None = None,
    full_weight_dtype: torch.dtype = torch.bfloat16,
    merge_in_full_weight_dtype: bool = False,
) -> tuple[Iterator[tuple[str, torch.Tensor]], dict | None]:
    """Yield ``(name, tensor)`` for a rollout sync plus ``peft_config``-or-``None``.

    Args:
        module: The (possibly FSDP-wrapped) training module.
        model_config: Model config carrying ``lora`` (the ``merge`` flag) and,
            for diffusers engines, ``fsdp_layer_prefixes``.
        base_sync_done: ``False`` only until the rollout holds the base weights.
        adapter_name: PEFT adapter to export (``"default"``, ``"old"``); ``None``
            means ``"default"``.
        layered_summon: Summon one FSDP unit at a time during collect.
        is_diffusers: Diffusion-pipeline export: skips the AR base-layer rename,
            selects the diffusers layered walker, and honors
            ``fsdp_layer_prefixes``.
        key_prefix: Prefix prepended to every exported name (``"transformer."``
            for diffusion pipelines, ``""`` for AR models).
        adapter_context: Engine hook opening writable adapter selection around
            the collect (diffusers ``use_adapter``).
        offload_fn: Engine memory management. Called after the params are
            materialized on the non-merged paths, and when the merged stream
            finishes.
        stream_transform: Engine post-processing applied to the non-merged
            export stream; merged exports bypass it, matching upstream verl.
        full_weight_dtype: Floating dtype for gathered full-weight DTensors;
            adapter-only exports and plain tensors retain their dtypes.
        merge_in_full_weight_dtype: Merge with the base weight and the adapters
            cast to ``full_weight_dtype`` first, as :func:`use_merged_lora_forward`
            does, so the merged weights equal the ones the actor forwards with.

    Returns:
        ``(iterator, peft_config_dict)`` where ``peft_config_dict`` is ``None``
        unless adapter-mode tensors are being shipped.
    """
    peft_model = getattr(module, "_fsdp_wrapped_module", module)
    has_lora = hasattr(peft_model, "peft_config")
    # Resolved unconditionally (like the pre-refactor engines did): the resolver
    # fail-fast-validates the LoRA config surface even for full-weight runs.
    merge_lora = resolve_lora_config(model_config).merge
    adapter = adapter_name or "default"
    peft_config = None

    if has_lora:
        if merge_lora:
            if adapter_name not in (None, "default"):
                # merged_lora_context merges the active ("default") adapter only;
                # silently exporting it for a named rollout_adapter would sync the
                # wrong policy.
                raise ValueError(
                    f"model.lora.merge=True exports the active 'default' adapter only; "
                    f"got rollout_adapter={adapter_name!r}."
                )
            return _merged_lora_stream(
                module,
                key_prefix=key_prefix,
                offload_fn=offload_fn,
                full_weight_dtype=full_weight_dtype,
                merge_in_full_weight_dtype=merge_in_full_weight_dtype,
            ), None
        peft_config = peft_model.peft_config.get(adapter, None)
        adapter_ctx = adapter_context() if adapter_context is not None else nullcontext()
        if is_diffusers:
            # Passed through exactly as the engine did: an empty list empties the
            # prefix walker, which then falls back to the full LoRA dump.
            layer_prefixes = model_config.fsdp_layer_prefixes
        else:
            layer_prefixes = ("transformer_blocks.",)
        with adapter_ctx:
            params = collect_lora_params(
                module=module,
                layered_summon=layered_summon,
                base_sync_done=base_sync_done,
                is_diffusers=is_diffusers,
                adapter_name=adapter,
                layer_prefixes=layer_prefixes,
            )
        if not base_sync_done and not is_diffusers:
            # The rollout model is PEFT-wrapped: plain leaf names must land inside
            # the LoRA-wrapped module. Diffusion pipelines load plain names.
            params = {replace_lora_wrapper(k, peft_config): v for k, v in params.items()}
    else:
        params = module.state_dict()

    params = convert_weight_keys(params, peft_model)

    if offload_fn is not None:
        offload_fn()

    if peft_config is not None and base_sync_done:
        per_tensor_param = params.items()
    else:
        per_tensor_param = ((name, _cast_for_sync(param, full_weight_dtype)) for name, param in params.items())

    if key_prefix:
        per_tensor_param = ((f"{key_prefix}{name}", tensor) for name, tensor in per_tensor_param)

    if stream_transform is not None:
        per_tensor_param = stream_transform(per_tensor_param)

    peft_config_dict = peft_config.to_dict() if peft_config is not None else None
    return per_tensor_param, peft_config_dict
