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
"""Contracts between the V1 trainers and the pinned verl runtime."""

import importlib
import inspect
import pkgutil
import types
from copy import deepcopy

import pytest
from omegaconf import OmegaConf
from verl.trainer.ppo.v1.streaming_dataloader import (
    StreamingDataloader,
    StreamingDataloaderAsync,
    resolve_gen_batch_size,
    resolve_streaming_dataloader_cls,
)
from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient, LLMServerManager

import verl_omni.trainer.diffusion.v1 as diffusion_v1
import verl_omni.trainer.omni as omni
from verl_omni.trainer.omni.streaming_dataloader import create_omni_streaming_dataloader_actor_cls
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.workers.rollout.diffusion_llm_server import DiffusionWholeSampleRetryLLMServerClient

TRAINER_PACKAGES = (omni, diffusion_v1)
VERL_MODULE_PREFIX = "verl."
FUNCTION_TYPES = (types.FunctionType, staticmethod, classmethod)
POSITIONAL_KINDS = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
KEYWORD_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
# ``ray.remote`` appends this keyword-only parameter to every method of the actor class.
RAY_ACTOR_PARAMETER = "_ray_trace_ctx"


def _is_verl(cls: type) -> bool:
    return cls.__module__.startswith(VERL_MODULE_PREFIX)


def _trainer_classes() -> list[type]:
    """Classes the trainer packages define on a verl base."""
    module_names = sorted(
        f"{package.__name__}.{module.name}"
        for package in TRAINER_PACKAGES
        for module in pkgutil.iter_modules(package.__path__)
    )
    classes = []
    for module_name in module_names:
        module = importlib.import_module(module_name)
        classes += [
            cls
            for cls in vars(module).values()
            if isinstance(cls, type)
            and cls.__module__ == module_name
            and any(_is_verl(base) for base in cls.__mro__[1:])
        ]
    return classes


def _verl_overrides() -> list[tuple[type, str, type]]:
    """Unique ``(owner, name, base)``: verl-omni code that ``base.name`` resolves to in a trainer's MRO."""
    pairs: dict[tuple[int, str, int], tuple[type, str, type]] = {}
    for cls in _trainer_classes():
        mro = cls.__mro__
        for name in dir(cls):
            owner_index = next(index for index, klass in enumerate(mro) if name in vars(klass))
            owner = mro[owner_index]
            if _is_verl(owner) or not isinstance(vars(owner)[name], FUNCTION_TYPES):
                continue
            base = next((klass for klass in mro[owner_index + 1 :] if _is_verl(klass) and name in vars(klass)), None)
            if base is not None:
                pairs.setdefault((id(owner), name, id(base)), (owner, name, base))
    return list(pairs.values())


OVERRIDES = _verl_overrides()
OVERRIDE_IDS = [f"{owner.__name__}.{name}" for owner, name, _ in OVERRIDES]


def _parameters(function: types.FunctionType | staticmethod | classmethod) -> list[tuple[str, inspect._ParameterKind]]:
    """Parameter names and kinds without ``self``/``cls`` and without the Ray-injected actor parameter."""
    function = function.__func__ if isinstance(function, staticmethod | classmethod) else function
    rows = [(parameter.name, parameter.kind) for parameter in inspect.signature(function).parameters.values()]
    if rows and rows[0][0] in ("self", "cls"):
        rows = rows[1:]
    return [row for row in rows if row[0] != RAY_ACTOR_PARAMETER]


def _signature_violations(
    override: types.FunctionType | staticmethod | classmethod, base: types.FunctionType | staticmethod | classmethod
) -> list[str]:
    override_params, base_params = _parameters(override), _parameters(base)
    override_positional = [name for name, kind in override_params if kind in POSITIONAL_KINDS]
    base_positional = [name for name, kind in base_params if kind in POSITIONAL_KINDS]
    override_kinds = {kind for _, kind in override_params}
    violations = []
    if inspect.Parameter.VAR_POSITIONAL not in override_kinds and len(override_positional) < len(base_positional):
        violations.append(f"takes {len(override_positional)} of the {len(base_positional)} positional arguments")
    if override_positional[: len(base_positional)] != base_positional[: len(override_positional)]:
        violations.append(f"names its positional parameters {override_positional} instead of {base_positional}")
    base_keywords = {name for name, kind in base_params if kind in KEYWORD_KINDS}
    override_keywords = {name for name, kind in override_params if kind in KEYWORD_KINDS}
    if inspect.Parameter.VAR_KEYWORD not in override_kinds and not base_keywords <= override_keywords:
        violations.append(f"rejects the keyword arguments {sorted(base_keywords - override_keywords)}")
    return violations


def test_sweep_reaches_the_verl_metric_hook():
    assert any(owner is OmniPPOTrainer and name == "_compute_metrics" for owner, name, _ in OVERRIDES)


@pytest.mark.parametrize(("owner", "name", "base"), OVERRIDES, ids=OVERRIDE_IDS)
def test_override_accepts_every_call_of_the_verl_method(owner: type, name: str, base: type):
    violations = _signature_violations(vars(owner)[name], vars(base)[name])
    assert not violations, f"{owner.__name__}.{name} vs {base.__name__}.{name}: " + "; ".join(violations)


def test_verl_manager_builds_client_from_actor_handle():
    """Colocate-async failed when the manager became an actor and lost get_client."""
    handle = object()
    config = OmegaConf.create({})
    sync = LLMServerManager.build_client(handle, config)
    omni_async = LLMServerManager.build_client(handle, config, client_cls=FullyAsyncLLMServerClient)
    diffusion_async = LLMServerManager.build_client(
        handle, config, client_cls=DiffusionWholeSampleRetryLLMServerClient, only_hybrid=True, request_timeout_s=12.5
    )

    assert not hasattr(LLMServerManager, "get_client")
    assert isinstance(sync, LLMServerClient)
    assert isinstance(omni_async, FullyAsyncLLMServerClient)
    assert isinstance(diffusion_async, DiffusionWholeSampleRetryLLMServerClient)
    assert diffusion_async.only_hybrid is True
    assert diffusion_async.request_timeout_s == 12.5
    for client in (sync, omni_async, diffusion_async):
        assert client.config is config
        assert client._load_balancer is handle


@pytest.mark.parametrize(
    "trainer_mode",
    sorted(diffusion_v1.DIFFUSION_TRAINER_REGISTRY)
    + sorted(mode for mode in TRAINER_REGISTRY if mode.startswith("omni_")),
)
def test_verl_resolves_data_actor_mode_and_batch_size(trainer_mode: str, monkeypatch):
    """Exact mode comparisons sent omni_sync to the async loader with one prompt per batch."""
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": trainer_mode, "sampler": {}}},
            "data": {"train_batch_size": 8},
            "algorithm": {},
        }
    )
    if trainer_mode.startswith("omni_"):
        actor_cls = create_omni_streaming_dataloader_actor_cls(config).__ray_metadata__.modified_class

        def capture_verl_config(self, *, config, **kwargs):
            self.config_at_init = deepcopy(config)

        monkeypatch.setattr(StreamingDataloader, "__init__", capture_verl_config)
        config = actor_cls(config=config, tokenizer=None, processor=None).config_at_init
        assert f"omni_{config.trainer.v1.trainer_mode}" == trainer_mode

    sync = trainer_mode in {"sync", "omni_sync"}
    assert resolve_streaming_dataloader_cls(config) is (StreamingDataloader if sync else StreamingDataloaderAsync)
    assert resolve_gen_batch_size(config) == (8 if sync else 1)
