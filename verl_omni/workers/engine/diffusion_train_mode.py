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
"""Training cleanup shared by the diffusion engines."""

from collections.abc import Callable
from types import TracebackType

from verl.workers.engine.base import BaseEngine


def finish_train_mode(
    engine: BaseEngine,
    parent_exit: Callable[..., None],
    exc_info: tuple[type[BaseException] | None, BaseException | None, TracebackType | None],
    *,
    zero_grad: bool = False,
) -> None:
    """Always attempt offload and preserve the first failure across cleanup steps."""
    original_error = exc_info[1]
    error = original_error
    if zero_grad:
        try:
            engine.optimizer_zero_grad()
        except BaseException as grad_error:
            if error is None:
                error = grad_error
            else:
                error.add_note(f"Clearing gradients failed with {grad_error!r}")

    try:
        parent_exit(*exc_info)
    except BaseException as offload_error:
        if error is None:
            raise
        error.add_note(f"Training offload failed with {offload_error!r}")
    finally:
        engine.mode = None

    # The with statement already propagates the original error.
    if original_error is None and error is not None:
        raise error
