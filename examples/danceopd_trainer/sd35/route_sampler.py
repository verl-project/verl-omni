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
"""Single-route sampler for distillation from several teachers.

Loaded through ``data.sampler.class_path`` / ``data.sampler.class_name``.
"""

from itertools import islice

import torch
from torch.utils.data import Sampler


class RouteSampler(Sampler[int]):
    """Fill every training batch from one route, drawn by weight.

    A route is a ``data_source`` value; it shows all its rows before it repeats one. The order never ends, so a
    resumed run continues it from any step.

    Args:
        data_source: ``RLHFDataset`` whose ``dataframe`` has a ``data_source`` column.
        data_config: Data config providing ``train_batch_size`` and ``seed``.
        weights: Relative weight per route; a route left out is never drawn. Default: equal weights.
    """

    def __init__(self, data_source, data_config, weights: dict[str, float] | None = None):
        routes = data_source.dataframe["data_source"]
        rows: dict[str, list[int]] = {}
        for index, route in enumerate(routes):
            rows.setdefault(route, []).append(index)
        if weights is None:
            weights = dict.fromkeys(rows, 1.0)
        self.route_rows = [torch.tensor(rows[route]) for route in weights]
        self.weights = torch.tensor(list(weights.values()), dtype=torch.float)
        if not (self.weights >= 0).all() or not 0 < self.weights.sum() < torch.inf:
            raise ValueError(f"Route weights must be finite, non-negative and not all zero, got {weights}.")
        self.batch_size = data_config.train_batch_size
        self.seed = data_config.seed or 0
        self.num_rows = len(routes)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        streams = [self._shuffled_rows(rows, generator) for rows in self.route_rows]
        while True:
            route = torch.multinomial(self.weights, 1, generator=generator).item()
            yield from islice(streams[route], self.batch_size)

    @staticmethod
    def _shuffled_rows(rows, generator):
        while True:
            yield from rows[torch.randperm(len(rows), generator=generator)].tolist()

    def __len__(self) -> int:
        return self.num_rows
