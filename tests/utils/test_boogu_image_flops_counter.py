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
"""Boogu-Image FLOPs formula ground truth on a real tiny transformer; needs boogu-image (GPU smoke lane)."""

import os

import pytest

from tests.utils.test_diffusion_flops_counter_on_cpu import BOOGU_IMAGE_CONFIG
from verl_omni.utils.mfu import BooguImageFlops


class TestBooguImageFlopsParamCount:
    """Ground-truth correctness: the formula's implied per-token parameter
    counts must match the actual ``numel()`` of the corresponding Linear weights
    in an instantiated ``BooguImageTransformer2DModel`` (modulo the elementwise
    RMSNorm scales and biases the convention ignores).
    """

    @pytest.fixture(scope="class")
    def tiny_boogu_image(self):
        # Force the non-flash CPU attention path before the module reads the env.
        os.environ.setdefault("device", "cpu")
        from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel

        # ``hidden_size // num_attention_heads`` must equal
        # ``sum(axes_dim_rope)``: 64 // 4 == 4 + 6 + 6.
        return BooguImageTransformer2DModel(
            patch_size=2,
            in_channels=8,
            hidden_size=64,
            num_layers=3,
            num_double_stream_layers=1,
            num_refiner_layers=1,
            num_attention_heads=4,
            num_kv_heads=2,
            multiple_of=8,
            axes_dim_rope=(4, 6, 6),
            axes_lens=(64, 64, 64),
            instruction_feature_configs={
                "instruction_feat_dim": 32,
                "reduce_type": "mean",
                "num_instruction_feat_layers": 1,
            },
        )

    def _linear_weight_numel(self, *modules):
        """Sum Linear weight params only (skip Dropout / RMSNorm scales)."""
        return sum(m.weight.numel() for m in modules)

    def _config_dict(self, model) -> dict:
        return dict(model.config)

    def test_single_stream_block_matches_formula(self, tiny_boogu_image):
        block = tiny_boogu_image.single_stream_layers[0]
        cfg = self._config_dict(tiny_boogu_image)
        flops = BooguImageFlops(cfg)

        weights = self._linear_weight_numel(
            block.attn.to_q,
            block.attn.to_k,
            block.attn.to_v,
            block.attn.to_out[0],
            block.feed_forward.linear_1,
            block.feed_forward.linear_2,
            block.feed_forward.linear_3,
        )
        assert weights == flops.single_stream_n, (weights, flops.single_stream_n)

    def test_context_refiner_has_no_modulation_params(self, tiny_boogu_image):
        """``context_refiner`` is the same block with ``modulation=False``, so it
        has four RMSNorms instead of a ``LuminaRMSNormZero`` projection."""
        refiner = tiny_boogu_image.context_refiner[0]
        single = tiny_boogu_image.single_stream_layers[0]
        assert sum(p.numel() for p in refiner.feed_forward.parameters()) == sum(
            p.numel() for p in single.feed_forward.parameters()
        )
        # The modulation projection is the whole difference.
        expected_delta = sum(p.numel() for p in single.norm1.parameters()) - sum(
            p.numel() for p in refiner.norm1.parameters()
        )
        assert expected_delta > 0
        assert sum(p.numel() for p in single.parameters()) - sum(p.numel() for p in refiner.parameters()) == (
            expected_delta
        )

    def test_double_stream_img_side_matches_formula(self, tiny_boogu_image):
        block = tiny_boogu_image.double_stream_layers[0]
        cfg = self._config_dict(tiny_boogu_image)
        flops = BooguImageFlops(cfg)
        processor = block.img_instruct_attn.processor

        img_joint = self._linear_weight_numel(
            processor.img_to_q, processor.img_to_k, processor.img_to_v, processor.img_out
        ) + self._linear_weight_numel(block.img_instruct_attn.to_out[0])
        img_self = self._linear_weight_numel(
            block.img_self_attn.to_q,
            block.img_self_attn.to_k,
            block.img_self_attn.to_v,
            block.img_self_attn.to_out[0],
        )
        img_ffn = self._linear_weight_numel(
            block.img_feed_forward.linear_1, block.img_feed_forward.linear_2, block.img_feed_forward.linear_3
        )

        assert img_joint + img_self + img_ffn == flops.double_stream_img_n, (
            img_joint + img_self + img_ffn,
            flops.double_stream_img_n,
        )

    def test_double_stream_instruct_side_matches_formula(self, tiny_boogu_image):
        block = tiny_boogu_image.double_stream_layers[0]
        cfg = self._config_dict(tiny_boogu_image)
        flops = BooguImageFlops(cfg)
        processor = block.img_instruct_attn.processor

        instruct_joint = self._linear_weight_numel(
            processor.instruct_to_q, processor.instruct_to_k, processor.instruct_to_v, processor.instruct_out
        ) + self._linear_weight_numel(block.img_instruct_attn.to_out[0])
        instruct_ffn = self._linear_weight_numel(
            block.instruct_feed_forward.linear_1,
            block.instruct_feed_forward.linear_2,
            block.instruct_feed_forward.linear_3,
        )

        assert instruct_joint + instruct_ffn == flops.double_stream_instruct_n, (
            instruct_joint + instruct_ffn,
            flops.double_stream_instruct_n,
        )

    def test_gqa_kv_projection_is_narrower_than_q(self, tiny_boogu_image):
        """Pins the GQA assumption the estimator encodes: the K/V projections
        scale with ``head_dim * num_kv_heads``, not with ``dim``. On the real
        Boogu config that ratio is a quarter; the tiny fixture uses 4/2."""
        block = tiny_boogu_image.single_stream_layers[0]
        cfg = self._config_dict(tiny_boogu_image)
        dim = int(cfg["hidden_size"])
        head_dim = dim // int(cfg["num_attention_heads"])
        kv_dim = head_dim * int(cfg["num_kv_heads"])
        assert kv_dim < dim

        assert block.attn.to_q.weight.numel() == dim * dim
        assert block.attn.to_k.weight.numel() == dim * kv_dim
        assert block.attn.to_v.weight.numel() == dim * kv_dim

        # The shipped checkpoint is 28 heads / 7 KV heads -> kv_dim = dim // 4.
        real = BooguImageFlops(BOOGU_IMAGE_CONFIG)
        assert real.kv_dim == real.num_attention_heads * real.head_dim // 4
