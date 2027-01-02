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
"""Architecture identities shared by model publishing and validation."""

_TRANSFORMERS = {
    "QwenImagePipeline": "QwenImageTransformer2DModel",
    "QwenImageEditPlusPipeline": "QwenImageTransformer2DModel",
    "QwenImage21Pipeline": "QwenImage21Transformer2DModel",
    "StableDiffusion3Pipeline": "SD3Transformer2DModel",
    "FluxPipeline": "FluxTransformer2DModel",
    "WanPipeline": "WanTransformer3DModel",
    "LTX2Pipeline": "LTX2VideoTransformer3DModel",
    "MiniMaxH3Pipeline": "MiniMaxH3Transformer3DModel",
    "BooguImagePipeline": "BooguImageTransformer2DModel",
}
_PIPELINES = frozenset(_TRANSFORMERS)
# Pipelines published from a native, fused transformer base, keyed by pipeline class name.
NATIVE_TRANSFORMERS = {
    "MiniMaxH3Pipeline": "MiniMaxH3DiTModel",
}
