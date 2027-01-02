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

"""Speech-in, text-out policy and sampling adapters for Fish Realtime1-Mini."""

from itertools import groupby

import torch
from transformers import AutoConfig, AutoTokenizer, BatchFeature

from verl_omni.pipelines.model_base import OmniModelBase, OmniRolloutPipelineBase


class FishProcessor:
    """Expand one placeholder per recording and pack mel frames in conversation order."""

    def __init__(self, tokenizer, config):
        from vllm_omni.model_executor.models.fish_realtime.audio_frontend import FishAudioFeatureExtractor

        self.tokenizer = tokenizer
        self.chat_template = tokenizer.chat_template
        self.audio_token_id = config.audio_pad_token_id
        self.feature_extractor = FishAudioFeatureExtractor.from_frontend_dict(config.fish_audio_frontend)
        # Pinned verl detects all multimodal processors via image_processor, including audio-only ones.
        self.image_processor = object()
        if tokenizer.convert_tokens_to_ids("<|audio_pad|>") != self.audio_token_id:
            raise ValueError("Fish tokenizer and audio_pad_token_id disagree")

    def save_pretrained(self, save_directory, **kwargs):
        return self.tokenizer.save_pretrained(save_directory, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        kwargs.setdefault("chat_template", self.chat_template)
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def dedup_pad_tokens(self, prompt_ids):
        collapsed = []
        for token, run in groupby(prompt_ids):
            if token == self.audio_token_id:
                collapsed.append(token)
            else:
                collapsed.extend(run)
        return collapsed

    def __call__(self, text, audio=None, sampling_rate=16000, images=None, videos=None, return_tensors="pt", **kwargs):
        from vllm_omni.model_executor.models.fish_realtime.audio_frontend import get_feat_extract_output_lengths

        if images or videos or sampling_rate != 16000:
            raise ValueError("Fish Thinker accepts 16 kHz audio and text only")
        if not isinstance(text, str):
            (text,) = text
        ids = self.dedup_pad_tokens(self.tokenizer.encode(text, add_special_tokens=False))
        clips = [] if audio is None else audio
        if ids.count(self.audio_token_id) != len(clips):
            raise ValueError("Expected one audio placeholder per recording")
        inputs = {}
        if clips:
            mels = [self.feature_extractor.extract(clip).T.contiguous() for clip in clips]
            lengths = [len(mel) for mel in mels]
            inputs["audio_frames"] = torch.cat(mels)
            inputs["audio_lengths"] = torch.tensor(lengths)
            counts = iter(get_feat_extract_output_lengths(length) for length in lengths)
            ids = [token for token in ids for _ in range(next(counts) if token == self.audio_token_id else 1)]
        return BatchFeature(
            {"input_ids": [ids], "attention_mask": [[1] * len(ids)], **inputs}, tensor_type=return_tensors
        )


class FishLoader:
    @classmethod
    def from_pretrained(cls, **kwargs):
        from verl_omni.models.transformers.fish_realtime1 import FishThinker

        model, info = FishThinker.from_pretrained(**kwargs, output_loading_info=True)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"Fish checkpoint {key}: {info[key]}")
        return model

    @classmethod
    def from_config(cls, config, **kwargs):
        from verl_omni.models.transformers.fish_realtime1 import FishThinker

        return FishThinker(config)


@OmniModelBase.register("FishOmniModel", stage="thinker")
class FishThinkerAdapter(OmniModelBase):
    """Load the Thinker without the inference-only MTP head."""

    auto_model_class = FishLoader

    @classmethod
    def configure_model(cls, module, model_config):
        """Set audio trainability after both checkpoint and meta initialization."""
        module.audio_encoder.requires_grad_(model_config.override_config.get("train_audio_encoder", False))
        return module

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config):
        return [] if model_config.override_config.get("train_audio_encoder", False) else ["audio_encoder"]

    @classmethod
    def register_auto_classes(cls):
        from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig

        AutoConfig.register("fish_omni", FishOmniConfig, exist_ok=True)

    @classmethod
    def prepare_model_inputs(cls, model_inputs, micro_batch, model_config):
        if micro_batch["input_ids"].size(0) != 1:
            raise ValueError("Fish recurrent layers require one sequence per micro-batch")
        return model_inputs

    @classmethod
    def get_strip_modules(cls, model_config):
        return []

    @classmethod
    def configure_tokenizer(cls, model_path, model_config):
        from vllm_omni.model_executor.models.fish_realtime.processing import FISH_REALTIME_THINKER_CHAT_TEMPLATE

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.chat_template = FISH_REALTIME_THINKER_CHAT_TEMPLATE
        return tokenizer

    @classmethod
    def configure_processor(cls, model_path, model_config):
        return FishProcessor(model_config.tokenizer, model_config.hf_config)


@OmniRolloutPipelineBase.register("fish_omni_thinker")
class FishRolloutAdapter(OmniRolloutPipelineBase):
    """Use the single-stage Fish Thinker text policy."""

    @classmethod
    def build_stage_configs(cls, pipeline_mode="thinker_only"):
        from vllm_omni.model_executor.models.fish_realtime.pipeline import FISH_REALTIME_THINKER_PIPELINE

        if pipeline_mode != "thinker_only":
            raise ValueError(f"Unsupported Fish pipeline mode {pipeline_mode!r}")
        return list(FISH_REALTIME_THINKER_PIPELINE.stages)

    @classmethod
    def rollout_flags(cls, pipeline_mode="thinker_only"):
        return {}

    @classmethod
    def get_pipeline_id(cls, pipeline_mode="thinker_only"):
        return "fish_omni_thinker"
