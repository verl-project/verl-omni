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
"""CPU tests for the MiniCPM-o video slot parity (loader-side expansion, engine collapse)."""

from __future__ import annotations

import importlib.util
import re
import unittest
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

_STACK_MISSING = importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm_omni") is None


def _load_stack_module(name: str):
    """Import a verl_omni module, skipping the test when the stack is absent."""
    if _STACK_MISSING:
        raise unittest.SkipTest("requires the verl_omni dependency stack")
    return importlib.import_module(name)


_adapter_module = _load_stack_module("verl_omni.pipelines.minicpm.omni_rollout_adapter")
MiniCPMORolloutAdapter = _adapter_module.MiniCPMORolloutAdapter
_parity_module = _load_stack_module("verl_omni.pipelines.minicpm.prompt_parity")
MINICPM_AUDIO_SLOT = _parity_module.MINICPM_AUDIO_SLOT
MINICPM_ENGINE_VIDEO_SLOT = _parity_module.MINICPM_ENGINE_VIDEO_SLOT
MINICPM_IMAGE_SLOT = _parity_module.MINICPM_IMAGE_SLOT
MINICPM_VIDEO_SLOT = _parity_module.MINICPM_VIDEO_SLOT
MiniCPMMediaTokens = _parity_module.MiniCPMMediaTokens
_expand_video_slots = _parity_module._expand_video_slots
_minicpm_video_frames = _parity_module._minicpm_video_frames
bind_minicpm_processor = _parity_module.bind_minicpm_processor
flatten_block_content_to_slots = _parity_module.flatten_block_content_to_slots

_SPECIAL_TOKENS = {
    "<image>": 100,
    "</image>": 101,
    "<unk>": 102,
    "<slice>": 103,
    "</slice>": 104,
    "<|audio_start|>": 105,
    "<|audio_end|>": 106,
    "<image_id>": 107,
    "</image_id>": 108,
}
_SPECIAL_RE = re.compile("(" + "|".join(re.escape(token) for token in _SPECIAL_TOKENS) + ")")


class _StubTokenizer:
    """Char-level tokenizer with 1:1 special-token round-trip (same contract as the parity tests)."""

    im_start_id = _SPECIAL_TOKENS["<image>"]
    im_end_id = _SPECIAL_TOKENS["</image>"]
    slice_start_id = _SPECIAL_TOKENS["<slice>"]
    slice_end_id = _SPECIAL_TOKENS["</slice>"]
    audio_start_id = _SPECIAL_TOKENS["<|audio_start|>"]
    audio_end_id = _SPECIAL_TOKENS["<|audio_end|>"]
    unk_token = "<unk>"

    def convert_tokens_to_ids(self, token):
        return _SPECIAL_TOKENS.get(token, -1)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        ids = []
        for part in _SPECIAL_RE.split(text):
            if not part:
                continue
            if part in _SPECIAL_TOKENS:
                ids.append(_SPECIAL_TOKENS[part])
            else:
                ids.extend(ord(char) + 1000 for char in part)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        reverse = {token_id: token for token, token_id in _SPECIAL_TOKENS.items()}
        parts = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in reverse:
                if not skip_special_tokens:
                    parts.append(reverse[token_id])
            else:
                parts.append(chr(token_id - 1000))
        return "".join(parts)


class _StubProcessor:
    def __init__(self):
        self.tokenizer = _StubTokenizer()
        self.calls = []

    def __call__(self, text=None, images=None, audios=None, **kwargs):
        self.calls.append({"text": text, "images": images, "audios": audios, **kwargs})
        ids = self.tokenizer.encode(text if isinstance(text, str) else text[0])
        return BatchFeature({"input_ids": torch.tensor([ids])})


def _tokens() -> MiniCPMMediaTokens:
    return MiniCPMMediaTokens(_StubTokenizer())


def _frames(n: int = 3) -> np.ndarray:
    """One THWC uint8 clip of ``n`` frames with a distinct constant per frame."""
    clip = np.zeros((n, 8, 8, 3), dtype=np.uint8)
    for i in range(n):
        clip[i] = (i * 20) % 255
    return clip


def test_video_slots_are_counted_in_both_forms():
    tokens = _tokens()
    text = f"{MINICPM_VIDEO_SLOT} one {MINICPM_ENGINE_VIDEO_SLOT} two {MINICPM_IMAGE_SLOT}"
    assert tokens.count_video_slots(text) == 2
    assert tokens.count_slots(text) == (1, 0)  # the image/audio counts stay untouched


def test_collapse_to_slots_normalizes_engine_video_slots():
    tokens = _tokens()
    collapsed = tokens.collapse_to_slots(f"a {MINICPM_ENGINE_VIDEO_SLOT} b", engine_slots=False)
    assert collapsed == f"a {MINICPM_VIDEO_SLOT} b"


def test_flatten_block_content_renders_video_blocks_in_order():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "/data/clip.mp4"},
                {"type": "text", "text": "What happens?"},
            ],
        }
    ]
    flattened = flatten_block_content_to_slots(messages)
    assert flattened[0]["content"] == f"{MINICPM_VIDEO_SLOT}What happens?"


def test_expand_video_slots_replaces_each_slot_with_its_frame_count():
    tokens = _tokens()
    text = f"before {MINICPM_VIDEO_SLOT} mid {MINICPM_VIDEO_SLOT} after"
    expanded = _expand_video_slots(tokens, text, [3, 2], None)
    assert expanded == (f"before {MINICPM_IMAGE_SLOT * 3} mid {MINICPM_IMAGE_SLOT * 2} after")


def test_expand_video_slots_appends_missing_slots_and_repairs_audio():
    tokens = _tokens()
    expanded = _expand_video_slots(tokens, "What song?", [4], [b"wav"])
    # The appended video slot is fully consumed by the expansion — the remote
    # processor only scans image/audio slots, so none may survive in the text.
    assert expanded == f"What song?{MINICPM_IMAGE_SLOT * 4}{MINICPM_AUDIO_SLOT}"


def test_expand_video_slots_rejects_more_slots_than_videos():
    tokens = _tokens()
    with pytest.raises(ValueError, match="video slots but only"):
        _expand_video_slots(tokens, f"{MINICPM_VIDEO_SLOT}{MINICPM_VIDEO_SLOT}", [3], None)


def test_video_frames_unpacks_pairs_arrays_and_lists():
    from PIL import Image

    counts, flat = _minicpm_video_frames([(_frames(3), {"fps": 1.0}), _frames(2), [Image.new("RGB", (4, 4))] * 1])
    assert counts == [3, 2, 1]
    assert len(flat) == 6


def test_video_frames_rejects_bad_containers():
    with pytest.raises(ValueError, match="no videos"):
        _minicpm_video_frames([])
    with pytest.raises(ValueError, match="must be"):
        _minicpm_video_frames([np.zeros((4, 8, 8))])  # 3-D is not THWC
    with pytest.raises(ValueError, match="must be"):
        _minicpm_video_frames([{"video": "path"}])


def test_processor_call_routes_videos_through_the_images_channel():
    processor = bind_minicpm_processor(_StubProcessor())
    processor(text=["Describe the clip."], videos=[(_frames(3), {"fps": 1.0})])
    call = processor.calls[-1]
    # The engine's video path: frames ride the remote images channel, one slice
    # per frame, no image-id prefix — rollout and actor recompute stay in lockstep.
    assert call["max_slice_nums"] == 1
    assert call["use_image_id"] is False
    assert call["images"] is not None and len(call["images"]) == 3
    assert call["audios"] is None
    assert call["text"] == [f"Describe the clip.{MINICPM_IMAGE_SLOT * 3}"]


def test_verl_replays_expanded_minicpm_video_and_audio_slots():
    """Stripping special tokens on decode would move MiniCPM-o frame and audio slots to the end."""
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    processor = bind_minicpm_processor(_StubProcessor())
    worker = object.__new__(AgentLoopWorker)
    worker.processor = processor
    worker.tokenizer = processor.tokenizer
    media = {"videos": [(_frames(2), {"fps": 1.0})], "audios": [b"wav"]}
    output = SimpleNamespace(multi_modal_data=media, mm_processor_kwargs={})
    clip = "<image><unk><unk></image>" * 2
    audio = "<|audio_start|><unk><unk><|audio_end|>"
    ids = processor.tokenizer.encode(f"{clip} with {audio} describe.")
    worker._compute_multi_modal_inputs(output, torch.tensor([ids]))

    call = processor.calls[-1]
    assert call["text"] == [f"{MINICPM_IMAGE_SLOT * 2} with {MINICPM_AUDIO_SLOT} describe."]
    assert len(call["images"]) == 2
    assert call["audios"] == media["audios"]
    assert "video_metadata" not in call and "do_sample_frames" not in call


def test_processor_call_rejects_mixed_image_and_video():
    processor = bind_minicpm_processor(_StubProcessor())
    with pytest.raises(ValueError, match="mix real images with video frames"):
        processor(text=["?"], images=["img.png"], videos=[_frames(2)])


def test_collapse_ids_groups_frame_spans_per_video():
    tokens = _tokens()
    tokenizer = _StubTokenizer()
    # Two videos (3 + 2 frames) render as consecutive single-slice image spans,
    # the exact shape the parity expansion produces.
    ids = tokenizer.encode(
        "A<image><unk></image><image><unk></image><image><unk></image>B<image><unk></image><image><unk></image>C"
    )
    collapsed = tokens.collapse_ids_to_slots(ids, num_images=0, num_audios=0, num_videos=2, video_frame_counts=[3, 2])
    assert tokenizer.decode(collapsed) == f"A{MINICPM_ENGINE_VIDEO_SLOT}B{MINICPM_ENGINE_VIDEO_SLOT}C"


def test_collapse_ids_rejects_mixed_image_and_video():
    tokens = _tokens()
    with pytest.raises(ValueError, match="mix real images with video"):
        tokens.collapse_ids_to_slots([100], num_images=1, num_audios=0, num_videos=1, video_frame_counts=[1])


def test_collapse_ids_requires_one_frame_count_per_video():
    tokens = _tokens()
    with pytest.raises(ValueError, match="one frame count per video"):
        tokens.collapse_ids_to_slots([100], num_images=0, num_audios=0, num_videos=2, video_frame_counts=[1])
    with pytest.raises(ValueError, match="one frame count per video"):
        tokens.collapse_ids_to_slots([100], num_images=0, num_audios=0, num_videos=1)


def test_collapse_ids_raises_when_frame_spans_run_short():
    tokens = _tokens()
    tokenizer = _StubTokenizer()
    ids = tokenizer.encode("<image><unk></image>")
    with pytest.raises(ValueError, match="frame spans"):
        tokens.collapse_ids_to_slots(ids, num_images=0, num_audios=0, num_videos=1, video_frame_counts=[2])


def test_engine_prompt_collapses_video_frames_to_engine_slots():
    processor = bind_minicpm_processor(_StubProcessor())
    model_config = SimpleNamespace(processor=processor)
    tokenizer = _StubTokenizer()
    prompt_ids = tokenizer.encode(f"q{MINICPM_IMAGE_SLOT * 3}")
    prompt = MiniCPMORolloutAdapter.prepare_engine_prompt(
        prompt_ids,
        model_config,
        {"video": [(_frames(3), {"fps": 1.0})]},
    )
    assert tokenizer.decode(prompt["prompt_token_ids"]) == f"q{MINICPM_ENGINE_VIDEO_SLOT}"


def test_engine_frame_counts_do_not_unwrap_a_frame_pair():
    from verl_omni.pipelines.minicpm.omni_rollout_adapter import _engine_video_frame_counts

    # A two-element tuple without a metadata dict is a two-frame video, not a
    # (frames, metadata) pair — the loader's pair form carries the dict.
    assert _engine_video_frame_counts([(_frames(1), _frames(2))]) == [2]
    assert _engine_video_frame_counts([(_frames(3), {"fps": 1.0})]) == [3]
