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

"""Video timing regression tests using real HF processor execution on CPU."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def processor_module():
    path = Path(__file__).resolve().parents[2] / "verl_omni/pipelines/qwen3_omni/video_processor.py"
    spec = importlib.util.spec_from_file_location("nextqa_processor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_processor_passes_actual_sampled_fps_without_resampling(processor_module, monkeypatch):
    calls = []
    monkeypatch.setattr(processor_module.Qwen3OmniMoeProcessor, "__call__", lambda self, **kw: calls.append(kw))
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    meta = [{"fps": 30, "total_num_frames": 1800, "frames_indices": list(range(32))}]
    original = {"fps": 1, "do_sample_frames": True}
    processor(videos=[object()], video_metadata=meta, videos_kwargs=original, fps=99)
    assert calls[0]["videos_kwargs"] == {"fps": 32 / 60, "do_sample_frames": False}
    assert "fps" not in calls[0]
    assert original == {"fps": 1, "do_sample_frames": True}


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_processor_rejects_invalid_video_clock(processor_module, duration):
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    with pytest.raises(ValueError, match="duration"):
        processor(videos=[object()], video_metadata=[{"duration": duration, "frames_indices": [0, 1]}])


def test_processor_rejects_mixed_clocks(processor_module):
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    with pytest.raises(ValueError, match="one sampled FPS"):
        processor(
            videos=[object(), object()],
            video_metadata=[{"duration": 2, "frames_indices": [0, 1]}, {"duration": 4, "frames_indices": [0, 1]}],
        )


def test_real_hf_processor_returns_sampled_video_time(processor_module):
    import torch

    class Tokenizer:
        init_kwargs = {}

        def __call__(self, text, **kwargs):
            return {"input_ids": [[1, 2]]}

    class VideoProcessor:
        temporal_patch_size = 2

        def __call__(self, videos, **kwargs):
            assert kwargs["do_sample_frames"] is False
            return {"video_grid_thw": [[16, 2, 2]]}

    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    processor.tokenizer = Tokenizer()
    processor.video_processor = VideoProcessor()
    processor.audio_token = "<|audio_pad|>"
    processor.replace_multimodal_special_tokens = lambda text, *args, **kwargs: text
    result = processor(
        text="video",
        videos=[torch.zeros(32, 3, 28, 28)],
        video_metadata=[{"fps": 30, "total_num_frames": 1800, "frames_indices": list(range(32))}],
        return_tensors="pt",
    )
    torch.testing.assert_close(result["video_second_per_grid"], torch.tensor([3.75]))


@pytest.mark.parametrize("metadata", [[], [{"duration": 1}], [{"duration": 1, "frames_indices": []}]])
def test_processor_rejects_missing_sample_indices(processor_module, metadata):
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    with pytest.raises(ValueError):
        processor(videos=[object()], video_metadata=metadata)


def test_processor_preserves_nonvideo_inputs(processor_module, monkeypatch):
    calls = []
    monkeypatch.setattr(processor_module.Qwen3OmniMoeProcessor, "__call__", lambda self, **kw: calls.append(kw))
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    images, audio = [object()], [object()]
    processor(text="question", images=images, audio=audio, return_tensors="pt")
    assert calls == [{"text": "question", "images": images, "videos": None, "audio": audio, "return_tensors": "pt"}]


def test_explicit_duration_and_nested_metadata_control_sample_clock(processor_module, monkeypatch):
    calls = []
    monkeypatch.setattr(processor_module.Qwen3OmniMoeProcessor, "__call__", lambda self, **kw: calls.append(kw))
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    metadata = [{"duration": 4, "fps": 30, "total_num_frames": 300, "frames_indices": [0, 30]}]
    kwargs = {"video_metadata": metadata, "fps": 99, "do_sample_frames": True}
    processor(videos=[object()], videos_kwargs=kwargs)
    forwarded = calls[0]["videos_kwargs"]
    assert forwarded["fps"] == pytest.approx(0.5)
    assert forwarded["do_sample_frames"] is False
    assert forwarded["video_metadata"] == metadata
    assert kwargs["fps"] == 99
    assert kwargs["do_sample_frames"] is True


def _audio_capturing_processor(processor_module, monkeypatch):
    calls = []
    monkeypatch.setattr(processor_module.Qwen3OmniMoeProcessor, "__call__", lambda self, **kw: calls.append(kw))
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    return processor, calls


def _set_placeholder_tokens(processor):
    processor.audio_token = "<|audio_pad|>"
    processor.image_token = "<|image_pad|>"
    processor.video_token = "<|video_pad|>"


def test_collapses_expanded_audio_runs_to_one_placeholder_per_audio_item(processor_module, monkeypatch):
    processor, calls = _audio_capturing_processor(processor_module, monkeypatch)
    audios = [object(), object()]
    expanded = [
        "<|audio_bos|>" + "<|audio_pad|>" * 50 + "<|audio_eos|> describe <|image_pad|> then <|video_pad|>",
        "<|audio_pad|>" * 73 + " answer",
    ]
    processor(text=expanded, audio=audios, images=[object()], videos=[object()])
    assert calls[0]["text"] == [
        "<|audio_bos|><|audio_pad|><|audio_eos|> describe <|image_pad|> then <|video_pad|>",
        "<|audio_pad|> answer",
    ]
    assert calls[0]["audio"] is audios

    processor(text="say " + "<|audio_pad|>" * 50, audio=[object()])
    assert calls[1]["text"] == "say <|audio_pad|>"


@pytest.mark.parametrize(
    "text", ["<|image_pad|> and <|video_pad|>", ["first <|image_pad|>", "second"]], ids=["str", "list"]
)
def test_audio_free_request_is_forwarded_unchanged(processor_module, monkeypatch, text):
    processor, calls = _audio_capturing_processor(processor_module, monkeypatch)
    processor(text=text, images=[object()], videos=[object()])
    assert calls[0]["text"] is text


@pytest.mark.parametrize(
    ("text", "audio"),
    [
        ("<|audio_pad|> <|audio_pad|>", [object()]),
        ("<|audio_pad|>", [object(), object()]),
    ],
    ids=["extra-run", "extra-audio"],
)
def test_rejects_audio_runs_that_do_not_match_audio_items(processor_module, text, audio):
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    with pytest.raises(ValueError, match="audio placeholder runs"):
        processor(text=text, audio=audio)


def test_verl_replays_expanded_audio_and_video_through_hf(processor_module):
    """Keeping special tokens on decode used to exhaust the HF audio-length iterator on expanded runs."""
    import torch
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    texts = []

    class RecordingTokenizer(PreTrainedTokenizerFast):
        def __call__(self, text, **kwargs):
            texts.append(text)
            return super().__call__(text, **kwargs)

    class FeatureExtractor:
        def __call__(self, audio, **kwargs):
            count = len(audio)
            return {
                "attention_mask": torch.ones(count, 16, dtype=torch.long),
                "input_features": torch.zeros(count, 128, 16),
            }

    class MediaProcessor:
        merge_size = 2
        temporal_patch_size = 2

        def __call__(self, videos, **kwargs):
            return {"video_grid_thw": torch.tensor([[2, 2, 2]] * len(videos))}

    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    backend = Tokenizer(models.WordLevel())
    backend.decoder = decoders.Fuse()
    backend.add_special_tokens([processor.audio_token, processor.video_token, processor.image_token])
    backend.add_tokens(["first", "second"])
    processor.tokenizer = RecordingTokenizer(tokenizer_object=backend)
    processor.feature_extractor = FeatureExtractor()
    processor.image_processor = MediaProcessor()
    processor.video_processor = MediaProcessor()
    audios = [torch.zeros(2560), torch.zeros(2560)]
    videos = [torch.zeros(4, 3, 28, 28)]
    prompt = "<|audio_pad|>first<|video_pad|>second<|audio_pad|>"
    expanded = processor(text=prompt, audio=audios, videos=videos, return_tensors="pt")
    worker = object.__new__(AgentLoopWorker)
    worker.processor = processor
    worker.tokenizer = processor.tokenizer
    output = SimpleNamespace(multi_modal_data={"audios": audios, "videos": videos}, mm_processor_kwargs={})
    # A response may contain an image pad even though the prompt has no image.
    response = torch.tensor([[processor.tokenizer.convert_tokens_to_ids(processor.image_token)]])
    worker._compute_multi_modal_inputs(output, torch.cat([expanded["input_ids"], response], dim=-1))

    assert texts[0] == ["<|audio_pad|>" * 2 + "first" + "<|video_pad|>" * 2 + "second" + "<|audio_pad|>" * 2]
    assert texts[0] == texts[1]
    # The parent alone exhausts its audio lengths on the expanded runs.
    with pytest.raises(StopIteration):
        processor_module.Qwen3OmniMoeProcessor.__call__(processor, text=processor.audio_token * 2, audio=audios[:1])


@pytest.mark.parametrize("audio", [None, []], ids=["none", "empty"])
@pytest.mark.parametrize("as_list", [False, True], ids=["str", "list"])
def test_drops_every_placeholder_when_the_request_has_no_media(processor_module, audio, as_list):
    """verl keeps special tokens when decoding the trajectory, so a random model's response carries placeholders."""
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    text = (
        "<|im_start|>assistant\n<|image_pad|><|audio_pad|><|audio_pad|>x<|video_pad|><|audio_bos|><|audio_pad|><|audio_eos|>"
        " done<|im_end|>"
    )
    text = [text] if as_list else text
    out = processor._collapse_audio_placeholders(text, audio, images=None, videos=[])
    expected = "<|im_start|>assistant\nx<|audio_bos|><|audio_eos|> done<|im_end|>"
    assert out == ([expected] if as_list else expected)


@pytest.mark.parametrize(
    ("media_kwargs", "expected"),
    [
        ({"images": [object()]}, "a <|image_pad|><|image_pad|> b  c "),
        ({"videos": [object()]}, "a  b <|video_pad|> c "),
        (
            {"images": [object()], "videos": [object()], "audio": [object()]},
            "a <|image_pad|><|image_pad|> b <|video_pad|> c <|audio_pad|>",
        ),
    ],
    ids=["image-only", "video-only", "all-media"],
)
def test_drops_only_the_placeholder_kinds_left_without_media(processor_module, media_kwargs, expected):
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)
    text = "a <|image_pad|><|image_pad|> b <|video_pad|> c <|audio_pad|>"
    out = processor._collapse_audio_placeholders(
        text, media_kwargs.get("audio"), **{k: v for k, v in media_kwargs.items() if k != "audio"}
    )
    assert out == expected


def test_generated_placeholders_never_reach_the_parent_without_media(processor_module):
    """With no media the parent's grid and length iterators are empty: one stray pad is a StopIteration."""
    processor = object.__new__(processor_module.Qwen3OmniVideoProcessor)
    _set_placeholder_tokens(processor)

    class MediaProcessor:
        merge_size = 2

    processor.image_processor = processor.video_processor = MediaProcessor()
    text = "<|im_start|>assistant\n<|image_pad|><|audio_pad|><|audio_pad|><|video_pad|> done<|im_end|>"
    cleaned = processor._collapse_audio_placeholders(text, None, images=None, videos=None)
    out = processor_module.Qwen3OmniMoeProcessor.replace_multimodal_special_tokens(
        processor, [cleaned], iter([]), iter([]), iter([]), iter([]), False, 13.0, 2.0
    )
    assert out == [cleaned]
