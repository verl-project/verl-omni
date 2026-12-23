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

"""Preserve the sampling clock of decoded Qwen3-Omni videos and re-collapse expanded audio placeholders."""

import math
import re

from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor


class Qwen3OmniVideoProcessor(Qwen3OmniMoeProcessor):
    """Use the actual sampled FPS, as the pinned vLLM-Omni processor does.

    Transformers computes video_second_per_grid from one scalar FPS even
    when decoded frames come with metadata. NExT-QA supplies one video per
    request. Reject mixed clocks rather than silently mis-time another video.

    verl's agent loop collapses expanded image and video runs before decoding a
    trajectory for the processor but leaves audio runs expanded, and the parent takes
    one audio length per placeholder; collapse the audio runs here.
    """

    def __call__(self, text=None, images=None, videos=None, audio=None, **kwargs):
        video_kwargs = dict(kwargs.get("videos_kwargs") or {})
        metadata = video_kwargs.get("video_metadata", kwargs.get("video_metadata"))
        if videos is not None and metadata is not None:
            rates = []
            for item in metadata:
                get = item.get if isinstance(item, dict) else lambda key, item=item: getattr(item, key, None)
                indices = get("frames_indices")
                duration = get("duration")
                if duration is None:
                    source_fps, frames = get("fps"), get("total_num_frames")
                    if source_fps is not None and source_fps > 0 and frames is not None:
                        duration = frames / source_fps
                if (
                    indices is None
                    or len(indices) == 0
                    or duration is None
                    or not math.isfinite(duration)
                    or duration <= 0
                ):
                    raise ValueError("Presampled video needs frame indices and a finite, positive duration.")
                rates.append(len(indices) / float(duration))
            if not rates or any(rate != rates[0] for rate in rates):
                raise ValueError("Qwen3-Omni requires one sampled FPS per request; use one video per NExT-QA row.")
            kwargs.pop("fps", None)
            kwargs.pop("do_sample_frames", None)
            video_kwargs.update(fps=rates[0], do_sample_frames=False)
            kwargs["videos_kwargs"] = video_kwargs
        text = self._collapse_audio_placeholders(text, audio, images=images, videos=videos)
        return super().__call__(text=text, images=images, videos=videos, audio=audio, **kwargs)

    def _collapse_audio_placeholders(self, text, audio, images=None, videos=None):
        """Shrink each audio placeholder run to one token per audio item; drop placeholders left without media.

        verl decodes the whole trajectory with special tokens kept, so a generated response may carry
        image, video or audio placeholders. A kind with no media item has no legitimate placeholder:
        drop them, or the parent consumes its grid or length iterators on phantom media.
        """
        if isinstance(text, str):
            texts = [text]
        elif isinstance(text, list):
            texts = text
        else:
            return text
        counts = [
            len(media) if isinstance(media, list | tuple) else int(media is not None)
            for media in (audio, images, videos)
        ]
        vacant = [
            tok
            for tok, count in zip((self.audio_token, self.image_token, self.video_token), counts, strict=True)
            if count == 0
        ]
        stray = re.compile("|".join(rf"(?:{re.escape(tok)})+" for tok in vacant)) if vacant else None
        if stray and any(stray.search(sample) for sample in texts):
            texts = [stray.sub("", sample) for sample in texts]
            text = texts[0] if isinstance(text, str) else texts
        run_pattern = rf"(?:{re.escape(self.audio_token)})+"
        run_count = sum(len(re.findall(run_pattern, sample)) for sample in texts)
        if run_count == 0:
            return text
        if run_count != counts[0]:
            raise ValueError(
                f"Qwen3-Omni text carries {run_count} audio placeholder runs for {counts[0]} audio items; "
                "give each audio item exactly one placeholder."
            )
        collapsed = [re.sub(run_pattern, self.audio_token, sample) for sample in texts]
        return collapsed[0] if isinstance(text, str) else collapsed
