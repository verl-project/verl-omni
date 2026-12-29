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
"""Keep the three renderings of a MiniCPM-o prompt consistent.

An RL prompt reaches the trainer as agent-loop ids, the engine as its own prompt,
and the actor as text re-fed to the processor — each wanting the media in a
different form. ``bind_minicpm_processor`` rewrites the processor-facing forms,
and ``resolve_media_tokens`` exposes the marker vocabulary plus the id-space
collapse the rollout adapter applies to engine prompts.
"""

from __future__ import annotations

import numbers
import re
from functools import lru_cache
from typing import Any

import torch

__all__ = [
    "bind_minicpm_processor",
    "resolve_media_tokens",
]

# Slot forms. The HF processor splits on the bare forms; vLLM-Omni's token-id
# prompt updates search the parenthesized forms.
MINICPM_IMAGE_SLOT = "<image>./</image>"
MINICPM_AUDIO_SLOT = "<audio>./</audio>"
MINICPM_VIDEO_SLOT = "<video>./</video>"
MINICPM_ENGINE_IMAGE_SLOT = "(<image>./</image>)"
MINICPM_ENGINE_AUDIO_SLOT = "(<audio>./</audio>)"
MINICPM_ENGINE_VIDEO_SLOT = "(<video>./</video>)"

# Remote tokenizer attributes (see processing_minicpmo.py get_inputs_ids).
_MEDIA_TOKEN_ID_ATTRS = {
    "im_start": "im_start_id",
    "im_end": "im_end_id",
    "slice_start": "slice_start_id",
    "slice_end": "slice_end_id",
    "audio_start": "audio_start_id",
    "audio_end": "audio_end_id",
}


@lru_cache(maxsize=8)
def resolve_media_tokens(processor: Any) -> MiniCPMMediaTokens:
    """Resolve (and cache) media tokens from a configured MiniCPM-o processor."""
    tokenizer = getattr(processor, "tokenizer", processor)
    return MiniCPMMediaTokens(tokenizer)


def bind_minicpm_processor(processor: Any) -> Any:
    """Upgrade a MiniCPM-o processor in place with the RL parity behaviors.

    A runtime subclass of the processor's own class (assigned via ``__class__``)
    rather than a proxy, so attribute access, isinstance, and pickle/dill probes
    stay native and the dynamic class stays reference-picklable for dataset workers.

    Args:
        processor: The processor loaded by the training adapter.

    Returns:
        The same processor instance, with ``__call__`` and ``apply_chat_template``
        rebound.
    """
    parity_cls = type(
        "MiniCPMOParityProcessor",
        (type(processor),),
        {
            "_parity_tokens": resolve_media_tokens(processor),
            "__call__": _parity_call,
            "apply_chat_template": _parity_apply_chat_template,
        },
    )
    processor.__class__ = parity_cls
    return processor


class MiniCPMMediaTokens:
    """Special-token strings/ids for one MiniCPM-o tokenizer instance."""

    def __init__(self, tokenizer: Any):
        """Resolve the marker tokens, span regexes, and engine slot ids for ``tokenizer``."""
        missing = [attr for attr in _MEDIA_TOKEN_ID_ATTRS.values() if getattr(tokenizer, attr, None) is None]
        if missing:
            raise AttributeError(
                "The MiniCPM-o tokenizer wrapper must expose "
                f"{sorted(_MEDIA_TOKEN_ID_ATTRS.values())} (missing {missing}); "
                "got an incompatible tokenizer."
            )
        self.ids = {name: int(getattr(tokenizer, attr)) for name, attr in _MEDIA_TOKEN_ID_ATTRS.items()}
        unk_id = tokenizer.convert_tokens_to_ids("<unk>")
        if not isinstance(unk_id, int) or unk_id < 0:
            raise ValueError("MiniCPM-o tokenizer has no <unk> token; cannot recognize expanded media spans.")
        self.ids["unk"] = int(unk_id)
        self.strings = {name: tokenizer.decode([token_id]) for name, token_id in self.ids.items()}
        self.tokenizer = tokenizer
        self._image_id_ids = self._resolve_image_id_ids()
        self._media_ids = frozenset(self.ids.values())
        # Markers only valid inside a span: meeting one at unit position is malformed.
        self._orphan_markers = frozenset(
            {self.ids[name] for name in ("unk", "im_end", "slice_start", "slice_end", "audio_end")}
            | ({self._image_id_ids[1]} if self._image_id_ids[1] is not None else set())
        )
        self._image_span_re = self._compile_image_span_re()
        self._audio_span_re = self._compile_audio_span_re()
        # Engine slot encodings are fixed strings — encode once, splice many.
        self._engine_image_slot_ids = tokenizer.encode(MINICPM_ENGINE_IMAGE_SLOT, add_special_tokens=False)
        self._engine_audio_slot_ids = tokenizer.encode(MINICPM_ENGINE_AUDIO_SLOT, add_special_tokens=False)
        self._engine_video_slot_ids = tokenizer.encode(MINICPM_ENGINE_VIDEO_SLOT, add_special_tokens=False)

    def has_media_tokens(self, input_ids: torch.Tensor | list[int]) -> bool:
        """True when any id is an expanded-media marker or placeholder."""
        return any(int(token_id) in self._media_ids for token_id in input_ids.reshape(-1).tolist())

    def collapse_to_slots(self, text: str, *, engine_slots: bool) -> str:
        """Replace every expanded media span with its compact slot string."""
        image_slot = MINICPM_ENGINE_IMAGE_SLOT if engine_slots else MINICPM_IMAGE_SLOT
        audio_slot = MINICPM_ENGINE_AUDIO_SLOT if engine_slots else MINICPM_AUDIO_SLOT
        video_slot = MINICPM_ENGINE_VIDEO_SLOT if engine_slots else MINICPM_VIDEO_SLOT
        text = self._audio_span_re.sub(audio_slot, text)
        text = self._image_span_re.sub(image_slot, text)
        return text.replace(MINICPM_ENGINE_VIDEO_SLOT, video_slot)

    def count_slots(self, text: str) -> tuple[int, int]:
        """``(images, audios)`` slot counts in ``text``."""
        return (
            text.count(MINICPM_IMAGE_SLOT),
            text.count(MINICPM_AUDIO_SLOT),
        )

    def count_video_slots(self, text: str) -> int:
        """``videos`` slot count in ``text`` (either slot form).

        The bare form is a substring of the engine form, so counting the bare
        form alone already covers both — adding the engine count would
        double-count every parenthesized slot.
        """
        return text.count(MINICPM_VIDEO_SLOT)

    def collapse_ids_to_slots(
        self,
        input_ids: list[int],
        *,
        num_images: int,
        num_audios: int,
        num_videos: int = 0,
        video_frame_counts: list[int] | None = None,
    ) -> list[int]:
        """Replace the request's expanded media spans with vLLM-Omni's parenthesized slots.

        Args:
            input_ids: Processor-expanded prompt ids, optionally followed by the
                response ids a teacher scores.
            num_images: Images attached to the request.
            num_audios: Audio clips attached to the request.
            num_videos: Videos attached to the request. Video frames expand to
                image spans too, so a request mixing real images with videos is
                rejected — the span kinds cannot be told apart once collapsed.
            video_frame_counts: Frames per video, in request order; required
                when ``num_videos`` is set so each video's span group collapses
                back to one engine slot.

        Returns:
            The ids with the first ``num_images`` image spans and ``num_audios``
            audio spans replaced by engine slots. Ids after the last of them pass
            through verbatim, so media markers a student samples stay part of the
            response; malformed markers before it raise rather than yielding a
            mismatched prompt.
        """
        if num_videos:
            if num_images:
                raise ValueError(
                    "MiniCPM-O requests cannot mix real images with video frames yet: both expand to "
                    "image spans, and the collapse cannot tell them apart. Split the request or file an "
                    "issue for interleaved image+video support."
                )
            if not video_frame_counts or len(video_frame_counts) != num_videos:
                raise ValueError(
                    f"collapse_ids_to_slots needs one frame count per video ({num_videos} videos, "
                    f"got {video_frame_counts!r})."
                )
        # Splicing in id space avoids a decode -> text -> re-encode round trip, which
        # risks BPE drift around the media markers and would silently desync the
        # engine context from the training ids.
        ids = [int(token_id) for token_id in input_ids]
        marker = self.ids
        image_id_open = self._image_id_ids[0]

        out: list[int] = []
        images_left, audios_left = num_images, num_audios
        frame_counts = list(video_frame_counts or [])
        i = 0
        while i < len(ids) and (images_left or audios_left or frame_counts):
            token = ids[i]
            if token in self._orphan_markers:
                raise ValueError(
                    f"Unbalanced MiniCPM media ids: token {token} at position {i} is only valid "
                    "inside an expanded media span; refusing to build a mismatched engine prompt."
                )
            if token == image_id_open:
                i = self._consume_image_id_prefix(ids, i, out)
            elif token == marker["im_start"] and frame_counts:
                # One video's frame group: num_slice_nums=1 renders each frame as a
                # single <image> span, so exactly `frame_counts[0]` spans collapse
                # into one engine video slot that vLLM-Omni re-expands itself.
                for _ in range(frame_counts[0]):
                    if i >= len(ids) or ids[i] != marker["im_start"]:
                        raise ValueError(
                            f"MiniCPM prompt ids carry fewer frame spans than the video's "
                            f"{frame_counts[0]} sampled frames."
                        )
                    i = self._consume_image_unit(ids, i)
                out.extend(self._engine_video_slot_ids)
                frame_counts.pop(0)
            elif token == marker["im_start"]:
                if not images_left:
                    raise ValueError(f"MiniCPM prompt ids carry more image spans than the {num_images} images given.")
                i = self._consume_image_unit(ids, i)
                out.extend(self._engine_image_slot_ids)
                images_left -= 1
            elif token == marker["audio_start"]:
                if not audios_left:
                    raise ValueError(f"MiniCPM prompt ids carry more audio spans than the {num_audios} audios given.")
                i = self._consume_audio_chunks(ids, i)
                out.extend(self._engine_audio_slot_ids)
                audios_left -= 1
            else:
                out.append(token)
                i += 1
        if images_left or audios_left or frame_counts:
            raise ValueError(
                f"MiniCPM prompt ids carry {num_images - images_left} of {num_images} image spans, "
                f"{num_audios - audios_left} of {num_audios} audio spans, and "
                f"{num_videos - len(frame_counts)} of {num_videos} video frame groups "
                "the request's media need."
            )
        out.extend(ids[i:])
        return out

    def derive_media_bounds(self, input_ids_1d: torch.Tensor) -> tuple[list[list[int]], list[list[int]]]:
        """Scan expanded ids for media spans, mirroring the remote scan.

        Args:
            input_ids_1d: One flattened prompt's ids.

        Returns:
            ``(image_bounds, audio_bounds)`` with ``[start, end)`` pairs; audio
            starts one token after ``<|audio_start|>`` so the bound covers only the
            ``<unk>`` run the embeddings replace.
        """
        ids = input_ids_1d.reshape(-1)
        image_start = (ids == self.ids["im_start"]) | (ids == self.ids["slice_start"])
        image_end = (ids == self.ids["im_end"]) | (ids == self.ids["slice_end"])
        image_start_idx = torch.nonzero(image_start).reshape(-1)
        image_end_idx = torch.nonzero(image_end).reshape(-1)
        if len(image_start_idx) != len(image_end_idx):
            raise ValueError(
                f"Unbalanced image span markers: {len(image_start_idx)} starts vs {len(image_end_idx)} ends."
            )
        image_bounds = torch.hstack([(image_start_idx + 1).unsqueeze(-1), image_end_idx.unsqueeze(-1)]).tolist()

        audio_start_idx = torch.nonzero(ids == self.ids["audio_start"]).reshape(-1)
        audio_end_idx = torch.nonzero(ids == self.ids["audio_end"]).reshape(-1)
        if len(audio_start_idx) != len(audio_end_idx):
            raise ValueError(
                f"Unbalanced audio span markers: {len(audio_start_idx)} starts vs {len(audio_end_idx)} ends."
            )
        audio_bounds = torch.hstack([(audio_start_idx + 1).unsqueeze(-1), audio_end_idx.unsqueeze(-1)]).tolist()
        return image_bounds, audio_bounds

    def _resolve_image_id_ids(self) -> tuple[int | None, int | None]:
        """Ids of ``<image_id>`` / ``</image_id>``, or ``(None, None)`` when absent."""
        tokenizer = self.tokenizer
        id_open = tokenizer.convert_tokens_to_ids("<image_id>")
        id_close = tokenizer.convert_tokens_to_ids("</image_id>")
        if isinstance(id_open, int) and id_open >= 0 and isinstance(id_close, int) and id_close >= 0:
            return int(id_open), int(id_close)
        return None, None

    def _compile_image_span_re(self) -> re.Pattern:
        """Regex for an expanded image span: optional id prefix, block, optional slice grid."""
        s = self.strings
        image_block = re.escape(s["im_start"]) + f"(?:{re.escape(s['unk'])})+" + re.escape(s["im_end"])
        grid_cell = re.escape(s["slice_start"]) + f"(?:{re.escape(s['unk'])})+" + re.escape(s["slice_end"])
        # The img-id prefix (<image_id>N</image_id>) may or may not precede the
        # block depending on use_image_id; tolerate both, plus an optional
        # slice grid (max_slice_nums>1 checkpoints).
        id_open, id_close = self._image_id_ids
        if id_open is not None:
            open_str = re.escape(self.tokenizer.decode([id_open]))
            close_str = re.escape(self.tokenizer.decode([id_close]))
            prefix = f"(?:{open_str}\\d+{close_str})?"
        else:
            prefix = ""
        grid = f"(?:\\s*{grid_cell})*"
        return re.compile(f"{prefix}{image_block}{grid}")

    def _compile_audio_span_re(self) -> re.Pattern:
        """Regex for one or more consecutive expanded audio spans."""
        s = self.strings
        chunk = re.escape(s["audio_start"]) + f"(?:{re.escape(s['unk'])})+" + re.escape(s["audio_end"])
        return re.compile(f"(?:{chunk})+")

    def _consume_image_id_prefix(self, ids: list[int], start: int, out: list[int]) -> int:
        """Drop an ``<image_id>N</image_id>`` prefix before an image block; keep it when stray."""
        after = self._scan_to(ids, start + 1, self._image_id_ids[1], "<image_id>")
        if not (after < len(ids) and ids[after] == self.ids["im_start"]):
            out.extend(ids[start:after])  # a stray id pair with no block: verbatim
        return after

    def _consume_image_unit(self, ids: list[int], start: int) -> int:
        """Index past one ``<image>`` block and any ``<slice>`` grid cells belonging to it."""
        marker = self.ids
        i = self._scan_to(ids, start + 1, marker["im_end"], "<image>")
        while True:
            probe = self._skip_whitespace_before_slice(ids, i)
            if probe >= len(ids) or ids[probe] != marker["slice_start"]:
                return i
            i = self._scan_to(ids, probe + 1, marker["slice_end"], "<slice>")

    def _skip_whitespace_before_slice(self, ids: list[int], start: int) -> int:
        """First index from ``start`` that is not whitespace introducing a slice cell."""
        probe = start
        while (
            probe < len(ids)
            and self._is_whitespace_token(ids[probe])
            and probe + 1 < len(ids)
            and ids[probe + 1] == self.ids["slice_start"]
        ):
            probe += 1
        return probe

    def _consume_audio_chunks(self, ids: list[int], start: int) -> int:
        """Index past consecutive ``<|audio_start|>...<|audio_end|>`` chunks."""
        marker = self.ids
        i = self._scan_to(ids, start + 1, marker["audio_end"], "<audio>")
        while i < len(ids) and ids[i] == marker["audio_start"]:
            i = self._scan_to(ids, i + 1, marker["audio_end"], "<audio>")
        return i

    def _is_whitespace_token(self, token_id: int) -> bool:
        """True when the token decodes to whitespace only."""
        decoded = self.tokenizer.decode([token_id])
        return bool(decoded) and decoded.strip() == ""

    def _scan_to(self, ids: list[int], start: int, end_id: int, what: str) -> int:
        """Index just past the next ``end_id``; raises when the block is unterminated."""
        index = start
        while index < len(ids) and ids[index] != end_id:
            index += 1
        if index >= len(ids):
            raise ValueError(f"Unbalanced MiniCPM media ids: unterminated {what} block starting at token {start}.")
        return index + 1


def flatten_block_content_to_slots(messages: list[dict]) -> list[dict]:
    """Render verl's OpenAI-style content blocks into MiniCPM-o slot strings.

    Media blocks become the processor's slot markers in content order; messages
    with string content pass through unchanged and the caller's dicts are never
    mutated.

    Args:
        messages: Chat messages whose content may be a list of block dicts.

    Returns:
        New messages with list content flattened to a slot-marked string.
    """
    flattened: list[dict] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            flattened.append(message)
            continue
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError(f"MiniCPM-o content blocks must be dicts, got {block!r}.")
            block_type = block.get("type")
            if block_type == "image":
                parts.append(MINICPM_IMAGE_SLOT)
            elif block_type == "audio":
                parts.append(MINICPM_AUDIO_SLOT)
            elif block_type == "video":
                parts.append(MINICPM_VIDEO_SLOT)
            elif block_type == "text":
                parts.append(block.get("text", ""))
            else:
                raise ValueError(
                    f"MiniCPM-o chat template cannot render content block type {block_type!r}; "
                    "supported: image, video, audio, text."
                )
        flattened.append({**message, "content": "".join(parts)})
    return flattened


def _parity_call(self, text=None, images=None, audio=None, audios=None, videos=None, **kwargs):
    """Call the remote processor with verl's media conventions adapted."""
    # verl passes ``audio=``; the remote processor's kwarg is ``audios=``.
    if audio is not None and audios is None:
        audios = audio
    # The remote processor expresses "no media" as None (it branches on
    # `is not None`, and audio extraction indexes audios[0]), while verl forwards
    # empty containers.
    if isinstance(images, list | tuple) and len(images) == 0:
        images = None
    if isinstance(audios, list | tuple) and len(audios) == 0:
        audios = None
    # verl's build layer attaches Qwen-style frame-sampling kwargs when video
    # metadata rides along; the MiniCPM loader samples frames itself, so the
    # remote processor must not see them.
    kwargs.pop("video_metadata", None)
    kwargs.pop("do_sample_frames", None)
    tokens: MiniCPMMediaTokens = self._parity_tokens
    if videos is not None:
        if images is not None:
            raise ValueError(
                "MiniCPM-O cannot mix real images with video frames in one processor call yet: "
                "frames ride the remote images channel under a different slice budget, and the "
                "expanded spans could not be told apart on the way back to the engine. "
                "Use image-only or video-only prompts per request."
            )
        frame_counts, flat_frames = _minicpm_video_frames(videos)
        if isinstance(text, list):
            text = [
                _expand_video_slots(tokens, item, frame_counts, audios) if isinstance(item, str) else item
                for item in text
            ]
        elif isinstance(text, str):
            text = _expand_video_slots(tokens, text, frame_counts, audios)
        # The engine's process_videos routes frames through the remote images
        # channel with one slice per frame and no image-id prefix; the identical
        # call here keeps rollout and actor-recompute expansions in lockstep.
        call_kwargs = {**kwargs, "max_slice_nums": 1, "use_image_id": False}
        base = type(self).__bases__[0]
        return _upgrade_batch_feature(base.__call__(self, text=text, images=flat_frames, audios=audios, **call_kwargs))
    if isinstance(text, list):
        text = [
            _parity_normalize_text(tokens, item, images, audios) if isinstance(item, str) else item for item in text
        ]
    elif isinstance(text, str):
        text = _parity_normalize_text(tokens, text, images, audios)
    # Call the remote processor's own __call__, then repair its BatchFeature.
    base = type(self).__bases__[0]
    return _upgrade_batch_feature(base.__call__(self, text=text, images=images, audios=audios, **kwargs))


def _minicpm_video_frames(videos: Any) -> tuple[list[int], list[Any]]:
    """Unpack verl's video container into per-video frame counts and flat frames.

    Accepts ``(frames, metadata)`` pairs (the verl convention the MiniCPM loader
    produces), bare ``(T, H, W, 3)`` arrays/tensors, and pre-decoded frame lists;
    every frame becomes a PIL image the remote images channel accepts.

    Returns:
        ``(frame_counts, flat_frames)`` — one count per video and the frames in
        video order, ready to ride one remote processor call.
    """
    import numpy as np
    from PIL import Image

    if not isinstance(videos, list | tuple):
        videos = [videos]
    unpacked: list[Any] = []
    for video in videos:
        if video is None:
            continue
        if isinstance(video, tuple) and len(video) == 2 and isinstance(video[1], dict):
            video = video[0]  # (frames, metadata) pair — metadata describes the loader's clock
        unpacked.append(video)
    if not unpacked:
        raise ValueError("MiniCPM-O video request carries no videos.")
    frame_lists: list[list[Image.Image]] = []
    for video in unpacked:
        if isinstance(video, torch.Tensor):
            video = video.numpy()
        if isinstance(video, np.ndarray):
            if video.ndim != 4:
                raise ValueError(f"MiniCPM-O video frames must be (T, H, W, 3), got shape {tuple(video.shape)}.")
            frames = [Image.fromarray(frame) for frame in video]
        elif isinstance(video, list | tuple):
            frames = [frame if isinstance(frame, Image.Image) else Image.fromarray(frame) for frame in video]
        else:
            raise ValueError(
                f"MiniCPM-O video container must be a THWC array, a tensor, or a frame list, "
                f"got {type(video).__name__}."
            )
        if not frames:
            raise ValueError("MiniCPM-O video carries zero sampled frames.")
        frame_lists.append(frames)
    return [len(frames) for frames in frame_lists], [frame for frames in frame_lists for frame in frames]


def _expand_video_slots(
    tokens: MiniCPMMediaTokens,
    text: str,
    frame_counts: list[int],
    audios: Any,
) -> str:
    """Collapse video slots to bare form, then expand each to its frames' worth of image slots.

    The remote processor only scans image/audio slots, so each video slot becomes
    ``frame_counts[i]`` image slots whose features the caller supplies as frames
    — the same shape the engine's own video path renders.
    """
    normalized = tokens.collapse_to_slots(text, engine_slots=False)
    have_videos = tokens.count_video_slots(normalized)
    if have_videos > len(frame_counts):
        raise ValueError(f"Text carries {have_videos} video slots but only {len(frame_counts)} videos were given.")
    if have_videos == 0 and normalized.count(MINICPM_IMAGE_SLOT) == sum(frame_counts):
        # Already-expanded form: the agent-loop recompute passes the text back
        # with its video slots rendered as image slots. When that count equals
        # the frames given, the text is already the expansion — pass through
        # untouched instead of appending video slots that would double the
        # image count. Any other slot-less text takes the append path below.
        return _parity_normalize_text(tokens, normalized, None, audios)
    normalized += MINICPM_VIDEO_SLOT * (len(frame_counts) - have_videos)
    pieces = normalized.split(MINICPM_VIDEO_SLOT)
    expanded = pieces[0]
    for count, piece in zip(frame_counts, pieces[1:], strict=False):
        expanded += MINICPM_IMAGE_SLOT * count + piece
    # Reuse the image/audio slot repair for the audio spans (images stay None:
    # the frames above satisfy the image slots this expansion just created).
    return _parity_normalize_text(tokens, expanded, None, audios)


def _parity_normalize_text(tokens: MiniCPMMediaTokens, text: str, images: Any, audios: Any) -> str:
    """Collapse the text's expanded spans and append the slots its media count still needs."""
    # verl always renders one prompt per processor call (text=[str]).
    normalized = tokens.collapse_to_slots(text, engine_slots=False)
    have_images, have_audios = tokens.count_slots(normalized)
    for name, given, have, slot in (
        ("image", images, have_images, MINICPM_IMAGE_SLOT),
        ("audio", audios, have_audios, MINICPM_AUDIO_SLOT),
    ):
        if given is None:
            continue
        n_given = 1 if isinstance(given, str | bytes) else len(given)
        if have > n_given:
            raise ValueError(f"Text carries {have} {name} slots but only {n_given} {name}s were given.")
        # Features are position-independent: the appended slots only satisfy the
        # remote processor's one-slot-per-media assert.
        normalized += slot * (n_given - have)
    return normalized


def _parity_apply_chat_template(self, messages, **kwargs):
    """Flatten block content, then render through the processor or tokenizer template."""
    # The MiniCPM-o template renders string content only, so flatten verl's blocks
    # (image/audio -> slot markers) at this boundary — the single choke point for
    # both rollout renders and the dataset's doc2len.
    base = type(self).__bases__[0]
    flattened = flatten_block_content_to_slots(messages)
    # Deterministic dispatch: the processor's own rendering or its processor-level
    # template first, then the tokenizer's. transformers >= 5's generic
    # ProcessorMixin.apply_chat_template never consults the tokenizer, while MiniCPM-o
    # ships the template on the tokenizer only (local checkpoint dirs have no
    # chat_template.json). Every verl call site renders with tokenize=False, where the
    # two are equivalent — so raise loudly when neither can render.
    if "apply_chat_template" in base.__dict__ or getattr(self, "chat_template", None) is not None:
        return base.apply_chat_template(self, flattened, **kwargs)
    if self.tokenizer is not None and getattr(self.tokenizer, "chat_template", None) is not None:
        return self.tokenizer.apply_chat_template(flattened, **kwargs)
    raise ValueError(
        "No renderable chat template for MiniCPM-o: the processor class does not "
        "implement apply_chat_template, the processor has no chat_template, and the "
        "tokenizer has none either. The checkpoint should ship one in "
        "tokenizer_config.json (or a chat_template.json next to it) — without it "
        "every prompt render fails."
    )


def _scalar_tree(value: Any) -> bool:
    """True when every recursive leaf is a scalar.

    Stacking scalars is unambiguous, but stacking same-shape tensor leaves
    collapses a sample's slice list into one tensor, so only these may convert
    wholesale.
    """
    if isinstance(value, list | tuple):
        return bool(value) and all(_scalar_tree(item) for item in value)
    return isinstance(value, numbers.Number)


def _safe_convert_to_tensors(self, tensor_type=None):
    """``convert_to_tensors`` that keeps ragged media structure and tensor leaves intact."""
    # Survives three converter defects: the remote override nulls already-tensor
    # leaves, the stock converter raises on ragged structures (MiniCPM's
    # pixel_values is a per-sample list of patch tensors), and transformers'
    # ``as_tensor`` wrapper stacks same-shape tensor lists (see ``_scalar_tree``).
    if tensor_type is None:
        return self

    is_tensor, as_tensor = self._get_is_as_tensor_fns(tensor_type)

    def convert(value):
        if is_tensor(value):
            return value
        if isinstance(value, list | tuple):
            if _scalar_tree(value):
                try:
                    return as_tensor(value)
                except Exception:
                    pass  # ragged scalars: descend, do not raise
            if isinstance(value, tuple):
                return tuple(convert(item) for item in value)
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        try:
            return as_tensor(value)  # bare leaves (np arrays, scalars)
        except Exception:
            return value

    for key, value in self.items():
        self[key] = convert(value)
    return self


def _upgrade_batch_feature(feature: Any) -> Any:
    """Re-point the remote BatchFeature's tensor-nulling ``convert_to_tensors``.

    The remote override maps already-tensor leaves to None, which would wipe every
    media feature while the rollout stays multimodal. Non-BatchFeature results and
    classes that no longer override the method pass through untouched.
    """
    from transformers.feature_extraction_utils import BatchFeature

    if not isinstance(feature, BatchFeature):
        return feature
    if type(feature).convert_to_tensors is BatchFeature.convert_to_tensors:
        return feature  # not overridden (e.g. already fixed upstream) — nothing to do
    feature.__class__ = type(
        "MiniCPMOBatchFeatureSafe",
        (type(feature),),
        {"convert_to_tensors": _safe_convert_to_tensors},
    )
    return feature
