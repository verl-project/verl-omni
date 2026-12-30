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
"""MiniCPM-o talker (TTS) training adapter.

Trains the talker on speech codec tokens while the thinker stays frozen.
``prepare_model_inputs`` unpacks the per-sample replay payload (the thinker's
text sequence plus the codec frames) of verl's packed actor batch and rebuilds
the padded thinker input from the replay text; the wrapped forward
teacher-forces the codec frames with every sample's talker rows packed into one
decoder sequence and scatters the codec distributions onto the response
positions of the packed batch. The replay contract follows the Qwen3-TTS
adapter: the batch's response tokens are the codec frames, the prompt is a
dummy token, and the real prompt travels in the replay payload.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger as eval_logger
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.model_base import OmniModelBase

__all__ = ["MiniCPMTalkerAdapter", "MiniCPMOWithTTS"]


# Teacher-forced forward mirroring MiniCPMO._generate_speech_non_streaming.
MINICPM_TALKER_REPLAY_KEY = "minicpm_talker_replay"


@dataclass
class TalkerTokens:
    """The scalar talker constants the teacher-forced forward needs."""

    text_eos_token_id: int
    audio_bos_token_id: int
    num_vq: int
    num_audio_tokens: int
    normalize_projected_hidden: bool

    @classmethod
    def from_config(cls, config) -> TalkerTokens:
        tts = config.tts_config
        return cls(
            int(tts.text_eos_token_id),
            int(tts.audio_bos_token_id),
            int(tts.num_vq),
            int(tts.num_audio_tokens),
            bool(tts.normalize_projected_hidden),
        )


@dataclass
class TalkerBatch:
    """A packed, teacher-forced talker input.

    Sample ``i``'s rows ``[conditioning, text_eos, audio_bos, codec_0..codec_{T-2}]``
    are concatenated along the sequence axis into ``input_embeds``
    ``[1, seq, hidden]``; ``position_ids`` restarts at every sample, from which
    the decoder derives the per-sample block-diagonal causal mask. Packed row
    ``logit_starts[i] + j`` predicts codec token ``j`` of sample ``i``.
    """

    input_embeds: torch.Tensor
    position_ids: torch.Tensor
    logit_starts: list[int]


def build_conditioning(model, text_tokens: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The ``hidden_text_merge`` conditioning (official math, batched).

    Args:
        model: The MiniCPMO module (uses ``tts.emb_text`` / ``tts.projector_semantic``).
        text_tokens: ``[batch, span]`` text ids the thinker produced.
        hidden_states: ``[batch, span, llm_hidden]`` thinker states at
            ``tts_proj_layer``, for the same span.
    """
    llm_embeds = model.tts.emb_text(text_tokens)
    hidden_embeds = model.tts.projector_semantic(hidden_states)
    if model.tts.config.normalize_projected_hidden:
        hidden_embeds = F.normalize(hidden_embeds, p=2, dim=-1)
    return llm_embeds + hidden_embeds


def build_talker_batch(
    model,
    text_ids: list[torch.Tensor],
    hidden_states: list[torch.Tensor],
    audio_codes: list[torch.Tensor],
    tokens: TalkerTokens,
) -> TalkerBatch:
    """Build the packed teacher-forced input for a per-sample batch.

    Args:
        model: The MiniCPMO module.
        text_ids: Per-sample response-span text ids ``[span_i]`` — the TTS
            region (the caller slices the full thinker sequence first).
        hidden_states: Per-sample thinker states for the same span
            ``[span_i, llm_hidden]`` at ``tts_proj_layer``.
        audio_codes: Per-sample codec tokens ``[codec_len_i]``.
        tokens: The scalar talker constants.
    """
    if len(text_ids) != len(hidden_states) or len(text_ids) != len(audio_codes):
        raise ValueError(
            "MiniCPM talker teacher forcing requires matching text / hidden / codec batches: "
            f"{len(text_ids)} / {len(hidden_states)} / {len(audio_codes)}."
        )
    if tokens.num_vq != 1:
        raise NotImplementedError(
            "MiniCPM-o 4.5 talker training is validated for the single-codebook "
            f"(num_vq=1) layout only, got num_vq={tokens.num_vq}."
        )
    device = next(model.tts.parameters()).device
    dtype = model.tts.emb_text.weight.dtype

    rows = []
    logit_starts = []
    packed_len = 0
    text_eos = model.tts.emb_text(torch.tensor([tokens.text_eos_token_id], device=device, dtype=torch.long))
    audio_bos = model.tts.emb_text(torch.tensor([tokens.audio_bos_token_id], device=device, dtype=torch.long))
    # The TTS region is the assistant's text response: everything after the
    # prompt. The rollout replays the full thinker sequence, so the span is
    # [prompt_len, text_len) — derived here from the replayed ids.
    for text, hidden, codes in zip(text_ids, hidden_states, audio_codes, strict=True):
        text = text.reshape(-1).to(device=device, dtype=torch.long)
        hidden = hidden.reshape(text.numel(), -1).to(device=device, dtype=dtype)
        codes = codes.reshape(-1).to(device=device, dtype=torch.long)
        if codes.numel() < 1:
            raise ValueError("MiniCPM talker replay rows must contain at least one codec frame.")
        if codes.min() < 0 or codes.max() >= tokens.num_audio_tokens:
            raise ValueError("MiniCPM talker codec ids are outside the codec vocabulary.")
        conditioning = build_conditioning(model, text.unsqueeze(0), hidden.unsqueeze(0))[0]
        codec_embeds = model.tts.emb_code[0](codes)
        rows.append(torch.cat([conditioning, text_eos, audio_bos, codec_embeds[:-1]], dim=0))
        # audio_bos, row cond_len + 1 of the sample, predicts codec_0.
        logit_starts.append(packed_len + conditioning.shape[0] + 1)
        packed_len += rows[-1].shape[0]

    return TalkerBatch(
        input_embeds=torch.cat(rows, dim=0).unsqueeze(0),
        position_ids=torch.cat([torch.arange(row.shape[0], device=device) for row in rows]).unsqueeze(0),
        logit_starts=logit_starts,
    )


def talker_logits(model, batch: TalkerBatch) -> torch.Tensor:
    """Backbone forward + the per-codebook ``head_code`` heads.

    Returns ``[1, seq, num_audio_tokens]`` for the validated single-codebook
    layout.
    """
    outputs = model.tts.model(
        inputs_embeds=batch.input_embeds,
        attention_mask=None,
        position_ids=batch.position_ids,
        use_cache=False,
    )
    hidden = outputs.last_hidden_state
    # The backbone is a bare LlamaModel; the weight-norm heads produce the
    # logits, exactly like tts.generate()'s decode loop.
    return model.tts.head_code[0](hidden)


def minicpm_talker_actor_logits(
    model,
    input_ids: torch.Tensor,
    text_ids: list[torch.Tensor],
    hidden_states: list[torch.Tensor],
    audio_codes: list[torch.Tensor],
    sample_offsets: torch.Tensor,
    prompt_lens: torch.Tensor,
    response_lens: torch.Tensor,
) -> torch.Tensor:
    """Teacher-forced talker logits aligned to the engine's log-prob rows of a packed batch.

    Args:
        model: The MiniCPMO module.
        input_ids: ``(1, N)`` packed policy tokens — a dummy prompt followed by
            the codec frames as the response; sample ``i`` spans
            ``sample_offsets[i]:sample_offsets[i + 1]``.
        text_ids: Per-sample response-span text ids (the TTS region).
        hidden_states: Per-sample thinker states for the same span.
        audio_codes: Per-sample codec tokens.
        sample_offsets: ``(B + 1,)`` sample offsets in ``input_ids``.
        prompt_lens: ``(B,)`` prompt token counts ``P_i``.
        response_lens: ``(B,)`` response token counts ``R_i``.

    Returns:
        ``(1, N, num_audio_tokens)`` — row ``sample_offsets[i] + P_i - 1 + j``
        carries the codec-frame distribution for response token ``j`` of
        sample ``i``; every other row is zeros.

    Raises:
        RuntimeError: If a sample's policy tokens differ from its codec ids.
    """
    tokens = TalkerTokens.from_config(model.config)
    batch = build_talker_batch(model, text_ids, hidden_states, audio_codes, tokens)
    logits = talker_logits(model, batch)
    if logits.shape[2] != tokens.num_audio_tokens:
        raise RuntimeError(f"Talker head produced vocab {logits.shape[2]}, expected {tokens.num_audio_tokens}.")

    offsets, prompts, responses = sample_offsets.tolist(), prompt_lens.tolist(), response_lens.tolist()
    aligned = logits.new_zeros((1, input_ids.shape[1], tokens.num_audio_tokens))
    for index, (offset, prompt_len, response_len) in enumerate(zip(offsets[:-1], prompts, responses, strict=True)):
        response_start = offset + prompt_len
        policy_ids = input_ids[0, response_start : response_start + response_len].long()
        codec_ids = audio_codes[index].reshape(-1).to(device=input_ids.device, dtype=torch.long)
        if not torch.equal(policy_ids, codec_ids):
            raise RuntimeError(f"MiniCPM-o talker codec trajectory is not aligned with actor labels: sample={index}.")
        # The engine scores row k against token k + 1, so codec_j's predictor sits one row before codec_j.
        target = response_start - 1
        source = batch.logit_starts[index]
        aligned[0, target : target + response_len] = logits[0, source : source + response_len]
    return aligned


def _packed_replay_payloads(micro_batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Validate the packed layout of an actor micro-batch and collect its replay payloads.

    Returns:
        ``(sample_offsets, prompt_lens, response_lens, payloads)``: the ``input_ids`` offsets,
        the per-sample prompt and response token counts, and one
        ``MINICPM_TALKER_REPLAY_KEY`` mapping per sample.

    Raises:
        RuntimeError: If ``extra_fields`` or the jagged ``input_ids`` / ``prompts`` /
            ``responses`` are missing, padded, or disagree with the sample count.
        TypeError: If ``extra_fields`` is not a list of mappings.
    """
    sample_extra_fields = tu.get(micro_batch, "extra_fields")
    if sample_extra_fields is None:
        raise RuntimeError(f"MiniCPM-o talker actor inputs require the {MINICPM_TALKER_REPLAY_KEY!r} replay payload.")
    if not isinstance(sample_extra_fields, list) or any(not isinstance(item, dict) for item in sample_extra_fields):
        raise TypeError("MiniCPM-o talker extra_fields must be a list of mappings.")
    input_ids, prompts, responses = (micro_batch[key] for key in ("input_ids", "prompts", "responses"))
    if not (input_ids.is_nested and prompts.is_nested and responses.is_nested):
        raise RuntimeError(
            "MiniCPM-o talker actor inputs must be packed: input_ids, prompts and responses have to be jagged."
        )
    sample_offsets = input_ids.offsets()
    if len(sample_extra_fields) != sample_offsets.numel() - 1:
        raise RuntimeError("MiniCPM-o talker extra_fields do not match the actor batch size.")
    if any(MINICPM_TALKER_REPLAY_KEY not in item for item in sample_extra_fields):
        raise RuntimeError(f"MiniCPM-o talker actor inputs require the {MINICPM_TALKER_REPLAY_KEY!r} replay payload.")
    payloads = [item[MINICPM_TALKER_REPLAY_KEY] for item in sample_extra_fields]
    return sample_offsets, prompts.offsets().diff(), responses.offsets().diff(), payloads


def _replay_sequences(payloads: list[dict], model_config, device) -> tuple[list, list, list, list]:
    """Materialize and validate the replay payloads' sequences on ``device``.

    Returns:
        ``(texts, codes, starts, ends)``: per-sample thinker text ids, codec frames, and
        the ``[start, end)`` span of the text the talker speaks.

    Raises:
        RuntimeError: If a payload lacks ``text_ids``, ``response_start`` or ``audio_codes``.
        TypeError: If a payload is not a mapping.
        ValueError: If a sequence is empty, the span lies outside its text, or a codec id
            falls outside the vocabulary.
    """
    if any(not isinstance(item, dict) for item in payloads):
        raise TypeError(f"MiniCPM-o talker {MINICPM_TALKER_REPLAY_KEY!r} must be a list of mappings.")
    if any("text_ids" not in item or "audio_codes" not in item or "response_start" not in item for item in payloads):
        raise RuntimeError("MiniCPM-o talker replay payloads must contain text_ids, response_start and audio_codes.")
    texts = [torch.as_tensor(item["text_ids"], dtype=torch.long, device=device).reshape(-1) for item in payloads]
    codes = [torch.as_tensor(item["audio_codes"], dtype=torch.long, device=device).reshape(-1) for item in payloads]
    starts = [int(item["response_start"]) for item in payloads]
    ends = [int(item.get("response_end", t.numel())) for item, t in zip(payloads, texts, strict=True)]
    if any(item.numel() < 1 for item in texts):
        raise ValueError("MiniCPM-o talker replay text sequences must be non-empty.")
    if any(item.numel() < 1 for item in codes):
        raise ValueError("MiniCPM-o talker replay codec sequences must be non-empty.")
    if any(not 0 <= s < e <= t.numel() for s, e, t in zip(starts, ends, texts, strict=True)):
        raise ValueError("MiniCPM-o talker replay response span is outside its text sequence.")
    if any(c.min() < 0 or c.max() >= model_config.hf_config.tts_config.num_audio_tokens for c in codes):
        raise ValueError("MiniCPM-o talker replay codec ids are outside the codec vocabulary.")
    return texts, codes, starts, ends


class MiniCPMOWithTTS:
    """``auto_model_class`` loader: the thinker loader with TTS weights kept.

    Identical to the thinker adapter's ``MiniCPMO`` loader except
    ``config.init_tts`` stays ``True`` so the talker weights load.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        from transformers import AutoModel

        from verl_omni.models.transformers.minicpm_o import (
            patch_minicpm_auto_model_init,
            patch_minicpm_siglip_flash_attn_support,
        )

        trust_remote_code = kwargs.get("trust_remote_code", False)
        config = kwargs.get("config")
        if not trust_remote_code:
            raise ValueError(
                "MiniCPM-o checkpoints define their classes in remote code, so "
                "actor_rollout_ref.model.trust_remote_code must be True."
            )
        # Training-path invariants, set before the remote __init__ reads them.
        if config is not None:
            config.init_tts = True
            config.use_cache = False
            config.stream_input = False
            # Transformers 5.x strips keys with no default from sub-configs
            # (top_p / top_k / repetition_penalty / tts_proj_layer); the remote
            # MiniCPMTTS.__init__ reads them unconditionally, so restore them.
            tts = getattr(config, "tts_config", None)
            if tts is not None:
                for key, value in (
                    ("top_p", 0.85),
                    ("top_k", 25),
                    ("repetition_penalty", 1.05),
                    ("tts_proj_layer", -1),
                ):
                    if not hasattr(tts, key):
                        setattr(tts, key, value)
        # Remote code omits post_init(), which transformers 5 calls before from_pretrained returns.
        patch_minicpm_auto_model_init(pretrained_model_name_or_path, config=config)
        # The remote vision tower declares only the pre-5 FA2 support flag.
        patch_minicpm_siglip_flash_attn_support(pretrained_model_name_or_path, config=config)
        model = AutoModel.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if hasattr(model, "resampler"):
            # Transformers initializes non-persistent buffers it cannot load to zero.
            resampler = model.resampler
            resampler._set_2d_pos_cache(resampler.max_size, device=resampler.pos_embed.device)
        return model


def _minicpm_talker_forward(
    self,
    tts_policy_ids=None,
    attention_mask=None,
    data=None,
    tts_text_ids=None,
    tts_text_lens=None,
    tts_response_starts=None,
    tts_response_ends=None,
    tts_audio_codes=None,
    tts_sample_offsets=None,
    tts_prompt_lens=None,
    tts_response_lens=None,
    **llm_kwargs,
):
    """Two-stage forward: thinker (frozen, no grad) → talker (trainable)."""
    from transformers.modeling_outputs import CausalLMOutputWithPast

    required = (
        tts_policy_ids,
        attention_mask,
        data,
        tts_text_ids,
        tts_text_lens,
        tts_response_starts,
        tts_response_ends,
        tts_audio_codes,
        tts_sample_offsets,
        tts_prompt_lens,
        tts_response_lens,
    )
    missing = [
        name
        for name, value in zip(
            (
                "tts_policy_ids",
                "attention_mask",
                "data",
                "tts_text_ids",
                "tts_text_lens",
                "tts_response_starts",
                "tts_response_ends",
                "tts_audio_codes",
                "tts_sample_offsets",
                "tts_prompt_lens",
                "tts_response_lens",
            ),
            required,
            strict=True,
        )
        if value is None
    ]
    if missing:
        raise RuntimeError(f"MiniCPM talker forward is missing fields: {missing}. present={sorted(llm_kwargs)}")

    # Stage 1: frozen thinker forward over the text sequence. The captured
    # class-level forward is called as a plain function; drop the embed-style
    # inputs the engine passes explicitly (we always need output_hidden_states).
    tts_proj_layer = int(self.config.tts_config.tts_proj_layer)
    for key in ("input_ids", "position_ids", "inputs_embeds", "output_hidden_states"):
        llm_kwargs.pop(key, None)
    with torch.no_grad():
        thinker_outputs = self._talker_original_forward(self, data=data, output_hidden_states=True, **llm_kwargs)
        hidden_states = thinker_outputs.hidden_states[tts_proj_layer]  # [b, text_len, llm_hidden]

    # Stage 2: per-sample response spans and the teacher-forced talker.
    batch_size = tts_prompt_lens.shape[0]
    eval_logger.info("MiniCPM-o talker micro-batch packed {} samples ({} tokens)", batch_size, tts_policy_ids.shape[1])
    text_rows, hidden_rows = [], []
    for index in range(batch_size):
        start = int(tts_response_starts[index])
        end = int(tts_response_ends[index])
        if not 0 <= start < end <= int(tts_text_lens[index]):
            raise ValueError(f"MiniCPM talker replay span is invalid for sample {index}: [{start}, {end}).")
        text_rows.append(tts_text_ids[index, start:end])
        hidden_rows.append(hidden_states[index, start:end, :])

    logits = minicpm_talker_actor_logits(
        self,
        input_ids=tts_policy_ids,
        text_ids=text_rows,
        hidden_states=hidden_rows,
        audio_codes=tts_audio_codes,
        sample_offsets=tts_sample_offsets,
        prompt_lens=tts_prompt_lens,
        response_lens=tts_response_lens,
    )
    return CausalLMOutputWithPast(logits=logits, past_key_values=None)


def _get_input_embeddings(self):
    return self.tts.emb_code[0]


def _set_input_embeddings(self, value):
    self.tts.emb_code[0] = value


@OmniModelBase.register("MiniCPMO", stage="talker")
class MiniCPMTalkerAdapter(OmniModelBase):
    """MiniCPM-o 4.5 talker-stage adapter: train the TTS AR policy."""

    auto_model_class = MiniCPMOWithTTS

    # Module stripping and freezing

    @classmethod
    def get_strip_modules(cls, model_config) -> list[str]:
        """Keep the TTS stage (unlike the thinker adapter, which strips it).

        Only the code2wav renderer is removed, at configure time — it is not
        needed for gradient computation and would waste GPU memory.
        """
        return []

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config) -> list[str]:
        """FSDP ignores the frozen thinker and encoder towers.

        The trainable talker (``tts.*``) is NOT ignored — it is the FSDP unit
        set that receives gradients and optimizer states.
        """
        return ["llm", "vpm", "apm", "resampler"]

    @classmethod
    def configure_model(cls, module, model_config):
        """Load the full model with TTS, freeze the thinker, wrap the forward."""
        from verl_omni.pipelines.minicpm.thinker_training_adapter import (
            _apply_remote_code_patches,
            _keep_rotary_frequencies_dtype,
        )

        # Base load (no stage stripping); remote-code patches already applied by the loader.
        module = super().configure_model(module, model_config)

        # Strip the code2wav renderer (audio_tokenizer): synthesis-only.
        if hasattr(module, "tts") and getattr(module.tts, "audio_tokenizer", None) is not None:
            module.tts.audio_tokenizer = None
            eval_logger.info("Stripped tts.audio_tokenizer (code2wav) for talker training")

        # Freeze the thinker (LLM backbone + vision/audio encoders + resampler).
        trainable = 0
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(name.startswith("tts."))
            trainable += int(parameter.requires_grad)
        eval_logger.info("MiniCPM-o talker adapter enabled {} trainable parameter tensors", trainable)

        # Whole-model dtype casts must not quantize the non-persistent RoPE frequencies.
        _keep_rotary_frequencies_dtype(module)
        # The thinker forward inside the talker stage hits the same remote-code
        # deviations the thinker adapter patches (batched media kernels etc.).
        _apply_remote_code_patches(module)

        # verl calls module(**kwargs); install the two-stage talker forward.
        module._talker_original_forward = module.__class__.forward
        module.forward = types.MethodType(_minicpm_talker_forward, module)
        # The talker's policy vocabulary is the codec table.
        module.get_input_embeddings = types.MethodType(_get_input_embeddings, module)
        module.set_input_embeddings = types.MethodType(_set_input_embeddings, module)
        # Wrap the talker's decoder layers, so each becomes its own FSDP unit.
        module._no_split_modules = ["LlamaDecoderLayer"]
        return module

    # Processor / tokenizer: shared with the thinker stage

    @classmethod
    def configure_processor(cls, model_path: str, model_config) -> Any:
        """Same processor configuration as the thinker stage (prompt parity)."""
        from verl_omni.pipelines.minicpm.thinker_training_adapter import MiniCPMThinkerAdapter

        return MiniCPMThinkerAdapter.configure_processor(model_path, model_config)

    @classmethod
    def configure_tokenizer(cls, model_path: str, model_config) -> Any:
        """Same tokenizer configuration as the thinker stage (answer-tag parity)."""
        from verl_omni.pipelines.minicpm.thinker_training_adapter import MiniCPMThinkerAdapter

        return MiniCPMThinkerAdapter.configure_tokenizer(model_path, model_config)

    # Input preparation

    @classmethod
    def prepare_model_inputs(cls, model_inputs: dict[str, Any], micro_batch, model_config) -> dict[str, Any]:
        """Unpack the replay payload and rebuild the padded thinker input over the packed actor batch.

        The packed batch carries each sample's dummy prompt token followed by
        its codec frames as the response tokens, plus the media tensors; the
        replay payload carries the thinker's full text sequence and the
        response start within it. The thinker input is rebuilt from the replay
        text (padded, with the batch's media), so the frozen forward sees
        exactly the rollout's context.

        Raises:
            RuntimeError: If the micro-batch is not packed, lacks its replay payloads, or
                the payloads' lengths disagree with the packed prompts and responses.
            TypeError: If ``extra_fields`` or a replay payload is not a mapping.
            ValueError: If a replay payload carries an empty sequence, a span
                outside its text, or codec ids outside the vocabulary.
        """
        from verl_omni.pipelines.minicpm.thinker_training_adapter import (
            _apply_media_bounds,
            split_minicpm_forward_kwargs,
        )

        model_inputs = dict(model_inputs)
        # _apply_media_bounds re-derives them from the ids instead of trusting the processor's coordinates.
        model_inputs.pop("image_bound", None)
        model_inputs.pop("audio_bounds", None)
        model_inputs.pop("image_sizes", None)

        device = model_inputs["input_ids"].device
        sample_offsets, prompt_lens, response_lens, payloads = _packed_replay_payloads(micro_batch)
        texts, codes, starts, ends = _replay_sequences(payloads, model_config, device)
        if not torch.equal(sample_offsets.diff(), prompt_lens + response_lens):
            raise RuntimeError("MiniCPM-o talker input_ids do not match the packed prompt and response lengths.")
        if any(prompt_len < 1 for prompt_len in prompt_lens.tolist()):
            raise RuntimeError("MiniCPM-o talker prompts must contain at least one token.")
        if response_lens.tolist() != [c.numel() for c in codes]:
            raise RuntimeError("MiniCPM-o talker replay codec counts do not match the actor response lengths.")

        # The engine's packed policy ids ([dummy prompt, codec frames] per
        # sample) stay the talker's; the padded text sequence and its mask
        # replace what the thinker forward consumes.
        policy_ids = model_inputs["input_ids"]
        batch_size = len(texts)
        max_text_len = max(int(t.numel()) for t in texts)
        text_buffer = torch.zeros((batch_size, max_text_len), dtype=torch.long, device=device)
        text_mask = torch.zeros((batch_size, max_text_len), dtype=torch.long, device=device)
        text_lens = torch.empty(batch_size, dtype=torch.long, device=device)
        for index, text in enumerate(texts):
            text_buffer[index, : text.numel()] = text
            text_mask[index, : text.numel()] = 1
            text_lens[index] = text.numel()

        # The thinker consumes the TEXT sequence; replace the codec-mixed ids.
        model_inputs["input_ids"] = text_buffer
        model_inputs["attention_mask"] = text_mask
        model_inputs["position_ids"] = (
            torch.arange(max_text_len, device=device).long().unsqueeze(0).expand(batch_size, -1)
        )
        data, llm_kwargs = split_minicpm_forward_kwargs(model_inputs)
        _apply_media_bounds(data, model_config)

        return {
            "data": data,
            "tts_policy_ids": policy_ids,
            "tts_sample_offsets": sample_offsets,
            "tts_prompt_lens": prompt_lens,
            "tts_response_lens": response_lens,
            "tts_text_ids": text_buffer,
            "tts_text_lens": text_lens,
            "tts_response_starts": torch.tensor(starts, dtype=torch.long, device=device),
            "tts_response_ends": torch.tensor(ends, dtype=torch.long, device=device),
            "tts_audio_codes": codes,
            **llm_kwargs,
        }
