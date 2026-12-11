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
"""Native Qwen3-Omni Talker rollout and replay for codec-0 and EOS."""

import torch


def incremental_codec0_logits(talker, prefix, trailing, pad, frames, residual_embeddings):
    """Use the sampler's prefill and one-token forward shapes for teacher forcing."""
    cache = None
    inputs = prefix
    logits = []
    for index in range(len(frames) + 1):
        output = talker.model(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        logits.append(talker.codec_head(output.last_hidden_state[:, -1])[0])
        if index < len(frames):
            frame = frames[index : index + 1]
            pieces = [talker.get_input_embeddings()(frame[:, :1])]
            pieces.extend(layer(frame[:, j + 1 : j + 2]) for j, layer in enumerate(residual_embeddings))
            inputs = torch.stack(pieces, dim=1).sum(dim=1)
            inputs = inputs + (trailing[:, index : index + 1] if index < trailing.shape[1] else pad)
    return torch.stack(logits)


def configure_codec0_policy(talker):
    """Freeze conditioning projections and the residual predictor before wrapping."""
    for name, parameter in talker.named_parameters():
        parameter.requires_grad_(name.startswith(("model.", "codec_head.")))


def codec0_forward(talker, prefix, trailing, pad, codes, *, terminal_eos, min_codec0_tokens=0, incremental=False):
    """Teacher-force codec-0 actions with recorded residual codes as conditioning.

    The caller constructs the native conditioning tensors, preserving any
    trainable prefix embeddings in the graph. This function does not define a
    rollout payload or implement Thinker conditioning extraction.
    """
    if type(terminal_eos) is not bool:
        raise ValueError("terminal_eos must explicitly distinguish EOS from truncation")
    if prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.shape[1] < 1:
        raise ValueError("Expected one nonempty conditioning prefix")
    width = prefix.shape[-1]
    if trailing.ndim != 3 or trailing.shape[0] != 1 or trailing.shape[-1] != width:
        raise ValueError("Invalid trailing conditioning")
    if pad.shape != (1, 1, width):
        raise ValueError("Invalid padding embedding")
    for tensor in (prefix, trailing, pad):
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError("Conditioning must be finite floating point")
        if tensor.device != prefix.device or tensor.dtype != prefix.dtype:
            raise ValueError("Conditioning device and dtype must agree")
    config = talker.config
    groups = config.num_code_groups
    vocab = config.code_predictor_config.vocab_size
    if codes.ndim != 2 or codes.shape[1] != groups or codes.dtype != torch.long:
        raise ValueError("Expected int64 frames by codebooks")
    if codes.device != prefix.device or bool(((codes < 0) | (codes >= vocab)).any()):
        raise ValueError("Invalid codec IDs or device")
    if not len(codes) and not terminal_eos:
        raise ValueError("Empty trajectory requires natural EOS")
    if min_codec0_tokens < 0 or (terminal_eos and len(codes) < min_codec0_tokens):
        raise ValueError("EOS is outside the minimum codec-0 token budget")
    residual_embeddings = talker.code_predictor.get_input_embeddings()
    if len(residual_embeddings) != groups - 1:
        raise ValueError("Residual embedding count does not match checkpoint config")
    if any(p.requires_grad for p in talker.code_predictor.parameters()):
        raise ValueError("The residual predictor must be frozen for codec-0 training")
    labels = codes[:, 0]
    if terminal_eos:
        labels = torch.cat((labels, codes.new_tensor([config.codec_eos_token_id])))

    # One frame is consumed only to predict the next action; never score residual IDs.
    consumed = len(labels) - 1
    frames = codes[:consumed]
    if incremental:
        logits = incremental_codec0_logits(talker, prefix, trailing, pad, frames, residual_embeddings)
    else:
        inputs = prefix
        if consumed:
            pieces = [talker.get_input_embeddings()(frames[:, 0])[None]]
            pieces.extend(layer(frames[:, i + 1])[None] for i, layer in enumerate(residual_embeddings))
            frame_embeddings = torch.stack(pieces, dim=1).sum(dim=1)
            text = torch.cat(
                (trailing[:, :consumed], pad.expand(1, max(0, consumed - trailing.shape[1]), width)),
                dim=1,
            )
            inputs = torch.cat((prefix, frame_embeddings + text), dim=1)
        output = talker.model(inputs_embeds=inputs, use_cache=False)
        logits = talker.codec_head(output.last_hidden_state[:, prefix.shape[1] - 1 :])[0]
    eos = config.codec_eos_token_id
    if not 0 < vocab <= logits.shape[-1] or not vocab <= eos < logits.shape[-1]:
        raise ValueError("Invalid checkpoint codec vocabulary/EOS")
    allow_eos = torch.arange(len(labels), device=logits.device)[:, None] >= min_codec0_tokens
    tokens = torch.arange(logits.shape[-1], device=logits.device)
    support = (tokens < vocab) | ((tokens == eos) & allow_eos)
    return logits.masked_fill(~support, -torch.inf), labels


def mask_first_logits(logits, *, codebook_vocab, eos, allow_eos=True):
    """Restrict a sampling step to valid codec-0 IDs and optional EOS."""
    if not 0 < codebook_vocab < logits.shape[-1] or not codebook_vocab <= eos < logits.shape[-1]:
        raise ValueError("Invalid codec support")
    tokens = torch.arange(logits.shape[-1], device=logits.device)
    valid = (tokens < codebook_vocab) | ((tokens == eos) & allow_eos)
    return logits.masked_fill(~valid, -torch.inf)


@torch.no_grad()
def sample(talker, prefix, trailing, pad, max_frames, seed, greedy, *, residual_seed=None, min_codec0_tokens=0):
    """Sample frame actions and retain all codebooks for replay."""
    if not 0 <= min_codec0_tokens <= max_frames:
        raise ValueError("Minimum codec-0 tokens must be within the rollout frame budget")
    if residual_seed is None:
        torch.manual_seed(seed)
        codec_generator = residual_generator = None
    else:
        codec_generator = torch.Generator(device=prefix.device).manual_seed(seed)
        residual_generator = torch.Generator(device=prefix.device).manual_seed(residual_seed)
    cache = None
    inputs = prefix
    frames = []
    raw = []
    chosen = []
    eos = False
    for t in range(max_frames):
        output = talker.model(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        hidden = output.last_hidden_state[:, -1:]
        logits = mask_first_logits(
            talker.codec_head(hidden[:, 0]),
            codebook_vocab=talker.config.code_predictor_config.vocab_size,
            eos=talker.config.codec_eos_token_id,
            allow_eos=t >= min_codec0_tokens,
        )
        token = (
            logits.argmax(-1)
            if greedy
            else torch.multinomial(logits.float().softmax(-1), 1, generator=codec_generator).squeeze(-1)
        )
        raw.append(logits[0].cpu())
        chosen.append(token.item())
        if token.item() == talker.config.codec_eos_token_id:
            eos = True
            break
        codes = [token]
        subcache = None
        subinput = torch.cat((hidden, talker.get_input_embeddings()(token[:, None])), dim=1)
        for j, head in enumerate(talker.code_predictor.lm_head):
            residual = talker.code_predictor.model(inputs_embeds=subinput, past_key_values=subcache, use_cache=True)
            subcache = residual.past_key_values
            logits = head(residual.last_hidden_state[:, -1])
            token = (
                logits.argmax(-1)
                if greedy
                else torch.multinomial(logits.float().softmax(-1), 1, generator=residual_generator).squeeze(-1)
            )
            raw.append(
                torch.nn.functional.pad(logits[0], (0, talker.vocab_size - logits.shape[-1]), value=-torch.inf).cpu()
            )
            chosen.append(token.item())
            codes.append(token)
            subinput = talker.code_predictor.get_input_embeddings()[j](token[:, None])
        frame = torch.stack(codes, dim=1)
        frames.append(frame[0])
        codec = [talker.get_input_embeddings()(frame[:, :1])]
        codec.extend(
            layer(frame[:, j + 1 : j + 2]) for j, layer in enumerate(talker.code_predictor.get_input_embeddings())
        )
        inputs = torch.stack(codec, dim=1).sum(dim=1)
        inputs = inputs + (trailing[:, t : t + 1] if t < trailing.shape[1] else pad)
    return (
        (
            torch.stack(frames)
            if frames
            else torch.empty((0, talker.config.num_code_groups), dtype=torch.long, device=prefix.device)
        ),
        torch.stack(raw),
        torch.tensor(chosen),
        eos,
    )
