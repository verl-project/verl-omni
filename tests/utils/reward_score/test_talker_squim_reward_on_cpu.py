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
"""CPU tests for the EOS-conditioned SQUIM talker reward."""

import pytest
import torch

pytest.importorskip("torchaudio")

import verl_omni.utils.reward_score.talker_squim_reward as reward_module
from verl_omni.utils.reward_score.talker_squim_reward import compute_score

# A deterministic non-silent waveform: pure silence short-circuits to the
# floor score before the (stubbed) model runs.
_WAVE = [0.1] * 16_000


class _StubModel(torch.nn.Module):
    """Deterministic stand-in for the torchaudio SQUIM objective bundle."""

    def __init__(self, stoi: float, pesq: float, sisdr: float):
        super().__init__()
        self.stoi, self.pesq, self.sisdr = stoi, pesq, sisdr

    def forward(self, waveform):
        return (
            torch.tensor([self.stoi]),
            torch.tensor([self.pesq]),
            torch.tensor([self.sisdr]),
        )


@pytest.fixture()
def stub_squim(monkeypatch):
    """Patch the merged scorer's cached single-shot scorer with a stub model."""

    def install(stoi: float, pesq: float, sisdr: float) -> _StubModel:
        import verl_omni.utils.reward_score.scorers.squim as squim_module

        model = _StubModel(stoi, pesq, sisdr)
        scorer = squim_module.SQUIMScorer.__new__(squim_module.SQUIMScorer)
        scorer.weights = squim_module._validate_weights(None)
        scorer.model = model
        scorer.device = torch.device("cpu")
        monkeypatch.setattr(squim_module, "_single_shot_scorer", lambda device: scorer)
        return model

    return install


def _extra_info(*, ended: bool) -> dict:
    return {
        "talker_ended_on_stop": ended,
        "audio": torch.tensor(_WAVE),
        "audio_sample_rate": 16_000,
    }


def test_an_ended_response_scores_the_raw_squim(stub_squim):
    from verl_omni.utils.reward_score.scorers.squim import _ranges

    pesq_top = _ranges()["pesq"][1]  # the wideband bound is not exactly 4.5
    stub_squim(stoi=1.0, pesq=pesq_top, sisdr=30.0)

    result = compute_score("tts", "10 11 6561", extra_info=_extra_info(ended=True))

    assert result["score"] == pytest.approx(1.0)  # every metric at its range top
    assert result["talker_ended_on_stop"] == 1.0
    assert result["squim_stoi"] == pytest.approx(1.0)


def test_a_truncated_response_is_penalized(stub_squim):
    from verl_omni.utils.reward_score.scorers.squim import _ranges

    pesq_top = _ranges()["pesq"][1]
    stub_squim(stoi=1.0, pesq=pesq_top, sisdr=30.0)

    result = compute_score("tts", "10 11 12", extra_info=_extra_info(ended=False), truncation_penalty=0.5)

    assert result["score"] == pytest.approx(0.5)
    assert result["talker_ended_on_stop"] == 0.0
    assert result["squim_stoi"] == pytest.approx(1.0)  # the raw quality is reported unpenalized


def test_the_penalty_separator_between_complete_and_truncated(stub_squim):
    """The offline separation property: every truncated score under every complete one.

    A complete response at the floor of measured quality (0.694) must stay
    above a truncated one at the measured ceiling (0.882) under the default
    penalty, and the scorer multiplies whatever the metrics say — it does
    not clamp or reshape the underlying quality.
    """
    stub_squim(stoi=0.7, pesq=2.5, sisdr=15.0)
    complete = compute_score("tts", "6561", extra_info=_extra_info(ended=True))["score"]
    stub_squim(stoi=0.95, pesq=4.4, sisdr=28.0)
    truncated = compute_score("tts", "1", extra_info=_extra_info(ended=False))["score"]

    assert complete > truncated


@pytest.mark.parametrize("penalty", [-0.1, 1.5, float("nan")])
def test_an_out_of_range_penalty_is_rejected(stub_squim, penalty):
    stub_squim(stoi=1.0, pesq=4.6, sisdr=30.0)

    with pytest.raises(ValueError, match="truncation_penalty"):
        compute_score("tts", "6561", extra_info=_extra_info(ended=True), truncation_penalty=penalty)


def test_a_missing_completion_flag_fails_closed(stub_squim):
    stub_squim(stoi=1.0, pesq=4.6, sisdr=30.0)

    with pytest.raises(KeyError, match="talker_ended_on_stop"):
        compute_score("tts", "6561", extra_info={"audio": torch.tensor(_WAVE), "audio_sample_rate": 16_000})


def test_a_missing_waveform_fails_closed():
    with pytest.raises(KeyError, match="audio"):
        compute_score("tts", "6561", extra_info={"talker_ended_on_stop": True, "audio_sample_rate": 16_000})


def test_the_reward_module_reexports_no_stale_names():
    assert reward_module.__all__ == ["compute_score"]
