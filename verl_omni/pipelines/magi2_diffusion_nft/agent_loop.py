from typing import Any

from tokenizers import Regex, pre_tokenizers
from verl.experimental.agent_loop.agent_loop import register

from verl_omni.agent_loop.utils import messages_to_text
from verl_omni.pipelines.ltx2_flow_grpo.agent_loop import LTX2DiffusionSingleTurnAgentLoop


@register("magi2_diffusion_nft_single_turn_agent")
class Magi2DiffusionNFTAgentLoop(LTX2DiffusionSingleTurnAgentLoop):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("MAGI-2 requires a fast tokenizer with a backend tokenizer.")

        cjk_split = pre_tokenizers.Split(
            pattern=Regex(
                r"([\u1100-\u11ff\u2e80-\ua4cf\uA840-\uD7AF"
                r"\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
            ),
            behavior="isolated",
        )
        if not getattr(self.tokenizer, "_magi2_cjk_split_applied", False):
            backend.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, backend.pre_tokenizer])
            self.tokenizer._magi2_cjk_split_applied = True

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        if kwargs.get("raw_negative_prompt") is not None:
            raise ValueError("MAGI-2 uses its native negative prompt and does not support raw_negative_prompt.")

        raw_prompt = messages_to_text(kwargs["raw_prompt"])
        if not raw_prompt:
            raise ValueError("MAGI-2 requires a non-empty text prompt.")

        sampling_params = {**sampling_params, "magi2_raw_prompt": raw_prompt}
        return await super().run(sampling_params, **kwargs)
