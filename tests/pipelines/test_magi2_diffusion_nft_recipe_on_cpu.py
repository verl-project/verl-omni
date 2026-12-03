import shlex
from pathlib import Path

from hydra import compose, initialize_config_dir


def test_magi2_launcher_hydra_config_composes():
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "examples/diffusionnft_trainer/magi2/run_magi2_diffusion_nft_v1.sh"
    config_dir = repo_root / "verl_omni/trainer/config"

    script = launcher.read_text(encoding="utf-8")
    command = script.split("python3 -m verl_omni.trainer.main_diffusion_v1", 1)[1]
    command = command.split('    "$@"', 1)[0].replace("\\\n", " ")

    overrides = shlex.split(command)
    replacements = {
        "$TRAIN_FILE": "/tmp/train.parquet",
        "$VAL_FILE": "/tmp/val.parquet",
        "$MODEL_PATH": "/tmp/magi2",
        "$LORA_RANK": "16",
        "$LORA_ALPHA": "32",
        "$ROLLOUT_N": "4",
        "$IMAGEBIND_MODEL_PATH": "/tmp/imagebind",
        "$IMAGEBIND_BUNDLE_INDEX": "0",
    }
    overrides = [
        next(
            (value.replace(source, replacement) for source, replacement in replacements.items() if source in value),
            value,
        )
        for value in overrides
    ]

    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="diffusion_trainer", overrides=overrides)

    assert cfg.actor_rollout_ref.model.architecture == "Magi2PreviewTransformer"
    assert cfg.actor_rollout_ref.model.tokenizer_path == "/tmp/magi2/text_encoder"
    assert cfg.actor_rollout_ref.model.fsdp_layer_prefixes == ["block.layers."]
    assert cfg.actor_rollout_ref.model.algorithm == "magi2_diffusion_nft"
    assert cfg.actor_rollout_ref.model.target_modules == []
    assert len(cfg.actor_rollout_ref.model.target_parameters) == 11
    assert cfg.actor_rollout_ref.actor.strategy == "fsdp2"
    assert cfg.actor_rollout_ref.actor.fsdp_config.model_dtype == "bfloat16"
    assert cfg.actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap == [
        "Magi2TransformerLayer"
    ]
    assert cfg.actor_rollout_ref.actor.diffusion_loss.loss_mode == "magi2_diffusion_nft"
    assert cfg.actor_rollout_ref.rollout.name == "vllm_omni"
    assert cfg.actor_rollout_ref.rollout.rollout_adapter == "old"
    assert cfg.algorithm.trainer_type == "direct_preference"
    assert cfg.trainer.use_v1 is True
    assert cfg.trainer.v1.trainer_mode == "sync"
    assert cfg.reward.models.imagebind.placement.devices == [0]
    assert cfg.reward.reward_functions.imagebind.mode == "audio_video"
    assert cfg.reward.reward_manager.name == "MultiVisualRewardManager"
