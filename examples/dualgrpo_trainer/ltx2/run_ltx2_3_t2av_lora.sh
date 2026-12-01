#!/usr/bin/env bash
# LTX-2.3 text-to-audio-video LoRA DualGRPO. Gemma and the transformer both train.
LTX_TASK=t2av
LTX_FREEZE_DIFFUSION=false
source "$(dirname "$(readlink -f "$0")")/_launch_v0.sh"
