#!/usr/bin/env bash
# LTX-2.3 AR-only DualGRPO. Rollout still samples video; only Gemma is updated.
LTX_TASK=t2av
LTX_FREEZE_DIFFUSION=true
source "$(dirname "$(readlink -f "$0")")/_launch_v0.sh"
