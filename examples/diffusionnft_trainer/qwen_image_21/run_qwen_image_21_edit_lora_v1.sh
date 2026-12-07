#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN21_EDIT_MODE=1 exec bash "$script_dir/run_qwen_image_21_ocr_lora_v1.sh" "$@"
