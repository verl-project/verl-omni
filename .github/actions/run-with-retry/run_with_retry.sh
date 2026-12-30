#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

max_attempts="${RETRY_MAX_ATTEMPTS:-3}"
delay="${RETRY_DELAY_SECONDS:-15}"
if ! [[ "${max_attempts}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid RETRY_MAX_ATTEMPTS=${max_attempts} (expected positive integer)" >&2
  exit 2
fi
if ! [[ "${delay}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "Invalid RETRY_DELAY_SECONDS=${delay} (expected non-negative decimal integer)" >&2
  exit 2
fi

attempt=1
status=0
while true; do
  if "$@"; then
    exit 0
  else
    status=$?
  fi
  if (( attempt >= max_attempts )); then
    exit "${status}"
  fi
  echo "::warning::Command failed (exit ${status}, attempt ${attempt}/${max_attempts}); retrying in ${delay}s..." >&2
  sleep "${delay}"
  attempt=$((attempt + 1))
  delay=$((delay * 2))
done
