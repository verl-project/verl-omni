#!/usr/bin/env bash

# Switch the launcher's defaults when the caller uses a legacy Hydra key. Keep
# caller arguments intact so Hydra still interprets their operators and values.
apply_legacy_reward_overrides() {
    local override key index grouped_legacy
    for override in "$@"; do
        key=${override%%=*}
        key=${key#++}
        key=${key#+}
        key=${key#"~"}
        case "$key" in
            reward.reward_functions|reward.reward_functions.*)
                ;;
            reward)
                [[ "$override" == *=* && "$override" != "~"* ]] || continue
                grouped_legacy=$(python3 - "$override" <<'PY'
import sys

from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import ChoiceSweep

value = OverridesParser.create().parse_overrides(sys.argv[1:])[0].value()
if isinstance(value, ChoiceSweep):
    choices = value.list
    legacy = all(isinstance(choice, dict) and choice.get("scorers") is None for choice in choices) and any(
        "reward_functions" in choice for choice in choices
    )
else:
    legacy = isinstance(value, dict) and "reward_functions" in value
print(legacy)
PY
                ) || return
                [[ "$grouped_legacy" == True ]] || continue
                ;;
            *)
                continue
                ;;
        esac

        for index in "${!reward_scorer_args[@]}"; do
            override=${reward_scorer_args[index]}
            key=${override%%=*}
            key=${key/+reward.scorers./+reward.reward_functions.}
            key=${key/.kwargs./.}
            reward_scorer_args[index]="${key}=${override#*=}"
        done
        if [[ "${legacy_reward_placeholder:-1}" == 1 ]]; then
            reward_scorer_args+=(
                reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi
                reward.custom_reward_function.name=_multi_reward_placeholder
            )
        fi
        return
    done
}
