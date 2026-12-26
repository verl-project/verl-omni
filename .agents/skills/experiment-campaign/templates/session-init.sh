#!/usr/bin/env bash
# From nothing to a closed session in six commands. Set the variables below, then run.
# The adapter lives at <skill>/adapters/session.py; the session directory is ./sessions/$ID.
# Every round records a result and a verdict even when the run fails: an open round blocks
# the next one, and an unrecorded failure is worse than a recorded crash.
set -uo pipefail

SESSION_TOOL="${SESSION_TOOL:-python3 /path/to/.agents/skills/experiment-campaign/adapters/session.py}"
ID="${ID:-20261121-qwen3omni-step-time}"
DIR="${DIR:-./sessions/$ID}"
KB="${KB:-_kb}"                                        # shared, so lessons outlive the session
LAUNCHER="${LAUNCHER:-bash /path/to/your_launcher.sh}"
EXTRACT="${EXTRACT:-bash /path/to/extract_metrics.sh}"   # prints one number on stdout
CAP="${CAP:-40m}"                                        # upper bound, not a duration
MISSION="${MISSION:-metric=timing_s/step,direction=lower,target=150}"
MAX_ROUNDS="${MAX_ROUNDS:-12}"

NUMBER='^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$'

round_id() { python3 -c 'import json,sys; print(json.load(sys.stdin)["round"])'; }
next_action() { python3 -c "import json; print(json.load(open('$DIR/state.json'))['next_action'])"; }

$SESSION_TOOL init --dir "$DIR" --id "$ID" \
    --mission "$MISSION" \
    --max-rounds "$MAX_ROUNDS" --round-timeout "$CAP" \
    --kb "$KB" \
    --launcher "$LAUNCHER" --extractor "$EXTRACT" || exit 1

# Run one round and ledger what happened, whatever happened. Extra args go to the launcher.
run_round() {  # run_round <round> <label> [launcher args...]
    local round="$1" label="$2" log value rc
    shift 2
    log="$DIR/rounds/$round/artifacts/run.log"
    timeout "$CAP" $LAUNCHER "$@" > "$log" 2>&1
    rc=$?
    value=$($EXTRACT "$log" 2>/dev/null || true)
    if [ "$rc" -ne 0 ] || ! [[ "$value" =~ $NUMBER ]]; then
        $SESSION_TOOL result  --dir "$DIR" --round "$round" --quality degraded \
            --why "crash_rc$rc" --evidence "rounds/$round/artifacts/run.log"
        $SESSION_TOOL verdict --dir "$DIR" --round "$round" --verdict crash \
            --why "crash_rc$rc" --notes "$label: no judgeable number (rc=$rc, value='${value}')"
        echo "  $round -> crash (rc=$rc); see $log"
        return 1
    fi
    $SESSION_TOOL result --dir "$DIR" --round "$round" --value "$value" \
        --why measured --evidence "rounds/$round/artifacts/run.log"
    echo "  $round -> $value"
    return 0
}

# Stop launching once the ledger says the budget is gone.
maybe_stop() {
    if [ "$(next_action)" = "close" ]; then
        $SESSION_TOOL close --dir "$DIR" --reason budget --detail "budget of $MAX_ROUNDS rounds spent"
        exit 0
    fi
}

# 2. PRELUDE: anchor the baseline twice or three times (one round each).
for repeat in 1 2 3; do
    maybe_stop
    round=$($SESSION_TOOL start --dir "$DIR" --phase prelude --change none \
        --command "timeout $CAP $LAUNCHER" | round_id) || break
    if run_round "$round" "baseline repeat $repeat"; then
        $SESSION_TOOL verdict --dir "$DIR" --round "$round" --verdict baseline \
            --why measured --notes "baseline repeat $repeat" >/dev/null
    fi
done

# 3. OPTIMIZATION: one change per round; the verdict follows the number, never a guess.
maybe_stop
CHANGE="actor_rollout_ref.rollout.max_num_seqs=128"
round=$($SESSION_TOOL start --dir "$DIR" --phase optimization --change "$CHANGE" \
    --command "timeout $CAP $LAUNCHER $CHANGE" | round_id) || exit 1
if ! run_round "$round" "candidate $CHANGE" "$CHANGE"; then
    exit 0   # the round is already recorded as a crash; the session stays consistent
fi
VERDICT=$(python3 - "$DIR" "$round" <<'PY'
import json, sys
state = json.load(open(f"{sys.argv[1]}/state.json"))
measured = json.load(open(f"{sys.argv[1]}/rounds/{sys.argv[2]}/result.json"))["value"]
anchor, floor = state["anchor"]["value"], state["noise_floor"]
lower = state["mission"]["direction"] == "lower"
if measured is None or anchor is None:
    print("revert no_number")
elif (lower and measured < anchor - floor) or (not lower and measured > anchor + floor):
    print("keep improved")
elif abs(measured - anchor) <= floor:
    print("revert within_noise")
else:
    print("revert regressed")
PY
)
set -- $VERDICT
$SESSION_TOOL verdict --dir "$DIR" --round "$round" --verdict "$1" --why "$2" \
    --notes "measured $CHANGE; verdict follows the floor" >/dev/null
echo "  $round -> $1 ($2)"
# A revert only records the decision: put the last kept state back before the next round.
if [ "$1" = "revert" ]; then echo "  restore the last kept code/config before the next round"; fi

# 4. …more optimization rounds and a sweep, then close with the actual stop condition.
DECIDED=$(python3 -c "import json; print(json.load(open('$DIR/state.json'))['rounds'])")
$SESSION_TOOL close --dir "$DIR" --reason budget --detail "$DECIDED of $MAX_ROUNDS rounds used"
