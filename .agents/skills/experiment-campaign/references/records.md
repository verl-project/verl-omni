# Records

Everything the session knows is in `rounds.tsv`. The other files are derived views, so
a disagreement is resolved by re-rendering, never by editing them.

## `rounds.tsv` (append-only)

Ten columns, one row per event. The header must match this order byte for byte;
the adapter refuses a log written by another schema instead of migrating it.

| Column | Meaning |
|---|---|
| `ts` | ISO 8601 with offset |
| `round` | `c<cycle>-<phase>-<seq>`, e.g. `c01-opt-002` (empty for `phase`/`close` rows) |
| `phase` | `prelude` `enablement` `optimization` `sweep` `close` |
| `event` | `start` · `result` · `verdict` · `phase` · `close` |
| `change` | the one change the round tries (`none` for baseline/sweep) |
| `value` | the measured objective |
| `noise` | the noise floor used for this verdict, when known |
| `verdict` | `baseline` · `keep` · `revert` · `crash` (only on `verdict` rows) |
| `quality` | `ok` · `smoke` · `degraded` |
| `why` | short reason code: `improved`, `within_noise`, `regressed`, `constraint`, `crash_timeout`, `measured`, … |

Round ids: `pre` prelude · `ena` enablement · `opt` optimization · `swp` sweep.
Sequence numbers are per phase per cycle and allocated under the ledger lock, so
`c01-opt-001`, `c01-opt-002` … never collide with another phase or a second writer.

**Ordering enforced by the adapter** (exit 4 otherwise):

- one open round at a time: a new `start` is refused until the current round has a verdict;
- `result` requires a `start`, is recorded once per round, and needs a number unless
  `--quality degraded` says no measurement exists (a crash, a truncated run);
- `verdict` requires a `result`, and is recorded once per round — verdicts are not rewritten,
  so a round whose measurement failed records `result --quality degraded` **then** `verdict crash`;
- `keep`/`baseline` require a measured `value`;
- `phase` moves must follow the phase graph (`references/phases.md`);
- `close` is terminal: nothing else may be appended afterwards.

`append` holds an exclusive lock and `fsync`s the row before returning. That makes the
row durable and keeps writers out of each other's way; it does **not** make the row
transactional. A crash in the middle of `write()` can leave a partial trailing line, and
the next command will then reject the header/length check. Recover by truncating the last
incomplete line (everything after the final newline), then re-run the command that wrote it.

## Round directory

`rounds/<round>/` carries the evidence a reviewer needs without reading the log:

| File | Written by | Content |
|---|---|---|
| `change.yaml` | `start` | phase + the change string |
| `command.txt` | `start` | the exact command that ran (launcher, overrides, timeout) |
| `result.json` | `result` | value, noise, quality, why, evidence pointer, timestamp |
| `verdict.json` | `verdict` | verdict, why, timestamp |
| `notes.md` | you | 3–8 lines: hypothesis, what the numbers said, why keep/revert |
| `artifacts/` | you | logs, profiles, traces — raw evidence, referenced from `result.json` |

## `state.json` (derived)

The anchor comes from the rounds whose phase is `prelude`. A baseline re-measured later
(a drift control during `sweep`) is counted in `anchor.controls` and never moves it —
otherwise every later verdict would be judged against a number that shifted underneath it.

| Field | Meaning |
|---|---|
| `session_id` | from `init --id` |
| `phase` | current phase |
| `cycle` | 1, and +1 per `sweep → optimization` reloop |
| `mission` | `metric`, `direction` (`lower`/`higher`), optional `target` |
| `budget` | `max_rounds`, `per_round_timeout` |
| `anchor` | `value` (median of the **prelude** baseline rounds), `sd`, `measurements`, `rounds`, `controls` |
| `noise_floor` | `max(1 % of the anchor, 2 × sd)` — fixed by the baseline phase, so a later verdict is judged against the same number |
| `best` | best **optimization** kept value (the anchor if nothing was kept) |
| `target_reached` | whether `best` meets `mission.target` in the mission direction |
| `stack` | **optimization** keeps only, in order: `{round, change, value}`. A sweep keep is validation evidence about another workload and never enters the stack |
| `rounds` / `crashes` | decided rounds and crashes |
| `current` | the open round id, or empty |
| `next_action` | `measure_baseline` · `finish_round` · `run_round` · `close` · `done` |
| `stop` | `{reason, detail}` once closed |

`next_action` is the first true row of: closed → `done`; a round is open →
`finish_round`; budget spent → `close`; phase is `prelude`/`enablement` without an anchor
→ `measure_baseline`; target reached → `close`; otherwise `run_round`.

**Known limitation (deferred):** `mission` and `budget` are session *inputs*, and they live
in `state.json` + `manifest.json`, not in the ledger — the ledger only records rounds. So
`state.json` is derived for the round history but authoritative for the mission; deleting it
without the manifest loses the direction. Persisting the mission in the ledger (an `init`
event) is a schema change, deliberately deferred.

## `session_breakdown.json` (derived, for downstream tools)

```json
{
  "schema_version": "verl-omni.session_breakdown.v1",
  "session_id": "…",
  "phases": {"order": ["prelude", "enablement", "optimization", "sweep", "close"],
             "entered": ["prelude", "optimization"],
             "current": "close", "cycles": 1},
  "outcome": {"baseline": 166.5, "baseline_sd": 1.45, "noise_floor": 2.9,
              "final": 155.9, "target_reached": false, "rounds": 3, "crashes": 0,
              "stop": {"reason": "budget", "detail": "…"}},
  "rounds": [{"round": "c01-opt-002", "phase": "optimization", "change": "max_num_seqs=128",
              "value": "155.9", "verdict": "keep", "why": "improved"}]
}
```

The schema version is part of the contract: add fields, do not repurpose them.

## `kb/` — what survives the session

`kb/` is meant to outlive the session, so point it at a shared directory:
`init --kb _kb` symlinks (relative paths are anchored at the directory holding the sessions) `kb/` to `sessions/_kb/`, and every session in that tree reads
and writes the same recipes and lessons. Without `--kb`, `kb/` is private to the session
and a later session will not see it — copy or symlink it if you want the lessons to carry.

- `recipes.jsonl`, one JSON object per line: the winning stack, the workload, the
  measured numbers, and the session id. This is what a later session warm-starts from.
- `lessons.md`, short bullets: what failed and **why**. A rejected idea with a reason is
  worth more than a winning number, because it stops the next session repeating it.

Both are read at `prelude` (so the first hypothesis starts from known ground) and
written at `close`. Keep entries short and numeric; a lesson without a number is a mood.

## Exit codes

`0` ok · `1` usage (missing `--dir`, existing session, bad mission, argparse errors) · `2` header drift ·
`3` invalid field (unknown event/verdict/quality, non-numeric value, tab in a field) ·
`4` refused by ordering (result before start, second verdict, illegal phase move,
anything after `close`).
