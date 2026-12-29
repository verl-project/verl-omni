---
name: run-cpu-tests
description: How to write and run verl-omni CPU tests (test_*_on_cpu.py) that exercise adapters, rewards, and configs without a GPU or model weights. Use when adding tests, reproducing a failure locally, or producing the test evidence a PR body requires.
---

# Run & Write CPU Tests

`docs/contributing/testing_guide.md` is authoritative for the layer hierarchy, the
`*_on_cpu.py` naming rule, placement, coverage, quality/runtime budget, the local
`pytest` invocations, and the steps for adding a test; see
[testing.md](../../rules/testing.md) for path-scoped gates and invariants. Follow
both. This skill adds operational idioms and CI deltas they leave to the reader.

## What CI does that the guide's local commands don't

- The CPU job exports `TORCH_COMPILE_DISABLE=1` and `TORCHINDUCTOR_DISABLE=1`
  (`.github/workflows/cpu_unit_tests.yml`). Set both locally when reproducing a
  failure that only CI sees.
- On pull requests the job triggers on `types: [labeled]` **and only when a label
  name contains `ci`** — a green checks page on an unlabelled PR means the tests never ran. The
  label is single-use: `drop-ci-labels.yml` removes every label whose name contains
  `ci` on every `synchronize`, so a new push does **not** re-run the job until you
  re-add a label whose name contains `ci`.
- `tests/special_sanity/` runs as its own job (sanity) and the CPU unit job ignores the
  whole directory (`--ignore=tests/special_sanity`): CI-infrastructure tests live there
  even when suffixed `*_on_cpu.py` (see the guide's Placement / CI-Test Tier sections).
  A failing `tests/special_sanity/*_on_cpu.py` belongs to sanity, not the unit job.

## Idioms the guide leaves to the reader

**Configs** — construct normally:

```python
cfg = DiffusionLossConfig(loss_mode="flow_dppo")
```

Bypass `__init__` only when `__post_init__` does I/O (loading tokenizers, resolving
paths), as `DiffusionModelConfig` does:

```python
cfg = object.__new__(DiffusionModelConfig)
object.__setattr__(cfg, "architecture", "QwenImagePipeline")
object.__setattr__(cfg, "algorithm", "dpo")
```

`object.__setattr__` is needed because `BaseConfig` gates assignment through
`_mutable_fields`, not because the dataclass is frozen
([config.md](../../rules/config.md)). Reaching for this where plain construction
works is a review comment.

**Hydra config and recipe checks** — compose YAML in-process instead of spawning
`subprocess`/`Popen`/`bash` cold-start Python processes in `*_on_cpu.py` (never
stack `@pytest.mark.parametrize` on subprocesses; reserve rare non-parametrized
subprocesses strictly for CLI entrypoints or import isolation):

```python
from hydra import compose, initialize_config_dir

with initialize_config_dir(config_dir=str(config_dir), version_base=None):
    cfg = compose(config_name="...", overrides=[...])
```

**Mocks, fixtures, and assertions** — mock external boundaries (model weights,
I/O, services) and assert observable contract behavior rather than mock-to-mock
wiring. Extend an existing `test_*_on_cpu.py` with representative/pairwise
`@pytest.mark.parametrize` cases and module-scoped read-only tiny fixtures instead
of rebuilding synthetic models per test (full anti-bloat rules:
[testing.md](../../rules/testing.md)). `TensorDict` batches usually carry metadata,
not pixels (`TensorDict({}, batch_size=2)` plus the fields under test). Use
`torch.testing.assert_close(a, b, rtol=..., atol=...)` for tensors and
`pytest.approx` for scalars — never `.equal()` on floats.

## Before opening a PR

Check per-test latency on touched files with `--durations=10` against the `< 0.5 s`
target and `> 3 s` refactor-or-justify threshold ([testing.md](../../rules/testing.md)):

```bash
pytest -s -x --asyncio-mode=auto --durations=10 tests/path/to/test_file_on_cpu.py
```

Paste the command **and its output** into the PR body (mandatory —
[commit-and-pr](../commit-and-pr/SKILL.md)), then run `pre-commit run --all-files`.

<!--
MAINTAINER GUIDE — keep this to the delta over docs/contributing/testing_guide.md.
Update when cpu_unit_tests.yml changes its env or label gate, when the config/Hydra
test idioms change, or when testing_guide.md's runtime budget changes.
-->
