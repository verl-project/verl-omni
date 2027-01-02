# Contributing to verl-omni

Thank you for considering a contribution to verl-omni! We welcome contributions of any kind - bug fixes, enhancements, documentation improvements, or even just feedback. Whether you're an experienced developer or this is your first open-source project, your help is invaluable.

Your support can take many forms:

- Report issues or unexpected behaviors.
- Suggest or implement new features.
- Improve or expand documentation.
- Review pull requests and assist other contributors.
- Spread the word: share verl-omni in blog posts, social media, or give the repo a ⭐.

## Finding Issues to Contribute

Looking for ways to dive in? Check out these issues:

- [Good first issues](https://github.com/verl-project/verl-omni/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
- [Call for contribution](https://github.com/verl-project/verl-omni/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22call%20for%20contribution%22)

Furthermore, you can learn the development plan and roadmap via the [RFC: Multi-modal Generation RL 2026Q2 Roadmap](https://github.com/verl-project/verl/issues/5755) and the [Q4 Road Map](https://github.com/verl-project/verl-omni/issues/700).

## Developing

For the full dependency setup, see the [installation doc](docs/start/install.md).

## Code Linting and Formatting

We rely on pre-commit to keep our code consistent. To set it up:

```bash
pip install pre-commit
pre-commit install
# for staged changes
pre-commit run
# for all files in the repo
pre-commit run --all-files
# run a specific hook with pre-commit
# pre-commit run --all-files --show-diff-on-failure --color=always <hook-id>
pre-commit run --all-files --show-diff-on-failure --color=always ruff
```

Pull requests labeled `ready-for-ci` or a targeted GPU/NPU smoke label run the
`Lint` reusable workflow (`pr-lint.yml`: Ruff lint/format, sanity hooks,
CI-policy enforcement, and incremental `check-pr-lint`) once inside `pr-ci.yml`,
followed by matching `cpu_unit_tests`, before allocating GPU or NPU smoke runners. Stage your changes and run
`uvx pre-commit run check-pr-lint` locally;
see [PR Lint Checks](docs/contributing/pr_lint_checks.md) for the rule catalog,
baseline semantics, and checker regression command.

The test workflows start only after a maintainer applies a CI label such as
`ready-for-ci`; see [CI/CD Layers](docs/contributing/ci_cd.md) for the rule.

The `check_pr_format` workflow checks the PR title and description automatically
on every open pull request on open, push, reopen, edit, or draft-state change.
Keep every section and checklist item of the PR template (write `N/A` where a
non-checklist section does not apply), and check every box and fill in every
`...` placeholder before marking the PR ready for review.

## Testing

Our test suites run on GitHub Actions. Check these [workflows](https://github.com/verl-project/verl-omni/tree/main/.github/workflows) for details.

### Adding CI tests

If possible, please add CI test(s) for your new feature:

1. CPU unit tests: add `tests/<module>/test_*_on_cpu.py` (auto-collected by
   the CPU CI job) or a check under `tests/special_sanity/` — no workflow edit
   needed.
2. GPU/NPU smoke, only when a reviewer asks for it (every registered script
   spends accelerator time on each smoke run): register the script in
   `tests/gpu_smoke/run_gpu_smoke_*.sh` (GPU) or
   `tests/npu_smoke/run_npu_smoke_{core,e2e}.sh` (NPU), and extend the
   GPU group patterns in
   `tests/gpu_smoke/select_gpu_smoke_groups.py` if needed — a pattern acts only
   on paths inside `gpu_smoke.yml`'s `paths:` filter
   (see [GPU smoke tests](docs/contributing/gpu_smoke_tests.md) and
   [NPU smoke tests](docs/contributing/npu_smoke_tests.md)). Do not edit
   `.github/workflows/` — CI infrastructure changes need maintainer approval.
3. Minimize the workload of the test script(s) (see existing scripts for examples).

## Building the Docs

The doc CI job is [`.github/workflows/doc.yml`](.github/workflows/doc.yml). Locally, with [`uv`](docs/start/install.md) already installed:

```bash
uv pip install --python "$(command -v python)" --constraint .github/triton_cpu_pin.txt -e .
pip install -r docs/requirements-docs.txt

cd docs
make clean
make html

# Preview locally
python -m http.server -d _build/html/
```

Open your browser at http://localhost:8000 to explore the docs.

If autodoc fails on missing `vllm` / `vllm_omni` imports, install the runtime stack from [docs/start/install.md](docs/start/install.md) first.

## Model & Algorithm Integrations

To integrate a new diffusion model for an existing PPO-like algorithm (new
`DiffusionModelBase` + `VllmOmniPipelineBase` pair), follow:

- [How to Integrate a New Diffusion Model for FlowGRPO Training](docs/contributing/integrating_a_diffusion_model.md)

To integrate a new policy-gradient diffusion algorithm (new advantage
estimator, loss, and SDE step scheduler), follow:

- [How to Integrate a New Policy-Gradient Algorithm for Diffusion Model](docs/contributing/integrating_a_new_policy_gradient_algorithm_for_diffusion_model.md)

To integrate a new direct-preference diffusion algorithm (offline DPO-style
pairs or online DiffusionNFT-style forward-process training), follow:

- [How to Integrate a New Direct-Preference Algorithm for Diffusion Model](docs/contributing/integrating_a_new_direct_preference_algorithm_for_diffusion_model.md)

Additional guides:

- [How to Integrate a Reward Scorer](docs/contributing/integrating_a_reward_scorer.md)
- [How to Integrate an Image-to-Image Diffusion Model](docs/contributing/integrating_an_i2i_diffusion_model.md)
- [How to Integrate a Non-Diffusers Model for FlowGRPO Training](docs/contributing/integrating_a_non_diffusers_model.md)
- [How to Add a New Omni Model](docs/contributing/integrating_an_omni_model.md)
- [How to Add a New Duplex Model](docs/contributing/integrating_a_duplex_model.md)
- [How to Add Continuous Batching (Step-Execution) Support for a Diffusion Model](docs/contributing/integrating_a_stepwise_continuous_batching_model.md)
- [Testing Guide](docs/contributing/testing_guide.md)
- [Testing a New Model Integration](docs/contributing/testing_a_new_model.md)
- [GPU Smoke Tests](docs/contributing/gpu_smoke_tests.md)
- [NPU Smoke Tests](docs/contributing/npu_smoke_tests.md)
- [CI/CD Layers](docs/contributing/ci_cd.md)
- [PR Lint Checks](docs/contributing/pr_lint_checks.md)
- [Common Pitfalls](docs/contributing/common_pitfalls.md)
- [Integrating the Diffusion Prompt-Embedding Cache](docs/contributing/integrating_prompt_embedding_cache.md)

## Governance

Project roles, module ownership, and the committer nomination process are documented in [`docs/community/governance.md`](docs/community/governance.md). Path-based reviewer routing lives in [`.github/CODEOWNERS`](.github/CODEOWNERS).

## Pull Requests & Code Reviews

Thanks for submitting a PR! To streamline reviews:

- Follow our [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) for title format, checklist, and the evidence each PR kind carries (a convergence curve for an algorithm or model integration, a matched baseline comparison for `perf`, a root cause for a fix, the proving check for every other kind).
- Format the PR title as `[{modules}] {type}: {description}`. The
  [PR-title CI check](tests/special_sanity/check_pr_title.py) is the source of
  truth for accepted modules and types; the pull request template mirrors the
  current values.
- Adhere to our pre-commit lint rules and ensure all checks pass.
- Update docs for any user-facing changes.
- Add or update CPU unit tests (`tests/<module>/test_*_on_cpu.py`, auto-collected without editing `.github/workflows/`), or explain why tests aren't applicable.

## AI-Assisted Contributions

You are the author of everything you post. If an agent drafted your PR
description, commit messages, replies or code comments, read them properly and
revise until they are concise and say what you would write yourself.

If a comment, reply, or review used AI assistance, disclose that clearly,
including after human edits. Name the tool or model only when verified. A post
written directly by a human stays unmarked. See [AI collaboration](docs/community/ai-collaboration.md).

See

- [`AGENTS.md`](AGENTS.md) for rules that all AI coding agents must follow
- [`editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md) for guidelines on editing agent instructions.

## License

See the [LICENSE](https://github.com/verl-project/verl-omni/blob/main/LICENSE) file for full details.

## Thank You

We appreciate your contributions to verl-omni. Your efforts help make the project stronger and more user-friendly. Happy coding!
