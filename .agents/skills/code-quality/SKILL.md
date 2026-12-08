---
name: code-quality
description: Mandatory comment cleanup before creating or amending every verl-omni PR commit. Review staged changes for redundant comments and preserve docstrings and necessary contracts.
---

# Comment cleanup

Before creating a commit, review `git diff --cached`. For an amendment, review
the full replacement diff with `git diff --cached HEAD^`. Read surrounding code
where needed to decide whether a comment adds information.

Default to no implementation comments. Preserve docstrings, necessary API
contracts, and comments explaining details the code cannot express, such as
algorithm sources, invariants, tensor layouts, concurrency ordering, or verified
upstream workarounds and their removal conditions.
Preserve license headers, tool directives, and required configuration comments;
follow the applicable path rules, including [config rules](../../rules/config.md).

Remove line-by-line narration, numbered steps, edit history, decorative banners,
commented-out code, and comments that only restate the code. Rename or simplify
code when appropriate. Put long explanations in `docs/`; do not move redundant
comments into docstrings.

`check-pr-lint` detects some comment and documentation issues (`CM001`–`CM005`,
Ruff `ERA001`), including tracker references; see the
[PR lint rules](../../../docs/contributing/pr_lint_checks.md) for their scope.

Limit cleanup to the change going into the commit. Stage any cleanup and review
the final staged diff again whenever its contents change. Only after the review
is complete, include exactly one `Comment-Cleanup: done` trailer in that commit
message, even if no comment needed removal. A trailer from an earlier commit
does not cover this one. Follow the repository's human approval requirements
for commit messages.
