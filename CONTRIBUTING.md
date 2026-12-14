# Contributing

Create a branch and open a pull request. Explain the user-visible change, validation, provenance effects and benchmark impact. Update documentation when behavior changes.

Commit exactly one file per commit, including tiny files and generated manifests. Stage an explicit path, commit it, and repeat for each file. Never combine multiple file changes into one commit or add empty commits to inflate counts. The local commit hook enforces this after hooks are enabled. Keep individual commits when merging: squash merging would combine files again, so use rebase merges for a multi-file PR.

Use Conventional Commit messages: `feat: add feature`, `fix: repair loader`, `docs: clarify rights`, `test: cover recovery`, `ci: update checks`, `chore: maintain dependencies`, or `security: harden downloads`. Keep the first line at most 100 characters and describe the actual change. PR titles follow the same convention. Squash and merge commits are disabled; rebase merges preserve the separate commits. Local checks are in `.githooks/commit-msg`; enable them with `git config core.hooksPath .githooks`.

Main requires a PR, one approval, resolved conversations, the `validate` and `security` checks, and a linear history. New pushes dismiss stale approvals. Force pushes and branch deletion are blocked. The repository administrator has a documented emergency bypass; solo-owner changes may need that bypass because GitHub does not allow self-approval. Checks still should pass. Signed commits are encouraged; mandatory signing is not enabled without an established signing setup.

Do not commit secrets, runtime environments or third-party material without documented source terms. Included sample data and historical smoke artifacts are intentionally versioned for reproducibility. Keep generated acquisition runs out of source control unless they are reviewed release artifacts.

Before a PR, run:

```bash
pip install -r requirements.txt
python scripts/validate_repo.py
python -m unittest discover -s tests
```

For benchmarks record data scope, device, seed, optimization steps, resolution, test coverage and the bicubic baseline. Do not call training loss "accuracy", invent a quality score, or describe the sample as 15 GB.
