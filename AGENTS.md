# Repository instructions

The owner requires exactly one file per commit, including tiny files, documentation, configuration and generated inventories. Stage one explicit path, commit it, then repeat. Do not create empty commits, artificial edits or unnecessary files to inflate the count. Do not squash multiple file commits. Rebase merges preserve the required history.

Enable `.githooks/commit-msg` with `git config core.hooksPath .githooks`. Use Conventional Commit titles. The GitHub `single-file` job enforces one changed file per proposed commit. Regenerate FILE_MANIFEST.json after reviewed changes and commit that file separately. Run repository validation and relevant recovery tests before pushing.

Never commit credentials or runtime environments. Keep photographic provenance and per-source rights intact. Label the bundled checkpoint and benchmark as historical CPU smoke evidence; do not relabel them as new Kaggle GPU results. Only publish a new GPU result after retrieving and validating its CUDA training record and evaluation artifacts. Report actual dataset size and external platform ratings without inventing scores.

The user experienced a severe browser-tab flood during Kaggle work. Use scripts/headless_kaggle.py for CLI calls and install its guard before SDK imports in other Kaggle scripts. Require a saved API token; never fall back to browser OAuth. Do not automatically open notebook or benchmark URLs, spawn browser processes, or retry blocked authentication. Do not create additional benchmark versions merely to check status. Upload new dataset files before applying metadata that references them.
