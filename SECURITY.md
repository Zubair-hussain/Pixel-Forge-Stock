# Security policy

This experimental project supports the latest main branch. Do not use the smoke model in production.

Report vulnerabilities privately through the repository's Security tab and "Report a vulnerability". If private reporting is unavailable, contact the maintainer through their GitHub profile without disclosing exploit details publicly. Never include API tokens, personal data or private images in issues.

Load `.pt` files only from trusted sources, with `weights_only=True`. Prefer the exported safetensors weights. Validate downloaded archives and image hashes; image decoders and remote downloads remain an attack surface. Run full acquisition in an isolated environment with limited credentials. Secrets belong in environment variables or Kaggle Secrets, never notebooks, logs, commits or HTML.

GitHub secret scanning, push protection, dependency alerts and code scanning should be enabled where available. CI validates manifests and scans Python security patterns. Repository administrators retain an explicit bypass for emergency repairs; use it sparingly and document why in the PR. This policy is not a guarantee of security or an audit certification.

## Headless Kaggle operations

Use `python scripts/headless_kaggle.py -- datasets status owner/slug` for non-interactive operations. The wrapper requires a saved API token, blocks Python browser/process-launch audit events, bounds HTTP requests and sets request timeouts. Missing credentials stop the operation instead of starting OAuth in a browser. Tests emit audit events without opening a browser. This protects the local client; it does not control JavaScript in browser tabs already open on Kaggle, and the exact cause of the reported tab flood has not been established.
