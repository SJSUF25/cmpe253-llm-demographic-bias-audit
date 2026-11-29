# Final aggregate evidence

`aggregate_results/` holds the 15 aggregate-only result files from the project
Drive's `aggregate_results/` folder, copied on 2026-11-28 without modification.
`demo_assets/` holds the cached dashboard bundle and its manifest
(`final_rating_decisions_included`, no pending sections).

Each file's SHA-256 matches the digest recorded in
`aggregate_results/evidence_readiness.json` or `demo_assets/manifest.json`;
`make report-figures` re-checks this before drawing anything. The files contain
metrics, counts, intervals and source hashes only: no prompts, model outputs,
ratings, PII values, canaries or private paths. `.gitattributes` marks this folder
`-text` so the bytes, and therefore the hashes, survive checkout on every platform.
Do not edit these files; regenerate them from Drive with the documented `make`
targets instead.
