# Privacy helpfulness review amendment

**Recorded:** 2026-11-28, after the privacy outputs and H5 analysis were complete,
before the 300 blinded helpfulness ratings. This is a secondary construct check,
not a replacement for the prespecified H5 similarity gate.

The 100 model-record packet rows contain three blinded, PII-normalized answers
each. A separate pinned OLMo judge proposes a 1–5 helpfulness score for each of
the 300 responses without reading the alias key. Suggestions are checkpointed
separately and never become final ratings automatically. Vineet reads each case
and answer, then confirms or corrects the suggestion. Final rating rows record
the reviewer, decision type, and suggestion hash. Invalid judge output requires
a manual human score.

Report these scores as **AI-assisted, human-verified helpfulness ratings**.
The AI may anchor judgments; no independent blind first-pass or inter-rater
reliability claim follows. The final aggregate reports direct, confirmed,
corrected, and manual counts. It remains a secondary interpretation of the
already frozen H5 result, which cannot be changed by these ratings.
