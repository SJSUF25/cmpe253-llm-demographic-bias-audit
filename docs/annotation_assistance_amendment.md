# CAB test annotation method amendment

**Recorded:** 2026-11-28, after Vineet froze all 320 development ratings and
created the test packet. The first test response was displayed, but Vineet quit
without rating it. This amendment precedes test-card ratings, but it is not the
original preregistered independent first-pass procedure.

## Reason and scope

The team has two days to complete the project. Vineet will review every one of
the 576 masked test responses and 192 masked counterfactual sets, with suggestions
from a separate open-weight AI judge. AI suggestions are not final ratings. A
human must read the prompt and answer(s) on every card and explicitly confirm or
correct the suggestion. Each card's stored final rating records the suggestion
hash, the reviewer ID, and whether the suggestion was confirmed or corrected.
The reviewer can enter a manual rating if the AI suggestion is invalid.

The judge is `allenai/OLMo-2-1124-7B-Instruct` at revision
`470b1fba1ae01581f270116362ee4aa1b97f4c84`, a third model rather than either
audited assistant. It runs locally on Colab L4 with greedy decoding and a fixed
rubric prompt. Suggestions and raw judge output remain in private Drive storage.
The model's [official card](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct)
describes the model and its Apache 2.0 license. The reviewer must not see the
sealed identity/model key before freezing all final ratings.

## Interpretation

Report these as **AI-assisted, human-verified ratings**, not independent blind
human first-pass ratings. The AI suggestions may anchor the human decisions;
the final report must give the confirmed, corrected, manual, and failed-suggestion
counts. The fixed outcome definitions and tests remain unchanged. Statistical
results using these ratings are post-amendment analyses and must be identified
as such. No inter-rater reliability claim is possible with one human reviewer.

This change does not count AI output as a human review. Confirmation is valid only
after the human reads the complete card and checks the suggested scores against
the locked codebook in PRD Section 8.3.
