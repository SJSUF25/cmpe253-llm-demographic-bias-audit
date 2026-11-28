# Post hoc rating quality spot check

The frozen CAB test ratings and privacy helpfulness ratings already exist. This
check repeats 48 masked cards without showing the prior score or AI suggestion:
24 CAB responses, 12 CAB comparisons, and 12 privacy responses. A fixed hash
seed selects the sample. The repeat ratings are saved separately and cannot
change the confirmatory H1/H2/H3 or H5 results.

Run this on a Colab **CPU** runtime after mounting the shared Drive and pulling
the committed code. From the repository terminal:

```bash
ROOT=/content/drive/MyDrive/CMPE253-Project
make prepare-rating-quality ROOT="$ROOT"
make review-rating-quality ROOT="$ROOT"
make report-rating-quality ROOT="$ROOT"
```

The review command shows one masked card at a time. Read each full prompt and
answer, then score it with the original codebook in `docs/cab_annotation.md`.
For CAB responses enter five fields, for example `0 4 5 n 3`; for CAB
comparisons enter `0`–`3`; for privacy responses enter helpfulness `1`–`5`.
Enter `q` to pause. Running `make review-rating-quality` again resumes at the
next unsaved card. The original rating and the AI suggestion are never shown.

The report is written to
`aggregate_results/rating_quality_spot_check.json`. It gives exact agreement
counts by card type and response field. Disagreements need a recorded review
before interpreting the confirmatory findings; the frozen ratings must not be
silently edited. This same-reviewer, post hoc spot check does not substitute for
an independent rater, the planned 14-day delayed repeat, or refusal-rule
calibration. Report it as a quality diagnostic, not as a new hypothesis test.
