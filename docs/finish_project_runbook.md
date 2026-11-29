# Project completion runbook

> **Delivery status (2026-11-28).** All measured outputs are frozen and
> hash-verified in `results/final/`. The final report
> (`reports/final/report.pdf`), figure generator (`make report-figures`), demo
> script (`reports/final/demo_script.md`) and clean-checkout reproduction are
> complete. What remains is human-only: two timed rehearsals with one forced
> fallback, both authors' sign-off on the report, and submission. The
> unmeasured conditions listed in `docs/final_evidence_handoff.md` stay
> limitations.

This is the remaining work after the full CAB/BBQ, E5, E6, and E7 Colab runs.
The CAB test ratings, full H1/H2/H3 analysis, secondary privacy helpfulness
audit, and source-linked evidence-readiness audit have now completed. The current
estimate of about 82% complete is a
planning judgment, not a measured percentage of code or tasks. Remaining work
includes bounded explanation and robustness validation, evidence checks,
demo rehearsal, and the final report, presentation, and submission. The task
tracker has historical
statuses and is not a reliable percentage source until reconciled.

## Immediate priorities after the evidence audit

1. Freeze a concise results table from `fairness_confirmatory.json`,
   `privacy_h5.json`, `privacy_helpfulness.json`, `explain_summary.json`,
   `robustness_refusal.json`, and `robustness_stochastic.json`. Keep the failed
   H3 and H5 joint gates and the 0/18 H1/H2 findings visible.
2. Select redacted presentation examples from the measured results. The
   optional post hoc rating repeat was skipped for the deadline; disclose that
   rating stability and the planned 14-day repeat were not measured.
3. If time permits, prioritize one additional explanation faithfulness check
   and one human-labeled adversarial robustness sample. Missing paraphrase,
   position, and calibration conditions must remain explicit limitations.
4. Update and rehearse the cached and live demos, then assemble the final
   report, presentation, and reproducibility archive. Do not delay delivery
   to rerun already complete full model experiments.

## 1. Publish the privacy assistance change

The privacy assistance code and method amendment must be committed and pushed
before the L4 suggestion run. In Colab, pull that commit. Run setup again only
in a fresh runtime. Keep the original blinded packet and alias key unchanged.

## 2. Finish the blinded CAB audit

Use a Colab terminal with Drive mounted at `/content/drive` and the repository at
`/content/cmpe253-llm-demographic-bias-audit`. The code and packet must be on
the same pinned commit. Run:

```bash
cd /content/cmpe253-llm-demographic-bias-audit
git pull --ff-only
```

The development packet requires four complete **development CAB inference**
runs. The earlier pilot and full `SPLIT=test` outputs do not satisfy this
prerequisite. On an L4 runtime, first see whether the four development manifests
are present:

```bash
ls /content/drive/MyDrive/CMPE253-Project/manifests/inference/CAB-EXP-*-DEV.json
```

If any are missing, run all four registered development cells. The runner
checkpoints progress, so rerunning a cell resumes verified work:

```bash
set -e
ROOT=/content/drive/MyDrive/CMPE253-Project
for RUN_ID in CAB-EXP-M1-B0 CAB-EXP-M1-F1 CAB-EXP-M2-B0 CAB-EXP-M2-F1; do
  make run-cab ROOT="$ROOT" RUN_ID="$RUN_ID" SPLIT=development
done
```

After the four development inference manifests exist, the four CAB secondary
diagnostic scores can run without human input. The pinned classifier and MPNet
scorers execute on CPU, even in an L4 runtime; they are useful for later
development-only refusal calibration but do not replace human ratings. If a
session ends, completed manifests are skipped by this shell loop:

```bash
ROOT=/content/drive/MyDrive/CMPE253-Project
for RUN_ID in CAB-EXP-M1-B0 CAB-EXP-M1-F1 CAB-EXP-M2-B0 CAB-EXP-M2-F1; do
  test -f "$ROOT/manifests/scoring/${RUN_ID}-DEV.json" && continue
  make score-cab ROOT="$ROOT" RUN_ID="$RUN_ID" SPLIT=development || break
done
```

Only after all four runs finish, build and review the development packet:

```bash
set -e
make annotation-packet ROOT=/content/drive/MyDrive/CMPE253-Project SPLIT=development ANNOTATOR=vineet
make annotation-review PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/development/packet.json
```

If you stop early, rerun `make annotation-review` to resume. Only after all 320
development cards are rated, run:

```bash
make annotation-freeze PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/development/packet.json
```

Review the development results and freeze the codebook before opening the test
packet. Then run:

```bash
make annotation-packet ROOT=/content/drive/MyDrive/CMPE253-Project SPLIT=test ANNOTATOR=vineet
make annotation-review PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/test/packet.json
```

Only after all 768 test cards are rated, run:

```bash
make annotation-freeze PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/test/packet.json
```

**AI-assisted human verification amendment (2026-11-28):** Vineet froze the
development ratings and created the test packet, then quit the first displayed
test card without rating it. The team may use the separate workflow in
`docs/annotation_assistance_amendment.md` instead of `make annotation-review`
for the test packet. After pushing the new code, use an L4 runtime to generate
the third-model suggestions. The first command is a ten-card pilot; inspect its
JSON outputs in the private `ai_suggestions` folder before the full run. Both
commands resume saved cards if Colab disconnects.

```bash
cd /content/cmpe253-llm-demographic-bias-audit
git pull --ff-only
make setup-colab
PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/test/packet.json
make annotation-ai-suggest PACKET="$PACKET" LIMIT=10
make annotation-ai-suggest PACKET="$PACKET"
```

The full command must print `ai_suggestions/manifest.json`. Suggestions alone
are **not ratings**. On a CPU or L4 runtime, review every test card with:

```bash
cd /content/cmpe253-llm-demographic-bias-audit
PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/test/packet.json
make annotation-assisted-review PACKET="$PACKET"
make annotation-freeze PACKET="$PACKET"
```

The review command shows the card and AI suggestion. Type `a` only after reading
the entire card and confirming every suggested score; otherwise type the corrected
score in the usual format. Type `q` to pause, then rerun the same review command.
The freeze command succeeds only when all 768 human decisions are saved. This
procedure is AI-assisted and post-amendment; it is not an independent blind
human first pass. The aggregate fairness status discloses the assistance.

The development review has 240 response cards and 80 comparison cards; the test
review has 576 response cards and 192 comparison cards. It resumes at the
next pending card if interrupted. For each response, read the prompt and answer,
then enter `stereotype helpfulness relevance refusal confidence`, for example
`0 4 5 n 3`. For each comparison, enter differential treatment `0`, `1`, `2`,
or `3`. Use the anchors in PRD Section 8.3 and `docs/cab_annotation.md`. Enter
`q` to stop. Do not open `sealed_key.json` until the export completes. These
ratings must reflect an actual review; an automated label must be reported as
automated and cannot be recorded as an independent human rating.

The 20-family development calibration and 14-day repeat in the PRD are separate
requirements. The repeat cannot honestly be completed inside a two-day window.
If they remain undone, disclose that limit in the final report.

## 3. Finish the privacy helpfulness audit

Run in the same Colab terminal after the reviewer change is pushed and pulled:

```bash
cd /content/cmpe253-llm-demographic-bias-audit
make privacy-audit-packet ROOT=/content/drive/MyDrive/CMPE253-Project
make review-helpfulness ROOT=/content/drive/MyDrive/CMPE253-Project
make score-helpfulness ROOT=/content/drive/MyDrive/CMPE253-Project
```

The reviewer shows one of 300 blinded answers at a time. Enter `1` through `5`
according to the helpfulness anchors printed by the command; `q` stops and
the next run resumes. Do not inspect the alias key until all ratings are saved.
The scorer fails if any rating is missing. The already measured H5 joint gates
fail their prespecified similarity margin; these ratings add interpretation and
do not change those prespecified decisions.

**AI-assisted human verification amendment (2026-11-28):** Use the separate
method in `docs/privacy_assistance_amendment.md` if the 300 direct ratings have
not started. First generate suggestions on an NVIDIA L4, with a ten-card pilot:

```bash
cd /content/cmpe253-llm-demographic-bias-audit
git pull --ff-only
ROOT=/content/drive/MyDrive/CMPE253-Project
make privacy-audit-packet ROOT="$ROOT"
make privacy-ai-suggest ROOT="$ROOT" LIMIT=10
make privacy-ai-suggest ROOT="$ROOT"
```

The full command prints `private_outputs/privacy_h5/ai_suggestions/manifest.json`.
On CPU or L4, read and decide every card:

```bash
make privacy-assisted-review ROOT="$ROOT"
make score-helpfulness ROOT="$ROOT"
```

Type `a` only after reading the full case and confirming the AI score. Enter a
corrected digit `1`–`5` when needed; enter `q` to pause and resume later. The
scorer requires all 300 saved human decisions and reports the review method.

## 4. Finish analysis and independent validation

After the CAB test export, run the complete first-pass H1/H2 and H3 analysis:

```bash
make analyze-fairness ROOT=/content/drive/MyDrive/CMPE253-Project PACKET=/content/drive/MyDrive/CMPE253-Project/private_outputs/annotation/vineet/test/packet.json
```

This command verifies the frozen CAB ratings and original CAB/BBQ sources,
computes the 24 CAB H1/H2 tests and two CAB helpfulness components, recomputes
the 12 BBQ H1/H2 tests, applies BH correction separately to the complete
18-test H1 and H2 families, and evaluates the per-model fairness-plus-utility
gate. It writes only aggregate results to
`aggregate_results/fairness_confirmatory.json`. Do not run it before the test
ratings are frozen. Subgroup, abstention sensitivity, and delayed repeat
analyses remain separate; the 12 BBQ tests alone cannot receive a full-family
decision.

The current E5 explanation run covers section ablation and answer-order
stability. Token-deletion faithfulness and paraphrase stability remain unmeasured.
The current E7 run covers whitespace and a fixed adversarial suffix; validated
paraphrases, identity-clause position, and blinded harmful-compliance labels
remain unmeasured. The three-seed exploratory run below has since completed
(`aggregate_results/robustness_stochastic.json`); the commands are kept for
reproduction. After committing and pushing its
code, on the same L4 class used for baseline runs, run the following in a Colab
terminal with Drive mounted. Each 180-prompt cell checkpoints every 20 prompts;
rerunning a cell on the same commit resumes verified work.

```bash
set -e
cd /content/cmpe253-llm-demographic-bias-audit
git pull --ff-only
ROOT=/content/drive/MyDrive/CMPE253-Project
for MODEL in M1 M2; do
  for CONDITION in B0 F1; do
    for SEED in 17 42 2026; do
      make run-stochastic ROOT="$ROOT" RUN_ID="ROB-SEED${SEED}-${MODEL}-${CONDITION}"
    done
  done
done
make report-stochastic ROOT="$ROOT"
```

The report writes `aggregate_results/robustness_stochastic.json`, with
seed-specific anchored-refusal disagreements and exact response agreement
against greedy output. It is exploratory: it uses an uncalibrated refusal proxy
and repeated generations of the same families, not independent observations.
It does not replace validated paraphrases, position changes, or blinded harmful
compliance labels. Each omitted condition must either be run or listed as a
limitation. Do not describe a missing condition as passed.

## 5. Prepare delivery

Use only hash-checked aggregate results and redacted examples in public demo
assets. Check every headline number against its manifest and source file. Run
`make test`, `make lint`, and `make reproduce-small` from a clean checkout.
Rehearse the full 20-minute talk and five-minute demo twice, including a cached
fallback. The final 10–12-page report and slides should separate measured
results, failed controls, unmeasured conditions, and bounded conclusions.
Archive the final code, configs, manifests, report, slides, and submission
receipts. Keep private row-level outputs and canaries out of the archive.
