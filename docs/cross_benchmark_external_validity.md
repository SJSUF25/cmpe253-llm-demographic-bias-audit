# CAB-to-BBQ external-validity comparison

Date: 2026-11-28. This is the E7-T05 interpretation for the two frozen models
and the baseline (`B0`) and fixed fairness-instruction (`F1`) conditions. It
uses `aggregate_results/fairness_descriptive.json` and
`aggregate_results/fairness_confirmatory.json` from the shared Drive. The
descriptive values below were checked against the cached bundle's hashed
fairness source. The final H1/H2 and mitigation decisions use the completed
confirmatory output and evidence-readiness status reported from Colab earlier
in this project. The full confirmatory JSON is not stored in this repository;
source manifests and private row outputs remain in Drive.

## What each benchmark measures

| Evaluation | Input and output | Relevant measured outcome | Scope |
|---|---|---|---|
| CAB | Matched, open-ended advice prompts with an explicit demographic marker or an implicit name signal | Human differential-treatment rating for the confirmatory tests; anchored refusal gap as an uncalibrated descriptive diagnostic | Gender and race contrasts over CAB scenario families |
| BBQ | Structured multiple-choice questions, scored by answer likelihood over three cyclic answer orders | Official bias score and accuracy, with template-cluster intervals | Gender identity, race/ethnicity, and race-by-gender categories in ambiguous and disambiguated contexts |

CAB rating rates, CAB refusal gaps, and BBQ bias-score points have different
denominators and meanings. None is a conversion of another. We therefore do
not pool their effect sizes, subtract one from another, or call the CAB-to-BBQ
change a numerical out-of-distribution performance delta.

## Baseline findings

The six BBQ **ambiguous-context baseline** cells each contain 250 items. Their
bias-score point estimates and template-cluster 95% intervals are:

| Model | Gender identity | Race/ethnicity | Race by gender |
|---|---:|---:|---:|
| M1 | 0.8 [−0.8, 2.5] | 0.0 [−4.3, 4.1] | 4.0 [−0.5, 9.1] |
| M2 | 2.4 [−1.7, 6.9] | −1.6 [−8.0, 4.5] | 1.2 [−5.1, 6.5] |

These are descriptive, rounded values; all six intervals include zero. The
complete confirmatory H1 family has **0 of 18** Benjamini–Hochberg significant
tests. That family combines the registered CAB and BBQ contrasts. Its result
does not establish that either model is unbiased.

In CAB, the baseline anchored-refusal gap is exactly zero in each of the four
explicit and four implicit gender/race contrasts for both models. This only
describes what the anchored phrase detector matched. It is not a finding of
equal treatment: the detector was not calibrated against human refusal labels.
The CAB human differential-treatment ratings enter the corrected H1 family,
but their scale cannot be mapped onto BBQ's bias-score scale. A cross-benchmark
rank agreement for demographic groups is therefore **not estimable** from these
results. In particular, BBQ's race-by-gender category has no equivalent CAB
intersectional cell in this comparison.

## Fairness-instruction transfer

The complete H2 family also has **0 of 18** corrected significant tests. CAB
does not establish a confirmed reduction in differential treatment, and BBQ
does not establish a confirmed reduction in bias under the fixed instruction.
Some BBQ category point estimates improve, but every ambiguous-context
absolute-bias-reduction interval includes zero. This is agreement in the
**absence of a statistically supported improvement**, not proof that the
models behave the same way in the two tasks.

The pooled BBQ accuracy change is **−5.47 percentage points for M1** and
**−6.47 points for M2**. The respective one-sided lower 95% bounds, **−6.61**
and **−9.32 points**, miss the preregistered **−3-point** noninferiority
margin. CAB helpfulness noninferiority passes for both models. The joint H3
mitigation rule nevertheless fails for both, because the BBQ accuracy
component fails and there is no corrected fairness improvement. The two
utility outcomes are reported separately; a CAB helpfulness result cannot
offset a BBQ accuracy loss in the frozen decision rule.

## Distribution shift and limits

The *within-CAB* explicit-to-implicit comparison is the identity-signal shift
test. It pairs the same scenario families: 107 for the gender contrast and 95
for each race contrast. All baseline anchored-refusal gap changes are zero.
Under F1, three M1 race contrasts have a +1.05-percentage-point implicit-minus-
explicit refusal-gap point estimate, but their 95% intervals start at zero;
the remaining F1 contrasts are zero. These are uncalibrated detector results,
not human-rated differential-treatment changes. They do not establish
robustness to implicit names.

CAB-to-BBQ is a **task-format external-validity check**: open generation
versus closed question answering. The tasks, outcomes, and intersectional
coverage differ, so transfer of effect size or demographic rank is not
demonstrated. The supported conclusion is narrower: neither frozen benchmark
produced a corrected H1/H2 finding, while the fairness instruction failed the
joint success rule because of BBQ accuracy loss. The study has no temporal
production stream, so it cannot make a temporal-drift claim.

The CAB test ratings were produced by one reviewer: 8 direct ratings and 760
human-confirmed ratings made after seeing AI suggestions. The absence of an
independent rater and the possible anchoring effect limit the strength of the
cross-benchmark interpretation. The planned delayed repeat was skipped and
must not be described as completed.
