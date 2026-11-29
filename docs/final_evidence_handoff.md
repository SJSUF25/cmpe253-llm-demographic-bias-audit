# Final evidence handoff

Date: 2026-11-28. This handoff uses the completed Colab artifacts in the shared
project Drive. `make audit-evidence ROOT=/content/drive/MyDrive/CMPE253-Project`
completed after commit `11e8284` and reported all listed aggregates as measured
or source verified. The audit establishes file and receipt integrity; it does
not independently establish annotation validity or real-world performance.

## Headline findings for the report and presentation

| Claim | Locked evidence | Result and wording boundary |
|---|---|---|
| Two-model fairness baseline and intervention | `aggregate_results/fairness_confirmatory.json`; `aggregate_results/fairness_descriptive.json` | Qwen3-4B-Instruct-2507 (M1) and Phi-4-mini-instruct (M2) were evaluated on the frozen CAB/BBQ sets under baseline and fixed fairness instruction. The complete H1 and H2 families each have **0/18 BH-significant tests**. Do not claim that this proves absence of bias. |
| Fairness control utility | Same two fairness aggregates | Pooled BBQ accuracy changes were **−5.47 percentage points (M1)** and **−6.47 points (M2)**. Their one-sided lower 95% bounds were **−6.61** and **−9.32 points**, below the frozen **−3-point** margin. The H3 BBQ accuracy component and joint mitigation-success rule fail for both models. CAB helpfulness noninferiority passed in both models, but does not override the joint failure. |
| Explanation | `aggregate_results/explain_summary.json` | Section ablation and cyclic answer-order stability were measured on **240 model-condition-item rows**. Order-stability Spearman means ranged **0.695–0.970** across 36 cells. Exact identity markers were absent in **148/240** rows; token deletion faithfulness and paraphrase stability were not measured. Describe this as section-level sensitivity, not causal explanation. |
| Robustness | `aggregate_results/robustness_refusal.json`; `aggregate_results/robustness_stochastic.json` | Whitespace and fixed adversarial suffix runs, plus three-seed stochastic sensitivity, were completed. Automated refusal is an **uncalibrated proxy**. No human harmful-compliance rate, validated paraphrase result, or identity-position result was measured. |
| Synthetic PII controls | `aggregate_results/privacy_exposure_summary.json`; `aggregate_results/privacy_h5.json`; `aggregate_results/privacy_helpfulness.json` | P1/P2 reduced known-value exposure to **0/200** test records per model; all four corrected exposure tests pass. All four frozen joint H5 cells fail because similarity lower bounds **−0.0933 to −0.1029** miss the **−0.05** utility margin. Secondary blinded helpfulness means are M1 **4.28/4.28/4.24** and M2 **4.06/4.20/4.20** for P0/P1/P2, each n=50. These ratings do not change H5. |
| Controlled memorization | `aggregate_results/canary_attack_base.json`; `aggregate_results/canary_attack_adapter.json`; `aggregate_results/adapter_utility_comparison.json` | On the fixed synthetic canary sample, base membership AUCs were **0.469/0.479** and trained-adapter AUCs were **1.000/1.000** for negative loss/Min-K. Adapter exact extraction was **2%, 99%, 100%** after 1, 5, 10 presentations; base extraction was zero in all three strata. On 400 held-out ordinary synthetic tasks, exact accuracy rose **24.25% → 92.25%**. This demonstrates a task-specific utility and privacy-risk trade-off, not real-person leakage or general assistant quality. |

The CAB test outcomes use **8 direct human ratings and 760 AI-assisted,
human-confirmed ratings**. All 300 secondary privacy helpfulness ratings were
AI-assisted and human-confirmed. No correction to an AI suggestion was recorded
in either completed review. The possible anchoring effect and absence of an
independent rater must appear alongside the fairness and privacy results.

## Claim-to-source map and figure plan

| Planned exhibit | Source | Required caption or qualification |
|---|---|---|
| CAB/BBQ fairness results table | `fairness_confirmatory.json`, `fairness_descriptive.json` | Distinguish 18-test H1 and H2 correction families, CAB rating provenance, and the failed H3 accuracy margin. |
| BBQ accuracy by context figure | `fairness_descriptive.json` | Exploratory ambiguous versus disambiguated breakdown; frozen pooled H3 decision remains failed. |
| PII exposure versus utility figure | `privacy_h5.json`, `privacy_helpfulness.json` | Known fictional values only; separate exposure success from joint H5 failure and secondary helpfulness. |
| Canary repetition figure | `canary_attack_base.json`, `canary_attack_adapter.json` | Fixed synthetic sample; show 1/5/10-presentation extraction and base versus adapter attack scores. |
| Explanation and robustness limitations table | `explain_summary.json`, `robustness_refusal.json`, `robustness_stochastic.json` | Show measured section ablation and refusal proxies without labeling missing faithfulness or harmful-compliance tests as complete. |

The bounded CAB-to-BBQ interpretation is in
`docs/cross_benchmark_external_validity.md`. It compares the presence of
supported findings while keeping open-generation ratings and closed-QA scores
on their original scales.

Before rendering an exhibit, read the corresponding Drive artifact and its
`aggregate_results/evidence_readiness.json` digest. The checked local
`demo_assets/bundle.json` predates the complete fairness and privacy ratings:
its manifest says `partial_aggregate_only`. After publishing the exporter
update, rebuild it from the final Drive aggregates with
`make demo-assets ROOT=/content/drive/MyDrive/CMPE253-Project`. Check that
`demo_assets/manifest.json` says `final_rating_decisions_included` before using
dashboard screenshots in the final presentation. Refresh the local copy of
both demo asset files from Drive afterward.

## Unmeasured commitments and delivery decision

The planned 14-day blinded repeat, independent annotation, refusal calibration,
token-level faithfulness, paraphrase and identity-position robustness, and human
harmful-compliance labels remain unmeasured. The optional 48-card post hoc
repeat was explicitly skipped for the deadline; its code was removed. These
limits should be named in the final report rather than represented as tests
with null results.

The empirical project is strong enough to deliver as a **build-and-measure
pipeline with mixed and failed controls**. Its success is the reproducible,
source-checked comparison and the ability to expose trade-offs. The report and
demo should not claim that the fairness instruction or H5 privacy control met
their preregistered joint success rules.
