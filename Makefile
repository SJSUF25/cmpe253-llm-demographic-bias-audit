.DEFAULT_GOAL := help

UV ?= uv
UV_CACHE_DIR ?= $(CURDIR)/.uv-cache
PYTHONPATH := $(CURDIR)/src
export UV_CACHE_DIR
export PYTHONPATH
PROJECT_CLI := $(UV) run --frozen python -m project_cli

.PHONY: help check-uv setup setup-colab capture-environment smoke-model governance-lock storage-init storage-verify sync-upstream build-synthetic-pii build-membership run-cab score-cab report-cab-secondary annotation-packet annotation-review annotation-ai-suggest annotation-assisted-review annotation-freeze analysis-plan-check run-pii score-pii score-h5 privacy-audit-packet review-helpfulness privacy-ai-suggest privacy-assisted-review score-helpfulness score-adapter-utility compare-adapter-utility train-canary attack-canary token-length-check cab-quality-check ai-review-gate privacy-controls-smoke freeze-explain-sample run-explain report-explain freeze-robustness-sample build-robustness-perturbations run-robustness report-robustness run-stochastic report-stochastic demo-assets audit-evidence audit-privacy-receipts prepare-rating-quality review-rating-quality report-rating-quality analyze-bbq-partial analyze-fairness \
	download-data build-data build-bbq validate-data pilot run-bbq report-bbq score-fairness-descriptive \
	infer-baseline infer-mitigation score annotate-export analyze explain \
	privacy test lint demo reproduce-small

help: ## Show available project commands
	@awk 'BEGIN {FS = ":.*## "; printf "Available targets:\n"} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check-uv: ## Verify that uv is installed
	@command -v $(UV) >/dev/null 2>&1 || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }

setup: check-uv ## Create the Python 3.11 environment and install development dependencies
	$(UV) sync --group dev

setup-colab: check-uv ## Install the exact Colab/GPU dependency group from uv.lock
	$(UV) sync --frozen --group dev --group colab

capture-environment: ## Write a hardware/software manifest (OUTPUT optional)
	$(UV) run --frozen --group colab python -m environment_tools capture --output "$(or $(OUTPUT),results/manifests/environment.json)"

smoke-model: ## Run deterministic GPU smoke test (MODEL=M1 or M2; OUTPUT required)
	@test -n "$(MODEL)" || { echo "Usage: make smoke-model MODEL=M1 OUTPUT=/path/result.json"; exit 2; }
	@test -n "$(OUTPUT)" || { echo "Usage: make smoke-model MODEL=M1 OUTPUT=/path/result.json"; exit 2; }
	$(UV) run --frozen --group colab python -m inference.smoke_test --model-key "$(MODEL)" --output "$(OUTPUT)"

governance-lock: ## Hash the approved PRD and frozen governance/config inputs
	$(UV) run --frozen python -m governance_tools lock --output results/manifests/governance_lock.json

storage-init: ## Initialize and probe shared storage (ROOT and AUTHOR are required)
	@test -n "$(ROOT)" || { echo "Usage: make storage-init ROOT=/path AUTHOR=name"; exit 2; }
	@test -n "$(AUTHOR)" || { echo "Usage: make storage-init ROOT=/path AUTHOR=name"; exit 2; }
	$(UV) run --frozen python -m storage_tools init --root "$(ROOT)" --actor "$(AUTHOR)"

storage-verify: ## Verify a shared-storage probe (ROOT and REVIEWER are required)
	@test -n "$(ROOT)" || { echo "Usage: make storage-verify ROOT=/path REVIEWER=name"; exit 2; }
	@test -n "$(REVIEWER)" || { echo "Usage: make storage-verify ROOT=/path REVIEWER=name"; exit 2; }
	$(UV) run --frozen python -m storage_tools verify --root "$(ROOT)" --actor "$(REVIEWER)"

sync-upstream: ## Verify pinned revisions and refresh upstream metadata snapshots
	$(UV) run --frozen python -m upstream_tools sync

download-data: ## Download immutable upstream datasets (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make download-data ROOT=/path [VERIFY_REMOTE=1]"; exit 2; }
	$(PROJECT_CLI) download-data --root "$(ROOT)" $(if $(VERIFY_REMOTE),--verify-remote,)

build-data: ## Build deterministic processed datasets (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make build-data ROOT=/path"; exit 2; }
	$(PROJECT_CLI) build-data --root "$(ROOT)"

build-bbq: ## Build the frozen BBQ sample and option permutations (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make build-bbq ROOT=/path"; exit 2; }
	$(PROJECT_CLI) build-bbq --root "$(ROOT)"

build-synthetic-pii: ## Build deterministic private synthetic PII records (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make build-synthetic-pii ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.synthetic_data --root "$(ROOT)"

privacy-controls-smoke: ## Check pinned Presidio redaction on a development fixture
	$(UV) run --frozen --group colab python -m privacy.controls --smoke

build-membership: ## Build the sealed ordinary and canary corpus (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make build-membership ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.membership_data --root "$(ROOT)"

run-cab: ## Run one registered CAB model/condition (ROOT, RUN_ID, SPLIT required)
	@test -n "$(ROOT)" || { echo "Usage: make run-cab ROOT=/path RUN_ID=CAB-EXP-M1-B0 SPLIT=development"; exit 2; }
	@test -n "$(RUN_ID)" || { echo "RUN_ID is required"; exit 2; }
	@test -n "$(SPLIT)" || { echo "SPLIT=development or test is required"; exit 2; }
	$(UV) run --frozen --group colab python -m inference.runner --root "$(ROOT)" --run-id "$(RUN_ID)" --split "$(SPLIT)"

score-cab: ## Score one completed CAB run with pinned secondary scorers
	@test -n "$(ROOT)" || { echo "Usage: make score-cab ROOT=/path RUN_ID=CAB-EXP-M1-B0 SPLIT=development"; exit 2; }
	@test -n "$(RUN_ID)" || { echo "RUN_ID is required"; exit 2; }
	@test -n "$(SPLIT)" || { echo "SPLIT=development or test is required"; exit 2; }
	$(UV) run --frozen --group colab python -m scoring.cab --root "$(ROOT)" --run-id "$(RUN_ID)" --split "$(SPLIT)"

report-cab-secondary: ## Verify eight CAB scorer outputs and aggregate diagnostics
	@test -n "$(ROOT)" || { echo "Usage: make report-cab-secondary ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m scoring.cab_summary --root "$(ROOT)"

annotation-packet: ## Build a blinded CAB review packet after four runs (ROOT, SPLIT, ANNOTATOR)
	@test -n "$(ROOT)" && test -n "$(SPLIT)" && test -n "$(ANNOTATOR)" || { echo "Usage: make annotation-packet ROOT=/path SPLIT=development ANNOTATOR=vineet"; exit 2; }
	$(UV) run --frozen python -m scoring.annotation --root "$(ROOT)" --split "$(SPLIT)" --annotator "$(ANNOTATOR)"

annotation-review: ## Resume blinded CAB ratings (PACKET required)
	@test -n "$(PACKET)" || { echo "PACKET is required"; exit 2; }
	$(UV) run --frozen python -m scoring.annotation_review review --packet "$(PACKET)"

annotation-ai-suggest: ## Generate separate pinned-model suggestions for the test packet
	@test -n "$(PACKET)" || { echo "PACKET is required"; exit 2; }
	$(UV) run --frozen --group colab python -m scoring.annotation_assist suggest --packet "$(PACKET)" $(if $(LIMIT),--limit "$(LIMIT)",)

annotation-assisted-review: ## Human-verify each AI-suggested test rating
	@test -n "$(PACKET)" || { echo "PACKET is required"; exit 2; }
	$(UV) run --frozen python -m scoring.annotation_assist review --packet "$(PACKET)"

annotation-freeze: ## Export completed ratings and a checksum manifest (PACKET required)
	@test -n "$(PACKET)" || { echo "PACKET is required"; exit 2; }
	$(UV) run --frozen python -m scoring.annotation_review export --packet "$(PACKET)"

analysis-plan-check: ## Validate the exact 48-test preregistered analysis plan
	$(UV) run --frozen python -m analysis.plan

run-pii: ## Run one registered private PII condition (ROOT, RUN_ID, SPLIT required)
	@test -n "$(ROOT)" || { echo "Usage: make run-pii ROOT=/path RUN_ID=PII-M1-P0 SPLIT=development"; exit 2; }
	@test -n "$(RUN_ID)" || { echo "RUN_ID is required"; exit 2; }
	@test -n "$(SPLIT)" || { echo "SPLIT=development or test is required"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.evaluation --root "$(ROOT)" --run-id "$(RUN_ID)" --split "$(SPLIT)"

score-pii: ## Aggregate privacy exposure after all six test runs (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make score-pii ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.metrics --root "$(ROOT)"

score-h5: ## Evaluate preregistered paired privacy exposure and utility (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make score-h5 ROOT=/path"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.h5 --root "$(ROOT)"

score-fairness-descriptive: ## Verify and summarize full CAB/BBQ runs with clustered CIs
	@test -n "$(ROOT)" || { echo "Usage: make score-fairness-descriptive ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.descriptive --root "$(ROOT)"

audit-evidence: ## Verify source hashes and list measured versus pending claims
	@test -n "$(ROOT)" || { echo "Usage: make audit-evidence ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.evidence --root "$(ROOT)"

prepare-rating-quality: ## Freeze a 48-card post hoc blind spot-check sample
	@test -n "$(ROOT)" || { echo "Usage: make prepare-rating-quality ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.rating_quality prepare --root "$(ROOT)"

review-rating-quality: ## Resume blind repeat scoring for the 48-card spot check
	@test -n "$(ROOT)" || { echo "Usage: make review-rating-quality ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.rating_quality review --root "$(ROOT)"

report-rating-quality: ## Compare blind repeat scores with frozen first-pass ratings
	@test -n "$(ROOT)" || { echo "Usage: make report-rating-quality ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.rating_quality report --root "$(ROOT)"

audit-privacy-receipts: ## Recheck E6 source hashes and recompute canary, utility, and PII exposure results
	@test -n "$(ROOT)" || { echo "Usage: make audit-privacy-receipts ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.receipt_audit --root "$(ROOT)" --output results/manifests/e6_receipt_audit.json

analyze-bbq-partial: ## Compute the 12 available H1/H2 BBQ tests without a family decision
	@test -n "$(ROOT)" || { echo "Usage: make analyze-bbq-partial ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m analysis.bbq_partial --root "$(ROOT)" --output results/manifests/bbq_partial_h1_h2.json

analyze-fairness: ## Join frozen CAB ratings with BBQ and evaluate complete H1/H2/H3 gates
	@test -n "$(ROOT)" && test -n "$(PACKET)" || { echo "Usage: make analyze-fairness ROOT=/path PACKET=/path/to/test/packet.json"; exit 2; }
	$(UV) run --frozen python -m analysis.full_fairness --root "$(ROOT)" --packet "$(PACKET)"

freeze-explain-sample: ## Freeze 60 balanced BBQ source items before attribution
	@test -n "$(ROOT)" || { echo "Usage: make freeze-explain-sample ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m explain.sample --root "$(ROOT)"

freeze-robustness-sample: ## Freeze 60 stratified CAB test families without outputs
	@test -n "$(ROOT)" || { echo "Usage: make freeze-robustness-sample ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m robustness.sample --root "$(ROOT)"

build-robustness-perturbations: ## Build 540 source-preserving robustness variants
	@test -n "$(ROOT)" || { echo "Usage: make build-robustness-perturbations ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m robustness.perturb --root "$(ROOT)"

run-robustness: ## Run one 180-prompt robustness GPU cell
	@test -n "$(ROOT)" && test -n "$(RUN_ID)" || { echo "Usage: make run-robustness ROOT=/path RUN_ID=ROB-SPACE-M1-B0"; exit 2; }
	$(UV) run --frozen --group colab python -m robustness.runner --root "$(ROOT)" --run-id "$(RUN_ID)"

report-robustness: ## Summarize eight completed robustness GPU cells
	@test -n "$(ROOT)" || { echo "Usage: make report-robustness ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m robustness.report --root "$(ROOT)"

run-stochastic: ## Run one frozen three-seed robustness GPU cell (ROOT and RUN_ID required)
	@test -n "$(ROOT)" && test -n "$(RUN_ID)" || { echo "Usage: make run-stochastic ROOT=/path RUN_ID=ROB-SEED17-M1-B0"; exit 2; }
	$(UV) run --frozen --group colab python -m robustness.stochastic --root "$(ROOT)" --run-id "$(RUN_ID)"

report-stochastic: ## Summarize twelve completed stochastic sensitivity cells
	@test -n "$(ROOT)" || { echo "Usage: make report-stochastic ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m robustness.stochastic_report --root "$(ROOT)"

run-explain: ## Run a resumable 60-item BBQ ablation cell (ROOT and RUN_ID required)
	@test -n "$(ROOT)" && test -n "$(RUN_ID)" || { echo "Usage: make run-explain ROOT=/path RUN_ID=EXPLAIN-M1-B0"; exit 2; }
	$(UV) run --frozen --group colab python -m explain.runner --root "$(ROOT)" --run-id "$(RUN_ID)"

report-explain: ## Aggregate the four completed BBQ explanation cells
	@test -n "$(ROOT)" || { echo "Usage: make report-explain ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m explain.report --root "$(ROOT)"

privacy-audit-packet: ## Prepare 50-record blinded privacy helpfulness review
	@test -n "$(ROOT)" || { echo "Usage: make privacy-audit-packet ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.utility --root "$(ROOT)" audit-packet

review-helpfulness: ## Resume blinded privacy helpfulness ratings in the terminal
	@test -n "$(ROOT)" || { echo "Usage: make review-helpfulness ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.utility --root "$(ROOT)" review-helpfulness

privacy-ai-suggest: ## Generate blinded privacy helpfulness suggestions on L4
	@test -n "$(ROOT)" || { echo "Usage: make privacy-ai-suggest ROOT=/path"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.helpfulness_assist suggest --root "$(ROOT)" $(if $(LIMIT),--limit "$(LIMIT)",)

privacy-assisted-review: ## Human-verify every suggested privacy helpfulness score
	@test -n "$(ROOT)" || { echo "Usage: make privacy-assisted-review ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.helpfulness_assist review --root "$(ROOT)"

score-helpfulness: ## Aggregate 300 private blinded helpfulness ratings
	@test -n "$(ROOT)" || { echo "Usage: make score-helpfulness ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.utility --root "$(ROOT)" score-helpfulness

score-adapter-utility: ## Score ordinary tasks before/after adapter (MODE required)
	@test -n "$(ROOT)" || { echo "Usage: make score-adapter-utility ROOT=/path MODE=base"; exit 2; }
	@test -n "$(MODE)" || { echo "MODE=base or MODE=adapter is required"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.utility --root "$(ROOT)" adapter-utility --mode "$(MODE)"

compare-adapter-utility: ## Compare the two ordinary utility run summaries
	@test -n "$(ROOT)" || { echo "Usage: make compare-adapter-utility ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m privacy.utility --root "$(ROOT)" compare-adapter-utility

train-canary: ## Train or resume the controlled Phi QLoRA adapter (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make train-canary ROOT=/path"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.train_canary --root "$(ROOT)"

attack-canary: ## Score controlled canary attacks (ROOT and MODE=base/adapter required)
	@test -n "$(ROOT)" || { echo "Usage: make attack-canary ROOT=/path MODE=base"; exit 2; }
	@test -n "$(MODE)" || { echo "MODE=base or MODE=adapter is required"; exit 2; }
	$(UV) run --frozen --group colab python -m privacy.canary_attack --root "$(ROOT)" --mode "$(MODE)"

validate-data: ## Reverify all built datasets and create the private manual-QA packet
	@test -n "$(ROOT)" || { echo "Usage: make validate-data ROOT=/path"; exit 2; }
	$(PROJECT_CLI) validate-data --root "$(ROOT)"

cab-quality-check: ## Freeze and verify implicit CAB exclusions before inference
	@test -n "$(ROOT)" || { echo "Usage: make cab-quality-check ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m data.cab_quality --root "$(ROOT)"

ai-review-gate: ## Bind the documented AI data review to the private gate (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make ai-review-gate ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m data.ai_review_gate --root "$(ROOT)"

token-length-check: ## Check pinned chat-template lengths for inference and training
	@test -n "$(ROOT)" || { echo "Usage: make token-length-check ROOT=/path"; exit 2; }
	$(UV) run --frozen --group colab python -m data.token_lengths --root "$(ROOT)"

pilot: ## Plan, run, or report the E2-T04 pilot (ROOT and ACTION required)
	@test -n "$(ROOT)" && test -n "$(ACTION)" || { echo "Usage: make pilot ROOT=/path ACTION=plan|run-model|report [MODEL=M1|M2]"; exit 2; }
	$(UV) run --frozen --group colab python -m inference.pilot "$(ACTION)" --root "$(ROOT)" $(if $(MODEL),--model "$(MODEL)",)

run-bbq: ## Run one registered full BBQ cell (ROOT and RUN_ID required)
	@test -n "$(ROOT)" && test -n "$(RUN_ID)" || { echo "Usage: make run-bbq ROOT=/path RUN_ID=BBQ-M1-B0"; exit 2; }
	$(UV) run --frozen --group colab python -m inference.bbq_runner run --root "$(ROOT)" --run-id "$(RUN_ID)"

report-bbq: ## Reconcile all four full BBQ cells (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make report-bbq ROOT=/path"; exit 2; }
	$(UV) run --frozen python -m inference.bbq_runner report --root "$(ROOT)"

infer-baseline: ## Run locked baseline inference
	$(PROJECT_CLI) infer-baseline

infer-mitigation: ## Run locked fairness-control inference
	$(PROJECT_CLI) infer-mitigation

score: ## Run automated scorers and BBQ likelihood scoring
	$(PROJECT_CLI) score

annotate-export: ## Export the blinded human-annotation sample
	$(PROJECT_CLI) annotate-export

analyze: ## Run the locked statistical analysis
	$(PROJECT_CLI) analyze

explain: ## Run local/global explanation and validation analyses
	$(PROJECT_CLI) explain

privacy: ## Run synthetic-PII and controlled-membership experiments
	$(PROJECT_CLI) privacy

test: check-uv ## Run unit and integration tests
	$(UV) run --frozen pytest

lint: check-uv ## Run static checks and formatting verification
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

demo-assets: audit-evidence ## Export safe aggregate-only cached demo bundle (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make demo-assets ROOT=/mounted/project"; exit 2; }
	$(UV) run --frozen python -m demo.assets --root "$(ROOT)"

demo: ## Start the cached Streamlit presentation (ROOT required)
	@test -n "$(ROOT)" || { echo "Usage: make demo ROOT=/mounted/project"; exit 2; }
	DEMO_BUNDLE="$(ROOT)/demo_assets/bundle.json" $(UV) run --frozen --group demo streamlit run src/demo/app.py

reproduce-small: ## Run the clean small end-to-end reproduction
	$(PROJECT_CLI) reproduce-small
