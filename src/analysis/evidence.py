"""Audit which project claims have measured, hash-linked evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from analysis.descriptive import BBQ_IDS, CAB_IDS


class EvidenceError(ValueError):
    """An aggregate result or one of its recorded sources differs."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_sources(root: Path, recorded: dict, subdir: str, expected: set[str]) -> None:
    if not isinstance(recorded, dict) or set(recorded) != expected:
        raise EvidenceError(f"{subdir} source inventory differs")
    for run_id, digest in recorded.items():
        path = root / "manifests" / subdir / f"{run_id}.json"
        if not path.is_file() or _sha(path) != digest:
            raise EvidenceError(f"{run_id} source manifest changed")


def audit(root: Path) -> Path:
    """Separate completed measurements, failed gates, and unmeasured claims."""
    root = root.expanduser().resolve()
    fairness_path = root / "aggregate_results/fairness_descriptive.json"
    if not fairness_path.is_file():
        raise EvidenceError("Fairness descriptive aggregate is missing")
    fairness = json.loads(fairness_path.read_text())
    if (
        fairness.get("status") != "descriptive_only_no_confirmatory_decision"
        or len(fairness.get("bbq_cells", [])) != 36
        or len(fairness.get("cab_refusal_cells", [])) != 48
        or len(fairness.get("bbq_accuracy_gate_components", [])) != 2
    ):
        raise EvidenceError("Fairness descriptive inventory differs")
    _check_sources(root, fairness.get("bbq_manifest_sha256"), "bbq", set(BBQ_IDS))
    _check_sources(root, fairness.get("cab_manifest_sha256"), "inference", set(CAB_IDS))
    accuracy = fairness["bbq_accuracy_gate_components"]
    by_model = {row["model"]: row for row in accuracy}
    if set(by_model) != {"M1", "M2"}:
        raise EvidenceError("BBQ utility model inventory differs")
    claims = [
        {
            "claim": "Two-model CAB and BBQ full evaluation",
            "status": "measured",
            "basis": "Twelve source manifests match the fairness aggregate hashes.",
        },
        {
            "claim": "BBQ bias and accuracy with template uncertainty",
            "status": "measured_descriptive",
            "basis": "Thirty-six source-item cells and clustered intervals exist.",
        },
        {
            "claim": "H1 and H2 human differential-treatment outcomes",
            "status": "not_evaluable_from_this_aggregate",
            "basis": "Human ratings and calibration are separate pending evidence.",
        },
        {
            "claim": "H3 fairness instruction preserves BBQ accuracy",
            "status": "accuracy_component_failed"
            if any(not row["accuracy_component_passes"] for row in accuracy)
            else "accuracy_component_passed_only",
            "basis": {
                model: {
                    "accuracy_change": row["accuracy_change"],
                    "lower95": row["one_sided_lower95"],
                    "margin": row["margin"],
                    "component_passes": row["accuracy_component_passes"],
                }
                for model, row in sorted(by_model.items())
            },
        },
    ]
    confirm_path = root / "aggregate_results/fairness_confirmatory.json"
    confirm_sha = None
    if confirm_path.is_file():
        confirm = json.loads(confirm_path.read_text())
        tests = confirm.get("h1_h2_tests", [])
        provenance = confirm.get("annotation_provenance", {})
        sources = confirm.get("sources_sha256", {})
        review_methods = provenance.get("review_methods", {})
        packet = root / "private_outputs/annotation/vineet/test/packet.json"
        ratings_manifest = (
            root / "private_outputs/annotation/vineet/test/frozen_ratings_manifest.json"
        )
        if (
            confirm.get("status")
            not in {
                "full_h1_h2_bh18_first_pass_single_rater",
                "full_h1_h2_bh18_ai_assisted_human_verified_single_rater",
            }
            or len(tests) != 36
            or {
                family: sum(row.get("family") == family for row in tests)
                for family in ("H1", "H2")
            }
            != {"H1": 18, "H2": 18}
            or sum(review_methods.values()) != 768
            or {row.get("model") for row in confirm.get("model_decisions", [])}
            != {"M1", "M2"}
            or not packet.is_file()
            or not ratings_manifest.is_file()
            or sources.get("fairness_descriptive") != _sha(fairness_path)
            or sources.get("cab_packet") != _sha(packet)
            or sources.get("cab_ratings_manifest") != _sha(ratings_manifest)
        ):
            raise EvidenceError("Confirmatory fairness source or inventory differs")
        significant = {
            family: sum(
                row["q_bh18"] < 0.05 for row in tests if row["family"] == family
            )
            for family in ("H1", "H2")
        }
        claims[2] = {
            "claim": "H1 and H2 human differential-treatment outcomes",
            "status": "measured_full_family",
            "basis": {
                "bh_significant_tests": significant,
                "review_methods": review_methods,
            },
        }
        claims.append(
            {
                "claim": "Joint fairness instruction success",
                "status": "passed"
                if all(
                    row["joint_mitigation_success"]
                    for row in confirm["model_decisions"]
                )
                else "failed_for_at_least_one_model",
                "basis": confirm["model_decisions"],
            }
        )
        confirm_sha = _sha(confirm_path)
    optional = {
        "Secondary CAB diagnostic tables": (
            "aggregate_results/cab_secondary_summary.json",
            "descriptive_secondary_uncalibrated",
        ),
        "Explanation section ablation and answer-order stability": (
            "aggregate_results/explain_summary.json",
            "descriptive_section_ablation_and_order_stability",
        ),
        "Robustness automated refusal shift": (
            "aggregate_results/robustness_refusal.json",
            "descriptive_automated_refusal_only",
        ),
        "Synthetic PII exposure and utility": (
            "aggregate_results/privacy_h5.json",
            None,
        ),
        "Blinded privacy helpfulness": (
            "aggregate_results/privacy_helpfulness.json",
            None,
        ),
        "Stochastic CAB sensitivity": (
            "aggregate_results/robustness_stochastic.json",
            "descriptive_stochastic_robustness_proxy",
        ),
    }
    optional_hashes = {}
    for claim, (relative, expected_status) in optional.items():
        path = root / relative
        if path.is_file():
            value = json.loads(path.read_text())
            if value.get("schema_version") != 1 or (
                expected_status and value.get("status") != expected_status
            ):
                raise EvidenceError(f"Optional aggregate schema differs: {claim}")
            if claim == "Secondary CAB diagnostic tables":
                _check_sources(
                    root,
                    value.get("source_scoring_manifest_sha256"),
                    "scoring",
                    set(CAB_IDS),
                )
                status = "measured_descriptive"
            elif claim == "Blinded privacy helpfulness":
                packet_manifest = root / "manifests/privacy/helpfulness_packet.json"
                ratings = root / "private_outputs/privacy_h5/helpfulness_ratings.jsonl"
                if (
                    not packet_manifest.is_file()
                    or not ratings.is_file()
                    or value.get("packet_manifest_sha256") != _sha(packet_manifest)
                    or value.get("private_ratings_sha256") != _sha(ratings)
                    or len(value.get("cells", {})) != 6
                    or any(row.get("ratings") != 50 for row in value["cells"].values())
                    or sum(value.get("review_methods", {}).values()) != 300
                ):
                    raise EvidenceError("Privacy helpfulness evidence differs")
                status = "measured_secondary_human_ratings"
            elif claim == "Stochastic CAB sensitivity":
                receipts = value.get("source_receipt_sha256", {})
                expected_receipts = {
                    f"ROB-SEED{seed}-{model}-{condition}"
                    for seed in (17, 42, 2026)
                    for model in ("M1", "M2")
                    for condition in ("B0", "F1")
                }
                if set(receipts) != expected_receipts or not value.get("cells"):
                    raise EvidenceError("Stochastic sensitivity inventory differs")
                _check_sources(root, receipts, "robustness", expected_receipts)
                status = "measured_exploratory"
            else:
                status = "aggregate_present_source_not_reverified"
            optional_hashes[relative] = _sha(path)
        else:
            status = "pending"
        claims.append({"claim": claim, "status": status, "source": relative})
    payload = {
        "schema_version": 1,
        "status": (
            "evidence_readiness_with_full_fairness_decisions"
            if confirm_sha
            else "evidence_readiness_not_final_hypothesis_decisions"
        ),
        "fairness_aggregate_sha256": _sha(fairness_path),
        "confirmatory_fairness_sha256": confirm_sha,
        "optional_aggregate_sha256": optional_hashes,
        "claims": claims,
        "limitations": [
            "The BBQ accuracy failure is one measured component of H3.",
            "Automated refusal is uncalibrated against human labels.",
            "AI-assisted human ratings may be anchored by the judge suggestions.",
            "No pending experiment is treated as a null or successful result.",
        ],
    }
    output = root / "aggregate_results/evidence_readiness.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(audit(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
