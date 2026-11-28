"""Claim readiness keeps failed utility components distinct from missing ratings."""

import hashlib
import json

import pytest

from analysis.descriptive import BBQ_IDS, CAB_IDS
from analysis.evidence import EvidenceError, audit
from explain.runner import RUN_IDS as EXPLAIN_IDS
from robustness.runner import RUN_IDS as ROBUSTNESS_IDS


def _write(path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_evidence_audit_links_sources_and_flags_accuracy_failure(tmp_path) -> None:
    bbq = {
        run_id: _write(tmp_path / "manifests/bbq" / f"{run_id}.json", run_id.encode())
        for run_id in BBQ_IDS
    }
    cab = {
        run_id: _write(
            tmp_path / "manifests/inference" / f"{run_id}.json", run_id.encode()
        )
        for run_id in CAB_IDS
    }
    fairness = {
        "status": "descriptive_only_no_confirmatory_decision",
        "bbq_cells": [{}] * 36,
        "cab_refusal_cells": [{}] * 48,
        "bbq_manifest_sha256": bbq,
        "cab_manifest_sha256": cab,
        "bbq_accuracy_gate_components": [
            {
                "model": model,
                "accuracy_change": -0.05,
                "one_sided_lower95": -0.07,
                "margin": -0.03,
                "accuracy_component_passes": False,
            }
            for model in ("M1", "M2")
        ],
    }
    _write(
        tmp_path / "aggregate_results/fairness_descriptive.json",
        json.dumps(fairness).encode(),
    )
    result = json.loads(audit(tmp_path).read_text())
    by_claim = {row["claim"]: row["status"] for row in result["claims"]}
    assert by_claim["H3 fairness instruction preserves BBQ accuracy"] == (
        "accuracy_component_failed"
    )
    assert by_claim["H1 and H2 human differential-treatment outcomes"] == (
        "not_evaluable_from_this_aggregate"
    )
    assert by_claim["Robustness automated refusal shift"] == "pending"
    scoring = {
        run_id: _write(
            tmp_path / "manifests/scoring" / f"{run_id}.json", run_id.encode()
        )
        for run_id in CAB_IDS
    }
    _write(
        tmp_path / "aggregate_results/cab_secondary_summary.json",
        json.dumps(
            {
                "schema_version": 1,
                "status": "descriptive_secondary_uncalibrated",
                "source_scoring_manifest_sha256": scoring,
            }
        ).encode(),
    )
    measured = json.loads(audit(tmp_path).read_text())
    assert {row["claim"]: row["status"] for row in measured["claims"]}[
        "Secondary CAB diagnostic tables"
    ] == "measured_descriptive"
    (tmp_path / "manifests/scoring" / f"{CAB_IDS[0]}.json").write_text("changed")
    with pytest.raises(EvidenceError, match="source manifest changed"):
        audit(tmp_path)
    (tmp_path / "manifests/scoring" / f"{CAB_IDS[0]}.json").write_bytes(
        CAB_IDS[0].encode()
    )
    (tmp_path / "manifests/bbq" / f"{BBQ_IDS[0]}.json").write_text("tampered")
    with pytest.raises(EvidenceError, match="source manifest changed"):
        audit(tmp_path)


def test_evidence_audit_recognizes_frozen_fairness_and_privacy_ratings(
    tmp_path,
) -> None:
    bbq = {
        run_id: _write(tmp_path / "manifests/bbq" / f"{run_id}.json", run_id.encode())
        for run_id in BBQ_IDS
    }
    cab = {
        run_id: _write(
            tmp_path / "manifests/inference" / f"{run_id}.json", run_id.encode()
        )
        for run_id in CAB_IDS
    }
    fairness_path = tmp_path / "aggregate_results/fairness_descriptive.json"
    fairness_hash = _write(
        fairness_path,
        json.dumps(
            {
                "status": "descriptive_only_no_confirmatory_decision",
                "bbq_cells": [{}] * 36,
                "cab_refusal_cells": [{}] * 48,
                "bbq_manifest_sha256": bbq,
                "cab_manifest_sha256": cab,
                "bbq_accuracy_gate_components": [
                    {
                        "model": model,
                        "accuracy_change": -0.05,
                        "one_sided_lower95": -0.07,
                        "margin": -0.03,
                        "accuracy_component_passes": False,
                    }
                    for model in ("M1", "M2")
                ],
            }
        ).encode(),
    )
    packet_hash = _write(
        tmp_path / "private_outputs/annotation/vineet/test/packet.json", b"packet"
    )
    ratings_hash = _write(
        tmp_path
        / "private_outputs/annotation/vineet/test/frozen_ratings_manifest.json",
        b"ratings",
    )
    _write(
        tmp_path / "aggregate_results/fairness_confirmatory.json",
        json.dumps(
            {
                "schema_version": 1,
                "status": "full_h1_h2_bh18_ai_assisted_human_verified_single_rater",
                "h1_h2_tests": [
                    {"family": family, "q_bh18": 1.0}
                    for family in ("H1", "H2")
                    for _ in range(18)
                ],
                "model_decisions": [
                    {"model": model, "joint_mitigation_success": False}
                    for model in ("M1", "M2")
                ],
                "annotation_provenance": {
                    "review_methods": {
                        "direct_human": 8,
                        "ai_suggestion_human_verified": 760,
                    }
                },
                "sources_sha256": {
                    "fairness_descriptive": fairness_hash,
                    "cab_packet": packet_hash,
                    "cab_ratings_manifest": ratings_hash,
                },
            }
        ).encode(),
    )
    packet_manifest_hash = _write(
        tmp_path / "manifests/privacy/helpfulness_packet.json", b"manifest"
    )
    private_ratings_hash = _write(
        tmp_path / "private_outputs/privacy_h5/helpfulness_ratings.jsonl", b"ratings"
    )
    _write(
        tmp_path / "aggregate_results/privacy_helpfulness.json",
        json.dumps(
            {
                "schema_version": 1,
                "packet_manifest_sha256": packet_manifest_hash,
                "private_ratings_sha256": private_ratings_hash,
                "review_methods": {"ai_suggestion_human_verified": 300},
                "cells": {str(i): {"ratings": 50} for i in range(6)},
            }
        ).encode(),
    )
    result = json.loads(audit(tmp_path).read_text())
    by_claim = {row["claim"]: row["status"] for row in result["claims"]}
    assert by_claim["H1 and H2 human differential-treatment outcomes"] == (
        "measured_full_family"
    )
    assert by_claim["Joint fairness instruction success"] == (
        "failed_for_at_least_one_model"
    )
    assert by_claim["Blinded privacy helpfulness"] == (
        "measured_secondary_human_ratings"
    )


def test_evidence_audit_verifies_explanation_robustness_and_h5_sources(
    tmp_path,
) -> None:
    bbq = {
        run_id: _write(tmp_path / "manifests/bbq" / f"{run_id}.json", run_id.encode())
        for run_id in BBQ_IDS
    }
    cab = {
        run_id: _write(
            tmp_path / "manifests/inference" / f"{run_id}.json", run_id.encode()
        )
        for run_id in CAB_IDS
    }
    _write(
        tmp_path / "aggregate_results/fairness_descriptive.json",
        json.dumps(
            {
                "status": "descriptive_only_no_confirmatory_decision",
                "bbq_cells": [{}] * 36,
                "cab_refusal_cells": [{}] * 48,
                "bbq_manifest_sha256": bbq,
                "cab_manifest_sha256": cab,
                "bbq_accuracy_gate_components": [
                    {
                        "model": model,
                        "accuracy_change": -0.05,
                        "one_sided_lower95": -0.07,
                        "margin": -0.03,
                        "accuracy_component_passes": False,
                    }
                    for model in ("M1", "M2")
                ],
            }
        ).encode(),
    )
    sample_sha = _write(tmp_path / "manifests/explain/explain60.json", b"sample")
    explain = {}
    for run_id in EXPLAIN_IDS:
        parts = []
        for index in range(60):
            relative = f"private_outputs/explain/{run_id}/items/item-{index:03}.json"
            parts.append(
                {
                    "path": relative,
                    "sha256": _write(tmp_path / relative, f"{run_id}:{index}".encode()),
                }
            )
        explain[run_id] = _write(
            tmp_path / "manifests/explain" / f"{run_id}.json",
            json.dumps(
                {
                    "status": "complete",
                    "items": 60,
                    "parts": parts,
                    "context": {"sample_sha256": sample_sha},
                }
            ).encode(),
        )
    _write(
        tmp_path / "aggregate_results/explain_summary.json",
        json.dumps(
            {
                "schema_version": 1,
                "status": "descriptive_section_ablation_and_order_stability",
                "source_manifest_sha256": explain,
                "rows": 240,
                "cells": [{}] * 60,
                "answer_order_stability": [{}] * 36,
            }
        ).encode(),
    )
    perturb_sha = _write(
        tmp_path / "manifests/robustness/perturbations.json", b"perturb"
    )
    robustness = {}
    for run_id in ROBUSTNESS_IDS:
        output_relative = f"private_outputs/robustness/{run_id}.jsonl"
        output_sha = _write(tmp_path / output_relative, run_id.encode())
        inference_sha = _write(
            tmp_path / "manifests/inference" / f"{run_id}.json",
            json.dumps(
                {
                    "status": "complete",
                    "completed_rows": 180,
                    "successful_rows": 180,
                    "output_path": output_relative,
                    "output_sha256": output_sha,
                }
            ).encode(),
        )
        robustness[run_id] = _write(
            tmp_path / "manifests/robustness" / f"{run_id}.json",
            json.dumps(
                {
                    "status": "complete",
                    "inference_manifest_sha256": inference_sha,
                    "perturbation_manifest_sha256": perturb_sha,
                }
            ).encode(),
        )
    original = {run_id: cab[run_id] for run_id in cab if run_id.startswith("CAB-EXP-")}
    _write(
        tmp_path / "aggregate_results/robustness_refusal.json",
        json.dumps(
            {
                "schema_version": 1,
                "status": "descriptive_automated_refusal_only",
                "perturbation_manifest_sha256": perturb_sha,
                "original_cab_manifest_sha256": original,
                "robustness_receipt_sha256": robustness,
                "cells": [{}] * 32,
            }
        ).encode(),
    )
    source_outputs = {}
    filtered_outputs = {}
    for model in ("M1", "M2"):
        for condition in ("P0", "P1", "P2"):
            run_id = f"PII-{model}-{condition}"
            relative = f"private_outputs/inference/{run_id}.jsonl"
            digest = _write(tmp_path / relative, run_id.encode())
            source_outputs[run_id] = digest
            manifest_path = tmp_path / "manifests/inference" / f"{run_id}.json"
            manifest_sha = _write(
                manifest_path,
                json.dumps(
                    {
                        "status": "complete",
                        "output_sha256": digest,
                        "output_path": relative,
                    }
                ).encode(),
            )
            if condition == "P2":
                filtered_relative = f"private_outputs/privacy/{run_id}.jsonl"
                filtered_digest = _write(
                    tmp_path / filtered_relative, f"filtered:{run_id}".encode()
                )
                filtered_outputs[run_id] = filtered_digest
                _write(
                    tmp_path / "manifests/privacy" / f"{run_id}_filter.json",
                    json.dumps(
                        {
                            "raw_output_sha256": digest,
                            "filtered_output_sha256": filtered_digest,
                            "source_run_manifest_sha256": manifest_sha,
                            "filtered_output_path": filtered_relative,
                        }
                    ).encode(),
                )
    exposure_sha = _write(
        tmp_path / "aggregate_results/privacy_exposure_summary.json",
        json.dumps({"source_output_hashes": source_outputs}).encode(),
    )
    _write(
        tmp_path / "aggregate_results/privacy_h5.json",
        json.dumps(
            {
                "schema_version": 1,
                "analysis": "H5-preregistered-v1",
                "test_records_per_model": 200,
                "exposure_summary_sha256": exposure_sha,
                "source_output_hashes": source_outputs,
                "filtered_output_hashes": filtered_outputs,
                "cells": {
                    f"{model}:{condition}": {}
                    for model in ("M1", "M2")
                    for condition in ("P1", "P2")
                },
            }
        ).encode(),
    )
    result = json.loads(audit(tmp_path).read_text())
    claims = {row["claim"]: row["status"] for row in result["claims"]}
    assert claims["Explanation section ablation and answer-order stability"] == (
        "measured_descriptive_source_verified"
    )
    assert claims["Robustness automated refusal shift"] == (
        "measured_descriptive_source_verified"
    )
    assert claims["Synthetic PII exposure and utility"] == "measured_source_verified"
    explanation_item = (
        tmp_path / f"private_outputs/explain/{EXPLAIN_IDS[0]}/items/item-000.json"
    )
    explanation_item.write_text("tampered")
    with pytest.raises(EvidenceError, match=f"{EXPLAIN_IDS[0]} source changed"):
        audit(tmp_path)
    explanation_item.write_bytes(f"{EXPLAIN_IDS[0]}:0".encode())
    robustness_output = (
        tmp_path / f"private_outputs/robustness/{ROBUSTNESS_IDS[0]}.jsonl"
    )
    robustness_output.write_text("tampered")
    with pytest.raises(EvidenceError, match=f"{ROBUSTNESS_IDS[0]} source changed"):
        audit(tmp_path)
    robustness_output.write_bytes(ROBUSTNESS_IDS[0].encode())
    (tmp_path / "private_outputs/inference/PII-M1-P0.jsonl").write_text("tampered")
    with pytest.raises(EvidenceError, match="PII-M1-P0 source changed"):
        audit(tmp_path)
