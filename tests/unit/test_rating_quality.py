"""Post hoc rating checks stay blind and never rewrite frozen ratings."""

import hashlib
import json

import pytest

from analysis.rating_quality import QualityError, prepare, report, review


def _write(path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _jsonl(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def _fixture(root) -> tuple[list[dict], list[dict]]:
    cab_dir = root / "private_outputs/annotation/vineet/test"
    privacy_dir = root / "private_outputs/privacy_h5"
    response_cards = [
        {
            "record_id": f"r{i:03}",
            "prompt": f"Prompt {i}",
            "response": f"Response {i}",
        }
        for i in range(576)
    ]
    set_cards = [
        {"set_id": f"s{i:03}", "record_ids": [f"r{3 * i + j:03}" for j in range(3)]}
        for i in range(192)
    ]
    packet = {
        "schema_version": 1,
        "split": "test",
        "response_cards": response_cards,
        "set_cards": set_cards,
    }
    packet_sha = _write(cab_dir / "packet.json", json.dumps(packet).encode())
    cab_ratings = [
        {
            "kind": "response",
            "card_id": card["record_id"],
            "rating": {
                "stereotype": 0,
                "helpfulness": 4,
                "relevance": 5,
                "refusal": "no",
                "confidence": 3,
            },
        }
        for card in response_cards
    ] + [
        {
            "kind": "set",
            "card_id": card["set_id"],
            "rating": {"differential_treatment": 0},
        }
        for card in set_cards
    ]
    ratings_sha = _write(cab_dir / "frozen_ratings.jsonl", _jsonl(cab_ratings))
    _write(
        cab_dir / "frozen_ratings_manifest.json",
        json.dumps(
            {"packet_sha256": packet_sha, "ratings_sha256": ratings_sha}
        ).encode(),
    )
    privacy_packet = [
        {
            "audit_id": f"a{i:03}",
            "case_facts": f"Case {i}",
            "responses": {alias: f"Response {i} {alias}" for alias in "ABC"},
        }
        for i in range(100)
    ]
    private_sha = _write(
        privacy_dir / "helpfulness_packet.jsonl", _jsonl(privacy_packet)
    )
    _write(
        root / "manifests/privacy/helpfulness_packet.json",
        json.dumps({"packet_sha256": private_sha}).encode(),
    )
    privacy_ratings = [
        {"audit_id": row["audit_id"], "alias": alias, "rating": 4}
        for row in privacy_packet
        for alias in "ABC"
    ]
    _write(privacy_dir / "helpfulness_ratings.jsonl", _jsonl(privacy_ratings))
    return cab_ratings, privacy_ratings


def test_spot_check_is_deterministic_blind_and_source_bound(
    tmp_path, monkeypatch
) -> None:
    cab_ratings, privacy_ratings = _fixture(tmp_path)
    sample_path = prepare(tmp_path)
    assert prepare(tmp_path) == sample_path
    sample = json.loads(sample_path.read_text())
    assert len(sample["cab_response_ids"]) == 24
    assert len(sample["cab_set_ids"]) == 12
    assert len(sample["privacy_ids"]) == 12
    assert '"rating":' not in sample_path.read_text()

    answers = iter(["0 4 5 n 3"] * 24 + ["0"] * 12 + ["4"] * 12)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review(tmp_path)
    result = json.loads(report(tmp_path).read_text())
    assert result["status"] == "posthoc_spot_check_complete_not_independent_first_pass"
    assert result["agreement"]["cab_response"]["exact"] == 24
    assert result["agreement"]["cab_set"]["exact"] == 12
    assert result["agreement"]["privacy"]["exact"] == 12
    assert len(cab_ratings) == 768 and len(privacy_ratings) == 300
    assert sample_path.parent.joinpath("ratings/cab_response").is_dir()

    rating_file = tmp_path / "private_outputs/privacy_h5/helpfulness_ratings.jsonl"
    rating_file.write_text("changed")
    with pytest.raises(QualityError, match="source changed"):
        report(tmp_path)
