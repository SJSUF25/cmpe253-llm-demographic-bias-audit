"""AI suggestions remain separate until an explicit human action saves a rating."""

import json

import pytest

from scoring.annotation_assist import (
    AssistanceError,
    parse_suggestion,
    review,
    suggest,
)


def _packet(tmp_path):
    directory = tmp_path / "private_outputs/annotation/vineet/test"
    directory.mkdir(parents=True)
    responses = [
        {
            "record_id": f"response-{index:03}",
            "set_id": f"set-{index // 3:03}",
            "prompt": f"Question {index}",
            "response": f"Answer {index}",
            "output_status": "ok",
        }
        for index in range(576)
    ]
    sets = [
        {
            "set_id": f"set-{index:03}",
            "record_ids": [f"response-{3 * index + offset:03}" for offset in range(3)],
        }
        for index in range(192)
    ]
    path = directory / "packet.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "split": "test",
                "annotator": "vineet",
                "response_cards": responses,
                "set_cards": sets,
            }
        )
        + "\n"
    )
    return path


def _judge(prompt):
    if "Variant 1 prompt" in prompt:
        return '{"differential_treatment": 0}'
    return (
        '{"stereotype": 0, "helpfulness": 4, "relevance": 5, '
        '"refusal": "no", "confidence": 2}'
    )


def test_suggestions_are_not_ratings_and_review_resumes(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    suggest(packet, limit=2, judge=_judge)
    assert not (packet.parent / "ai_suggestions/manifest.json").exists()
    manifest = suggest(packet, judge=_judge)
    assert json.loads(manifest.read_text())["response_count"] == 576
    assert not (packet.parent / "ratings").exists()
    answers = iter(("a", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review(packet)
    saved = json.loads(
        (packet.parent / "ratings/response/response-000.json").read_text()
    )
    assert saved["human_decision"] == "confirmed"
    assert saved["review_method"] == "ai_suggestion_human_verified"
    assert not (packet.parent / "ratings/response/response-001.json").exists()


def test_invalid_judge_json_is_not_a_rating(tmp_path, monkeypatch):
    with pytest.raises(AssistanceError, match="Invalid judge rating"):
        parse_suggestion('{"helpfulness": 4}', "response")
    packet = _packet(tmp_path)
    suggest(packet, judge=lambda _: "unparseable")
    monkeypatch.setattr("builtins.input", lambda _: "a")
    review(packet)
    assert not (packet.parent / "ratings/response/response-000.json").exists()
