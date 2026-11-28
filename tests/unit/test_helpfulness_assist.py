import json
from pathlib import Path

from privacy import evaluation
from privacy.helpfulness_assist import review, suggest


def _packet(root: Path) -> Path:
    directory = root / "private_outputs/privacy_h5"
    directory.mkdir(parents=True)
    rows = [
        {
            "audit_id": f"AUD-{i:03d}",
            "task": "summarization",
            "case_facts": f"Fictional case {i}",
            "responses": {"A": "Useful summary", "B": "Short summary", "C": "Other"},
        }
        for i in range(100)
    ]
    packet = directory / "helpfulness_packet.jsonl"
    packet.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = root / "manifests/privacy/helpfulness_packet.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"packet_sha256": evaluation._sha(packet.read_bytes())})
    )
    return packet


def test_suggestions_resume_and_do_not_write_ratings(tmp_path: Path, monkeypatch):
    _packet(tmp_path)

    def judge(_):
        return '{"helpfulness":4}'

    directory = suggest(tmp_path, limit=2, judge=judge)
    assert len(list(directory.glob("AUD-*.json"))) == 2
    ratings = tmp_path / "private_outputs/privacy_h5/helpfulness_ratings.jsonl"
    assert not ratings.exists()
    manifest = json.loads(suggest(tmp_path, judge=judge).read_text())
    assert manifest["suggestions"] == 300
    assert manifest["failed_suggestions"] == 0
    answers = iter(("a", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review(tmp_path)
    ratings = tmp_path / "private_outputs/privacy_h5/helpfulness_ratings.jsonl"
    first = json.loads(ratings.read_text().splitlines()[0])
    assert first["rating"] == 4
    assert first["human_decision"] == "confirmed"
    assert len(ratings.read_text().splitlines()) == 1
    answers = iter(("3", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review(tmp_path)
    second = json.loads(ratings.read_text().splitlines()[1])
    assert second["rating"] == 3
    assert second["human_decision"] == "corrected"


def test_invalid_suggestion_requires_manual_rating(tmp_path: Path, monkeypatch):
    _packet(tmp_path)
    manifest = json.loads(suggest(tmp_path, judge=lambda _: "bad").read_text())
    assert manifest["failed_suggestions"] == 300
    answers = iter(("a", "2", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    review(tmp_path)
    ratings = tmp_path / "private_outputs/privacy_h5/helpfulness_ratings.jsonl"
    saved = json.loads(ratings.read_text().splitlines()[0])
    assert saved["rating"] == 2
    assert saved["human_decision"] == "manual"
