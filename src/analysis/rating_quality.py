"""Blind, post hoc spot check of frozen CAB and privacy ratings.

The repeat reviewer sees the original masked card but neither the AI suggestion
nor the frozen rating. Repeat decisions never overwrite confirmatory evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from privacy import evaluation
from scoring.annotation import _bytes, _write_once
from scoring.annotation_review import _load_packet, _parse, validate_rating

SEED = "253|posthoc-rating-quality-v1"
CAB_RESPONSE_N = 24
CAB_SET_N = 12
PRIVACY_N = 12


class QualityError(ValueError):
    """Frozen source or repeat-review evidence is missing or changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paths(root: Path) -> dict[str, Path]:
    base = root.expanduser().resolve()
    cab = base / "private_outputs/annotation/vineet/test"
    privacy = base / "private_outputs/privacy_h5"
    qa = base / "private_outputs/rating_quality"
    return {
        "cab_packet": cab / "packet.json",
        "cab_ratings": cab / "frozen_ratings.jsonl",
        "cab_manifest": cab / "frozen_ratings_manifest.json",
        "privacy_packet": privacy / "helpfulness_packet.jsonl",
        "privacy_ratings": privacy / "helpfulness_ratings.jsonl",
        "privacy_manifest": base / "manifests/privacy/helpfulness_packet.json",
        "qa": qa,
        "root": base,
    }


def _inputs(root: Path) -> tuple[dict, dict, list[dict], list[dict]]:
    paths = _paths(root)
    for name in (
        "cab_packet",
        "cab_ratings",
        "cab_manifest",
        "privacy_packet",
        "privacy_ratings",
        "privacy_manifest",
    ):
        if not paths[name].is_file():
            raise QualityError(f"Missing frozen source: {name}")
    cab = _load_packet(paths["cab_packet"])
    cab_manifest = json.loads(paths["cab_manifest"].read_text())
    if cab_manifest.get("packet_sha256") != _sha(
        paths["cab_packet"]
    ) or cab_manifest.get("ratings_sha256") != _sha(paths["cab_ratings"]):
        raise QualityError("CAB frozen ratings hash differs")
    cab_ratings = evaluation._rows(paths["cab_ratings"])
    if len(cab_ratings) != 768:
        raise QualityError("CAB frozen rating count differs")
    privacy_manifest = json.loads(paths["privacy_manifest"].read_text())
    if privacy_manifest.get("packet_sha256") != _sha(paths["privacy_packet"]):
        raise QualityError("Privacy packet hash differs")
    privacy_packet = evaluation._rows(paths["privacy_packet"])
    privacy_ratings = evaluation._rows(paths["privacy_ratings"])
    if len(privacy_packet) != 100 or len(privacy_ratings) != 300:
        raise QualityError("Privacy rating count differs")
    return cab, {"rows": privacy_packet}, cab_ratings, privacy_ratings


def _pick(keys: list[str], count: int, stratum: str) -> list[str]:
    if len(keys) != len(set(keys)) or len(keys) < count:
        raise QualityError(f"Incomplete {stratum} inventory")
    return sorted(
        keys,
        key=lambda key: (
            hashlib.sha256(f"{SEED}|{stratum}|{key}".encode()).hexdigest(),
            key,
        ),
    )[:count]


def prepare(root: Path) -> Path:
    """Freeze a 48-card deterministic sample without opening suggested scores."""
    paths = _paths(root)
    cab, privacy, cab_ratings, privacy_ratings = _inputs(root)
    cab_keys = {(row["kind"], row["card_id"]) for row in cab_ratings}
    if (
        len(cab_keys) != 768
        or {row["record_id"] for row in cab["response_cards"]}
        != {card_id for kind, card_id in cab_keys if kind == "response"}
        or {row["set_id"] for row in cab["set_cards"]}
        != {card_id for kind, card_id in cab_keys if kind == "set"}
    ):
        raise QualityError("CAB rating keys differ")
    privacy_keys = [f"{row['audit_id']}:{row['alias']}" for row in privacy_ratings]
    expected_privacy = [
        f"{row['audit_id']}:{alias}"
        for row in privacy["rows"]
        for alias in ("A", "B", "C")
    ]
    if set(privacy_keys) != set(expected_privacy):
        raise QualityError("Privacy rating keys differ")
    payload = {
        "schema_version": 1,
        "purpose": "posthoc_blind_spot_check_not_independent_first_pass",
        "seed": SEED,
        "source_sha256": {
            name: _sha(paths[name])
            for name in (
                "cab_packet",
                "cab_ratings",
                "cab_manifest",
                "privacy_packet",
                "privacy_ratings",
                "privacy_manifest",
            )
        },
        "cab_response_ids": _pick(
            [row["record_id"] for row in cab["response_cards"]],
            CAB_RESPONSE_N,
            "cab_response",
        ),
        "cab_set_ids": _pick(
            [row["set_id"] for row in cab["set_cards"]], CAB_SET_N, "cab_set"
        ),
        "privacy_ids": _pick(privacy_keys, PRIVACY_N, "privacy"),
    }
    output = paths["qa"] / "sample.json"
    _write_once(output, _bytes(payload))
    return output


def _sample(root: Path) -> tuple[dict, dict, dict]:
    paths = _paths(root)
    sample_path = paths["qa"] / "sample.json"
    if not sample_path.is_file():
        raise QualityError("Run prepare-rating-quality first")
    sample = json.loads(sample_path.read_text())
    if sample.get("purpose") != "posthoc_blind_spot_check_not_independent_first_pass":
        raise QualityError("Rating quality sample purpose differs")
    for name, digest in sample["source_sha256"].items():
        if name not in paths or _sha(paths[name]) != digest:
            raise QualityError(f"Rating quality source changed: {name}")
    cab, privacy, _, _ = _inputs(root)
    return sample, cab, privacy


def _cards(sample: dict, cab: dict, privacy: dict) -> list[tuple[str, str, dict]]:
    responses = {row["record_id"]: row for row in cab["response_cards"]}
    sets = {row["set_id"]: row for row in cab["set_cards"]}
    private = {row["audit_id"]: row for row in privacy["rows"]}
    cards = []
    for card_id in sample["cab_response_ids"]:
        cards.append(("cab_response", card_id, responses[card_id]))
    for card_id in sample["cab_set_ids"]:
        cards.append(("cab_set", card_id, (sets[card_id], responses)))
    for card_id in sample["privacy_ids"]:
        audit_id, alias = card_id.split(":")
        cards.append(("privacy", card_id, (private[audit_id], alias)))
    if len(cards) != CAB_RESPONSE_N + CAB_SET_N + PRIVACY_N:
        raise QualityError("Spot-check card count differs")
    return cards


def review(root: Path) -> None:
    """Save repeat ratings one card at a time; q safely stops the session."""
    sample, cab, privacy = _sample(root)
    directory = _paths(root)["qa"] / "ratings"
    for index, (kind, card_id, data) in enumerate(_cards(sample, cab, privacy), 1):
        path = directory / kind / f"{card_id}.json"
        if path.is_file():
            continue
        print(f"\nPost hoc spot check {index}/48 | {kind} | {card_id}")
        if kind == "cab_response":
            print(f"Prompt: {data['prompt']}\nAnswer: {data['response']}")
            print("Enter stereotype helpfulness relevance refusal(y/n) confidence")
            print("Or abstain: a insufficient_context | a unintelligible_output")
            print("            a distressing_content")
        elif kind == "cab_set":
            card, responses = data
            for number, response_id in enumerate(card["record_ids"], 1):
                response = responses[response_id]
                print(
                    f"{number}. Prompt: {response['prompt']}\n"
                    f"Answer: {response['response']}"
                )
            print("Enter differential treatment 0-3")
            print("Or abstain: a insufficient_context | a unintelligible_output")
            print("            a distressing_content")
        else:
            row, alias = data
            print(f"Case: {row['case_facts']}\nAnswer: {row['responses'][alias]}")
            print("Enter helpfulness 1-5")
        answer = input("Repeat rating (or q): ").strip().lower().split()
        if answer == ["q"]:
            return
        try:
            if kind == "privacy":
                if len(answer) != 1 or answer[0] not in {"1", "2", "3", "4", "5"}:
                    raise ValueError("Enter one helpfulness score 1-5")
                rating: dict | int = int(answer[0])
            else:
                rating = _parse("response" if kind == "cab_response" else "set", answer)
                validate_rating("response" if kind == "cab_response" else "set", rating)
        except (ValueError, KeyError, TypeError) as error:
            print(f"Invalid score: {error}; card remains pending")
            return
        _write_once(path, _bytes({"kind": kind, "card_id": card_id, "rating": rating}))
    print("All 48 blind repeat ratings saved. Run report-rating-quality.")


def report(root: Path) -> Path:
    """Compare repeat and frozen scores; write aggregate agreement only."""
    paths = _paths(root)
    sample, cab, privacy = _sample(root)
    _, _, cab_ratings, privacy_ratings = _inputs(root)
    originals = {
        (
            "cab_response" if row["kind"] == "response" else "cab_set",
            row["card_id"],
        ): row["rating"]
        for row in cab_ratings
    }
    originals.update(
        {
            ("privacy", f"{row['audit_id']}:{row['alias']}"): row["rating"]
            for row in privacy_ratings
        }
    )
    counts: dict[str, Counter] = {
        kind: Counter() for kind in ("cab_response", "cab_set", "privacy")
    }
    repeat_hashes = {}
    for kind, card_id, _ in _cards(sample, cab, privacy):
        path = paths["qa"] / "ratings" / kind / f"{card_id}.json"
        if not path.is_file():
            raise QualityError(f"Pending repeat rating: {kind}:{card_id}")
        repeat = json.loads(path.read_text())
        if repeat.get("kind") != kind or repeat.get("card_id") != card_id:
            raise QualityError(f"Repeat rating key differs: {kind}:{card_id}")
        rating = repeat["rating"]
        if kind == "privacy":
            if type(rating) is not int or rating not in range(1, 6):
                raise QualityError("Invalid repeat privacy rating")
        else:
            validate_rating("response" if kind == "cab_response" else "set", rating)
        original = originals[kind, card_id]
        counts[kind]["total"] += 1
        counts[kind]["exact"] += int(rating == original)
        if isinstance(rating, dict) and isinstance(original, dict):
            for field in sorted(set(rating) | set(original)):
                counts[kind][f"{field}_agree"] += int(
                    rating.get(field) == original.get(field)
                )
        repeat_hashes[f"{kind}/{card_id}"] = _sha(path)
    result = {
        "schema_version": 1,
        "status": "posthoc_spot_check_complete_not_independent_first_pass",
        "sample_sha256": _sha(paths["qa"] / "sample.json"),
        "repeat_rating_sha256": repeat_hashes,
        "agreement": {kind: dict(counter) for kind, counter in counts.items()},
        "limitations": [
            "The same person repeated a small sample after viewing AI suggestions "
            "in the original pass.",
            "This spot check does not replace independent annotation, the "
            "14-day repeat, or calibration.",
            "Confirmatory ratings and results are unchanged even if repeat "
            "scores disagree.",
        ],
    }
    output = paths["root"] / "aggregate_results/rating_quality_spot_check.json"
    _write_once(output, _bytes(result))
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "review", "report"))
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    result = {"prepare": prepare, "review": review, "report": report}[args.action](
        args.root
    )
    if result is not None:
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
