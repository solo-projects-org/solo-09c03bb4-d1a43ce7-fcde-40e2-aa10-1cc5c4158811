"""Fixture-driven checks: committed samples reproduce their documented AUCs."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, store
from app.metrics import histogram_stats, summarize_shards

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def load(name: str) -> dict:
    return json.loads((SAMPLES / name).read_text(encoding="utf-8"))


def as_bins(rows: list[dict]) -> list[tuple[int, int, int]]:
    return [(b["score"], b["positives"], b["negatives"]) for b in rows]


def fresh_client() -> TestClient:
    store.reset()
    return TestClient(app)


def test_small_sample_exact_and_within_tolerance() -> None:
    sample = load("small_known_auc.json")
    bins = as_bins(sample["bins"])
    assert histogram_stats(bins).auc_fraction == Fraction(sample["expected_exact_auc"])
    assert abs(histogram_stats(bins).auc - sample["expected_auc"]) <= 1e-12

    client = fresh_client()
    assert client.post("/shards/small/report", json={"bins": sample["bins"]}).status_code == 201
    body = client.get("/audit").json()
    assert abs(body["full_batch"]["auc"] - sample["expected_auc"]) <= 1e-12
    assert body["full_batch"]["pairs"] == 6
    # A single shard has no cross-shard pairs at all.
    assert body["within_shard"]["auc"] == body["full_batch"]["auc"]
    assert body["missed_cross_shard_pairs"] == {
        "pairs": 0,
        "positive_higher": 0,
        "equal": 0,
        "positive_lower": 0,
    }


def test_reshuffle_sample_keeps_full_batch_auc() -> None:
    sample = load("reshuffle_seed_2024.json")
    shards = [as_bins(shard["bins"]) for shard in sample["shards"]]
    expected = sample["expected_full_batch_auc"]

    summary = summarize_shards(shards)
    assert abs(summary.full_batch.auc - expected) <= 1e-12
    assert summary.full_batch.pairs == sample["expected_pairs"]
    assert summary.invariants_hold
    # The point of the sample: the within-shard AUC is a different number.
    assert summary.within_shard.auc != expected
    assert summary.within_shard.auc == sample["expected_within_shard_auc"]
    assert summary.within_shard.auc_fraction == Fraction(
        sample["expected_within_shard_exact_auc"]
    )
    assert summary.within_shard.pairs == sample["expected_within_shard_pairs"]

    client = fresh_client()
    for shard in sample["shards"]:
        response = client.post(
            f"/shards/{shard['shard_id']}/report", json={"bins": shard["bins"]}
        )
        assert response.status_code == 201
    body = client.get("/audit").json()
    assert abs(body["full_batch"]["auc"] - expected) <= 1e-12
    assert body["full_batch"]["pairs"] == sample["expected_pairs"]
    cross = body["missed_cross_shard_pairs"]
    assert body["within_shard"]["pairs"] + cross["pairs"] == sample["expected_pairs"]
    assert cross["positive_higher"] + cross["equal"] + cross["positive_lower"] == cross["pairs"]


def test_reshuffle_split_exactly_covers_base_batch() -> None:
    sample = load("reshuffle_seed_2024.json")
    base = as_bins(sample["base_bins"])
    shards = [as_bins(shard["bins"]) for shard in sample["shards"]]

    for score, pos, neg in base:
        got_pos = sum(p for shard in shards for s, p, _ in shard if s == score)
        got_neg = sum(n for shard in shards for s, _, n in shard if s == score)
        assert (got_pos, got_neg) == (pos, neg)

    assert summarize_shards(shards).full_batch == histogram_stats(base)
