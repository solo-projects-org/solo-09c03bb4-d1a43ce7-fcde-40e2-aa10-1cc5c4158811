"""Tests for exact AUC/pair accounting and the audit API."""

from __future__ import annotations

from fractions import Fraction

import pytest
from fastapi.testclient import TestClient

from app.main import app, store
from app.metrics import histogram_stats, summarize_shards
from app.sampling import exact_auc, reshuffle_bins


@pytest.fixture()
def client() -> TestClient:
    store._snapshot = store._snapshot.__class__()
    store._versions.clear()
    return TestClient(app)


# --- hand-verified small examples -------------------------------------------


def test_perfect_separation() -> None:
    stats = histogram_stats([(1, 0, 3), (2, 4, 0)])
    assert stats.auc == 1.0
    assert (stats.positive_higher, stats.equal, stats.positive_lower) == (12, 0, 0)


def test_complete_tie() -> None:
    stats = histogram_stats([(5, 2, 3)])
    assert stats.auc == 0.5
    assert (stats.positive_higher, stats.equal, stats.positive_lower) == (0, 6, 0)


def test_known_small_auc() -> None:
    # positives at 1,2; negatives at 2,3
    # 1v2=0, 1v3=0, 2v2=0.5, 2v3=0 => 0.5/4 = 0.125
    stats = histogram_stats([(1, 1, 0), (2, 1, 1), (3, 0, 1)])
    assert stats.auc == 0.125
    assert stats.wins_twice == 1
    assert stats.pair_count == 4


def test_one_third_is_correctly_rounded() -> None:
    # 1 positive at 1, negatives at 0 and 2,2 => one win out of three pairs.
    stats = histogram_stats([(0, 0, 1), (1, 1, 0), (2, 0, 2)])
    assert stats.auc_fraction == Fraction(1, 3)
    assert stats.auc == 1 / 3  # correctly rounded double, no accumulated error


def test_no_pairs_is_empty() -> None:
    stats = histogram_stats([(1, 3, 0)])
    assert stats.pair_count == 0
    assert stats.auc is None
    assert stats.auc_fraction is None


def test_histogram_order_independence() -> None:
    ordered = histogram_stats([(1, 1, 0), (2, 1, 1), (3, 0, 1)])
    shuffled = histogram_stats([(3, 0, 1), (1, 1, 0), (2, 1, 1)])
    assert ordered == shuffled


# --- reshuffle invariance -----------------------------------------------------

ORIGINAL = [(1, 2, 5), (2, 3, 4), (3, 6, 1), (4, 1, 3), (5, 4, 0)]


@pytest.mark.parametrize("seed", [7, 2024, 99991])
def test_reshard_leaves_full_batch_auc_unchanged(seed: int) -> None:
    reference = exact_auc(ORIGINAL)
    assert reference is not None
    expected = float(reference)
    for shard_count in (2, 3, 5, 8):
        shards = reshuffle_bins(seed, ORIGINAL, shard_count)
        assert (
            sum(pos for shard in shards for _, pos, _ in shard)
            == sum(b[1] for b in ORIGINAL)
        )
        assert (
            sum(neg for shard in shards for _, _, neg in shard)
            == sum(b[2] for b in ORIGINAL)
        )
        summary = summarize_shards(shards)
        assert summary.full_batch.auc == expected
        assert summary.full_batch.wins_twice == histogram_stats(ORIGINAL).wins_twice
        assert summary.invariants_hold


def test_reshuffle_is_deterministic_for_seed() -> None:
    assert reshuffle_bins(11, ORIGINAL, 3) == reshuffle_bins(11, ORIGINAL, 3)


def test_within_shard_auc_matches_pair_weighted_sum() -> None:
    shards = [[(1, 2, 1), (3, 1, 2)], [(2, 1, 1), (4, 1, 0)]]
    summary = summarize_shards(shards)
    per = [histogram_stats(shard) for shard in shards]
    total_pairs = sum(stat.pair_count for stat in per)
    weighted = sum(stat.wins_twice for stat in per) / (2 * total_pairs)
    assert summary.within_shard.auc == weighted
    assert summary.within_shard.pair_count == total_pairs
    assert summary.cross_shard.pair_count == (
        summary.full_batch.pair_count - total_pairs
    )
    assert (
        summary.cross_shard.positive_higher
        + summary.cross_shard.equal
        + summary.cross_shard.positive_lower
        == summary.cross_shard.pair_count
    )
    assert summary.invariants_hold
