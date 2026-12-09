"""Brute-force verification of the counting implementation.

The exhaustive reference enumerates every positive/negative pair, which is
only tractable for tiny inputs but removes any doubt about the closed-form
counting used by the API.
"""

from __future__ import annotations

import random
from fractions import Fraction

from app.metrics import histogram_stats, summarize_shards
from app.sampling import reshuffle_bins


def brute(bins: list[tuple[int, int, int]]) -> tuple[int, int, int, int, int, int]:
    pos = [score for score, p, _ in bins for _ in range(p)]
    neg = [score for score, _, n in bins for _ in range(n)]
    higher = equal = lower = 0
    for p in pos:
        for n in neg:
            if p > n:
                higher += 1
            elif p == n:
                equal += 1
            else:
                lower += 1
    return len(pos), len(neg), higher, equal, lower


def check_sample(bins: list[tuple[int, int, int]]) -> None:
    stats = histogram_stats(bins)
    assert (stats.positives, stats.negatives, stats.positive_higher, stats.equal, stats.positive_lower) == brute(bins)
    assert stats.wins_twice == 2 * stats.positive_higher + stats.equal


def test_bruteforce_random_histograms() -> None:
    rng = random.Random(12345)
    for _ in range(150):
        scores = rng.sample(range(-5, 8), rng.randint(1, 8))
        bins = [
            (score, rng.randint(0, 3), rng.randint(0, 3))
            for score in scores
            if rng.random() < 0.9
        ]
        check_sample(bins)


def test_bruteforce_random_shard_aggregation() -> None:
    rng = random.Random(98765)
    for _ in range(80):
        scores = list(range(-3, 6))
        bins = [(score, rng.randint(0, 3), rng.randint(0, 3)) for score in scores]
        shards = reshuffle_bins(rng.randrange(1_000_000), bins, rng.randint(1, 5))
        summary = summarize_shards(shards)
        check_sample(bins)
        expected = histogram_stats(bins)
        assert summary.full_batch == expected
        assert summary.invariants_hold
        if summary.within_shard.pair_count:
            assert summary.within_shard.auc_fraction == Fraction(
                summary.within_shard.wins_twice, 2 * summary.within_shard.pair_count
            )
        else:
            assert summary.within_shard.auc_fraction is None
        if summary.cross_shard.pair_count:
            assert summary.cross_shard.auc_fraction == Fraction(
                summary.cross_shard.wins_twice, 2 * summary.cross_shard.pair_count
            )
        else:
            assert summary.cross_shard.auc_fraction is None
