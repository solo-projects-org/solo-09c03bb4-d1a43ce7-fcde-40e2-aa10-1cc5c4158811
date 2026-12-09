"""Utilities: deterministic re-sharding and exact AUC reference values."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Sequence

from .metrics import Bin, histogram_stats


def reshuffle_bins(seed: int, bins: Sequence[Bin], shard_count: int) -> list[list[Bin]]:
    """Redistribute counted examples over shards with a fixed seed.

    Examples are expanded only for shuffling; the split is deterministic for
    a given ``seed``, ``bins`` and ``shard_count``.  Each returned shard is
    sorted by score and contains non-zero counts only.
    """

    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    pool: list[tuple[int, int]] = []
    for score, pos, neg in bins:
        pool.extend((score, 1) for _ in range(pos))
        pool.extend((score, -1) for _ in range(neg))
    rng = random.Random(seed)
    rng.shuffle(pool)

    shards: list[list[Bin]] = []
    for index in range(shard_count):
        counts: dict[int, list[int]] = {}
        for score, label in pool[index::shard_count]:
            slot = counts.setdefault(score, [0, 0])
            slot[0 if label == 1 else 1] += 1
        shards.append([(s, c[0], c[1]) for s, c in sorted(counts.items())])
    return shards


def exact_auc(bins: Sequence[Bin]) -> Fraction | None:
    """Exact reference AUC, for tests and documentation examples."""

    stats = histogram_stats(bins)
    return stats.auc_fraction
