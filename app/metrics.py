"""Exact ROC AUC and pair accounting from integer-score histograms.

Each bin is ``(score, positive_count, negative_count)``.  AUC is the mean
score over every positive/negative pair, where a positive scored above a
negative contributes 1, a tie contributes 0.5, and a lower positive score
contributes 0.

All pair counts and ``wins_twice`` values are integers.  Therefore the
returned float AUC is obtained by one correctly-rounded division and no
intermediate floating point arithmetic is involved.

Pair counts are tracked explicitly rather than derived from example totals.
That matters when aggregating shards: the number of valid pairs is the sum
of each shard's positive*negative products, not (sum positives) * (sum
negatives).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

Bin = tuple[int, int, int]


@dataclass(frozen=True)
class PairStats:
    """Exact pair statistics for a set of score bins.

    ``positives``/``negatives`` are example totals for display.  ``pairs`` is
    the number of positive/negative pairs actually counted; it is not
    necessarily ``positives * negatives`` after shard aggregation.
    """

    positives: int
    negatives: int
    pairs: int
    positive_higher: int
    equal: int
    positive_lower: int
    # 2 * wins + (0.5-contributions counted as 1), i.e. 2W + E.
    wins_twice: int

    @property
    def pair_count(self) -> int:
        return self.pairs

    @property
    def auc(self) -> float | None:
        if self.pairs == 0:
            return None
        return self.wins_twice / (2 * self.pairs)

    @property
    def auc_fraction(self) -> Fraction | None:
        if self.pairs == 0:
            return None
        return Fraction(self.wins_twice, 2 * self.pairs)

    def __add__(self, other: "PairStats") -> "PairStats":
        return PairStats(
            positives=self.positives + other.positives,
            negatives=self.negatives + other.negatives,
            pairs=self.pairs + other.pairs,
            positive_higher=self.positive_higher + other.positive_higher,
            equal=self.equal + other.equal,
            positive_lower=self.positive_lower + other.positive_lower,
            wins_twice=self.wins_twice + other.wins_twice,
        )

    def __sub__(self, other: "PairStats") -> "PairStats":
        values = {
            "positives": self.positives - other.positives,
            "negatives": self.negatives - other.negatives,
            "pairs": self.pairs - other.pairs,
            "positive_higher": self.positive_higher - other.positive_higher,
            "equal": self.equal - other.equal,
            "positive_lower": self.positive_lower - other.positive_lower,
            "wins_twice": self.wins_twice - other.wins_twice,
        }
        negative = {name: value for name, value in values.items() if value < 0}
        if negative:
            raise ValueError(f"subtraction produced negative pair statistics: {negative}")
        return PairStats(**values)


EMPTY_STATS = PairStats(0, 0, 0, 0, 0, 0, 0)


def histogram_stats(bins: Iterable[Bin]) -> PairStats:
    """Compute exact pair statistics for one histogram.

    Bins are expected to be unique by score; callers build them from a
    mapping.  Sorting makes the result independent of input order.
    """

    ordered = sorted(bins, key=lambda item: item[0])
    for index in range(1, len(ordered)):
        if ordered[index][0] == ordered[index - 1][0]:
            raise ValueError(f"duplicate score {ordered[index][0]} in histogram")
    for _, pos, neg in ordered:
        if pos < 0 or neg < 0:
            raise ValueError("histogram counts must be non-negative")

    total_pos = sum(pos for _, pos, _ in ordered)
    total_neg = sum(neg for _, _, neg in ordered)
    neg_below = 0
    higher = equal = lower = 0
    wins_twice = 0

    for _, pos, neg in ordered:
        neg_above = total_neg - neg_below - neg
        higher += pos * neg_below
        equal += pos * neg
        lower += pos * neg_above
        wins_twice += 2 * pos * neg_below + pos * neg
        neg_below += neg

    return PairStats(
        positives=total_pos,
        negatives=total_neg,
        pairs=total_pos * total_neg,
        positive_higher=higher,
        equal=equal,
        positive_lower=lower,
        wins_twice=wins_twice,
    )


def merge_histograms(histograms: Iterable[Iterable[Bin]]) -> list[Bin]:
    """Merge histograms without changing global pair statistics."""

    merged: dict[int, list[int]] = {}
    for bins in histograms:
        for score, pos, neg in bins:
            if score not in merged:
                merged[score] = [0, 0]
            merged[score][0] += pos
            merged[score][1] += neg
    return [(score, values[0], values[1]) for score, values in sorted(merged.items())]


@dataclass(frozen=True)
class BatchSummary:
    """Full-batch, within-shard and cross-shard pair accounting."""

    full_batch: PairStats
    within_shard: PairStats
    cross_shard: PairStats

    @property
    def invariants_hold(self) -> bool:
        return (
            self.full_batch.pair_count
            == self.within_shard.pair_count + self.cross_shard.pair_count
            and self.full_batch.wins_twice
            == self.within_shard.wins_twice + self.cross_shard.wins_twice
            and self.cross_shard.wins_twice
            == 2 * self.cross_shard.positive_higher + self.cross_shard.equal
            and self.cross_shard.positive_higher
            + self.cross_shard.equal
            + self.cross_shard.positive_lower
            == self.cross_shard.pair_count
        )


def summarize_shards(shards: Sequence[Sequence[Bin]]) -> BatchSummary:
    """Summarize all reports from one consistent snapshot.

    ``within_shard`` is the pair-weighted (micro) average over every
    positive/negative pair whose two examples belong to the same shard.
    Cross-shard pairs are exactly the pairs excluded from that AUC.
    """

    shard_stats = [histogram_stats(bins) for bins in shards]
    within = EMPTY_STATS
    for stats in shard_stats:
        within += stats

    full = histogram_stats(merge_histograms(shards))
    cross = full - within
    summary = BatchSummary(full_batch=full, within_shard=within, cross_shard=cross)
    if not summary.invariants_hold:  # Defensive: arithmetic above should guarantee it.
        raise AssertionError("pair accounting invariant violated")
    return summary
