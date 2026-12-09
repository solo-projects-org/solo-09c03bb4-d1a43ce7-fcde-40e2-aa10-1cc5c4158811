"""In-memory, copy-on-write report store with atomic snapshot reads.

Report submission validates a whole replacement, then publishes a new
immutable snapshot under a lock.  An audit takes a reference to exactly one
snapshot and computes every field from that reference, so metrics and pair
counts can never mix two report versions, even while a late annotation is
being replaced concurrently.

Pair statistics are maintained incrementally instead of being recomputed
from every shard on each submission:

* each shard's own :class:`~app.metrics.PairStats` is computed once, when
  its report is accepted, and the within-shard totals are adjusted by
  ``within - old_shard + new_shard`` (exact integer arithmetic);
* the full-batch histogram is kept in a segment tree keyed by score whose
  nodes carry exact sub-range aggregates (positives, negatives, tie pairs
  and positive-higher pairs), so a re-report that corrects a handful of
  bins costs one O(log m) point update per changed score.

All arithmetic stays in Python integers, so the incrementally maintained
values are bit-for-bit identical to a full recomputation with
:func:`~app.metrics.summarize_shards` (which remains as the reference
implementation and test oracle), including when pair counts exceed 64
bits.  If a submission introduces previously unseen scores the tree is
rebuilt from the merged histogram; that path is still linear in the number
of distinct scores rather than in the total number of bins.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Mapping

from .metrics import Bin, BatchSummary, PairStats, histogram_stats
from .models import ReportIn, ScoreBinIn


@dataclass(frozen=True)
class EffectiveReport:
    shard_id: str
    bins: tuple[Bin, ...]
    report_version: int
    received_at: datetime
    revision_of: str | None = None
    # Cached at acceptance time so audits never rescan the bins.
    positives: int = 0
    negatives: int = 0
    score_bins: int = 0


@dataclass(frozen=True)
class Snapshot:
    version: int
    created_at: datetime
    reports: Mapping[str, EffectiveReport] = field(default_factory=dict)
    summary: BatchSummary | None = None


class ReportValidationError(ValueError):
    """A report was rejected; the previously effective report remains."""


def normalize_bins(bins: list[ScoreBinIn], shard_id: str) -> tuple[Bin, ...]:
    """Validate and canonicalize a whole report's histogram."""

    if not bins:
        raise ReportValidationError(f"shard {shard_id!r}: bins must not be empty")
    if len(bins) > 1_000_000:
        raise ReportValidationError(f"shard {shard_id!r}: too many score bins")

    seen: set[int] = set()
    normalized: list[Bin] = []
    for item in bins:
        if item.positives < 0 or item.negatives < 0:
            raise ReportValidationError(
                f"shard {shard_id!r}: negative counts are not allowed "
                f"(score {item.score}: positives={item.positives}, negatives={item.negatives})"
            )
        if item.score in seen:
            raise ReportValidationError(f"shard {shard_id!r}: duplicate score {item.score}")
        seen.add(item.score)
        if item.positives == 0 and item.negatives == 0:
            continue  # Harmless but pointless; keep the snapshot compact.
        normalized.append((item.score, item.positives, item.negatives))
    if not normalized:
        raise ReportValidationError(
            f"shard {shard_id!r}: report contains no positive or negative examples"
        )
    normalized.sort(key=lambda bin_: bin_[0])
    return tuple(normalized)


class MergedHistogram:
    """Merged per-score counts over all effective reports.

    Keeps a segment tree over the sorted distinct scores.  Each node stores
    the exact aggregates of its score range::

        P  = sum of positive counts
        N  = sum of negative counts
        EQ = sum of p_i * n_i            (tie pairs)
        HI = sum of p_i * (n_j for j<i)  (positive-higher pairs)

    Two ranges merge with ``HI = HI_L + HI_R + N_L * P_R`` because every
    score in the left range is below every score in the right range.  The
    root therefore yields the same values as
    ``histogram_stats(merge_histograms(shards))`` while a point update
    costs O(log m) big-integer additions.
    """

    __slots__ = ("counts", "scores", "index", "cap", "t_pos", "t_neg", "t_eq", "t_hi")

    def __init__(self) -> None:
        # score -> [positives, negatives]; the source of truth for rebuilds.
        self.counts: dict[int, list[int]] = {}
        self.scores: list[int] = []
        self.index: dict[int, int] = {}
        self.cap = 1  # leaf capacity; leaves live at [cap, cap + len(scores))
        self.t_pos = [0, 0]
        self.t_neg = [0, 0]
        self.t_eq = [0, 0]
        self.t_hi = [0, 0]

    def apply(self, deltas: Mapping[int, tuple[int, int]]) -> None:
        """Add ``(d_pos, d_neg)`` to the merged counts of each score."""

        if not deltas:
            return
        unseen = False
        for score, (d_pos, d_neg) in deltas.items():
            slot = self.counts.get(score)
            if slot is None:
                self.counts[score] = [d_pos, d_neg]
                unseen = True
            else:
                slot[0] += d_pos
                slot[1] += d_neg
        if unseen:
            self._rebuild()
        else:
            for score in deltas:
                self._point_update(score)

    def stats(self) -> PairStats:
        """Exact full-batch pair statistics from the tree root."""

        pos = self.t_pos[1]
        neg = self.t_neg[1]
        equal = self.t_eq[1]
        higher = self.t_hi[1]
        pairs = pos * neg
        return PairStats(
            positives=pos,
            negatives=neg,
            pairs=pairs,
            positive_higher=higher,
            equal=equal,
            positive_lower=pairs - higher - equal,
            wins_twice=2 * higher + equal,
        )

    # -- internals ---------------------------------------------------------

    def _pull(self, node: int) -> None:
        left, right = 2 * node, 2 * node + 1
        self.t_pos[node] = self.t_pos[left] + self.t_pos[right]
        self.t_neg[node] = self.t_neg[left] + self.t_neg[right]
        self.t_eq[node] = self.t_eq[left] + self.t_eq[right]
        self.t_hi[node] = (
            self.t_hi[left] + self.t_hi[right] + self.t_neg[left] * self.t_pos[right]
        )

    def _point_update(self, score: int) -> None:
        pos, neg = self.counts[score]
        node = self.index[score] + self.cap
        self.t_pos[node] = pos
        self.t_neg[node] = neg
        self.t_eq[node] = pos * neg
        self.t_hi[node] = 0
        node //= 2
        while node:
            self._pull(node)
            node //= 2

    def _rebuild(self) -> None:
        # Scores whose merged count fell to zero carry no pairs; drop them.
        self.counts = {s: c for s, c in self.counts.items() if c[0] or c[1]}
        self.scores = sorted(self.counts)
        self.index = {score: i for i, score in enumerate(self.scores)}
        size = len(self.scores)
        self.cap = 1
        while self.cap < size:
            self.cap *= 2
        self.t_pos = [0] * (2 * self.cap)
        self.t_neg = [0] * (2 * self.cap)
        self.t_eq = [0] * (2 * self.cap)
        self.t_hi = [0] * (2 * self.cap)
        for i, score in enumerate(self.scores):
            pos, neg = self.counts[score]
            node = self.cap + i
            self.t_pos[node] = pos
            self.t_neg[node] = neg
            self.t_eq[node] = pos * neg
        for node in range(self.cap - 1, 0, -1):
            self._pull(node)


def _bin_deltas(
    old_bins: tuple[Bin, ...], new_bins: tuple[Bin, ...]
) -> dict[int, tuple[int, int]]:
    """Per-score count difference between two normalized histograms."""

    old_map = {score: (pos, neg) for score, pos, neg in old_bins}
    deltas: dict[int, tuple[int, int]] = {}
    for score, pos, neg in new_bins:
        old_pos, old_neg = old_map.pop(score, (0, 0))
        if (pos, neg) != (old_pos, old_neg):
            deltas[score] = (pos - old_pos, neg - old_neg)
    for score, (old_pos, old_neg) in old_map.items():
        deltas[score] = (-old_pos, -old_neg)
    return deltas


class ReportStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = Snapshot(version=0, created_at=datetime.now().astimezone())
        self._versions: dict[str, int] = {}
        self._shard_stats: dict[str, PairStats] = {}
        self._within = PairStats(0, 0, 0, 0, 0, 0, 0)
        self._merged = MergedHistogram()

    def submit(
        self, shard_id: str, report: ReportIn, revision_of: str | None = None
    ) -> tuple[EffectiveReport, Snapshot]:
        """Validate and atomically publish a whole-shard report.

        All validation happens before any state changes.  If any check
        fails, ``ReportValidationError`` is raised and the previous report
        and snapshot version remain untouched.
        """

        bins = normalize_bins(report.bins, shard_id)
        # Per-shard statistics of the candidate report; pure computation.
        new_stats = histogram_stats(bins)

        with self._lock:
            current = self._snapshot
            if revision_of is not None:
                if revision_of not in current.reports:
                    raise ReportValidationError(
                        f"cannot revise {revision_of!r}: no effective report"
                    )
                if revision_of != shard_id:
                    raise ReportValidationError(
                        "revision_of must name the same shard as the replacement"
                    )

            old = current.reports.get(shard_id)
            old_stats = self._shard_stats.get(shard_id)
            deltas = _bin_deltas(old.bins if old else (), bins)

            # Exact integer adjustments; computed before any mutation and
            # never negative because ``within`` includes ``old_stats``.
            within = self._within - old_stats if old_stats is not None else self._within
            within = within + new_stats

            # Apply the merged-histogram delta; roll back exactly if the
            # defensive checks below ever fail, so a rejected update can
            # never leave the caches ahead of the published snapshot.
            self._merged.apply(deltas)
            try:
                full = self._merged.stats()
                cross = full - within
                summary = BatchSummary(
                    full_batch=full, within_shard=within, cross_shard=cross
                )
                if not summary.invariants_hold:  # Defensive: integer math guarantees it.
                    raise AssertionError("pair accounting invariant violated")
            except Exception:
                self._merged.apply(
                    {score: (-d_pos, -d_neg) for score, (d_pos, d_neg) in deltas.items()}
                )
                raise

            now = datetime.now().astimezone()
            report_version = self._versions.get(shard_id, 0) + 1
            effective = EffectiveReport(
                shard_id=shard_id,
                bins=bins,
                report_version=report_version,
                received_at=now,
                revision_of=revision_of,
                positives=new_stats.positives,
                negatives=new_stats.negatives,
                score_bins=len(bins),
            )

            reports = dict(current.reports)
            reports[shard_id] = effective
            self._snapshot = Snapshot(
                version=current.version + 1,
                created_at=now,
                reports=MappingProxyType(reports),
                summary=summary,
            )
            self._versions[shard_id] = report_version
            self._shard_stats[shard_id] = new_stats
            self._within = within
            return effective, self._snapshot

    # -- reads -------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        """Return the current immutable snapshot.

        Reading one reference is the atomic operation; no lock is needed
        because snapshots are never mutated after publication.
        """

        return self._snapshot

    def reset(self) -> None:
        """Discard every report (tests and demonstrations only)."""

        with self._lock:
            self._snapshot = Snapshot(version=0, created_at=datetime.now().astimezone())
            self._versions.clear()
            self._shard_stats.clear()
            self._within = PairStats(0, 0, 0, 0, 0, 0, 0)
            self._merged = MergedHistogram()
