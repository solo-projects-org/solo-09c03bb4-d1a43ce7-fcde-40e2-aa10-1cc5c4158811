"""Frozen copy of the original full-recompute store (pre-incremental engine).

This module preserves the previous version of ``app.store`` — the one that
recomputed ``summarize_shards`` over every shard on each submission — so
that ``scripts/benchmark.py`` can compare the old and new engines through
identical HTTP routes on the same machine (see ``app.main.create_app``).

It is not used by the running service and receives no maintenance beyond
keeping it importable; the current engine is ``app.store.ReportStore``.
"""


from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Mapping

from .metrics import Bin, BatchSummary, summarize_shards
from .models import ReportIn, ScoreBinIn


@dataclass(frozen=True)
class EffectiveReport:
    shard_id: str
    bins: tuple[Bin, ...]
    report_version: int
    received_at: datetime
    revision_of: str | None = None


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


class ReportStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = Snapshot(version=0, created_at=datetime.now().astimezone())
        self._versions: dict[str, int] = {}

    def submit(
        self, shard_id: str, report: ReportIn, revision_of: str | None = None
    ) -> tuple[EffectiveReport, Snapshot]:
        """Validate and atomically publish a whole-shard report.

        All validation happens before the snapshot is swapped.  If any check
        fails, ``ReportValidationError`` is raised and the previous report
        and snapshot version remain untouched.
        """

        bins = normalize_bins(report.bins, shard_id)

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

            now = datetime.now().astimezone()
            report_version = self._versions.get(shard_id, 0) + 1
            effective = EffectiveReport(
                shard_id=shard_id,
                bins=bins,
                report_version=report_version,
                received_at=now,
                revision_of=revision_of,
            )

            reports = dict(current.reports)
            reports[shard_id] = effective
            # Compute the summary before publishing; a failure leaves both
            # the snapshot and the version counters unchanged.
            summary = summarize_shards([item.bins for item in reports.values()])

            self._snapshot = Snapshot(
                version=current.version + 1,
                created_at=now,
                reports=MappingProxyType(reports),
                summary=summary,
            )
            self._versions[shard_id] = report_version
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
