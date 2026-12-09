"""FastAPI application exposing the AUC audit endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from .metrics import PairStats
from .models import (
    AuditOut,
    CrossPairBreakdownOut,
    EffectiveReportOut,
    PairBreakdownOut,
    ReportIn,
    ReportOut,
    RejectedOut,
)
from .store import EffectiveReport, ReportStore, ReportValidationError, Snapshot


def _pair_breakdown(stats: PairStats, scope: str) -> PairBreakdownOut:
    note = None
    if stats.pair_count == 0:
        missing = []
        if stats.positives == 0:
            missing.append("no positives")
        if stats.negatives == 0:
            missing.append("no negatives")
        if missing:
            detail = f" ({', '.join(missing)})"
            reason = f"No positive/negative pair is available{detail}"
        elif scope == "shard":
            reason = (
                "Every positive/negative candidate pair spans two shards, so "
                "no within-shard pair exists"
            )
        else:
            reason = "No positive/negative pair is available"
        note = f"{reason}; this AUC is undefined and left empty."
    return PairBreakdownOut(
        positives=stats.positives,
        negatives=stats.negatives,
        pairs=stats.pair_count,
        auc=stats.auc,
        auc_note=note,
        positive_higher=stats.positive_higher,
        equal=stats.equal,
        positive_lower=stats.positive_lower,
    )


def _report_out(report: EffectiveReport) -> EffectiveReportOut:
    # Reports accepted by the current store carry their example counts;
    # fall back to scanning the bins for reports that do not (legacy store).
    positives = getattr(report, "positives", None)
    if positives is None:
        positives = sum(pos for _, pos, _ in report.bins)
    negatives = getattr(report, "negatives", None)
    if negatives is None:
        negatives = sum(neg for _, _, neg in report.bins)
    score_bins = getattr(report, "score_bins", None)
    if score_bins is None:
        score_bins = len(report.bins)
    return EffectiveReportOut(
        shard_id=report.shard_id,
        report_version=report.report_version,
        positives=positives,
        negatives=negatives,
        score_bins=score_bins,
        received_at=report.received_at,
    )


def _audit(snapshot: Snapshot) -> AuditOut:
    """Build every response field from one immutable snapshot reference."""

    if snapshot.summary is None:
        raise HTTPException(
            status_code=409,
            detail="No effective shard report yet; submit a report before auditing.",
        )
    summary = snapshot.summary
    return AuditOut(
        snapshot_version=snapshot.version,
        snapshot_created_at=snapshot.created_at,
        effective_reports=[
            _report_out(report)
            for report in sorted(snapshot.reports.values(), key=lambda item: item.shard_id)
        ],
        full_batch=_pair_breakdown(summary.full_batch, scope="batch"),
        within_shard=_pair_breakdown(summary.within_shard, scope="shard"),
        missed_cross_shard_pairs=CrossPairBreakdownOut(
            pairs=summary.cross_shard.pair_count,
            positive_higher=summary.cross_shard.positive_higher,
            equal=summary.cross_shard.equal,
            positive_lower=summary.cross_shard.positive_lower,
        ),
    )


def create_app(report_store: ReportStore) -> FastAPI:
    """Build the API around one store instance.

    The store only needs ``submit``/``snapshot``/``reset``; passing the
    legacy full-recompute store (``app.legacy``) serves the old engine
    through the exact same routes, which the benchmark uses to compare the
    two versions on an identical workload.
    """

    app = FastAPI(
        title="AUC Audit API",
        version="1.0.0",
        description=(
            "Audit ROC AUC over shard reports of integer-confidence-score counts. "
            "Returns the full-batch AUC, the within-shard pair AUC, and the counts "
            "of positive/negative pairs excluded from the within-shard AUC because "
            "they span shards."
        ),
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/shards/{shard_id}/report",
        response_model=ReportOut,
        status_code=201,
        responses={
            409: {"model": RejectedOut, "description": "Rejected; previous report kept"},
            422: {"description": "Malformed body (non-integer counts, unknown fields, ...)"},
        },
    )
    def submit_report(
        shard_id: str,
        report: ReportIn,
        revision_of: str | None = Query(
            default=None,
            description=(
                "Pass the shard id to replace that shard's whole earlier report "
                "(late annotation).  The old report stays effective if the new one "
                "is rejected."
            ),
        ),
    ) -> ReportOut:
        try:
            effective, snapshot = report_store.submit(shard_id, report, revision_of)
        except ReportValidationError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"{exc} (previous report kept)",
            ) from exc
        return ReportOut(
            shard_id=effective.shard_id,
            report_version=effective.report_version,
            # Captured atomically with the report by store.submit.
            snapshot_version=snapshot.version,
            received_at=effective.received_at,
        )

    @app.get(
        "/audit",
        response_model=AuditOut,
        responses={409: {"model": RejectedOut, "description": "No report submitted yet"}},
    )
    def audit() -> AuditOut:
        # One snapshot reference feeds every field of this response.
        return _audit(report_store.snapshot())

    @app.get("/reports", response_model=list[EffectiveReportOut])
    def list_reports() -> list[EffectiveReportOut]:
        snapshot = report_store.snapshot()
        return [
            _report_out(report)
            for report in sorted(snapshot.reports.values(), key=lambda item: item.shard_id)
        ]

    return app


store = ReportStore()
app = create_app(store)
