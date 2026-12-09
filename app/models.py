"""Request and response models for the AUC audit API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ScoreBinIn(BaseModel):
    """Positive/negative example counts at one integer confidence score."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: int
    positives: int
    negatives: int


class ReportIn(BaseModel):
    """A complete shard report: this body replaces the whole shard."""

    model_config = ConfigDict(extra="forbid", strict=True)

    bins: list[ScoreBinIn]


class ReportOut(BaseModel):
    shard_id: str
    report_version: int
    snapshot_version: int
    accepted: bool = True
    received_at: datetime


class EffectiveReportOut(BaseModel):
    shard_id: str
    report_version: int
    positives: int
    negatives: int
    score_bins: int
    received_at: datetime


class PairBreakdownOut(BaseModel):
    positives: int
    negatives: int
    pairs: int
    auc: float | None
    auc_note: str | None = None
    positive_higher: int
    equal: int
    positive_lower: int


class CrossPairBreakdownOut(BaseModel):
    pairs: int
    positive_higher: int
    equal: int
    positive_lower: int


class AuditOut(BaseModel):
    snapshot_version: int
    snapshot_created_at: datetime
    effective_reports: list[EffectiveReportOut]
    full_batch: PairBreakdownOut
    within_shard: PairBreakdownOut
    missed_cross_shard_pairs: CrossPairBreakdownOut


class RejectedOut(BaseModel):
    """Error body for rejected reports or an audit with no data."""

    detail: str
