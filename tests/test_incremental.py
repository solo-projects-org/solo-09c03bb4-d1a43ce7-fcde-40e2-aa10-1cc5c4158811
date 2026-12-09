"""Incremental-engine correctness against the full-recompute oracle.

The store maintains pair statistics incrementally (per-shard deltas plus a
segment tree over the merged histogram).  These tests pin the property
that every published snapshot is bit-for-bit identical to recomputing
``summarize_shards`` from the effective reports — including when bins are
added or removed, when pair counts exceed 64 bits, and under concurrent
revisions of different shards.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from fastapi.testclient import TestClient

from app.main import create_app
from app.metrics import PairStats, histogram_stats, merge_histograms, summarize_shards
from app.store import MergedHistogram, ReportStore
from app.models import ReportIn


def make_client() -> tuple[ReportStore, TestClient]:
    store = ReportStore()
    return store, TestClient(create_app(store))


def report_body(bins: list[tuple[int, int, int]]) -> dict:
    return {"bins": [{"score": s, "positives": p, "negatives": n} for s, p, n in bins]}


def oracle_summary(store: ReportStore):
    """Full recompute from the currently effective reports."""

    snapshot = store.snapshot()
    return summarize_shards([report.bins for report in snapshot.reports.values()])


def assert_matches_oracle(store: ReportStore) -> None:
    snapshot = store.snapshot()
    oracle = oracle_summary(store)
    assert snapshot.summary is not None
    assert snapshot.summary.full_batch == oracle.full_batch
    assert snapshot.summary.within_shard == oracle.within_shard
    assert snapshot.summary.cross_shard == oracle.cross_shard
    assert snapshot.summary.invariants_hold


# --- segment tree vs merged-histogram recompute -------------------------------


def test_merged_histogram_matches_full_merge_over_random_deltas() -> None:
    rng = random.Random(20261209)
    shards: list[dict[int, list[int]]] = [{} for _ in range(4)]
    merged = MergedHistogram()
    for _ in range(300):
        shard = rng.randrange(len(shards))
        # Replace a random slice of one shard's bins (add, change, remove).
        new_bins: dict[int, list[int]] = {}
        for score in rng.sample(range(-20, 40), rng.randint(1, 15)):
            pos, neg = rng.randint(0, 5), rng.randint(0, 5)
            if pos or neg:
                new_bins[score] = [pos, neg]
        old_bins = shards[shard]
        shards[shard] = new_bins

        deltas: dict[int, tuple[int, int]] = {}
        for score, (pos, neg) in new_bins.items():
            old_pos, old_neg = old_bins.get(score, (0, 0))
            if (pos, neg) != (old_pos, old_neg):
                deltas[score] = (pos - old_pos, neg - old_neg)
        for score, (old_pos, old_neg) in old_bins.items():
            if score not in new_bins:
                deltas[score] = (-old_pos, -old_neg)
        merged.apply(deltas)

        all_bins = [
            (score, pos, neg)
            for shard_bins in shards
            for score, (pos, neg) in shard_bins.items()
        ]
        expected = histogram_stats(merge_histograms([all_bins])) if all_bins else None
        got = merged.stats()
        if expected is None:
            assert got == PairStats(0, 0, 0, 0, 0, 0, 0)
        else:
            assert got == expected


# --- randomized revision histories vs oracle -----------------------------------


def test_store_matches_oracle_over_random_revision_history() -> None:
    rng = random.Random(97531)
    store = ReportStore()
    shard_ids = [f"shard-{i}" for i in range(6)]
    effective: dict[str, list[tuple[int, int, int]]] = {}

    for step in range(120):
        shard_id = rng.choice(shard_ids)
        lo = rng.randint(-30, 0)
        hi = lo + rng.randint(1, 25)
        bins = []
        for score in range(lo, hi):
            if rng.random() < 0.7:
                pos, neg = rng.randint(0, 4), rng.randint(0, 4)
                if pos or neg:
                    bins.append((score, pos, neg))
        if not bins:
            bins = [(lo, 1, 0)]
        revision_of = shard_id if shard_id in effective and rng.random() < 0.8 else None
        store.submit(shard_id, ReportIn.model_validate(report_body(bins)), revision_of)
        effective[shard_id] = bins

        assert_matches_oracle(store)
        snapshot = store.snapshot()
        assert snapshot.version == step + 1
        assert snapshot.reports[shard_id].bins == tuple(
            sorted(bins, key=lambda row: row[0])
        )


def test_bins_added_and_removed_stay_exact() -> None:
    """Revisions that change the score set (tree rebuild path) match the oracle."""

    store, client = make_client()
    histories = [
        [(1, 2, 1), (2, 1, 3), (5, 0, 2)],
        [(10, 1, 1), (20, 3, 0), (30, 0, 4)],  # disjoint scores: full rebuild
        [(2, 1, 3), (10, 2, 2)],  # some kept, one removed, one added
        [(2, 1, 3)],  # shrink to a single bin
        [(1, 2, 1), (2, 1, 3), (5, 0, 2), (40, 7, 7)],  # grow again
    ]
    for i, bins in enumerate(histories):
        url = "/shards/qa/report" if i == 0 else "/shards/qa/report?revision_of=qa"
        response = client.post(url, json=report_body(bins))
        assert response.status_code == 201
        assert_matches_oracle(store)


# --- counts beyond 64 bits ------------------------------------------------------


def test_pair_counts_beyond_64_bits_are_exact() -> None:
    big = 2**62 + 12345  # per-bin counts; pairs reach ~2**124
    store, client = make_client()
    assert client.post(
        "/shards/A/report", json=report_body([(1, big, 2), (3, 0, big)])
    ).status_code == 201
    assert client.post(
        "/shards/B/report", json=report_body([(2, big, big), (4, 3, 1)])
    ).status_code == 201
    # Revise one shard; the huge counts must survive the delta path exactly.
    assert client.post(
        "/shards/A/report?revision_of=A", json=report_body([(1, big, 2), (5, 1, big)])
    ).status_code == 201

    assert_matches_oracle(store)
    snapshot = store.snapshot()
    full = snapshot.summary.full_batch
    assert full.pairs > 2**64
    assert full.wins_twice > 2**64
    # The float AUC is one correctly rounded division of the exact integers.
    assert full.auc == float(Fraction(full.wins_twice, 2 * full.pairs))

    body = client.get("/audit").json()
    assert body["full_batch"]["pairs"] == full.pairs  # JSON round-trip is exact
    assert body["full_batch"]["auc"] == full.auc
    assert (
        body["within_shard"]["pairs"] + body["missed_cross_shard_pairs"]["pairs"]
        == full.pairs
    )


# --- concurrency -----------------------------------------------------------------


def test_concurrent_revisions_of_different_shards_both_land() -> None:
    store, client = make_client()
    assert client.post("/shards/A/report", json=report_body([(1, 1, 1)])).status_code == 201
    assert client.post("/shards/B/report", json=report_body([(2, 1, 1)])).status_code == 201
    rounds = 60

    def revise(shard: str, score: int) -> None:
        for i in range(rounds):
            response = client.post(
                f"/shards/{shard}/report?revision_of={shard}",
                json=report_body([(score, 1 + (i % 3), 1), (score + 1, 1, 2)]),
            )
            assert response.status_code == 201

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(revise, "A", 10), pool.submit(revise, "B", 20)]
        for future in futures:
            future.result()

    snapshot = store.snapshot()
    # Every accepted submission advanced the snapshot exactly once.
    assert snapshot.version == 2 + 2 * rounds
    assert snapshot.reports["A"].report_version == 1 + rounds
    assert snapshot.reports["B"].report_version == 1 + rounds
    # The final audit reflects both shards' last corrections, exactly.
    assert_matches_oracle(store)
    body = client.get("/audit").json()
    versions = {r["shard_id"]: r["report_version"] for r in body["effective_reports"]}
    assert versions == {"A": 1 + rounds, "B": 1 + rounds}
    assert body["snapshot_version"] == 2 + 2 * rounds


def test_audit_during_concurrent_revisions_reads_one_snapshot() -> None:
    store, client = make_client()
    client.post("/shards/A/report", json=report_body([(1, 0, 4), (2, 4, 0)]))
    client.post("/shards/B/report", json=report_body([(3, 0, 4), (4, 4, 0)]))

    observations = []
    stop = False

    def check() -> None:
        while not stop:
            body = client.get("/audit").json()
            observations.append(body)

    def revise() -> None:
        for i in range(120):
            client.post(
                "/shards/A/report?revision_of=A",
                json=report_body([(1, 0, 4), (2, 4, 0)] if i % 2 == 0 else [(5, 4, 0)]),
            )

    with ThreadPoolExecutor(max_workers=3) as pool:
        readers = [pool.submit(check) for _ in range(2)]
        writer = pool.submit(revise)
        writer.result()
        stop = True
        for reader in readers:
            reader.result()

    for body in observations:
        # Report versions and metrics always come from one snapshot: the
        # pair split is consistent and the AUC matches its own pair counts.
        full = body["full_batch"]
        within = body["within_shard"]
        cross = body["missed_cross_shard_pairs"]
        assert within["pairs"] + cross["pairs"] == full["pairs"]
        assert (
            within["positive_higher"] + within["equal"] + within["positive_lower"]
            == within["pairs"]
        )
        assert (
            cross["positive_higher"] + cross["equal"] + cross["positive_lower"]
            == cross["pairs"]
        )
        if full["pairs"]:
            wins_twice = 2 * full["positive_higher"] + full["equal"]
            assert full["auc"] == wins_twice / (2 * full["pairs"])


# --- rejection and resubmission semantics ---------------------------------------


def test_rejection_keeps_snapshot_and_caches_consistent() -> None:
    store, client = make_client()
    assert client.post("/shards/A/report", json=report_body([(1, 2, 1)])).status_code == 201
    assert client.post("/shards/B/report", json=report_body([(2, 1, 3)])).status_code == 201
    before = client.get("/audit").json()

    rejected = client.post(
        "/shards/A/report?revision_of=A", json=report_body([(1, -1, 5), (9, 2, 2)])
    )
    assert rejected.status_code == 409
    after = client.get("/audit").json()
    assert after["snapshot_version"] == before["snapshot_version"]
    assert after["effective_reports"] == before["effective_reports"]
    assert after["full_batch"] == before["full_batch"]
    assert_matches_oracle(store)

    # A valid revision right after a rejection still lands exactly.
    assert client.post(
        "/shards/A/report?revision_of=A", json=report_body([(7, 3, 3), (8, 0, 1)])
    ).status_code == 201
    assert_matches_oracle(store)


def test_identical_reupload_keeps_metrics_and_bumps_versions() -> None:
    store, client = make_client()
    body = report_body([(1, 2, 1), (3, 1, 2)])
    assert client.post("/shards/A/report", json=body).status_code == 201
    first = client.get("/audit").json()
    assert client.post("/shards/A/report?revision_of=A", json=body).status_code == 201
    second = client.get("/audit").json()
    assert second["snapshot_version"] == first["snapshot_version"] + 1
    assert second["effective_reports"][0]["report_version"] == 2
    assert second["full_batch"] == first["full_batch"]
    assert second["within_shard"] == first["within_shard"]
    assert_matches_oracle(store)
