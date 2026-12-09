"""API-level tests: submission, revision, rejection and snapshot consistency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.main import app, store


def fresh_client() -> TestClient:
    store.reset()
    return TestClient(app)


def report(*rows: tuple[int, int, int]) -> dict:
    return {"bins": [{"score": s, "positives": p, "negatives": n} for s, p, n in rows]}


def test_audit_needs_a_report_first() -> None:
    client = fresh_client()
    assert client.get("/audit").status_code == 409


def test_two_shard_audit_accounting() -> None:
    client = fresh_client()
    # shard A: pos 3 at score 5; neg 2 at score 1 and 1 at score 4
    # shard B: pos 2 at score 2; neg 1 at score 3
    assert client.post("/shards/A/report", json=report((1, 0, 2), (4, 0, 1), (5, 3, 0))).status_code == 201
    assert client.post("/shards/B/report", json=report((2, 2, 0), (3, 0, 1))).status_code == 201

    body = client.get("/audit").json()
    # Full batch pairs = 5 * 4 = 20.
    full = body["full_batch"]
    assert full["positives"] == 5 and full["negatives"] == 4 and full["pairs"] == 20
    # Within shard: A has 3*3=9 pairs, B has 2*1=2 pairs => 11.
    within = body["within_shard"]
    assert within["pairs"] == 11
    assert within["positive_higher"] + within["equal"] + within["positive_lower"] == 11
    cross = body["missed_cross_shard_pairs"]
    assert cross["pairs"] == 9
    assert cross["positive_higher"] + cross["equal"] + cross["positive_lower"] == 9

    # Hand check the full batch:
    # positives 5,5,5,2,2; negatives 1,1,4,3.
    # each 5 beats {1,1,4,3} = 4 * 3 = 12 wins; each 2 beats {1,1} = 2 * 2 = 4.
    assert full["auc"] == 0.8
    assert full["positive_higher"] == 16 and full["equal"] == 0
    assert full["positive_lower"] == 4
    # Coverage: within AUC + cross pairs == full pairs and all wins accounted.
    assert (
        within["positive_higher"] * 2 + within["equal"]
        + cross["positive_higher"] * 2 + cross["equal"]
        == full["positive_higher"] * 2 + full["equal"]
    )


def test_empty_auc_is_null_with_note() -> None:
    client = fresh_client()
    client.post("/shards/A/report", json=report((1, 2, 0)))
    client.post("/shards/B/report", json=report((2, 0, 1)))
    body = client.get("/audit").json()
    assert body["full_batch"]["auc"] is not None
    assert body["within_shard"]["pairs"] == 0
    assert body["within_shard"]["auc"] is None
    assert "spans two shards" in body["within_shard"]["auc_note"]
    assert body["within_shard"]["auc"] is None
    assert body["missed_cross_shard_pairs"]["pairs"] == 2


def test_whole_shard_resubmission_replaces_previous_counts() -> None:
    client = fresh_client()
    assert client.post("/shards/A/report", json=report((1, 1, 1))).status_code == 201
    # Re-submitting the shard replaces it whole; counts are not added.
    assert client.post("/shards/A/report", json=report((1, 2, 0))).status_code == 201
    body = client.get("/audit").json()
    assert body["full_batch"]["positives"] == 2
    assert body["full_batch"]["negatives"] == 0
    assert body["effective_reports"][0]["report_version"] == 2
    # revision_of must name the same shard when used.
    assert client.post("/shards/A/report?revision_of=B", json=report((1, 3, 0))).status_code == 409


def test_negative_counts_rejected_and_old_report_kept() -> None:
    client = fresh_client()
    ok = client.post("/shards/A/report", json=report((1, 1, 1)))
    assert ok.status_code == 201
    version = ok.json()["report_version"]
    bad = client.post("/shards/A/report", json=report((1, -1, 5)))
    assert bad.status_code == 409
    assert client.get("/audit").json()["effective_reports"][0]["report_version"] == version
    assert client.get("/audit").json()["full_batch"]["positives"] == 1


def test_revision_replaces_whole_shard() -> None:
    client = fresh_client()
    client.post("/shards/A/report", json=report((1, 2, 1)))
    client.post("/shards/B/report", json=report((2, 1, 1)))
    before = client.get("/audit").json()
    # Replace A entirely via revision_of; B is untouched.
    rev = client.post(
        "/shards/A/report?revision_of=A", json=report((1, 0, 1), (3, 4, 0))
    )
    assert rev.status_code == 201
    assert rev.json()["report_version"] == 2
    after = client.get("/audit").json()
    assert after["full_batch"]["positives"] == 5  # 4 new + 1 from B
    assert after["effective_reports"][0]["report_version"] == 2
    assert after["full_batch"]["pairs"] != before["full_batch"]["pairs"]

    # A rejected revision leaves the effective report and its version as-is.
    assert client.post(
        "/shards/A/report?revision_of=A", json=report((1, 0, 3), (3, 4, -1))
    ).status_code == 409
    kept = client.get("/audit").json()
    assert kept["effective_reports"][0]["report_version"] == 2
    assert kept["full_batch"]["positives"] == 5


def test_audit_reads_one_snapshot_under_concurrent_revision() -> None:
    client = fresh_client()
    client.post("/shards/A/report", json=report((1, 0, 4), (2, 4, 0)))
    client.post("/shards/B/report", json=report((3, 0, 4), (4, 4, 0)))

    observations: list[tuple[int, int, int, int, float]] = []

    def check() -> None:
        for _ in range(200):
            body = client.get("/audit").json()
            observations.append(
                (
                    body["snapshot_version"],
                    body["full_batch"]["pairs"],
                    body["within_shard"]["pairs"],
                    body["missed_cross_shard_pairs"]["pairs"],
                    body["full_batch"]["auc"],
                )
            )

    revisions = [
        report((1, 0, 4), (2, 4, 0)),
        report((5, 4, 0)),  # whole-shard replacement
        report((4, 4, 4)),  # all ties
    ]

    def revise() -> None:
        for index in range(200):
            client.post("/shards/A/report?revision_of=A", json=revisions[index % 3])

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(check) for _ in range(4)]
        futures.append(pool.submit(revise))
        for future in futures:
            future.result()

    for version, full_pairs, within_pairs, cross_pairs, auc in observations:
        # Every consistent A report has either 4/4 or 4/0 examples.  A
        # response that mixed two report versions would show pair counts or an
        # AUC outside these exact tuples.
        assert (full_pairs, within_pairs, cross_pairs, auc) in {
            (64, 32, 32, 0.75),
            (32, 16, 16, 1.0),
        }
        assert within_pairs + cross_pairs == full_pairs
        assert version >= 2


def test_auc_null_and_note_when_a_shard_has_only_one_class() -> None:
    client = fresh_client()
    client.post("/shards/only-pos/report", json=report((1, 3, 0)))
    body = client.get("/audit").json()
    assert body["full_batch"]["pairs"] == 0
    assert body["full_batch"]["auc"] is None
    assert "no negatives" in body["full_batch"]["auc_note"]
    assert body["within_shard"]["auc_note"] is not None


def test_extra_fields_and_non_integer_scores_rejected() -> None:
    client = fresh_client()
    assert client.post(
        "/shards/A/report",
        json={"bins": [{"score": 1, "positives": 2, "negatives": 1}], "surprise": 1},
    ).status_code == 422
    assert client.post(
        "/shards/A/report",
        json={"bins": [{"score": 1.5, "positives": 2, "negatives": 1}]},
    ).status_code == 422
