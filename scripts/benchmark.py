"""Benchmark: legacy full-recompute engine vs current incremental engine.

Workload (fixed by the acceptance criteria):

* 48 shards; shard ``i`` reports 4096 consecutive score bins starting at
  score ``1024 * i``, so adjacent shards overlap by 3072 bins.
* Every timed step re-reports one whole shard (late annotation,
  ``?revision_of=...``) that corrects exactly 4 bin counts of that shard,
  then issues ``GET /audit``.  The measured interval is from issuing the
  re-report POST to receiving the subsequent /audit response.
* The identical batch of 48 reports and the same revision plan are
  replayed against both versions on this machine: the legacy
  full-recompute store (``app.legacy``) and the current incremental store
  (``app.store``), each behind the same FastAPI routes
  (``app.main.create_app``).
* Warmup iterations run before any timing; the reported figure is the
  median over the timed revisions.

Modes:

* ``http`` (default) serves each engine with uvicorn on 127.0.0.1 — the
  same stack ``docker compose up`` runs — and times it with httpx.
* ``in-process`` serves both through FastAPI's TestClient instead; handy
  where binding local ports is not allowed.

Usage::

    python3 scripts/benchmark.py                 # http mode, 6x check
    python3 scripts/benchmark.py --mode in-process
    python3 scripts/benchmark.py --revisions 40 --required-speedup 6

Exits 0 iff the two engines agree on every audited number and
``median_new * required_speedup <= median_legacy``.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.legacy import ReportStore as LegacyReportStore  # noqa: E402
from app.main import create_app  # noqa: E402
from app.store import ReportStore  # noqa: E402

SHARDS = 48
BINS_PER_SHARD = 4096
OVERLAP = 3072
CORRECTED_BINS = 4


def build_workload(
    seed: int, shards: int, bins: int, overlap: int, revisions: int
) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """Deterministic initial batch plus whole-shard 4-bin corrections."""

    rng = random.Random(seed)
    step = bins - overlap

    def histogram(start: int) -> dict[int, dict]:
        bins_by_score = {}
        for offset in range(bins):
            score = start + offset
            pos = rng.randint(0, 4)
            neg = rng.randint(0, 6)
            if pos == 0 and neg == 0:
                pos = 1
            bins_by_score[score] = {"score": score, "positives": pos, "negatives": neg}
        return bins_by_score

    def payload(bins_by_score: dict[int, dict], start: int) -> dict:
        return {"bins": [bins_by_score[start + offset] for offset in range(bins)]}

    initial: list[tuple[str, dict]] = []
    plans: list[tuple[str, dict]] = []
    for shard in range(shards):
        start = shard * step
        bins_by_score = histogram(start)
        shard_id = f"shard-{shard:02d}"
        initial.append((shard_id, payload(bins_by_score, start)))
        # Whole-shard re-report correcting exactly CORRECTED_BINS counts.
        offsets = rng.sample(range(bins), CORRECTED_BINS)
        for offset in offsets:
            entry = bins_by_score[start + offset]
            entry["positives"] = rng.randint(0, 9)
            entry["negatives"] = rng.randint(0, 9)
            if entry["positives"] == 0 and entry["negatives"] == 0:
                entry["positives"] = 1
        plans.append((shard_id, payload(bins_by_score, start)))

    # Interleave and repeat the per-shard corrections to reach `revisions`.
    revision_plan = [plans[i % shards] for i in range(revisions)]
    return initial, revision_plan


class HttpRunner:
    """Measure one engine through uvicorn on 127.0.0.1 (the served stack)."""

    def __init__(self, store, port: int) -> None:
        import httpx  # local import: only needed in http mode
        import uvicorn

        self._httpx = httpx
        config = uvicorn.Config(
            create_app(store), host="127.0.0.1", port=port, log_level="error"
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "HttpRunner":
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("uvicorn did not start within 30s")
            time.sleep(0.02)
        return self

    def run(self, initial, revision_plan, warmup: int) -> tuple[list[float], dict]:
        port = self._server.config.port
        with self._httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as client:
            for shard_id, body in initial:
                response = client.post(f"/shards/{shard_id}/report", json=body)
                assert response.status_code == 201, response.text
            for shard_id, body in revision_plan[:warmup]:
                client.post(f"/shards/{shard_id}/report?revision_of={shard_id}", json=body)
                client.get("/audit")
            times: list[float] = []
            for shard_id, body in revision_plan[warmup:]:
                start = time.perf_counter()
                response = client.post(
                    f"/shards/{shard_id}/report?revision_of={shard_id}", json=body
                )
                assert response.status_code == 201, response.text
                audit = client.get("/audit")
                assert audit.status_code == 200, audit.text
                times.append(time.perf_counter() - start)
            return times, audit.json()

    def __exit__(self, *exc) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


class InProcessRunner:
    """Measure one engine through FastAPI's TestClient (no ports needed)."""

    def __init__(self, store, port: int) -> None:
        from fastapi.testclient import TestClient

        self._client = TestClient(create_app(store))

    def __enter__(self) -> "InProcessRunner":
        return self

    def run(self, initial, revision_plan, warmup: int) -> tuple[list[float], dict]:
        client = self._client
        for shard_id, body in initial:
            response = client.post(f"/shards/{shard_id}/report", json=body)
            assert response.status_code == 201, response.text
        for shard_id, body in revision_plan[:warmup]:
            client.post(f"/shards/{shard_id}/report?revision_of={shard_id}", json=body)
            client.get("/audit")
        times = []
        for shard_id, body in revision_plan[warmup:]:
            start = time.perf_counter()
            response = client.post(
                f"/shards/{shard_id}/report?revision_of={shard_id}", json=body
            )
            assert response.status_code == 201, response.text
            audit = client.get("/audit")
            assert audit.status_code == 200, audit.text
            times.append(time.perf_counter() - start)
        return times, audit.json()

    def __exit__(self, *exc) -> None:
        pass


def metric_fields(audit: dict) -> dict:
    """Every audited number, for the cross-engine equality check."""

    return {
        "snapshot_version": audit["snapshot_version"],
        "effective_reports": [
            (r["shard_id"], r["report_version"], r["positives"], r["negatives"], r["score_bins"])
            for r in audit["effective_reports"]
        ],
        "full_batch": audit["full_batch"],
        "within_shard": audit["within_shard"],
        "missed_cross_shard_pairs": audit["missed_cross_shard_pairs"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("http", "in-process"), default="http")
    parser.add_argument("--port-base", type=int, default=18101)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument("--bins", type=int, default=BINS_PER_SHARD)
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--revisions", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--required-speedup", type=float, default=6.0)
    args = parser.parse_args()

    if args.revisions <= args.warmup:
        parser.error("--revisions must exceed --warmup")

    initial, revision_plan = build_workload(
        args.seed, args.shards, args.bins, args.overlap, args.revisions
    )
    print(
        f"workload: {args.shards} shards x {args.bins} consecutive bins "
        f"(adjacent overlap {args.overlap}); each revision corrects "
        f"{CORRECTED_BINS} bin counts; {args.revisions} revisions "
        f"({args.warmup} warmup), seed {args.seed}"
    )
    runner_cls = HttpRunner if args.mode == "http" else InProcessRunner
    print(f"mode: {args.mode}\n")

    results = {}
    audits = {}
    # New engine first: the colder slot penalizes the new numbers, which
    # makes the measured speedup conservative.
    for label, store, port in (
        ("new (incremental)", ReportStore(), args.port_base),
        ("legacy (full recompute)", LegacyReportStore(), args.port_base + 1),
    ):
        with runner_cls(store, port) as runner:
            times, audit = runner.run(initial, revision_plan, args.warmup)
        results[label] = times
        audits[label] = audit
        print(
            f"{label:26s} median {statistics.median(times) * 1e3:8.2f} ms "
            f"(min {min(times) * 1e3:.2f}, max {max(times) * 1e3:.2f}, "
            f"n={len(times)})"
        )

    new_key = "new (incremental)"
    legacy_key = "legacy (full recompute)"
    # Timestamps legitimately differ between the two runs; every audited
    # number (versions, AUC, pair counts) must be identical.
    new_metrics = metric_fields(audits[new_key])
    legacy_metrics = metric_fields(audits[legacy_key])
    if new_metrics != legacy_metrics:
        mismatch = [key for key in new_metrics if new_metrics[key] != legacy_metrics[key]]
        print(f"\nFAIL: engines disagree on audit fields: {mismatch}")
        return 1
    print("\nboth engines return identical audit numbers for the same workload")

    new_med = statistics.median(results[new_key])
    legacy_med = statistics.median(results[legacy_key])
    speedup = legacy_med / new_med
    print(f"speedup: {speedup:.1f}x (median {legacy_med * 1e3:.2f} ms -> {new_med * 1e3:.2f} ms)")
    required = args.required_speedup
    if speedup >= required:
        print(f"PASS: median revise->audit is at most 1/{required:g} of the old version")
        return 0
    print(f"FAIL: required at least a {required:g}x median speedup")
    return 1


if __name__ == "__main__":
    sys.exit(main())
