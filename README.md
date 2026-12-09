# AUC Audit API

FastAPI service that audits ROC AUC computed from shard reports of
**integer confidence scores**: for each score it receives the number of
positive and negative examples. No raw per-example scores are stored.

AUC is the average score over every positive/negative pair: positive
confidence above negative → 1, equal → 0.5, below → 0.

Because the reports are integer histograms, **all pair counts are exact
integers** and the float AUC is one correctly rounded division
(`(2 * wins_twice) / (2 * pairs)` from integer arithmetic). Nothing
accumulates floating-point error, which is why the full-batch AUC is
bit-for-bit identical before and after re-sharding.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | liveness |
| `POST` | `/shards/{shard_id}/report` | submit/replace one shard's whole report |
| `GET` | `/audit` | metrics from one consistent snapshot |
| `GET` | `/reports` | effective report per shard (version, example counts) |

Every `POST /shards/{shard_id}/report` replaces that shard's whole report.
`?revision_of=<shard_id>` marks an explicit late annotation and makes a
missing target an error instead of a first submission. If the body is
rejected, the old report stays effective.

### Audit response

```json
{
  "snapshot_version": 5,
  "snapshot_created_at": "...",
  "effective_reports": [{"shard_id": "shard-1", "report_version": 1, "...": "..."}],
  "full_batch": {
    "positives": 19, "negatives": 17, "pairs": 323, "auc": 0.5696594427244582,
    "auc_note": null,
    "positive_higher": 161, "equal": 46, "positive_lower": 116
  },
  "within_shard": {
    "positives": 19, "negatives": 17, "pairs": 61, "auc": 0.6065573770491803,
    "auc_note": null,
    "positive_higher": 32, "equal": 10, "positive_lower": 19
  },
  "missed_cross_shard_pairs": {
    "pairs": 262, "positive_higher": 129, "equal": 36, "positive_lower": 97
  }
}
```

* `full_batch.auc` — AUC over every positive/negative pair in the batch.
* `within_shard.auc` — the same AUC restricted to pairs whose two examples
  are in the same shard (pair-weighted, not an average of per-shard AUCs).
* `missed_cross_shard_pairs` — exactly the pairs excluded from
  `within_shard`, split into positive-higher / equal / lower.
* `positive_higher` / `equal` / `positive_lower` in `full_batch` and
  `within_shard` are the same split for their own pair sets.
* Invariants (always satisfied): `full_batch.pairs == within_shard.pairs +
  missed_cross_shard_pairs.pairs`, and the three branch counts sum to the
  pair count.
* When a pair set is empty, `auc` is `null` and `auc_note` says why: no
  positives, no negatives, or (for `within_shard`) every candidate pair spans
  two shards.

### Semantics and decisions

* **Validation.** Counts must be integers (JSON numbers such as `1.0`, or
  booleans, are rejected with 422 by strict parsing). Negative counts are
  rejected with **409** and the previously effective report is kept. Empty
  bins or all-zero counts are also refused. Duplicate scores are rejected.
* **Whole-shard replacement.** A body always replaces that shard entirely and
  is never merged with or added to earlier counts, so late annotations that
  report a complete corrected shard are safe to re-send. `revision_of=<shard>`
  is accepted as an explicit late-annotation marker; using it for a shard
  with no effective report, or naming a different shard, is refused (409).
  A rejected report never advances the shard's `report_version` or the
  snapshot.
* **Consistency during revisions.** `GET /audit` reads one immutable
  snapshot reference and derives every field (metrics, pair counts and the
  listed report versions) from it. Submissions validate fully and compute the
  summary before atomically publishing a new snapshot, so at no point can an
  audit mix an old report version with new metrics. A test races audits
  against 200 revisions to prove this.
* **Persistence.** Reports live in process memory. One uvicorn worker is
  used on purpose: scaling to several workers would require an external
  store, which is out of scope here (see *Not done*).

## Run with Docker Compose

```bash
docker compose up -d --build
curl -s localhost:8000/health
./scripts/demo.sh            # end-to-end sample walk-through
docker compose down
```

`./scripts/demo.sh` needs a fresh service (it refuses to run if `/audit`
already returns 200). Restart with `docker compose restart` for another run.

## Tests

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest -q
```

25 tests: hand-checked AUCs, a brute-force pair enumerator, re-sharding
invariance across several seeds and shard counts, sample fixtures, report
rejection/revision behaviour, and snapshot consistency under concurrent
revisions.

## Samples (`samples/`)

* `small_known_auc.json` — positives at 1, 2, 3; negatives at 2, 4. Pair
  outcomes 0,0,0.5,0,1,0 → AUC = 1.5/6 = **0.25** exactly. API returns
  `0.25`; error ≤ 1e-12 (it is exactly representable and checked to the bit).
* `reshuffle_seed_2024.json` — a base batch (`(1,2,5),(2,3,4),(3,6,1),
  (4,1,3),(5,4,0),(6,0,2)`) re-sharded into 4 shards with `random.Random(2024)`.
  Base AUC = **293/480 = 0.6104166666666667**, 240 pairs. Re-sharding keeps
  full-batch AUC and pair counts bit-identical; the within-shard AUC is
  71/110 over 55 pairs (documented in the fixture), and the remaining 185
  pairs are cross-shard. `demo.sh` additionally loads the small sample, so its
  combined batch is 184/323 over 323 pairs.

Regenerate the re-shuffle fixture (byte-stable):

```bash
python3 -I scripts/make_samples.py
```

## Layout

```
app/metrics.py     exact pair counting (integer → one float division)
app/sampling.py    deterministic re-sharding for samples/tests
app/store.py       copy-on-write snapshots, whole-shard replacement
app/models.py      strict request/response schemas
app/main.py        FastAPI endpoints
scripts/           fixture generator, expected-value helper, demo
```

## Not done

* No persistence: restarting the container loses reports. Multi-worker
  deployment would need a shared store.
* No authentication or per-shard authorization.
* Scores are unbounded Python ints (fine for the histogram math); there is
  no declared confidence-score range.
* Audit cost is linear in the number of distinct scores per report and
  re-computed on every submission; for very large batches a cached
  incremental merge per shard would be worthwhile.
* Docker Compose is provided but **Docker was unavailable in this
  environment**, so the image build and compose startup were not executed
  here; the same package was verified to install and import via
  `pip install --target`.
