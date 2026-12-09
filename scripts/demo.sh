#!/usr/bin/env bash
# End-to-end walk through the committed samples against a freshly started
# service.
#
#   docker compose up -d --build
#   ./scripts/demo.sh
#
# The service keeps reports in memory, so the script refuses to run unless
# the current state is empty (GET /audit returns 409).  Restart the stack
# (`docker compose restart`) to start another run.
#
# Requires curl and python3.
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SAMPLES="$ROOT/samples"

pretty() { python3 -I -c 'import json,sys; print(json.dumps(json.load(sys.stdin), indent=2, ensure_ascii=False))'; }
post() { curl -sS -X POST "$BASE$1" -H 'Content-Type: application/json' --data-binary "@$2"; echo; }
get()  { curl -sS "$BASE$1"; echo; }

python3 -I -c 'import json,sys; print(json.dumps({"bins": json.load(open(sys.argv[1], encoding="utf-8"))["bins"]}))' \
  "$SAMPLES/small_known_auc.json" > /tmp/small-report.json
python3 -I -c '
import json, sys
for shard in json.load(open(sys.argv[1], encoding="utf-8"))["shards"]:
    print(shard["shard_id"], json.dumps({"bins": shard["bins"]}))
' "$SAMPLES/reshuffle_seed_2024.json" > /tmp/reshuffle-shards.txt

echo "== health =="
get /health

code="$(curl -sS -o /dev/null -w '%{http_code}' "$BASE/audit")"
if [ "$code" != "409" ]; then
  echo "ERROR: service already holds reports (GET /audit -> $code)." >&2
  echo "Start from a fresh stack: docker compose restart" >&2
  exit 2
fi
echo "(fresh state confirmed: /audit -> 409 before any report)"

echo
echo "== 1. small known-AUC sample: expect AUC 0.25, 6 pairs =="
post /shards/small/report /tmp/small-report.json
get /audit | python3 -I -c '
import json, sys
b = json.load(sys.stdin)
small = b["full_batch"]
assert abs(small["auc"] - 0.25) <= 1e-12, small
assert small["pairs"] == 6, small
assert b["missed_cross_shard_pairs"]["pairs"] == 0
print(json.dumps(b, indent=2, ensure_ascii=False))
print("OK: small sample AUC = %.17g (exact 1/4), pairs = %d" % (small["auc"], small["pairs"]))
'

echo
echo "== 2. fixed-seed reshuffle sample: the four shards are 293/480 exactly; adding them keeps full-batch exact =="
while read -r shard_id body; do
  printf '%s' "$body" > "/tmp/${shard_id}.json"
  post "/shards/${shard_id}/report" "/tmp/${shard_id}.json"
done < /tmp/reshuffle-shards.txt

# Expected combined exact AUC of the small sample plus the four shards,
# computed from the sample files (not from the API under test).
expected_lines="$(python3 -I "$ROOT/scripts/expected.py" \
  "$SAMPLES/small_known_auc.json" "$SAMPLES/reshuffle_seed_2024.json")"
expected_exact="$(printf '%s\n' "$expected_lines" | sed -n 1p)"
expected_float="$(printf '%s\n' "$expected_lines" | sed -n 2p)"
shard_lines="$(python3 -I "$ROOT/scripts/expected.py" "$SAMPLES/reshuffle_seed_2024.json")"
shard_exact="$(printf '%s\n' "$shard_lines" | sed -n 1p)"
shard_float="$(printf '%s\n' "$shard_lines" | sed -n 2p)"
echo "expected four-shard AUC: $shard_exact ($shard_float)"
echo "expected combined AUC (small + four shards): $expected_exact ($expected_float)"
get /audit | python3 -I -c '
import json, sys
expected = float(sys.argv[1])
b = json.load(sys.stdin)
full = b["full_batch"]
assert abs(full["auc"] - expected) <= 1e-12, (full["auc"], expected)
assert full["pairs"] == 323, full  # 6 pairs from "small" + 240 from the four shards
cross = b["missed_cross_shard_pairs"]
assert b["within_shard"]["pairs"] + cross["pairs"] == full["pairs"]
assert cross["positive_higher"] + cross["equal"] + cross["positive_lower"] == cross["pairs"]
print("OK: full-batch AUC = %.17g, pairs = %d, within-shard pairs = %d, missed cross-shard = %d"
      % (full["auc"], full["pairs"], b["within_shard"]["pairs"], cross["pairs"]))
print("full_batch:", json.dumps(full, ensure_ascii=False))
print("within_shard:", json.dumps({k: b["within_shard"][k] for k in ("pairs", "auc")}, ensure_ascii=False))
print("missed_cross_shard_pairs:", json.dumps(cross, ensure_ascii=False))
' "$expected_float"

echo
echo "== 3. late annotation: whole-shard replacement of shard-1 =="
cat > /tmp/revision.json <<'JSON'
{"bins": [{"score": 1, "positives": 1, "negatives": 6}, {"score": 6, "positives": 9, "negatives": 0}]}
JSON
post '/shards/shard-1/report?revision_of=shard-1' /tmp/revision.json
get /audit | python3 -I -c '
import json, sys
b = json.load(sys.stdin)
print(json.dumps({
    "snapshot_version": b["snapshot_version"],
    "shard_versions": {r["shard_id"]: r["report_version"] for r in b["effective_reports"]},
    "full_batch_pairs": b["full_batch"]["pairs"],
    "full_batch_auc": b["full_batch"]["auc"],
}, indent=2, ensure_ascii=False))
'

echo
echo "== 4. rejected revision (negative count): 409 and previous report kept =="
cat > /tmp/bad-revision.json <<'JSON'
{"bins": [{"score": 1, "positives": -2, "negatives": 7}]}
JSON
curl -sS -o /tmp/rejected.json -w 'HTTP %{http_code}\n' \
  -X POST "$BASE/shards/shard-1/report?revision_of=shard-1" \
  -H 'Content-Type: application/json' --data-binary @/tmp/bad-revision.json
pretty < /tmp/rejected.json
get /audit | python3 -I -c '
import json, sys
b = json.load(sys.stdin)
shard1 = next(r for r in b["effective_reports"] if r["shard_id"] == "shard-1")
print("still effective: shard-1 report_version =", shard1["report_version"],
      "| snapshot_version =", b["snapshot_version"])
assert shard1["report_version"] == 2
'
