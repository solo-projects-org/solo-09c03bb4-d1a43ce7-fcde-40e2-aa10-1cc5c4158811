"""Generate and verify the committed sample fixtures.

Run from the repository root:

    python3 -I scripts/make_samples.py

``-I`` keeps the interpreter from importing anything out of the samples
directory.  Resharding uses ``random.Random(seed)`` only, so the output is
byte-stable for a fixed seed.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.metrics import histogram_stats, summarize_shards  # noqa: E402
from app.sampling import reshuffle_bins  # noqa: E402

SAMPLES = ROOT / "samples"
SEED = 2024
SHARD_COUNT = 4

# Hand-checkable small case: 3 positives and 2 negatives.
# positives at scores 1,2,3 ; negatives at scores 2,4.
# pair scores: 1v2=0, 1v4=0, 2v2=0.5, 2v4=0, 3v2=1, 3v4=0  => 1.5/6 = 0.25
SMALL = [(1, 1, 0), (2, 1, 1), (3, 1, 0), (4, 0, 1)]

# Larger base histogram used for re-sharding.  All counts are integers and
# every example at a score is interchangeable, so any split of the counts
# across shards leaves the global pair set untouched.
BASE = [(1, 2, 5), (2, 3, 4), (3, 6, 1), (4, 1, 3), (5, 4, 0), (6, 0, 2)]


def bin_json(bins) -> list[dict[str, int]]:
    return [{"score": s, "positives": p, "negatives": n} for s, p, n in bins]


def main() -> None:
    SAMPLES.mkdir(exist_ok=True)

    small = {
        "description": (
            "Hand-checkable case. Positives {1,2,3}, negatives {2,4}. "
            "Pair outcomes: 0, 0, 0.5, 0, 1, 0 => AUC = 1.5/6 = 0.25."
        ),
        "bins": bin_json(SMALL),
        "expected_exact_auc": "1/4",
        "expected_auc": 0.25,
    }
    (SAMPLES / "small_known_auc.json").write_text(
        json.dumps(small, indent=2, ensure_ascii=False) + "\n"
    )

    shards = reshuffle_bins(SEED, BASE, SHARD_COUNT)
    full = histogram_stats(BASE)
    expected = float(Fraction(full.wins_twice, 2 * full.pair_count))
    summary = summarize_shards(shards)
    assert summary.full_batch.auc == expected, "resharding changed full-batch AUC"
    assert summary.invariants_hold

    reshuffle = {
        "description": (
            "Base batch split over shards with a fixed seed. The full-batch AUC "
            "must not change under this re-sharding; the within-shard AUC does."
        ),
        "seed": SEED,
        "shard_count": SHARD_COUNT,
        "base_bins": bin_json(BASE),
        "expected_exact_auc": f"{full.wins_twice}/{2 * full.pair_count}",
        "expected_full_batch_auc": expected,
        "expected_pairs": full.pair_count,
        "expected_within_shard_auc": summary.within_shard.auc,
        "expected_within_shard_exact_auc": str(summary.within_shard.auc_fraction),
        "expected_within_shard_pairs": summary.within_shard.pair_count,
        "shards": [
            {"shard_id": f"shard-{index + 1}", "bins": bin_json(bins)}
            for index, bins in enumerate(shards)
        ],
    }
    (SAMPLES / "reshuffle_seed_2024.json").write_text(
        json.dumps(reshuffle, indent=2, ensure_ascii=False) + "\n"
    )

    print("small sample: exact", small["expected_exact_auc"], "float", small["expected_auc"])
    print(
        "reshuffle sample: full-batch AUC %.17g, pairs %d, within-shard AUC %s"
        % (
            expected,
            full.pair_count,
            f"{summary.within_shard.wins_twice}/{2 * summary.within_shard.pair_count}",
        )
    )
    if summary.within_shard.auc != expected:
        print(" (within-shard AUC differs, as expected when examples are split)")


if __name__ == "__main__":
    main()
