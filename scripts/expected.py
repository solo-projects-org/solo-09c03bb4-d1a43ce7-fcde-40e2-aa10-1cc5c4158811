"""Print the exact combined AUC of the committed samples.

Used by scripts/demo.sh so the expected value comes from the fixtures rather
than from the service under test.  Output is two lines:
a Fraction literal and the correctly rounded float.

    python3 -I scripts/expected.py samples/small_known_auc.json samples/reshuffle_seed_2024.json
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.metrics import histogram_stats, merge_histograms  # noqa: E402


def rows_to_bins(rows):
    return [(row["score"], row["positives"], row["negatives"]) for row in rows]


def collect(paths: list[str]) -> list[tuple[int, int, int]]:
    all_bins = []
    for path in paths:
        sample = json.loads(Path(path).read_text(encoding="utf-8"))
        if "bins" in sample:
            all_bins.extend(rows_to_bins(sample["bins"]))
        else:
            for shard in sample["shards"]:
                all_bins.extend(rows_to_bins(shard["bins"]))
    return all_bins


def main(paths: list[str]) -> None:
    stats = histogram_stats(merge_histograms([collect(paths)]))
    exact = Fraction(stats.wins_twice, 2 * stats.pairs)
    print(exact)
    print(repr(float(exact)))


if __name__ == "__main__":
    main(sys.argv[1:])
