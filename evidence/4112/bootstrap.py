"""Recompute the quality changes and paired 95% percentile intervals from conversation totals."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics

DEFAULT = Path(__file__).resolve().parent / "paired.csv"
COLUMNS = ("conversation", "rows", "base_kl_sum", "pr_kl_sum", "base_top1_matches",
           "pr_top1_matches", "changed_top1", "base_missing_ids", "pr_missing_ids", "targets",
           "base_nll_sum", "pr_nll_sum", "reference_nll_sum")


def load(path):
    rows = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != COLUMNS:
            raise ValueError("unexpected column names")
        for i, fields in enumerate(reader):
            if len(fields) != len(COLUMNS) or int(fields[0]) != i:
                raise ValueError(f"missing or reordered conversation at {i}")
            row = tuple(float(x) if name.endswith("_sum") else int(x)
                        for name, x in zip(COLUMNS[1:], fields[1:]))
            if not all(map(math.isfinite, row)) or not 0 < row[8] <= row[0]:
                raise ValueError(f"bad counts or sums at {i}")
            if not all(0 <= x <= row[0] for x in row[3:6]) or abs(row[3] - row[4]) > row[5]:
                raise ValueError(f"inconsistent agreement counts at {i}")
            rows.append(row)
    return rows


def pool(rows):
    return list(map(sum, zip(*rows)))


def changes(t):
    # Candidate minus main. The shared reference cancels in the PPL ratio.
    return [(t[2] - t[1]) / t[0], 100 * (t[4] - t[3]) / t[0],
            math.exp((t[10] - t[9]) / t[8]) - 1.0]


def bootstrap(rows, draws, seed):
    if len(rows) != 417 or draws < 2:
        raise ValueError("expected 417 pairs and at least two draws")
    totals = pool(rows)
    if totals[0] != 491059:
        raise ValueError("incomplete reference")
    result = dict(conversations=len(rows), rows=totals[0], changed_top1=totals[5], draws=draws, seed=seed)
    for j, arm in enumerate(("base", "4112")):
        result[arm] = dict(kld_mean=totals[1+j] / totals[0],
                           top1_pct=100 * totals[3+j] / totals[0],
                           ppl_ratio=math.exp((totals[9+j] - totals[11]) / totals[8]))
    rng = random.Random(seed)
    samples = [changes(pool(rng.choices(rows, k=len(rows)))) for _ in range(draws)]
    names = ("delta_kld_nats", "delta_top1_pp", "relative_ppl_change")
    for key, delta, sample in zip(names, changes(totals), zip(*samples)):
        cuts = statistics.quantiles(sample, n=40, method="inclusive")
        result[key] = dict(delta=delta, paired_se=statistics.stdev(sample), ci95=[cuts[0], cuts[-1]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(bootstrap(load(args.csv), args.draws, args.seed), indent=2))
