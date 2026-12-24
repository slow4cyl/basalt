"""Collect host counters from the two diagnostic logs, including the warmup."""
import argparse
import csv
import json
from pathlib import Path

FIELDS = ("arm", "request", "slots", "shift_rows", "copy_start", "copy_end", "peer_start",
          "peer_end", "ordinary_start", "ordinary_end", "lookups_start", "lookups_end",
          "reported_hits", "reported_lookups")


def collect(folder, tag):
    with (folder / "warm.jsonl").open() as source:
        events = [e for e in map(json.loads, source) if e["kind"] in ("warm", "score")]
    if len(events) != 418 or events[0]["kind"] != "warm":
        raise ValueError(f"{tag} expected one warmup and 417 scores")
    i = 0
    begin = end = None
    with (folder / "engine-quality.log").open() as source:
        for line in source:
            if line.startswith("QCounters "):
                snapshot = tuple(map(int, line.split()[1:]))
                if len(snapshot) != 4 or (end and any(b < a for a, b in zip(end, snapshot))):
                    raise ValueError(f"{tag} counter reset at {i}")
                begin = begin or snapshot
                end = snapshot
            if not line.startswith("basalt serve: prompt ") or "tokens = " not in line:
                continue
            if begin is None:
                raise ValueError(f"{tag} no diagnostic counter at {i}")
            event = events[i]
            done = event["done"].split()
            cp, peer, hits, lookups = (b - a for a, b in zip(begin, end))
            if int(done[9]) != hits + cp or int(done[10]) != lookups or peer != 0:
                raise ValueError(f"{tag} DONE and counter deltas disagree at {i}")
            if i == 0:
                name, slots, shift = "warm", event["active"][0], 0
            else:
                name, slots, shift = event["index"], event["slots"], event["first"] - event["start"]
            yield (tag, name, slots, shift, *(v for pair in zip(begin, end) for v in pair),
                   int(done[9]), int(done[10]))
            i += 1
            begin = None
    if i != len(events):
        raise ValueError(f"{tag} missing counter readings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for tag in ("base", "4112"):
            writer.writerows(collect(args.logs / tag, tag))
