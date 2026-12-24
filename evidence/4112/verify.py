"""Verify the posted sample against the native summaries, counters and original full-precision intervals."""
import csv
import json
import math
from pathlib import Path
from bootstrap import DEFAULT, bootstrap, load, pool

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, label, rel=6e-6, absolute=6e-7):
    check(math.isclose(a, b, rel_tol=rel, abs_tol=absolute), f"{label}: got {a}, expected {b}")


def verify():
    rows = load(DEFAULT)
    result = bootstrap(rows, draws=2000, seed=0)
    total = pool(rows)
    check(len(rows) == 417 and total[0] == total[8] == 491059, "incomplete sample")
    check(result["changed_top1"] == 8637, "unexpected top-1 disagreements")
    for arm in ("base", "4112"):
        native = json.loads((ROOT / f"{arm}.json").read_text())
        q = native["quality"]
        j = int(arm == "4112")
        check(native["commit"] == "e88502193a" and
              native["engine_info"]["commit"] == ("a8eb187580", "81987979c6")[j], "wrong binary")
        check(q["ran"] and not q["error"] and not q["smoke"] and q["role"] == "assistant", "wrong run")
        check(q["rows"] == total[0] and q["conversations"] == len(rows) and
              q["conversations_skipped"] == q["rows_target_outside_topk"] == 0 and
              q["missing_ref_ids"] == total[6+j], "native counts differ")
        close(math.exp(total[11] / total[8]), q["ppl_base"], "reference PPL")
        close(math.exp(total[9+j] / total[8]), q["ppl_q"], f"{arm} PPL")
        for name, value in result[arm].items():
            close(value, q[name], f"{arm} {name}")

    # Numbers from the original analysis, before rounding for the comment.
    expected = {
        "delta_kld_nats": (-7.75034144699748e-06, -8.539171774603048e-05, 6.984483074738509e-05),
        "delta_top1_pp": (0.020771434797040682, -0.015270311707244105, 0.056259251381876874),
        "relative_ppl_change": (2.970266932944554e-05, -0.00020794460990884167, 0.00026871416804131744)
    }
    for name, values in expected.items():
        entry = result[name]
        for got, target in zip([entry["delta"], *entry["ci95"]], values):
            close(got, target, name, rel=1e-10, absolute=1e-13)

    with (ROOT / "counters.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    check(len(events) == 2 * 418, "missing counter pairs")
    shifts = []
    for arm, slots in (("base", 4901), ("4112", 6616)):
        seq = [e for e in events if e["arm"] == arm]
        check([e["request"] for e in seq] == ["warm"] + [str(k) for k in range(417)], "counter order")
        shifts.append([int(e["shift_rows"]) for e in seq])
        inside = 0
        for e in seq:
            check(int(e["slots"]) == slots and int(e["peer_start"]) == int(e["peer_end"]) == 0,
                  f"{arm} slots or peer count")
            copies, hits, lookups = (int(e[f"{k}_end"]) - int(e[f"{k}_start"])
                                     for k in ("copy", "ordinary", "lookups"))
            check(copies + hits == int(e["reported_hits"]) and lookups == int(e["reported_lookups"]),
                  f"{arm} request {e['request']} counter discrepancy")
            check(copies > 0 if arm == "4112" else copies == 0, f"{arm} unexpected copy path")
            if e["request"] != "warm":
                inside += copies
        if arm == "4112":
            check([int(seq[0]["copy_start"]), int(seq[0]["copy_end"]), int(seq[-1]["copy_end"]), inside]
                  == [0, 6344, 10659038, 9841956], "unexpected temporary hits")
    check(shifts[0] == shifts[1] and sum(bool(n) for n in shifts[0]) == 27 and
          all(n >= 0 and n % 16 == 0 for n in shifts[0]), "different forcing windows")
    print("Verified native summaries, 417 conversation pairs, 8,637 top-1 differences, three intervals and tier counters.")


if __name__ == "__main__":
    verify()
