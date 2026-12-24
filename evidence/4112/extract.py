"""Regenerate paired conversation totals from warmed logs and the public reference."""
import argparse
import csv
import hashlib
import subprocess
import tempfile
import json
import math
import mmap
import multiprocessing as mp
from pathlib import Path
import struct
import sys

DIGEST = "d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76"
COLUMNS = ("conversation", "rows", "base_kl_sum", "pr_kl_sum", "base_top1_matches",
           "pr_top1_matches", "changed_top1", "base_missing_ids", "pr_missing_ids", "targets",
           "base_nll_sum", "pr_nll_sum", "reference_nll_sum")
NCONV, NROWS = 417, 491059
F32 = struct.Struct("<f")
SCORES = struct.Struct("<256f")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def reference():
    # Workers share a read-only mapping via fork. This specific reference
    # stores the log probabilities as F32, including the leftover mass.
    require(sys.byteorder == "little", "little-endian reference required")
    with REF.open("rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + struct.unpack_from("<Q", data)[0]
    meta = json.loads(data[8:base])

    def view(name, dtype, fmt):
        t = meta[name]
        begin, end = t["data_offsets"]
        require(t["dtype"] == dtype and 0 <= begin <= end <= len(data) - base, name)
        field = memoryview(data)[base + begin:base + end].cast(fmt)
        require([len(field)] == t["shape"], name + " shape")
        return field

    co = view("conv_off", "I64", "q")
    ro = view("row_off", "I64", "q")
    tokens = view("tokens", "I32", "i")
    roles = view("roles", "U8", "B")
    ids = view("topk_ids", "I32", "i")
    lp = view("topk_lp", "F32", "f")
    left = view("leftover", "F32", "f")
    require(len(co) == NCONV + 1 and co[0] == ro[0] == 0, "reference offsets")
    require(co[-1] == len(tokens) == len(roles) == len(left) == len(ro) - 1, "reference token extent")
    require(ro[-1] == len(ids) == len(lp), "reference distribution extent")
    return co, ro, tokens, roles, ids, lp, left


def run_info(path, score_file):
    q = json.loads((path / "bench.json").read_text())["quality"]
    require(q["ran"] and not q.get("error") and q["smoke"] is False and
            q["role"] == "assistant" and q["top_k"] == 256 and
            Path(q["ref"]).name == REF.name and q["max_context"] == 34000,
            f"{path} failed, wrong settings or wrong reference: {q.get('error')}")
    require((q["conversations"], q["conversations_skipped"], q["rows"]) == (NCONV, 0, NROWS),
            f"{path} incomplete native report: {q['conversations']} conversations, {q['rows']} rows")
    warm, scores = None, []
    with (path / "warm.jsonl").open() as file:
        for line in file:
            e = json.loads(line)
            kind = e["kind"]
            if kind == "warm":
                require(warm is None and not scores and e["done"].startswith("DONE ") and
                        int(e["done"].split()[7]) > 0, f"{path} invalid warmup")
                warm = e
            elif kind == "score":
                c = len(scores)
                require(warm and e["index"] == c and e["begin"] == (scores[-1]["end"] if c else 0)
                        and e["end"] > e["begin"] and e["done"].startswith("DONE "),
                        f"{path} discontinuous score trace for conversation {c}")
                require([e["slots"], e["expert_mib"]] == warm["active"],
                        f"{path} placement changed in conversation {c}")
                scores.append(e)
            elif kind == "card":
                if warm:
                    require([e["slots"], e["expert_mib"]] == warm["active"],
                            f"{path} transient placement change in {e['phase']}")
            else:
                raise ValueError(f"{path} unexpected event {kind}")
    require(warm and len(scores) == NCONV, f"{path} expected {NCONV} scores, saw {len(scores)}")
    require(scores[-1]["end"] == score_file.stat().st_size,
            f"{path} truncated or trailing rows")
    return q, warm, scores


def f32(x):
    return F32.unpack(F32.pack(float(x)))[0]


def parse(line, pos, target, selected):
    p, t, body = line.split(None, 2)
    require(int(p) == pos and t == target, "position or target mismatch")
    if not selected:
        return None
    # All 256 log probabilities pass through one FP32 round-trip, matching
    # quality_suite.cpp. The native parser resolves ties by first occurrence.
    fields = body.replace(b":", b" ").split()
    require(len(fields) == 514, "expected score_top=256")
    names = fields[2::2]
    values = SCORES.unpack(SCORES.pack(*map(float, fields[3::2])))
    require(math.isfinite(sum(values)), "non-finite log probability")
    entries = dict(zip(names, values))
    require(len(entries) == 256, "duplicate token IDs")
    return entries, names[values.index(max(values))], min(values), f32(fields[0])


def compare(c):
    co, ro, tokens, roles, ids, lp, left = REF_FIELDS
    lo, hi = co[c], co[c + 1]
    require(0 <= lo < hi <= len(tokens), f"conversation {c} bounds")
    first = next((i - lo for i in range(lo, hi - 1)
                  if ro[i + 1] > ro[i] and roles[i + 1] == 1), None)
    require(first is not None, f"no assistant scores for conversation {c}")
    a, b = TRACES[0][c], TRACES[1][c]
    start = a["start"]
    require(a["first"] == b["first"] == first and b["start"] == start and
            0 <= start <= first and (first - start) % 16 == 0, f"score windows differ at {c}")
    count = same0 = same1 = changed = miss0 = miss1 = matched = 0
    kl0 = kl1 = nll0 = nll1 = nllref = 0.
    exp, log = math.exp, math.log
    with FILES[0].open("rb", buffering=131072) as f, FILES[1].open("rb", buffering=131072) as g:
        f.seek(a["begin"])
        g.seek(b["begin"])
        for i in range(lo + start, hi - 1):
            pos = i - lo
            target = str(tokens[i + 1]).encode()
            r0, r1 = ro[i], ro[i + 1]
            selected = r1 > r0 and roles[i + 1] == 1
            try:
                x = parse(f.readline(), pos, target, selected)
                y = parse(g.readline(), pos, target, selected)
            except (ValueError, OverflowError, struct.error) as exc:
                raise ValueError(f"conversation {c} position {pos}: {exc}") from exc
            if not selected:
                continue
            get0, top0, low0, tgt0 = x
            get1, top1, low1, tgt1 = y
            gold = str(ids[r0]).encode()
            same0 += top0 == gold
            same1 += top1 == gold
            changed += top0 != top1
            count += 1
            q0 = q1 = k0 = k1 = 0.
            for j in range(r0, r1):
                key = str(ids[j]).encode()
                r = lp[j]
                p = exp(r)
                v0, v1 = get0.get(key), get1.get(key)
                if v0 is None:
                    miss0 += 1
                    v0 = tgt0 if key == target else low0
                if v1 is None:
                    miss1 += 1
                    v1 = tgt1 if key == target else low1
                q0 += exp(v0)
                q1 += exp(v1)
                k0 += p * (r - v0)
                k1 += p * (r - v1)
                if key == target:
                    matched += 1
                    nll0 -= v0
                    nll1 -= v1
                    nllref -= r
            mass = left[i]
            if mass > 0:
                k0 += mass * log(mass / max(f32(max(0., 1. - q0)), 1e-12))
                k1 += mass * log(mass / max(f32(max(0., 1. - q1)), 1e-12))
            kl0 += k0
            kl1 += k1
        require(f.tell() == a["end"] and g.tell() == b["end"], f"trace boundary mismatch at {c}")
    return count, kl0, kl1, same0, same1, changed, miss0, miss1, matched, nll0, nll1, nllref


def aggregate(rows):
    return list(map(sum, zip(*rows)))


def unpack(path, tmp):
    file = path / "quality_rows.txt"
    if file.is_file():
        return file
    dst = tmp / path.name
    subprocess.run(["zstd", "-q", "-d", str(file) + ".zst", "-o", str(dst)], check=True)
    return dst


def extract(args, tmp):
    global REF_FIELDS, TRACES, FILES, REF
    REF = args.reference.resolve()
    sha = hashlib.sha256()
    with REF.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    require(sha.hexdigest() == DIGEST, "wrong reference digest")
    paths = args.logs / "base", args.logs / "4112"
    FILES = tuple(unpack(path, tmp) for path in paths)
    reports, warm, TRACES = zip(*(run_info(path, file) for path, file in zip(paths, FILES)))
    initial = warm[0]["initial"]
    require(initial == warm[0]["active"] == warm[1]["initial"], "different initial placement")
    active = warm[1]["active"]
    require(active[0] > initial[0] + 512 and active[1] > initial[1], "candidate copies inactive")
    print("Initial slots/MiB", initial, "candidate active", active,
          "earlier windows", sum(e["start"] != e["first"] for e in TRACES[0]), flush=True)
    REF_FIELDS = reference()
    summary = []
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap(compare, range(NCONV), chunksize=1):
            summary.append(row)
            if len(summary) % 50 == 0:
                print(f"Recomputed {len(summary)}/{NCONV} conversations", file=sys.stderr, flush=True)
    tot = aggregate(summary)
    require(len(summary) == NCONV and tot[0] == NROWS and tot[8] > 0, "incomplete pair")
    for j, q in enumerate(reports):
        checks = dict(rows=tot[0], conversations=len(summary), missing_ref_ids=tot[6+j],
                      kld_mean=tot[1+j] / tot[0], top1_pct=100. * tot[3+j] / tot[0],
                      ppl_q=math.exp(tot[9+j] / tot[8]), rows_target_outside_topk=tot[0]-tot[8],
                      ppl_base=math.exp(tot[11] / tot[8]),
                      ppl_ratio=math.exp((tot[9+j] - tot[11]) / tot[8]))
        for key, val in checks.items():
            ok = val == q[key] if isinstance(val, int) else math.isclose(val, q[key], rel_tol=6e-6, abs_tol=6e-7)
            require(ok, f"{paths[j]} {key} mismatch {val} vs {q[key]}")
        print(paths[j], json.dumps(checks))

    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(COLUMNS)
        for c, row in enumerate(summary):
            writer.writerow((c, *row))
    print(f"{tot[5]} changed choices across {tot[0]} scored positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, help="warmed run folder containing base/ and 4112/")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path, help="new CSV file")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--scratch", type=Path, help="parent for temporary decompressed row files")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        extract(args, Path(temp))
