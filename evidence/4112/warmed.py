#!/usr/bin/env python3
"""Run a warmed quality comparison, or wrap the stdin engine for basalt-bench."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


OUT = Path(os.environ["OUTPUT"]).resolve()
DATA = Path(os.environ["DATA"]).resolve()
REF = Path(os.environ["REF"]).resolve()
ENGINES = {"4112": Path(os.environ["CANDIDATE"]).resolve(),
           "base": Path(os.environ["BASE"]).resolve()}


def require(ok, text):
    if not ok:
        raise RuntimeError(text)


def adapter(tag):
    require(tag in ("4112", "base"), "unknown tag")
    cmd = [str(ENGINES[tag]), *sys.argv[1:]]
    if "--serve" not in cmd or "--ppl-out" not in cmd:
        os.execv(cmd[0], cmd)
    rows = Path(cmd[cmd.index("--ppl-out") + 1])
    events = (rows.parent / "warm.jsonl").open("x", buffering=1)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    cards = []

    def event(**kw):
        print(json.dumps(kw), file=events)

    def read_until(stop, phase, forward=False):
        digest = hashlib.sha256()
        for line in proc.stdout:
            if line.startswith(("ERR", "FATAL")):
                raise RuntimeError(line.strip())
            if line.startswith("INFO cards="):
                parts = line.split("=", 1)[1].strip().split("/")
                cards.append([int(parts[1]), int(parts[3])])
                event(kind="card", phase=phase, slots=cards[-1][0], expert_mib=cards[-1][1])
            if line.startswith("T "):
                digest.update(line.split()[1].encode() + b",")
            if forward:
                print(line, end="", flush=True)
            if line.startswith(stop):
                return line, digest.hexdigest()
        raise RuntimeError(f"engine exited before {stop}, phase {phase}")

    def send(line):
        print(line, file=proc.stdin, flush=True)

    try:
        read_until("READY", "start", True)
        send("STATS")
        ids = (DATA / "bench/mistral5/conv.ids").read_text().strip()
        send("GEN 640 temperature=0 seed=3678 " + ids)
        warm, digest = read_until("DONE", "warm")
        require(cards, "STATS did not report card facts")
        initial, active = cards[0], cards[-1]
        event(kind="warm", done=warm.strip(), sha256=digest, initial=initial, active=active)
        require(int(warm.split()[7]) > 0, "warmup had no draft proposals")
        if tag == "4112":
            require(active[0] > initial[0] + 512 and active[1] > initial[1],
                    f"no proof of published target copies {initial} -> {active}")
        else:
            require(active == initial, f"baseline changed placement {initial} -> {active}")
        require(not rows.exists() or not rows.stat().st_size, "warmup wrote scores")
        prev = 0
        for n, req in enumerate(sys.stdin):
            if req.strip() == "QUIT":
                break
            m = re.match(r"GEN 1 score=(\d+) score_top=256 ppl_t=16 ", req)
            require(m is not None, "unexpected benchmark request")
            first = int(m[1])
            start = first if first <= 319 else 304 + first % 16
            send(req[:m.start(1)] + str(start) + req[m.end(1):].rstrip())
            before = len(cards)
            done, _ = read_until("DONE", n)
            size = rows.stat().st_size
            event(kind="score", index=n, first=first, start=start, begin=prev, end=size,
                  done=done.strip(), slots=cards[-1][0], expert_mib=cards[-1][1])
            require(size > prev, "engine did not write scores")
            require(all(card == active for card in cards[before:]), f"expert placement changed in score {n}")
            prev = size
            print(done, end="", flush=True)
        send("QUIT")
        require(proc.wait(timeout=60) == 0, "engine failed on exit")
    except Exception as exc:
        print("ERR warm4112", exc, flush=True)
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        events.close()


def main(tags):
    require(tags and set(tags) <= {"4112","base"}, "bad tags")
    folder = OUT / "quality"
    folder.mkdir(parents=True, exist_ok=True)
    print(folder, flush=True)
    histories = []
    for tag in tags:
        work = folder / tag
        work.mkdir()
        cmd = [Path(os.environ["BENCH"]).resolve(), "--engine", Path(__file__).resolve(), "--fixtures", DATA / "bench/mistral5",
               "--model", os.environ["PACK"], "--gpu", "0", "--spec", "4", "--quality", REF,
               "--quality-max-context", "34000", "--logs", work, "--seed", "3678", "-o", "json", "--",
               "--kv", "fp8", "--pool-workers", "15", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "512",
               "--expert-profile", DATA / "profiles/mistral5-72x512.prof", "--max-running", "1", "--max-context",
               "1048576", "--prompt-cache", "0"]
        (work / "cmd.json").write_text(json.dumps(list(map(str, cmd))))
        with (work / "bench.json").open("w") as output, (work / "bench.log").open("w") as log:
            subprocess.run(cmd, env=dict(os.environ, BASALT_WARM4112_TAG=tag), stdout=output, stderr=log, check=True)
        report = json.loads((work / "bench.json").read_text())
        trace = [json.loads(x) for x in (work / "warm.jsonl").read_text().splitlines()]
        warm = next(r for r in trace if r["kind"] == "warm")
        scores = [r for r in trace if r["kind"] == "score"]
        require(scores, "no full requests")
        print(tag, warm, len(scores), "requests,", sum(r["first"] != r["start"] for r in scores),
              "started forcing earlier", report["quality"], flush=True)
        histories.append((warm["initial"], [(r["first"], r["start"]) for r in scores]))
    if len(histories) > 1:
        require(histories[0] == histories[1], "initial placement or full windows differ")


if __name__ == "__main__":
    os.umask(0o077)
    if "BASALT_WARM4112_TAG" in os.environ:
        adapter(os.environ["BASALT_WARM4112_TAG"])
    else:
        main(sys.argv[1:] or ["4112", "base"])
