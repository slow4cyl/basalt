"""Run from the source root with the 1M profile, e.g. python3 docs/mistral5-nano-5090/context.py "$PACK" >context.csv."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

lengths = (1024, 8192, 32768, 65536, 131072, 262144, 524288, 786432, 1047552)
fixtures = Path("data/bench/mistral5")
# Keep each question's 14-token template. Add repeated prefill content before its user text.
filler = (fixtures / "prefill.ids").read_text().splitlines()[1].split(",")
config = json.loads(Path(__file__).with_name("nano-1m.json").read_text())["models"][0]
args = ["bin/basalt", "--serve", "--model", sys.argv[1], "--max-running", "1"]
for key, value in config.items():
    if key not in ("alias", "vision", "model"):
        args.extend(("--" + key, str(value)))
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("context", "task", "generated", "decode_ms", "tok_s", "finish", "accepted", "drafted", "reused", "prompt_ms"))
with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                      env=dict(os.environ, BASALT_NANO_HEAD="1")) as proc:
    def wait_for(event):
        for line in proc.stdout:
            if line.startswith(event):
                return line.strip().split()
            if line.startswith("ERR"):
                raise RuntimeError(line)
        raise RuntimeError("Engine exited before " + event)

    print(" ".join(wait_for("READY")), file=sys.stderr)
    for length in lengths:
        for task in ("conv", "prose"):
            prompt = (fixtures / (task + ".ids")).read_text().strip().split(",")
            n = length - len(prompt)
            body = (filler * (1 + n // len(filler)))[:n]
            ids = ",".join(prompt[:14] + body + prompt[14:])
            print("GEN 256 temperature=0", ids, file=proc.stdin, flush=True)
            row = wait_for("DONE ")
            count, ms = int(row[1]), float(row[4])
            if int(row[2]) != length or not count or ms <= 0 or row[5] not in ("length", "stop"):
                raise RuntimeError(row)
            out.writerow((length, task, count, ms, round(count * 1000 / ms, 2), *row[5:9], row[3]))
            sys.stdout.flush()
    print("QUIT", file=proc.stdin, flush=True)
if proc.returncode:
    raise SystemExit(proc.returncode)
