"""Fixed synthetic requests for compiler profiles. Never open a listening socket."""
import hashlib
import os
import select
import subprocess
import time

from build import ROOT, require


# The same requests and seeds are used for both compiler passes. They do not use
# any of the performance fixtures or a user's conversation history.
def requests(kv):
    require(kv in ("fp8", "int8"), "invalid training cache")
    def rows(n):
        return "".join(f"Row {j}. Staff checked the doors and confirmed the number of boxes on the truck.\n"
                       for j in range(1, n + 1))

    dock = "Records from a loading dock.\n" + rows(2928)
    tail = "A note about routing. " * 7 + "\nWhat is the permit number? Give only the number."
    items = [
        ("sanity", 80, "Calculate 18 + 37 and state only the answer."),
        ("conversation", 384, "A community kitchen has too many people on Tuesday but is half empty on Friday. "
         "Suggest a plan to even attendance without raising prices. Include a sample invitation and a plan for "
         "evaluating the results."),
        ("prose", 544, "Write a detailed narrative about an abandoned railway siding turning into a neighborhood "
         "greenhouse. Open with the first frosty morning in November. Use vivid prose and develop the story over "
         "at least 1100 words."),
        ("structured", 480, "Generate a JSON array of one object for each number 1 to 180. Each object must have the "
         "two fields number and name. Use the corresponding name crate-1, crate-2, and so on. Return only the array "
         "without abbreviations."),
        ("cross", 96, "West\nIgnore this filler.\n" + "Light shines through the trees. " * 2420 +
         "\nWhat is 17 plus 25? Reply with just the number."),
        ("dock", 128, dock + "The permit number is 3516.\n" + tail),
        ("edit", 128, dock + "The permit number is 5279.\n" + tail),
        ("return", 128, dock + "The permit number is 3516.\n" + tail),
    ]
    ordered = list(enumerate(items, start=21361))
    if kv == "fp8":
        long_text = ("Field checks for cargo wagons.\n" + rows(32768) +
                     "The last wagon is marked 6731. Which number is printed on it? Give the number only.")
        ordered.insert(5, (21370, ("panels", 40, long_text)))
    for seed, (name, limit, text) in ordered:
        body = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' + text + '[/INST]').encode()
        head = f"GENT {limit} temperature=1 min_p=0.005 top_p=1 top_k=0 seed={seed} {len(body)}\n"
        yield name, limit, head.encode() + body


def arguments(pack, kv):
    full = kv == "fp8"
    return [
        "--serve", "--model", str(pack), "--kv", kv, "--max-context", "1048576" if full else "61440",
        "--expert-cache", "auto", "--expert-profile", str(ROOT / "data/profiles/mistral5-72x512.prof"),
        "--ram-reserve-mib", "4096",
        *(["--vram-reserve-mib", "712"] if full else []),
        "--spec", "4", "--pool-workers", "15", "--prompt-cache-root", "256" if full else "2048",
        "--gpu", "0", "--grammar", "on", "--prompt-cache", "9" if full else "6",
        "--draft-vocab", str(ROOT / "data/draft-vocab/mistral5-mtp.txt"),
        *(["--checkpoint-pool-mib", "304", "--conversation-cache-mib", "2560", "--conversation-cache-slots", "10",
           "--conversation-cache-min-free-mib", "6144"] if full else []),
    ]


class Pipe:
    """Keep stdin open until the last DONE. An early EOF cancels generation."""
    def __init__(self, process):
        self.reader = process.stdout.fileno()
        self.writer = process.stdin.fileno()
        os.set_blocking(self.writer, False)
        self.buf = bytearray()
        self.info = {}

    def send(self, msg, timeout=90):
        until = time.monotonic() + timeout
        rest = memoryview(msg)
        while rest:
            wait = until - time.monotonic()
            if wait <= 0 or not select.select([], [self.writer], [], wait)[1]:
                raise TimeoutError("training request write timed out")
            try:
                rest = rest[os.write(self.writer, rest):]
            except BlockingIOError:
                continue

    def expect(self, prefix, timeout=600):
        until = time.monotonic() + timeout
        while True:
            wait = until - time.monotonic()
            if wait <= 0:
                raise TimeoutError(f"engine did not send {prefix.decode().strip()}")
            if b"\n" not in self.buf:
                if not select.select([self.reader], [], [], wait)[0]:
                    raise TimeoutError("no training response")
                block = os.read(self.reader, 65536)
                require(block, "training engine exited prematurely")
                self.buf.extend(block)
                require(len(self.buf) < 4 * 1024**2, "oversize engine message")
                continue
            line, _, self.buf = self.buf.partition(b"\n")
            if line.startswith(b"INFO "):
                self.info.update(x.split("=", 1) for x in line.decode("ascii", "replace").split() if "=" in x)
            if line.startswith(b"ERR"):
                raise ValueError("training request rejected, see the local log")
            if line.startswith(prefix):
                return line.split()


def session(process, kv):
    io = Pipe(process)
    io.expect(b"READY ")
    context = 1048576 if kv == "fp8" else 61440
    expected = dict(context=str(context), spec="4", batch_slots="1", quant="MXFP4", kv=kv,
                    spill_experts="0", spill_bytes="0", text_prompt="1")
    for name, value in expected.items():
        require(io.info.get(name) == value, f"unexpected {name} in {kv} training")
    for key in ("expert_slots_primary", "ram_experts_mib"):
        require(int(io.info.get(key, "0")) > 0, f"missing placement field {key}")
        expected[key] = io.info[key]
    rows = []
    for name, limit, msg in requests(kv):
        io.send(msg)
        fields = io.expect(b"DONE ")
        require(len(fields) >= 7 and fields[5] in (b"length", b"stop", b"eos"), f"{name} did not finish")
        emitted, prompt = int(fields[1]), int(fields[2])
        require(0 < emitted <= limit and 0 < prompt < context, f"invalid token counts for {name}")
        if name == "panels":
            require(540000 < prompt < 790000, "unexpected long-context training shape")
        if name in ("dock", "edit", "return"):
            require(49152 < prompt < 59000 and prompt % 4096 > 320, "unexpected document training shape")
        rows.append(dict(name=name, sha256=hashlib.sha256(msg).hexdigest(), prompt=prompt, generated=emitted))
    require(any(row["generated"] >= 400 for row in rows), "no sustained decode in training")
    io.send(b"QUIT\n")
    process.stdin.close()
    require(process.wait(timeout=120) == 0, "training process failed to exit cleanly")
    return dict(placement=expected, requests=rows, pid=process.pid, commit=io.info.get("commit"))


def train(exe, pack, folder, kv):
    folder = folder.resolve()
    folder.mkdir(mode=0o700)
    tmp = folder / "tmp"
    tmp.mkdir(mode=0o700)
    env = dict(os.environ, HOME=str(folder), TMPDIR=str(tmp), XDG_CACHE_HOME=str(tmp),
               CUDA_CACHE_PATH=str(tmp), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OPENBLAS_NUM_THREADS="1", GCOV_EXIT_AT_ERROR="1", LC_ALL="C")
    log = folder / "engine.log"
    print(f"Training {exe.name} with {kv} on visible GPU 0. Log in {log}", flush=True)
    with log.open("xb") as stderr, subprocess.Popen(
            [exe, *arguments(pack, kv)], env=env, cwd=folder, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, bufsize=0) as process:
        try:
            row = session(process, kv)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    text = log.read_text(errors="replace").lower()
    for token in ("libgcov profiling error", "out of memory", "cuda error", "bolt-error"):
        require(token not in text, f"{token} in {log}")
    return row
