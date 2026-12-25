#!/usr/bin/env python3
"""Recreate the native context prompts without touching a model or starting a service.

Run from a pinned Basalt source tree. The default prints the lengths and hashes
of the token sequences. --commands emits the corresponding native server records.
For a timed trial send one command at a time, waiting for DONE before each next.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys


LENGTHS = (1024, 8192, 32768, 65536, 131072, 262144, 524288, 786432, 1047552)
FIXTURES = {
    "conv": "caf39b5b4f96be6e8f42c55e97af6411da302e1fe06eea0ebf900adc2ffe1474",
    "prose": "c9926c398ea7a0f26a7ee12b992a5587060c4d619bdd81e7132df914fb6c572c",
    "prefill": "a72154b8f358b7f45c71622a89b0c4ffa40bbd3649c76f5bf461b00f0ed41988",
}


def _require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def cases(data):
    mode = "paired"
    files = {}
    for name, digest in FIXTURES.items():
        raw = (data / "bench" / "mistral5" / (name + ".ids")).read_bytes()
        _require(_sha(raw) == digest, f"{name} differs from Preview 2")
        files[name] = raw.strip().splitlines()
    filler = files["prefill"][1].split(b",")
    templates = {t: files[t][0].split(b",") for t in ("conv", "prose")}
    header = templates["conv"][:14]
    _require(header == templates["prose"][:14], "template headers differ")
    offsets = [filler.index(v) for v in itertools.islice(dict.fromkeys(filler),len(LENGTHS))]
    _require(len(offsets) == len(LENGTHS), "insufficient distinct IDs")
    for i, length in enumerate(LENGTHS):
        offset = offsets[i]
        cycle = filler[offset:] + filler[:offset]
        # The first 14 IDs are fixed. In paired mode ID 15 differs at each size.
        cut = length - 63
        prefix = header + (cycle * (1 + cut // len(cycle)))[:cut - len(header)]
        common = b",".join(prefix)
        start = (cut - len(header)) % len(cycle)
        prompts = {"prefix": common}
        for task, template in templates.items():
            tail = template[len(header):]
            _require(0 < len(tail) <= 32, "unexpected question length")
            suffix = (cycle + cycle)[start:start + 63 - len(tail)] + tail
            prompts[task] = common + b"," + b",".join(suffix)
        common_sha = _sha(common)
        for task, ids in prompts.items():
            prompt, cap = (cut, 1) if task == "prefix" else (length, 256)
            _require(ids.count(b",") + 1 == prompt, "unexpected prompt length")
            meta = dict(mode=mode, context=length, task=task, prompt=prompt,
                        max_new=cap, filler_offset=offset, prompt_sha256=_sha(ids),
                        prefix_len=cut, prefix_sha256=common_sha)
            yield meta, f"GEN {cap} temperature=0 ".encode() + ids + b"\n"



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commands', action='store_true', help='emit GEN commands in order')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='source root')
    args = parser.parse_args()
    for meta, command in cases(args.root / 'data'):
        if args.commands:
            sys.stdout.buffer.write(command)
        else:
            print(json.dumps(meta, sort_keys=True))


if __name__ == '__main__':
    main()
