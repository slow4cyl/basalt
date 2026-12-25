"""Rebuild both native-generation figures from the four automatic-placement records."""
import argparse
from decimal import Decimal as D, ROUND_HALF_UP
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FOREST, FIR, BERRY, GOLD, IVORY, SAGE = "#0A2624", "#196957", "#A8273C", "#F1BD65", "#FFF7E6", "#A4CFC2"
BUILDS = ("d7f166a2bb", "104b9ae258")
TESTS = (("tg conv", "Conversation"), ("tg prose", "Prose"), ("tg struct", "Structured"))
ORDER = ("1-upstream", "2-zen5", "3-zen5", "4-upstream")
SCALE = 2


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    if path.is_dir():
        sessions = []
        for arm in ORDER:
            folder = path / arm
            raw = (folder / "result.json").read_bytes()
            stamp = json.loads((folder / "end.json").read_text())
            check(stamp["result_sha256"] == hashlib.sha256(raw).hexdigest(), "mismatched result digest")
            sessions.append(json.loads(raw, parse_float=D))
        return sessions
    data = json.loads(path.read_text(), parse_float=D)
    for key, ref in zip(("upstream", "preview"), BUILDS):
        check(data["binaries"][key]["commit"].startswith(ref), f"unexpected {key} revision")
    rows = data["runs"]["auto"]
    check([r["order"] for r in rows] == [1, 2, 3, 4], "expected four ordered automatic runs")
    sessions = [r["benchmark"] for r in rows]
    for (test, _), (_, a, b, gain) in zip(TESTS, metrics(sessions)):
        summary = [row for row in data["summary"]["auto"] if row["test"] == test]
        check(len(summary) == 1, f"missing {test} summary")
        for key, result in (("upstream", a), ("preview", b), ("change_pct", gain)):
            check(abs(result - D(str(summary[0][key]))) < D("0.00001"), f"summary drift in {test}")
    return sessions


def metrics(runs):
    check(len(runs) == 4, "missing run")
    tables = []
    for i, run in enumerate(runs):
        arm = int(i in (1, 2))
        info = run["engine_info"]
        check(run["commit"] == BUILDS[arm] and run["power_limit"] == "600 W", "check commit and power limit")
        check(run["repetitions"] == 1 and str(run["seed"]) == "1", "check repetitions and seed")
        check(info["kv"] == "fp8" and int(info["context"]) == 1048576 and int(info["spec"]) == 4,
              "unexpected generation settings")
        check(int(info["expert_slots_primary"]) == (4872, 5394)[arm] and int(info["spill_experts"]) == 0,
              "check automatic GPU placement")
        table = {}
        for name, _ in TESTS:
            rates = [D(str(row["tok_s"])) for row in run["results"] if row["test"] == name]
            check(len(rates) == 1 and rates[0].is_finite() and rates[0] > 0, f"invalid result for {name}")
            table[name] = rates[0]
        tables.append(table)
    values = []
    for key, label in TESTS:
        a, b, c, d = (table[key] for table in tables)
        base, fork = (a + d) / 2, (b + c) / 2
        values.append((label, base, fork, (fork / base - 1) * 100))
    return values


def rounded(x, signed=False):
    n = x.quantize(D("0.1"), rounding=ROUND_HALF_UP)
    return (f"{n:+.1f}%" if signed else f"{n:,.1f}").replace("-", "−")


@lru_cache(maxsize=32)
def font(directory, size, weight, mono):
    path = directory / ("geist-mono-latin-wght.woff2" if mono else "geist-latin-wght.woff2")
    face = ImageFont.truetype(str(path), size * SCALE, layout_engine=ImageFont.Layout.BASIC)
    face.set_variation_by_axes([weight])
    return face


def coords(*xy):
    return tuple(round(v * SCALE) for v in xy)


class Plot:
    def __init__(self, phone, source):
        self.phone = phone
        self.w, self.h, self.pad = (724, 1184, 32) if phone else (2152, 1008, 60)
        self.r = self.w - self.pad
        self.im = Image.new("RGB", coords(self.w, self.h), FOREST)
        self.draw = ImageDraw.Draw(self.im)
        self.fonts = source / "serve/web/fonts"

    def label(self, x, y, text, size, ink=IVORY, weight=500, mono=False, right=False, limit=None):
        face = font(self.fonts, size, weight, mono)
        w = face.getlength(text) / SCALE
        if right:
            x -= w
        check(limit is None or w <= limit, f"{text} requires {w} px, only {limit} available")
        xy = coords(x, y)
        l, t, r, b = self.draw.textbbox(xy, text, font=face, anchor="ls")
        check(l >= 0 and t >= 0 and r <= self.im.width and b <= self.im.height, f"clipped label {text}")
        self.draw.text(xy, text, font=face, fill=ink, anchor="ls")
        return x + w

    def rect(self, x, y, w, h, color, radius=0):
        box = coords(x, y, x + w, y + h)
        self.draw.rounded_rectangle(box, radius=round(radius * SCALE), fill=color)

    def rule(self, y):
        self.rect(self.pad, y, self.w - 2 * self.pad, 2, FIR)

    def sprig(self, x, y, scale):
        def pts(p):
            return [coords(x + dx * scale, y + dy * scale) for dx, dy in p]

        for leaf in (((-5, 0), (-27, 2), (-50, -18), (-27, -18)), ((-4, 0), (-7, -24), (6, -42), (10, -14)),
                     ((1, 4), (20, -8), (44, -3), (23, 10))):
            self.draw.polygon(pts(leaf), fill=FIR)
        for xx, yy in ((-12, 1), (5, 1), (-4, 16)):
            self.draw.ellipse(pts(((xx - 8, yy - 8), (xx + 8, yy + 8))), fill=BERRY)
            self.draw.ellipse(pts(((xx - 4, yy - 5), (xx, yy - 1))), fill=GOLD)
        for xx, yy, rr in ((38, -38, 15), (-40, 17, 8)):
            star = [(0, -1), (.2, -.2), (1, 0), (.2, .2), (0, 1), (-.2, .2), (-1, 0), (-.2, -.2)]
            self.draw.polygon(pts([(xx + u * rr, yy + v * rr) for u, v in star]), fill=GOLD)

    def header(self):
        p = self.pad
        if self.phone:
            self.label(p, 59, "NANO  /  CHRISTMAS EDITION", 26, GOLD, 580, True)
            self.sprig(self.r - 44, 54, .8)
            self.label(p, 131, "Generation on RTX 5090", 52, weight=655, limit=660)
            self.label(p, 182, "Zen 5    ·    FP8 KV    ·    1M limit    ·    600 W", 28, SAGE, limit=660)
            self.rule(211)
            self.legend(p, 267, 28, SAGE, "Upstream")
            self.legend(278, 267, 28, GOLD, "Fork")
            self.label(self.r, 267, "Mean tok/s", 27, IVORY, 520, right=True)
        else:
            self.label(p, 79, "MISTRAL 5 NANO   /   CHRISTMAS EDITION", 30, GOLD, 590, True)
            self.sprig(self.r - 77, 126, 1.4)
            self.label(p, 175, "Generation on the RTX 5090", 76, weight=645)
            self.label(p, 242, "Native Zen 5 builds    ·    FP8 KV    ·    1M context limit    ·    600 W power limit",
                       35, SAGE, 480)
            self.rule(283)
            self.label(p, 358, "Workload", 33, weight=560)
            self.legend(446, 358, 33, SAGE, "Upstream main  " + BUILDS[0][:8])
            self.legend(980, 358, 33, GOLD, "Fork  " + BUILDS[1][:8])
            self.label(1737, 358, "Mean tok/s", 33, weight=560, right=True)
            self.label(self.r, 358, "Change", 33, weight=560, right=True)

    def legend(self, x, y, size, ink, label):
        self.rect(x, y - size * .64, size * .64, size * .64, ink, 4)
        self.label(x + size, y, label, size, ink, 550)

    def row(self, i, item, ceiling):
        name, base, result, change = item
        if self.phone:
            y = 333 + i * 206
            self.label(self.pad, y, name, 36, weight=620)
            self.label(self.r, y, rounded(change, True), 36, GOLD, 640, mono=True, right=True)
            x, cy, length, height, gap = self.pad, y + 49, 480, 26, 51
            marker, size = 16, 30
            self.rule(y + 146)
        else:
            y = 450 + i * 145
            self.label(self.pad, y + 15, name, 42, weight=575)
            self.label(self.r, y + 18, rounded(change, True), 54, GOLD, 640, mono=True, right=True)
            x, cy, length, height, gap = 446, y - 27, 1100, 32, 56
            marker, size = 24, 36
            self.rule(y + 73)
        for k, (rate, color) in enumerate(((base, SAGE), (result, GOLD))):
            bar = length * float(rate / ceiling)
            mid = cy + k * gap
            self.rect(x, mid - height / 2, bar, height, color, 4)
            self.label(x + bar + marker, mid + size * .35, rounded(rate), size, color, 560, mono=True)

    def footer(self):
        if self.phone:
            lines = ("Automatic expert placement", "Upstream 4,872 GPU slots   ·   Fork 5,394",
                     "Two runs per build. Output lengths varied.", "Upstream " + BUILDS[0][:8] + "   ·   Fork " + BUILDS[1][:8])
            for j, line in enumerate(lines):
                self.label(self.pad, 957 + 55 * j, line, 27 if j else 30, SAGE if j else IVORY,
                           470 if j else 600, j == 3, limit=660)
        else:
            self.label(self.pad, 895, "Automatic expert placement", 35, weight=620)
            self.label(632, 895, "Upstream 4,872 GPU slots    ·    Fork 5,394 GPU slots", 34, SAGE, 490)
            self.label(self.pad, 955, "Two runs per build. Output lengths varied. Both builds used the same compiler settings.",
                       31, SAGE, 470)

    def write(self, directory, data):
        self.header()
        maximum = max(max(a, b) for _, a, b, _ in data)
        for i, row in enumerate(data):
            self.row(i, row, maximum)
        self.footer()
        file = directory / ("upstream-phone.png" if self.phone else "upstream-web.png")
        self.im.resize((self.w, self.h), Image.Resampling.LANCZOS).save(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1])
    parser.add_argument("--data", type=Path, default=HERE / "upstream-results.json")
    parser.add_argument("--out", type=Path, default=HERE / "images")
    parser.add_argument("--values-only", action="store_true")
    args = parser.parse_args()
    data = metrics(load(args.data))
    for label, a, b, delta in data:
        print(label, rounded(a), rounded(b), rounded(delta, True))
    if not args.values_only:
        args.out.mkdir(exist_ok=True, parents=True)
        for phone in (True, False):
            Plot(phone, args.source).write(args.out, data)


if __name__ == "__main__":
    main()
