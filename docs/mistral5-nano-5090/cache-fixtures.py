#!/usr/bin/env python3
"""Generate the eight synthetic plain-text inputs as JSON Lines, without any network calls.

Send each body, in file order, to /v1/completions. Keep the server running.
The code prompt is a context switch. No tool is invoked, and the generated
answers never enter another request. Python 3.14 was used for the comparison.
"""

import json
import random


def stock(panel):
    rng = random.Random(453 + panel)
    table = '\n'.join(f'gate {i:05d} runs {rng.randrange(1000,9999)} shifts, zone {rng.choice("ABCDE")}, region {rng.randrange(111,999)}'
                      for i in range(2850 if panel else 560))
    return f'Inventory report batch {panel}.\n{table}\nEnd of inventory.\n'


def prompts(panel):
    report = stock(panel)
    yield 'insert', report + 'Give a one-paragraph summary of the record format.\nAnswer:', 160
    other = 'Develop a tested Python module for a stable discrete event simulation, with a command line interface and clear examples. '
    yield 'switch', other + f'Implementation {panel+1}.\nimport heapq\n', 448
    yield 'return', report + 'List the first three gates with their zone and region.\nAnswer:', 128
    at = len(report)*3//4
    edited = report[:at] + ' revised ' + report[at:]
    yield 'edit', edited + 'Explain this report in two short paragraphs.\nAnswer:', 136


def requests():
    for panel in (0,1):
        for _, text, cap in prompts(panel):
            yield dict(model='mistral-5-nano', prompt=text, temperature=0, seed=455, max_tokens=cap, stream=False)


if __name__ == '__main__':
    for body in requests():
        print(json.dumps(body, separators=(',',':')))
