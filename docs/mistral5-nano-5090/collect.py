#!/usr/bin/env python3
"""Extract public generation rates from four complete basalt-bench result files."""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


TASKS = {'tg conv': 'conversation', 'tg prose': 'prose', 'tg struct': 'structured'}
MODES = ('portable', 'zen5', 'zen5', 'portable')


def summarize(paths):
    runs = []
    common = None
    for path, mode in zip(paths, MODES, strict=True):
        raw = path.read_bytes()
        result = json.loads(raw)
        info = result['engine_info']
        settings = {
            'commit': result['commit'],
            'gpu': result['gpus'][0]['name'],
            'quantization': info['quant'],
            'expert_slots': int(info['expert_slots']),
            'max_context': int(info['context']),
            'kv': info['kv'],
            'spec': int(info['spec']),
        }
        if common is None:
            common = settings
        if common != settings or result['lossy'] or int(info['spill_experts']):
            raise ValueError('These runs do not share the expected settings')
        if settings['max_context'] != 65536 or settings['kv'] != 'fp8' or settings['spec'] != 4:
            raise ValueError('Check the context and KV settings in the chart caption')
        if result['repetitions'] != 1 or len(result['results']) != len(TASKS):
            raise ValueError('Expected one complete set of generation rates')
        rates = {TASKS[r['test']]: r['tok_s'] for r in result['results']}
        if min(rates.values()) <= 0 or set(rates) != set(TASKS.values()):
            raise ValueError('Incomplete measurements')
        runs.append({'build': mode, 'result_sha256': sha256(raw).hexdigest(), 'tok_s': rates})
    output = {'settings': common, 'runs': runs}
    for mode in dict.fromkeys(MODES):
        items = [r['tok_s'] for r in runs if r['build'] == mode]
        output[mode] = {name: float(mean(Decimal(str(item[name])) for item in items))
                        for name in TASKS.values()}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs=4, help='Portable, Zen 5, Zen 5, portable')
    print(json.dumps(summarize(parser.parse_args().files), indent=2, allow_nan=False))
