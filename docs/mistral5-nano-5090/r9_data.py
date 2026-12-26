"""Check and summarize the R9 benchmark records. Only the standard library is needed."""

import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import runpy
from statistics import mean, median

HERE = Path(__file__).resolve().parent
LENGTHS = (1024, 8192, 32768, 65536, 131072, 262144, 524288, 786432, 1047552)
SERVERS = ('upstream', 'r9')
TASKS = ('tg conv', 'tg prose', 'tg struct', 'pp16384', 'pp65536')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def mirrored(arms):
    return list(arms) + list(reversed(arms))


def read_csv(path, expected):
    check(sha256(path.read_bytes()).hexdigest() == expected, f'check the digest of {path.name}')
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def pool(rows, count):
    return 1000 * sum(int(r[count]) for r in rows) / sum(float(r['decode_ms']) for r in rows)


def center(rows, key):
    values = [float(r[key]) for r in rows if r[key] != '']
    return median(values) if values else None


def context(rows):
    series = {arm: {} for arm in SERVERS}
    points = [(n, task) for n in LENGTHS for task in ('prefix', 'conv', 'prose')]
    check(len(rows) == len(points) * 2, 'incomplete sweep')
    for idx, (size, task) in enumerate(points):
        group = rows[idx::len(points)]
        check(len({r['prompt_sha256'] for r in group}) == 1, 'context input changed')
        for r in group:
            check((int(r['context']), r['task']) == (size, task), 'sweep order')
            check(int(r['read_n']) + int(r['reused']) == int(r['prompt']) ==
                  size - (63 if task == 'prefix' else 0), 'prefix accounting')
            check(0 < int(r['generated']) <= (1 if task == 'prefix' else 256), 'response length')
            check(bool(int(r['reused'])) == (task != 'prefix'), 'unexpected cache state')
        for arm in SERVERS:
            row, = [r for r in group if r['build'] == arm]
            value = float(row['prompt_ms'])/1000 if task == 'prefix' else pool([row], 'generated')
            series[arm].setdefault(size, {})[task] = value
    return series


def server(rows):
    rates = {}
    for suite, prefix in [('full', '1M'), ('short', '64K')]:
        for arm in SERVERS:
            group = [r for r in rows if r['suite'] == suite and r['build'] == arm and r['warm'] == 'False']
            tasks = {
                'seeded': ('seeded', ('chat', 'prose'), 6),
                'seeded_chat': ('seeded', ('chat',), 3),
                'seeded_prose': ('seeded', ('prose',), 3),
            }
            if suite == 'full':
                tasks.update(history=('history', ('history',), 32),
                             structured=('seeded', ('structured',), 3), long=('seeded', ('long',), 3),
                             edits=('checks', ('edits',), 13), tools=('checks', ('tools',), 3))
            values = {}
            for name, (phase, groups, count) in tasks.items():
                found = [r for r in group if r['phase'] == phase and r['group'] in groups]
                check(len(found) == count, f'wrong number of requests in {name}')
                values[name] = dict(
                    rate=pool(found, 'tokens'), tokens=sum(int(r['tokens']) for r in found), count=len(found),
                    passed=sum(r['passed'] == 'True' for r in found), caps=sum(r['finish'] == 'length' for r in found),
                    first_ms=center(found, 'first_ms'), visible_ms=center(found, 'visible_ms'),
                    visible=sum(bool(r['visible_ms']) for r in found),
                    prompt_s=sum(float(r['prompt_ms']) for r in found)/1000,
                    wall_s=sum(float(r['wall_ms']) for r in found)/1000,
                )
            for idx, key in enumerate(('raw9k', 'raw48k')):
                for part in ('insert', 'return', 'edit'):
                    found = [r for r in group if r['group'] == key and r['name'] == f'{idx}-{part}']
                    check(len(found) == 1, 'missing document request')
                    values.setdefault(key, {})[part] = dict(
                        seconds=mean(float(r['prompt_ms']) for r in found)/1000,
                        reused=[int(r['reused']) for r in found], prompt=[int(r['prompt']) for r in found])
            rates.setdefault(prefix, {})[arm] = values
    return rates


def native(doc):
    values = {}
    builds = doc['native_builds']
    check(len(doc['native_runs']) == 8, 'native launch count')
    check(all(builds[a]['commands'] == builds['r9']['commands'] for a in SERVERS), 'different recipes')
    for mode in ('auto', 'fixed'):
        arms, tests = SERVERS, TASKS
        runs = [r for r in doc['native_runs'] if r['suite'] == mode]
        check([r['build'] for r in runs] == mirrored(arms), 'native launch order')
        rates = {a: {task: [] for task in tests} for a in arms}
        for order, run in enumerate(runs, 1):
            a, out, place = run['build'], run['output'], run['placement']
            info = out['engine_info']
            check(run['launch'] == order and out['commit'] == info['commit'] == builds[a]['source'][:10], 'native stamp')
            check(out['seed'] == '1' and not out['lossy'] and out['gpus'][0]['power_limit_w'] == 600, 'run settings')
            check(info['kv'] == 'fp8' and int(info['context']) == 1048576
                  and int(info['spill_experts']) == int(info['spill_bytes']) == 0, 'native placement')
            check(set(r['test'] for r in out['results']) == set(tests), 'native tasks')
            if mode == 'fixed':
                check(int(info['expert_slots_primary']) == 4147 and place['promoted'] == place['dropped'] == 0
                      and '--diag-tier-frozen' in run['command'] and '$RANKING' in run['command'], 'tier movement')
            for result in out['results']:
                key = result['test']
                if key.startswith('pp'):
                    check(result['reused_tokens'] == 0, 'warm prompt read')
                    rate = result['engine_tok_s']
                else:
                    rate = result['tok_s']
                    check(isclose(rate, 1000*result['tokens']/result['decode_ms'], rel_tol=.0001), 'native rate')
                rates[a][key].append(rate)
        check(all(len(v) == 2 for tasks in rates.values() for v in tasks.values()), 'native repeats')
        values[mode] = {arm: {k: mean(v) for k, v in tasks.items()} for arm, tasks in rates.items()}
    return values


def verify_inputs(folder, sweep, http):
    cases = runpy.run_path(str(folder / 'context.py'))['cases']
    expected = [meta['prompt_sha256'] for meta, _ in cases(folder.parents[1] / 'data')]
    check([r['prompt_sha256'] for r in sweep] == expected * 2, 'public context fixtures')
    requests = runpy.run_path(str(folder / 'cache-fixtures.py'))['requests']
    hashes = [sha256(json.dumps(body, separators=(',', ':'), sort_keys=True,
                                ensure_ascii=False).encode()).hexdigest() for body in requests()]
    check([r['input_sha'] for r in http if r['phase'] == 'raw'] == hashes * 4, 'public cache fixtures')


def load(folder=HERE):
    doc = json.loads((folder / 'r9-study.json').read_bytes())
    check(doc['power_limit_w'] == 600 and len(doc['sessions']) == 6, 'study configuration')
    files = {name: read_csv(folder / name, h) for name, h in doc['csv_sha256'].items()}
    sweep, http = files['r9-context.csv'], files['r9-http.csv']
    check(len(http) == 170, 'HTTP request count')
    for suite, count in [('curve', 27), ('short', 15), ('full', 70)]:
        runs = [s for s in doc['sessions'] if s['suite'] == suite]
        check([s['build'] for s in runs] == list(SERVERS[::-1] if suite == 'short' else SERVERS), 'session order')
        for run in runs:
            native_build = doc['native_builds'][run['build']]
            check(native_build['outputs']['basalt'] == run['engine_sha256']
                  and native_build['source'] == run['revision'], 'different server build')
        rows = [r for r in (sweep if suite == 'curve' else http) if r['suite'] == suite]
        check(len(rows) == count * len(runs), 'request count')
        for i, r in enumerate(rows):
            run = runs[i // count]
            check(run['order'] == int(r['launch']) == 1+i//count and int(r['request']) == 1+i%count
                  and r['build'] == run['build'] and r['commit'] == run['revision'][:10], 'request identity')
            check(run['file_per_layer'] == 0 and run['gpu_per_layer'] + run['ram_per_layer'] == 512, 'file spill')
            check(isclose(float(r['tok_s']), pool([r], 'generated' if suite == 'curve' else 'tokens')), 'rate')
            if suite != 'curve':
                check(r['input_sha'] == rows[i % count]['input_sha'], 'HTTP input changed')
                check(int(r['read_n']) + int(r['reused']) == int(r['prompt']), 'HTTP prompt accounting')
    verify_inputs(folder, sweep, http)
    return dict(native=native(doc), context=context(sweep), server=server(http), sessions=doc['sessions'])


if __name__ == '__main__':
    print(json.dumps(load(), indent=2, allow_nan=False))
