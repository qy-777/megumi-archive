"""Rebuild the handoff tables from scored calls using only Python's standard library."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
ARCHIVE = {
    'lock.json': 'ad87c1418c978592eed84e23e7d3a7f94bf2f765380eaa7e6fc5a34187b87671',
    'test.csv': '317ff8895a9049453e8792e4ac9c2afca81fabcba88bcd320868697ab3ba9885',
}
MODES = {
    'short': '只发摘要',
    'tag': '摘要加判断',
    'full': '每题都附原记录',
    'ask_short': '只发摘要，可追问',
    'ask_tag': '摘要加判断，可追问',
}
FULL = 'full/full'
FIELDS = ('correct', 'error', 'hold', 'pull', 'calls', 'input', 'output', 'ms')


def direct(row, rule):
    """Select a packet and honour at most one request before looking up the grade."""
    supported, other = rule.split('/')
    mode = supported if row['flag'] == 'supported' else other
    first = mode.removeprefix('ask_')
    fetch = mode.startswith('ask_') and row[first + '_request'] == '1'
    path = ['relay', first] + (['full'] if fetch else [])
    outcome = row[path[-1] + '_outcome']
    counts = [int(outcome == s) for s in ('correct', 'error', 'hold')]
    usage = [sum(int(row[k + '_' + m]) for k in path) for m in ('in', 'out', 'ms')]
    return counts + [int(fetch), len(path)] + usage


def score(rows, rule):
    totals = map(sum, zip(*(direct(r, rule) for r in rows)))
    result = dict(zip(FIELDS, totals))
    if sum(result[k] for k in FIELDS[:3]) != len(rows):
        raise ValueError('Unknown outcome')
    result['tokens'] = result['input'] + result['output']
    return result


def requests(rows):
    asked = [r for r in rows if r['tag_request'] == '1']
    return {
        'questions': len(rows), 'original_errors': sum(r['original'] == '0' for r in rows),
        'requests': len(asked),
        'before': dict(Counter(r['tag_outcome'] for r in asked)),
        'after': dict(Counter(r['full_outcome'] for r in asked)),
        'extra_tokens': sum(int(r['full_in']) + int(r['full_out']) for r in asked),
        'ids': {s: sorted(int(r['idx']) for r in asked if r['full_outcome'] == s)
                for s in ('correct', 'error', 'hold')},
    }


def rebuild(folder):
    def check(file, expected):
        if sha256((folder / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {file}')

    if folder.resolve() == ROOT:
        for name, digest in ARCHIVE.items():
            check(name, digest)
    lock = json.loads((folder / 'lock.json').read_text(encoding='utf8'))
    check('cal.csv', lock['hashes']['cal.csv'])

    def read(name):
        with (folder / name).open(encoding='utf8', newline='') as f:
            return list(csv.DictReader(f))

    cal = read('cal.csv')
    rules = ['/'.join(pair) for pair in product(MODES, repeat=2)]
    table = {k: score(cal, k) for k in rules}
    ref = table[FULL]
    eligible = [k for k, v in table.items()
                if v['correct'] >= ref['correct'] and v['error'] <= ref['error']]
    winner = min(eligible, key=lambda k: (table[k]['tokens'], k))
    if table != lock['calibration'] or winner != lock['rule']:
        raise ValueError('Calibration disagrees with the pre-test lock')

    test = read('test.csv')
    if (len(cal), len(test), len({r['idx'] for r in cal + test})) != (40, 70, 110):
        raise ValueError('Unexpected split or duplicate IDs')
    results = {k: score(test, k) for k in rules}
    changes = []
    for row in test:
        mode = winner.split('/')[int(row['flag'] != 'supported')]
        first = mode.removeprefix('ask_')
        pull = mode.startswith('ask_') and row[first + '_request'] == '1'
        final = row[('full' if pull else first) + '_outcome']
        if final != row['short_outcome']:
            changes.append(dict(id=int(row['idx']), before=row['short_outcome'],
                                after=final, requested=pull))
    groups = {label: requests([r for r in test if (r['flag'] == 'supported') == supported])
              for label, supported in [('supported', True), ('other', False)]}
    savings = [round(100 * (1 - t[winner]['tokens'] / t[FULL]['tokens']), 1)
               for t in (table, results)]
    return dict(rule=winner, calibration=table, test=results, groups=groups, changes_vs_short=changes,
                all_requests=requests(test), savings_pct=savings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT, help='Folder for a new, separately locked run')
    parser.add_argument('--json', action='store_true', help='Print all 25 rules and request IDs as JSON')
    args = parser.parse_args()
    data = rebuild(args.data)
    if args.json:
        print(json.dumps(data, indent=2))
        return
    if sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    print('已核对公开数据指纹' if args.data.resolve() == ROOT else '自备数据，未与公开测试集比对')
    print('40 题选规则，70 题检验。每题复核者都能看到题目和待核对的答案。')
    for label, mode in zip(('有依据', '拿不准或有矛盾'), data['rule'].split('/')):
        print(f'整理者认为{label} → {MODES[mode]}')
    print('\n允许每题追问时，各组实际要求调阅原记录的情况')
    for label, x in zip(('有依据', '拿不准或有矛盾', '合计'), [*data['groups'].values(), data['all_requests']]):
        c, e, h = (x['after'].get(k, 0) for k in FIELDS[:3])
        print(f"{label} {x['questions']} 题，追问 {x['requests']} 次，复核后 {c} 对、{e} 错、{h} 暂缓，追加 {x['extra_tokens']:,} Token")
    print('\n方案 | 追问 | 答对 | 答错 | 暂缓 | 总 Token')
    for name, rule in [(v, k + '/' + k) for k, v in MODES.items()] + [('MEGUMI', data['rule'])]:
        x = data['test'][rule]
        print(name, *(f'{x[k]:,}' for k in ('pull', 'correct', 'error', 'hold', 'tokens')), sep=' | ')
    print('与每题都附原记录相比，Token 节省比例预计 {}%，实测 {}%。'.format(*data['savings_pct']))
    base, chosen = data['test']['short/short'], data['test'][data['rule']]
    print('与只看摘要相比，Token 差值 {:+,}，答对 {:+}，答错 {:+}，未答 {:+}。'.format(
        *(chosen[k] - base[k] for k in ('tokens', 'correct', 'error', 'hold'))))
    labels = {'correct': '答对', 'error': '答错', 'hold': '未答'}
    for item in sorted(data['changes_vs_short'], key=lambda x: x['id']):
        print(item['id'], labels[item['before']], '→', labels[item['after']],
              '追问过' if item['requested'] else '未追问')


if __name__ == '__main__':
    main()
