"""Read the original course ZIP without extracting or executing its code."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def lines(path, rows):
    with path.open('w', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def key(r):
    return r['id'], r['iteration']


def unique(rows):
    by_id = {key(r): r for r in rows}
    check(len(rows) == len(by_id), 'duplicate attempt key')
    return by_id


def extract(row, first_obs):
    """Adapter for this archive only. Locate the actual goal by task ID."""
    h = row['agent_conversations']
    starts = [i for i, m in enumerate(h) if m['role'] == 'user' and m['content'] == first_obs]
    check(len(starts) == 1 and h[1]['content'].strip() == 'OK', key(row))
    start, = starts
    check(start == 10 and len(h) == 31, 'unexpected template or missing feedback')
    for i in range(start, len(h)-2, 2):
        a, b, c = h[i:i+3]
        check([m['role'] for m in (a,b,c)] == ['user','assistant','user'], key(row))
        after = c['content']
        yield dict(task=row['id'], attempt=row['iteration'], t=(i-start)//2,
                   raw_index=i+1, before=a['content'], request=b['content'], after=after,
                   format_error=after.startswith('Observation: Invalid format'),
                   final_score=row['agent_final_reward'] if i+3 == len(h) else None)


def audit(read, expert, out):
    base = 'exploration/webshop/exploration_outputs/'
    raw = unique(read(base+'explore/webshop_traj_0.json'))
    processed = read(base+'exploration.json')
    prm = read('prm/exploration_inference_results_webshop.json')
    batch = read('prm/sampled_data_rl_training_webshop_flatten.json')
    check(raw.keys() == unique(processed).keys() == unique(prm).keys(), 'attempt mismatch')
    train, test = [set(read('eval_agent/data/webshop/'+s+'_indices.json')) for s in ('train','test')]
    goals = {e['id']: e['conversations'][2]['value'] for e in expert}
    check(len(goals) == len(expert) and train == goals.keys(), 'expert IDs')
    save(out/'original_split_check.json', dict(overlap=sorted(train & test),
                                               test_id_only=sorted(test-train)))
    counts = Counter()
    steps, exceptions, mismatches = [], [], []
    # Only the legacy flattened export lacks IDs. Verify every response in order.
    for p in prm:
        r = raw[key(p)]
        trace = list(extract(r, goals[r['id']]))
        steps.extend(trace)
        observed = r['agent_conversations'][-1]['content']
        terminal = 'Thank you for shopping' in observed
        if r['success'] or r['agent_final_reward']:
            exceptions.append(dict(task=r['id'], attempt=r['iteration'],
                                   logged_success=r['success'], score=r['agent_final_reward'],
                                   terminal_page=terminal, last_observation=observed))
        counts['terminal_pages'] += terminal
        counts['terminal_full_score'] += terminal and r['agent_final_reward'] == 1
        counts['positive_scores'] += r['agent_final_reward'] > 0
        replies = [m['value'] for m in p['conversations'][1::2]]
        check(replies == ['OK']+[s['request'].strip() for s in trace], key(p))
        values = p['turn_values']
        if len(values) != len(replies):
            counts['partial' if values else 'empty'] += 1
            mismatches.append(dict(task=p['id'], attempt=p['iteration'], sample=p['sample_id'],
                                   replies=len(replies), scores=len(values)))
            continue
        old = batch[counts['kept']]
        check(old['response'] == [s+'<|eot_id|>' for s in replies], 'legacy order')
        bonus = [round(x-y, 6) for x,y in zip(old['reward'], values, strict=True)]
        counts['kept'] += 1
        counts['legacy_positions'] += len(bonus)
        counts['bonus_half'] += bonus.count(0.5)
        for step, add in zip(trace, bonus[1:], strict=True):
            step['legacy_bonus'] = add
            if step['format_error'] and add == 0.5:
                counts['bonus_on_format_errors'] += 1
                counts['of_which_final'] += step is trace[-1]
    check(counts['kept'] == len(batch), 'batch mismatch')
    lines(out/'transitions.jsonl', steps)
    save(out/'inspect.json', dict(score_cases=exceptions, length_mismatch=mismatches))
    return dict(experts=len(expert), train=len(train), test=len(test), overlap=len(train & test),
                test_id_only=len(test-train), tiny_is_full=processed == read(base+'exploration_tiny.json'),
                tasks=len({i for i,j in raw}), attempts=len(raw), steps=len(steps),
                format_errors=sum(s['format_error'] for s in steps), **counts)


FIELDS = set('color|size|flavor name|style|scent|flavor|pattern name|capacity|model|team name|'
             'material type|style name|item shape|fit type|special size|special size type'.split('|'))


def option_tasks(e):
    """Use a high-scoring recorded choice as a proxy label for each option group."""
    if e['reward'] != 1 or e['true_reward'] != 1:
        return
    c = e['conversations']
    clicks = [re.search(r'Action:\s*click\[(.+)\]\s*$', m['value'], re.I) for m in c[5::2]]
    if len(clicks) < 3 or not all(clicks):
        return
    asin, *choices, buy = [m[1].casefold().strip() for m in clicks]
    if not re.fullmatch('[a-z0-9]{10}', asin) or buy != 'buy now':
        return
    page = [v.strip() for v in c[6]['value'].split('[SEP]')]
    if '< Prev' not in page or 'Buy Now' not in page:
        return
    price = next((i for i,s in enumerate(page) if s.startswith('Price:')), None)
    if price is None:
        return
    attrs = [s.casefold() for s in page[page.index('< Prev')+1:price-1]]
    starts = [i for i,s in enumerate(attrs) if s in FIELDS]
    if len(starts) != len(choices) or starts[0] != 0:
        return
    for i,j in zip(starts, starts[1:]+[len(attrs)]):
        opts = attrs[i+1:j]
        selected = set(opts) & set(choices)
        if len(selected) != 1 or not 2 <= len(opts) <= 32 or len(set(opts)) != len(opts):
            continue
        target, = selected
        if attrs.count(target) != 1:
            continue
        random.Random(f"layout-{e['id']}-{i}").shuffle(opts)
        yield dict(uid=f"{e['id']}-{i}", task=e['id'], asin=asin, field=attrs[i],
                   goal=page[1], options=opts, label=opts.index(target))


def group_split(tasks):
    # Connected components prevent transitive leakage through ASIN or instruction.
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def group(t):
        return 'goal:' + ' '.join(re.findall(r'\w+', t['goal'].casefold().split(', and price')[0]))
    for t in tasks:
        parent[root(group(t))] = root(t['asin'])
    split = {}
    for t in tasks:
        component = root(t['asin'])
        bucket = int(sha256(('recover-v1:'+component).encode()).hexdigest(), 16) % 100
        name = 'train' if bucket < 70 else 'valid' if bucket < 85 else 'test'
        for k in (group(t), t['asin'], t['task']):
            check(split.setdefault(k,name) == name, 'leakage')
        t['split'] = name
    return {s:dict(cases=len(rows), products=len({r['asin'] for r in rows}),
                   instructions=len({r['task'] for r in rows}))
            for s in ('train','valid','test') if (rows:=[r for r in tasks if r['split']==s])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archive', type=Path)
    ap.add_argument('--out', default=Path('data'), type=Path)
    args = ap.parse_args()
    with ZipFile(args.archive) as z:
        def member(s):
            name, = [n for n in z.namelist() if n.endswith('/'+s) and not n.startswith('__MACOSX')]
            check(z.getinfo(name).file_size < 50_000_000, name)
            return z.read(name)
        code, demos = member('SPA.zip'), member('trajectories/webshop_sft.json')
    expert = json.loads(demos)
    with ZipFile(io.BytesIO(code)) as a:
        summary = audit(lambda s:json.loads(a.read('SPA/'+s)), expert, args.out)
    tasks = [t for e in expert for t in option_tasks(e)]
    summary['splits'] = group_split(tasks)
    summary['sha256'] = [sha256(b).hexdigest() for b in (code,demos)]
    save(args.out/'tasks.json', tasks)
    save(args.out/'audit.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
