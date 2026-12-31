"""Post-hoc control: repeat the first BC choice once, then submit without observing."""
import json
from pathlib import Path
from prepare import save, lines


def compare(rows1,rows2):
    wins1 = {r['uid'] for r in rows1 if r['inject']['ok']}
    wins2 = {r['uid'] for r in rows2 if r['inject']['ok']}
    return dict(both=len(wins1&wins2), terminal_only=sorted(wins1-wins2),
                progress_only=sorted(wins2-wins1), neither=len(rows1)-len(wins1|wins2))


def main():
    runs = Path('runs')
    tasks = {t['uid']:t for t in json.loads(Path('data/tasks.json').read_text(encoding='utf8'))
             if t['split']=='test'}
    metrics = json.loads((runs/'metrics.json').read_text())
    traces,analysis = {},{}
    for seed,groups in metrics.items():
        paths = {k:list(map(json.loads,(runs/seed/k/'test.jsonl').read_text().splitlines()))
                 for k in groups}
        traces[seed] = paths
        result = dict(injection_pairs=compare(paths['terminal'],paths['progress']))
        for k,rows in paths.items():
            assert [p['uid'] for p in rows]==list(tasks)
            # Require different first decisions on the two controlled states.
            result[k] = dict(first_step_pair=sum(
                p['correct']['steps'][0][1]==32 and p['wrong']['steps'][0][1]==tasks[p['uid']]['label']
                for p in rows))
        # With one replacement, requesting the same option twice guarantees it is selected.
        # Replay explicitly, including incorrect first picks.
        retry = []
        for p in paths['bc']:
            t=tasks[p['uid']]
            y=t['label']
            pick=p['normal']['steps'][0][1]
            assert pick!=32
            other=y+1 if y+1<len(t['options']) else y-1
            first=other if pick==y else pick
            retry.append(dict(uid=p['uid'],actions=[pick,pick,32],
                              effects=[first,pick,32],ok=pick==y))
        lines(runs/seed/'blind_retry.jsonl',retry)
        result['blind_retry']=dict(wins=sum(p['ok'] for p in retry),steps=3*len(retry),
                                   first_step_pair=0)
        analysis[seed]=result
    save(runs/'controls.json',analysis)
    print(json.dumps(analysis,ensure_ascii=False,indent=2))
    template=Path('viewer.html.in').read_text(encoding='utf8')
    data=json.dumps(dict(tasks=tasks,metrics=metrics,traces=traces,controls=analysis),
                    ensure_ascii=False).replace('<',r'\u003c')
    Path('demo.html').write_text(template.replace('__DATA__',data),encoding='utf8')


if __name__=='__main__':
    main()
