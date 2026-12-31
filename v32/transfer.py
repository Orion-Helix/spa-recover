"""Post-hoc screen checks. For --calibrated, old screens are training examples."""
from vision import *
from train import decode_check
def main():
    global OUT
    if '--calibrated' in sys.argv:OUT=OUT/'calibrated'
    elif '--middle' in sys.argv:OUT=OUT/'extended'
    model=load(OUT/'adapter')
    frames=Frames()
    paths=Path('runs/v31')
    rows=[]
    for order in [0,1]:
        left=[350,500][order]
        for sel in (0,350,500):
            # Same PNG under both capacity goals, independent of V3.1 task metadata.
            path=paths/f'{order}-{sel or 500}-0'/('1.png' if sel else '0.png')
            assert path.is_file()
            for ml in (350,500):
                # Held-out geometry from the unmodified V3.1 application.
                box=([42,872,678,976] if ml==sel else [42,675,350,775] if ml==left else [370,675,678,775])
                x,y=[round((box[k]+box[k+2])*500/[719,1279][k]) for k in (0,1)]
                rows.append(dict(goal=ml,image=path.as_posix(),box=box,
                                 target=dict(left=left,selected=sel,x=x,y=y)))
    prompts=[frames.encode(Image.open(r['image']),r['goal']) for r in rows]
    pred=decode_check(model,frames,rows,prompts)
    for p,r in zip(pred,rows):p['box']=r['box']
    def name_match(p):
        try:return json.loads(p['raw'])['button']==json.loads(p['expected'])['button']
        except (ValueError,KeyError,TypeError):return False
    counts=dict(n=len(rows),hit=sum(p['hit'] for p in pred),button=sum(name_match(p) for p in pred))
    if '--middle' in sys.argv or '--calibrated' in sys.argv:
        frozen=[]
        for episode in json.loads((OUT.parent/'test/episodes.json').read_bytes()):
            # Both conditions share a goal. Evaluate pre-action screens once per condition/state.
            ml=episode['goal']
            layout=episode['layout']
            left=350 if layout%2==0 else 500
            for event in episode['events']:
                t=event['t']
                if episode['fault'] and t!=1:continue
                sel=episode['events'][t-1]['after']['selected'] if t else 0
                box=episode['buttons']['add' if sel==ml else f'option-{ml}']
                x,y=[round((box[k]+box[k+2])*500/[719,1279][k]) for k in (0,1)]
                frozen.append(dict(goal=ml,image=event['image'],box=box,
                                   target=dict(left=left,selected=sel,x=x,y=y)))
        xs=[frames.encode(Image.open(r['image']),r['goal']) for r in frozen]
        checked=decode_check(model,frames,frozen,xs)
        save(OUT/'recheck.json',dict(n=len(checked),hits=sum(p['hit'] for p in checked),predictions=checked))
        print('retained',sum(p['hit'] for p in checked),len(checked))
    save(OUT/('v31_train_fit.json' if '--calibrated' in sys.argv else 'v31_transfer.json'),dict(counts=counts,predictions=pred))
    print(counts)
if __name__=='__main__':main()
