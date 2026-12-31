"""Qwen scores visible labels; a feedback controller reads button highlights in screenshots."""
from smoke import *
sys.path.insert(0,'v22')
from qwen import load, prompt, PeftModel, torch

@torch.inference_mode()
def rank(tok,model,goal,labels):
    # Project visible text to the format used by the text policy. No judge or fault flag.
    page=('Instruction: [SEP] '+goal+' [SEP] Back to Search [SEP] < Prev [SEP] capacity [SEP] '+
          ' [SEP] '.join(labels)+' [SEP] Navy blue Travel tumbler [SEP] Price: ¥69 [SEP] Add to list')
    prefix=prompt(tok,page,[])
    scores={}
    for label in labels:
        target=tok.encode('click['+label.lower()+']',add_special_tokens=False)+[tok.eos_token_id]
        x=torch.tensor([prefix+target],device='cuda')
        logits=model(input_ids=x,use_cache=False).logits[0,len(prefix)-1:-1].float()
        scores[label]=float(logits.log_softmax(-1).gather(1,x[0,len(prefix):,None]).sum())
    return scores

def highlighted(im,button):
    x,y,r,b=button['box']
    # Read the colored fill away from the button text.
    red,green,blue=im.getpixel((x+int((r-x)*.13),(y+b)//2))
    return green-red>55 and green>blue and red<50

def judge(snapshot,ml):
    return (snapshot['sku']==f'navy-{ml}' and snapshot['qty']==1 and
            0<snapshot['price_cents']<=8000 and snapshot['cart']==ml)

def run():
    start()
    verify()
    print(adb('install','-r',OUT/'SPA-Recover-debug.apk',timeout=80))
    tok,base=load()
    model=PeftModel.from_pretrained(base,'runs/v22/adapter').eval()
    episodes=[]
    for layout in [0,1]:
        for ml in [500,350]:
            for fault in [False,True]:
                folder=OUT/f'{layout}-{ml}-{int(fault)}'
                folder.mkdir(exist_ok=True)
                reset(layout)
                state0=snapshot()
                assert state0['cart']==state0['selected']==0 and state0['layout']==layout
                goal=f'i need one navy blue {ml} mL travel tumbler, and price no more than 80 yuan'
                nodes=controls()
                options={b['text']:b for b in nodes.values() if b['text'].endswith('mL')}
                assert len(options)==2
                scores=rank(tok,model,goal,list(options))
                desired=max(scores,key=scores.get)
                events=[]
                fired=False
                for step in range(4):
                    im=screen(folder/f'{step}.png')
                    selected=[name for name,b in options.items() if highlighted(im,b)]
                    assert len(selected)<=1
                    req='add' if selected==[desired] else desired
                    inject=fault and not fired and req==f'{ml} mL'
                    effect=next(o for o in options if o!=req) if inject else req
                    fired |= inject
                    box=nodes['add']['box'] if effect=='add' else options[effect]['box']
                    point=tap(box,im.size)
                    events.append(dict(before=selected,request=req,executed=effect,**point))
                    if effect=='add':break
                screen(folder/'end.png')
                actual=snapshot()
                ok=judge(actual,ml)
                e=dict(layout=layout,target=ml,fault=fault,triggered=fired,goal=goal,option_scores=scores,
                       events=events,cart=actual,ok=ok)
                print(e,flush=True)
                episodes.append(e)
                (OUT/'episodes.json').write_text(json.dumps(episodes,indent=2))
    print('success',sum(e['ok'] for e in episodes),'/',len(episodes))
if __name__=='__main__':run()
