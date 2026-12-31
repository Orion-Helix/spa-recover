"""Qwen single-action LoRA. Run from SPA-Recover root with the CUDA Python."""
import os, sys, random, re, time, json
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(Path("local/deps").resolve()))
import torch
import transformers
# This text-only model does not require the machine's legacy torchvision build.
transformers.utils.import_utils._torchvision_available=False
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

BASE='local/qwen'
OUT=Path('runs/v22')
SYS='You shop on WebShop. Return just one action. Search first, click a product ID from the results, select any requested options, then click[buy now]. Format: search[keywords] or click[value].'
def prompt(tok,page,past):
    page=page.strip().removeprefix('Observation:').strip()
    msgs=[dict(role='system',content=SYS),dict(role='user',content='Recent actions: '+'; '.join(past[-4:])+'\nPage: '+page)]
    return tok.apply_chat_template(msgs,add_generation_prompt=True,tokenize=True)

def examples(tok):
    rows=json.loads(Path('local/sft.json').read_bytes())
    split=json.loads(Path('data/original_split_check.json').read_bytes())
    banned=set(split['overlap'])
    prior=json.loads(Path('data/tasks.json').read_bytes())
    blocked={t['task'] for t in prior if t['split']!='train'}
    seen=set()
    rng=random.Random(2026)
    rng.shuffle(rows)
    train,valid=[],[]
    ids=[[],[]]
    for e in rows:
        c=e['conversations']
        if e['id'] in banned or e['id'] in blocked or e['reward']!=1 or e['true_reward']!=1:continue
        goal=c[2]['value'].split('[SEP]')[2].lower().split(', and price')[0].strip()
        match=re.search(r'click\[([a-z0-9]{10})\]',c[5]['value'],re.I)
        if not match or goal in seen or match[1].lower() in seen:continue
        history=[]
        group=[]
        for obs,reply in zip(c[2::2],c[3::2],strict=True):
            m=re.search(r'Action:\s*((?:search|click)\[.+?\])\s*$',reply['value'],re.I)
            if not m:break
            target=m[1].lower()
            x=prompt(tok,obs['value'],history)
            y=tok.encode(target,add_special_tokens=False)+[tok.eos_token_id]
            if len(x)+len(y)>1408 or len(y)>60:break
            assert tok.decode(y[:-1])==target
            group.append((x,y))
            history.append(target)
        else:
            if history[-1]!='click[buy now]':continue
            seen.update([goal,match[1].lower()])
            which=int(len(ids[0])>=128)
            ids[which].append(e['id'])
            (valid if which else train).extend(group)
            if len(ids[1])==12:break
    assert list(map(len,ids))==[128,12]
    return train,valid,ids

def load():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16,
                                              attn_implementation='sdpa',use_safetensors=True).to('cuda')
    base.config.use_cache=False
    return tok,base

def loss(model,tok,batch):
    # Computing the vocabulary projection only at supervised positions saves memory.
    seq=max(len(x)+len(y) for x,y in batch)
    tokens=torch.full((len(batch),seq),tok.pad_token_id,dtype=torch.long)
    mask=torch.zeros_like(tokens)
    labels=torch.full_like(tokens,-100)
    for i,(x,y) in enumerate(batch):
        n=len(x)+len(y)
        tokens[i,:n]=torch.tensor(x+y)
        mask[i,:n]=1
        labels[i,len(x)-1:n-1]=torch.tensor(y)
        assert labels[i].ne(-100).sum().item()==len(y)
    active=labels!=-100
    hidden=model.get_base_model().model(input_ids=tokens.cuda(),attention_mask=mask.cuda(),use_cache=False).last_hidden_state
    logits=model.get_base_model().lm_head(hidden[active.cuda()]).float()
    return torch.nn.functional.cross_entropy(logits,labels[active].cuda()),int(active.sum())

@torch.no_grad()
def evaluate(model,tok,data):
    model.eval()
    pairs=[loss(model,tok,data[i:i+4]) for i in range(0,len(data),4)]
    return sum(l.item()*n for l,n in pairs)/sum(n for l,n in pairs)

def train():
    torch.manual_seed(2026)
    OUT.mkdir(exist_ok=True,parents=True)
    tok,base=load()
    train,valid,ids=examples(tok)
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,task_type="CAUSAL_LM",
                   target_modules=['q_proj','v_proj','k_proj','o_proj'],bias='none')
    model=get_peft_model(base,cfg)
    params=[p for p in model.parameters() if p.requires_grad]
    assert all('lora_' in k for k,v in model.named_parameters() if v.requires_grad)
    report=dict(model="Qwen/Qwen2.5-0.5B-Instruct",revision=json.loads(Path(BASE,'source.json').read_bytes())['sha'],
                train_ids=ids[0],valid_ids=ids[1],train_actions=len(train),valid_actions=len(valid),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
                trainable=sum(p.numel() for p in params),seed=2026,lr=2e-4,epochs=1,batch=4)
    model.print_trainable_parameters()
    before=evaluate(model,tok,valid)
    print('actions',len(train),len(valid),'validation before',before,flush=True)
    opt=torch.optim.AdamW(params,lr=report['lr'])
    start=time.perf_counter()
    model.train()
    rng=random.Random(2026)
    train.sort(key=lambda pair:len(pair[0])+len(pair[1]))
    batches=[train[i:i+4] for i in range(0,len(train),4)]
    rng.shuffle(batches)
    with (OUT/'sft.jsonl').open('w') as f:
        for step,batch in enumerate(batches,1):
            opt.zero_grad(set_to_none=True)
            l,n=loss(model,tok,batch)
            l.backward()
            g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=step,loss=l.item(),tokens=n,grad=g.item())
            print(json.dumps(row),file=f,flush=True)
            if step%20==0 or step==1: print(row,flush=True)
    report.update(steps=len(batches),train_seconds=time.perf_counter()-start,
                  valid_nll_before=before,valid_nll_after=evaluate(model,tok,valid),
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    model.save_pretrained(OUT/'adapter',safe_serialization=True)
    print({k:v for k,v in report.items() if not isinstance(v,list)},flush=True)
    (OUT/'train.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__': train()
