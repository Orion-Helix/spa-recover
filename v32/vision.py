"""VLM policy. The only task inputs are a screenshot (RGB pixels) and the request."""
import sys,os,json,re
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,str(Path('local/deps').resolve()))
import torch,transformers
# Bypass incompatible legacy torchvision. Use HF's native Qwen image processor (PIL).
transformers.utils.import_utils._torchvision_available=False
from transformers import AutoTokenizer,Qwen2VLImageProcessor,Qwen2_5_VLForConditionalGeneration
from peft import PeftModel,LoraConfig,get_peft_model
from PIL import Image
BASE=Path('local/qwen-vl')
OUT=Path('runs/v32')
SIZE=(336,588)
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def request(ml):
    return (f'Add one {ml} mL bottle to the list. Look at the phone screenshot. '
            'Tap the requested capacity if it is not selected, even if another option is highlighted. '
            'Only tap Add to list when the selected capacity matches the request. '
            'Report the left capacity and current selection in mL (0 if none), requested mL, '
            'button (left, right or add), and its center as integer x,y normalized to 0..1000 '
            'from the top left. Return one JSON object with keys left, selected, target, button, x, y.')

def answer(row):
    d=row['target']
    x,y=d['x'],d['y']
    button='add' if d['selected']==row['goal'] else 'left' if row['goal']==d['left'] else 'right'
    return json.dumps(dict(left=d['left'],selected=d['selected'],target=row['goal'],
                           button=button,x=x,y=y),separators=(',',':'))

def parse(raw):
    # No UI labels, predicted intent, action repair, coordinate snapping, or fallback.
    try:
        d=json.loads(raw)
        if not isinstance(d,dict):return None
        xy=[d[k] for k in ('x','y')]
        if all(type(v) is int and 0<=v<=1000 for v in xy):
            return [round(v*m/1000) for v,m in zip(xy,(719,1279))]
    except (ValueError,KeyError,TypeError):pass
    return None

class Frames:
    def __init__(self):
        self.tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
        self.tok.chat_template=json.loads((BASE/'chat_template.json').read_bytes())['chat_template']
        self.image=Qwen2VLImageProcessor.from_pretrained(BASE,local_files_only=True)
    def encode(self,im,goal,target=None):
        if im.size!=(720,1280):raise ValueError('unexpected viewport')
        pix=self.image(images=im.convert('RGB').resize(SIZE,Image.Resampling.LANCZOS),return_tensors='pt')
        grid=pix['image_grid_thw']
        n=int(grid.prod())//self.image.merge_size**2
        chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=request(goal))])]
        prompt=self.tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        assert prompt.count('<|image_pad|>')==1
        ids=self.tok.encode(prompt.replace('<|image_pad|>','<|image_pad|>'*n),add_special_tokens=False)
        assert ids.count(151655)==n
        y=[]
        if target is not None:
            y=self.tok.encode(target,add_special_tokens=False)+[self.tok.eos_token_id]
            assert self.tok.decode(y[:-1])==target
        return dict(input_ids=torch.tensor(ids+y),pixel_values=pix['pixel_values'].bfloat16(),
                    image_grid_thw=grid,labels=torch.tensor([-100]*len(ids)+y))
    def batch(self,examples):
        length=max(len(x['input_ids']) for x in examples)
        tokens=torch.full((len(examples),length),self.tok.pad_token_id,dtype=torch.long)
        labels=torch.full_like(tokens,-100)
        mask=torch.zeros_like(tokens)
        for i,x in enumerate(examples):
            n=len(x['input_ids'])
            tokens[i,:n]=x['input_ids']
            mask[i,:n]=1
            labels[i,:n]=x['labels']
        return dict(input_ids=tokens.cuda(),attention_mask=mask.cuda(),
                    pixel_values=torch.cat([x['pixel_values'] for x in examples]).cuda(),
                    image_grid_thw=torch.cat([x['image_grid_thw'] for x in examples]).cuda()),labels.cuda()

def load(mode='base'):
    base=Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE,local_files_only=True,
          use_safetensors=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'})
    if mode=='train':
        modules=[n for n,m in base.named_modules() if isinstance(m,torch.nn.Linear) and (
             re.search(r'language_model.layers.\d+\.self_attn\.(q|v|k|o)_proj$',n)
             or re.search(r'visual\.blocks\.(30|31)\.attn\.(qkv|proj)$',n))]
        print('LoRA modules',len(modules),modules[:4],modules[-2:],flush=True)
        assert len(modules)==148
        cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=.025,target_modules=modules,task_type='CAUSAL_LM')
        return get_peft_model(base,cfg)
    if mode!='base':
        base=PeftModel.from_pretrained(base,mode,is_trainable=False)
    return base.eval()

@torch.inference_mode()
def predict(model,frames,im,goal):
    batch,_=frames.batch([frames.encode(im,goal)])
    n=batch['input_ids'].shape[1]
    generated=model.generate(**batch,do_sample=False,max_new_tokens=68,use_cache=True,
            pad_token_id=frames.tok.pad_token_id,eos_token_id=frames.tok.eos_token_id,
            top_p=1.,temperature=1.,top_k=50)
    return frames.tok.decode(generated[0,n:],skip_special_tokens=True).strip()
