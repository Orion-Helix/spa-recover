"""Validate run artifacts and produce a standalone offline evidence page."""
import base64,html,json,math
from pathlib import Path
from PIL import Image
def read(path):
    return json.loads(Path(path).read_bytes())
def esc(s):return html.escape(str(s))

out=Path('runs/v22')
train=read(out/'train.json')
logs=[json.loads(s) for s in (out/'sft.jsonl').read_text().splitlines()]
assert len(logs)==train['steps'] and all(math.isfinite(l['loss']) and l['grad']>0 for l in logs)
assert not set(train['train_ids']) & set(train['valid_ids'])
table=''
for exp,name in [(out,'标准解析'),(out/'relaxed','允许直接输出按钮文字')]:
    report=read(exp/'webshop.json')
    assert math.isclose(report['reloaded_nll'], train['valid_nll_after'], abs_tol=.005)
    assert not set(report['ids']) & set(train['train_ids']+train['valid_ids'])
    for mode,label in [('base','基座'),('lora','LoRA')]:
        rows=read(exp/(mode+'.json'))
        assert [e['id'] for e in rows]==report['ids']
        for e in rows:
            end=e['steps'][-1]
            assert bool(end.get('done'))==e['finished']
            assert (end.get('env_score') if e['finished'] else 0)==e['score']
            assert e['success']==(e['finished'] and e['score']==1)
            for a,b in zip(e['steps'],e['steps'][1:]):assert a['after']==b['before']
        r=report[mode]
        assert r['strict']==sum(e['success'] for e in rows) and r['finished']==sum(e['finished'] for e in rows)
        assert math.isclose(sum(e['score'] for e in rows)/len(rows),r['mean_score'])
        table+=f"<tr><td>{name}</td><td>{label}</td><td>{r['finished']} / {r['N']}</td><td>{r['strict']} / {r['N']}</td><td>{r['mean_score']:.3f}</td></tr>"
traces=''
for e in read(out/'lora.json'):
    title=e['steps'][0]['before'].split('[SEP]')[2].strip()
    acts=' → '.join(esc(s['raw']) for s in e['steps'])
    traces+=f"<details><summary>#{e['id']}　{e['stop']}　得分 {e['score']:.2f}</summary><p>{esc(title)}</p><code>{acts}</code></details>"

episodes=read('runs/v31/episodes.json')
assert len({(e['target'],e['layout'],e['fault']) for e in episodes})==8
cards=''
screens=0
for e in sorted(episodes,key=lambda e:(not e['fault'], e['layout'],-e['target'])):
    root=Path('runs/v31')/f"{e['layout']}-{e['target']}-{int(e['fault'])}"
    state=e['cart']
    assert e['ok']==(state['qty']==1 and state['price_cents']<=8000 and state['sku']==f"navy-{e['target']}")
    assert e['triggered']==any(a['request']!=a['executed'] for a in e['events'])
    frames=''
    for i in range(len(e['events'])+1):
        path=root/('end.png' if i==len(e['events']) else f'{i}.png')
        with Image.open(path) as im:
            assert im.size==(720,1280)
            im.verify()
        screens+=1
        if i==0:heading='起点 · 尚未选择'
        else:
            a=e['events'][i-1]
            assert all(0<=k<=1000 for k in a['normalized'])
            heading='提交 · '+state['sku'] if a['request']=='add' else (
                '误触 · '+a['executed'] if a['request']!=a['executed'] else '选中 · '+a['executed'])
        img=base64.b64encode(path.read_bytes()).decode()
        frames+=f'<figure><img alt="{heading}" src="data:image/png;base64,{img}"><figcaption>{heading}</figcaption></figure>'
    cards+=f"""<details {'open' if not cards else ''}><summary>布局 {e['layout']+1}　目标 {e['target']} mL　{'误触' if e['fault'] else '正常'}　{'通过' if e['ok'] else '失败'}</summary>
    <section>{frames}</section></details>"""
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SPA Recover · 本机实测</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{background:#f4f6f5;color:#163043;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;max-width:1050px;margin:auto;padding:26px 4vw 75px}}
small,b,summary{{color:#07675e}}small{{letter-spacing:.08em;font-weight:600}}
h1{{line-height:1.25;font-size:clamp(26px,4vw,40px);margin:12px 0}}h2{{font-size:23px;margin:35px 0 6px}}p{{margin:10px 0 16px}}
section{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}}figure{{margin:15px 0 0}}img{{width:100%;border-radius:12px}}figcaption{{text-align:center;font-weight:600;font-size:14px}}
details{{background:white;border:1px solid #d8e1df;border-radius:12px;padding:12px 18px;margin:8px 0}}summary{{cursor:pointer;font-weight:600}}
table{{width:100%;text-align:left;border-collapse:collapse;background:white;white-space:nowrap}}th,td{{border-bottom:1px solid #dde5e3;padding:10px 15px}}th{{background:#173747;color:#fff}}code{{overflow-wrap:anywhere}}@media(max-width:680px){{section{{grid-template-columns:1fr 1fr}}}}
</style><small>SPA RECOVER　 /　 QWEN2.5–0.5B　 /　 LOCAL RUN</small>
<h1>从 WebShop 到 Android 的购物智能体</h1>
<p>在 RTX 5090 Laptop 上微调 108 万个 LoRA 参数。128 条示范、455 次动作、114 步更新。43 个验证动作的平均 token 负对数似然由 {train['valid_nll_before']:.3f} 降至 {train['valid_nll_after']:.3f}。峰值分配显存 {train['peak_allocated_gib']:.2f} GiB。</p>
<h2>01　Android 13 误触回放</h2>
<p>一个商品、两个容量、两种排列。Qwen 为控件文字打分，规则程序根据截图高亮决定重试或加入清单。以下为模拟器原始截图，判分独立读取测试应用保存的 SKU、件数和价格。</p>
{cards}
<h2>02　真实 WebShop 环境对照</h2>
<p>使用本地 Lucene 索引，固定同一批 10 个留出 ID，每题最多 8 步。到达购买页后按实际终局分计分，严格成功要求满分。第二种解析是事后诊断，仅额外接受与页面可点击项完全匹配的文字。</p>
<div style="overflow:auto"><table><tr><th>动作解析</th><th>策略</th><th>终页</th><th>严格成功</th><th>平均得分</th></tr>{table}</table></div>
<h2>03　LoRA 逐题动作</h2><p>以下采用标准解析。invalid 表示输出格式或操作无效，budget 表示超出预算。保留失败样例供复盘。</p>{traces}
<p>结果用于本地功能验证。未完成视觉语言模型训练、AndroidWorld 评测或 Qwen 在线 PPO。</p></html>"""
Path('实测回放.html').write_text(page,encoding='utf8')
print('Verified',len(logs),'steps,',len(episodes),'Android runs,',screens,'screens and 4 WebShop groups')
