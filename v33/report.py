"""Build a standalone, offline report from the verified local experiment files."""
import base64,statistics,html
from scenes import *
from check import main as verify

def shot(path,point=None,request=None):
    data=base64.b64encode(Path(path).read_bytes()).decode()
    circles=''
    for p,c in [(point,'tap'),(request,'proposed')]:
        if p:circles+=f'<i class="{c}" style="left:{p[0]/7.2:.3f}%;top:{p[1]/12.8:.3f}%"></i>'
    return f'<div class="screen"><img loading="lazy" alt="模拟器截图" src="data:image/png;base64,{data}">{circles}</div>'
def fig(e):
    p,q=e['requested'],e['executed']
    name='误触注入' if p!=q else ('加入清单' if e['after']['qty'] else '选择规格')
    return f"""<figure>{shot(e['image'],q,p if p!=q else None)}<b>{e['t']+1} · {name}</b><br>请求 {p}<br>执行 {q}<br>已选 {e['after']['selected']} mL</figure>"""
def main():
    verify()
    checks=read(ROOT/'verified.json')
    metrics=read(ROOT/'metrics.json')
    a=read(ROOT/'baseline/new.json')
    seed=str(plan['live_seed'])
    rows=[];cards=[]
    for method,title in [('warm','共同起点'),('sft','继续监督微调'),('ppo','视觉 PPO')]:
        results=[s[method]['new'] for s in metrics.values()]
        hits=' · '.join(str(z['hits']) for z in results)
        pairs=' · '.join(str(z['paired']) for z in results)
        exp=statistics.mean(z['sampled_fault'] for z in results)
        rows.append(f'<tr><td>{title}</td><td>{hits}</td><td>{pairs}</td><td>{exp:.3%}</td></tr>')
    for method,label in [('sft','LoRA 监督组'),('ppo','视觉 PPO 组')]:
        scores=checks['live'][method]
        cards.append(f"""<section class="{method}"><h3>{label}　·　{scores['normal']+scores['disturbed']} / 16</h3>
        <p>8 次正常和 8 次误触测试。单次模型推理中位数 {scores['median_seconds']*1000:.0f} ms，不含 ADB 截屏与点击。</p>""")
        episodes=read(ROOT/seed/method/'live/episodes.json')
        for j,e in enumerate(sorted(episodes,key=lambda r:(not r['fault'],r['layout'],-r['goal']))):
            title=f"页面 {e['layout']}　 /　 {e['goal']} mL　 /　"+('注入误触' if e['fault'] else '正常提交')
            end=Path(e['events'][-1]['image']).with_name('end.png')
            cards.append(f"""<details {'open' if not j else ''}><summary>{title}<strong>{'通过' if e['success'] else '失败'}</strong></summary>
            <div class="strip">{''.join(map(fig,e['events']))}<figure>{shot(end)}<b>清单核验</b><br>SKU {html.escape(e['state']['sku'])}<br>数量 {e['state']['qty']}</figure></div></details>""")
        cards.append('</section>')
    new=read(ROOT/seed/'sft/new.json')
    old,now=next((o,n) for o,n in zip(a['decisions'],new['decisions']) if not o['hit'] and n['hit'] and o['point'])
    assert old['image']==now['image']
    extra=checks.get('device_update')
    text='' if not extra else f"""<h3>独立的模拟器在线更新</h3><p>只用训练页面实时执行 {extra['episodes']} 个回合，采样 {extra['samples']} 个动作，更新 {extra['steps']} 步。视觉 LoRA 参数变化的 L2 范数为 {extra['delta']:.5f}。单独保存权重，没有计入上方对照成绩。</p>"""
    template=Path('v33/template.html.in').read_text(encoding='utf8')
    for k,v in dict(OLD=shot(old['image'],old['point']),NOW=shot(now['image'],now['point']),
        OLDXY=str(old['point']),NEWXY=str(now['point']),GOAL=str(old['goal']),ROWS=''.join(rows),CASES=''.join(cards),
        EXTRA=text,NS=str(sum(r['samples'] for r in checks['ppo'].values())),BASE=str(a['metrics']['hits'])).items():
        template=template.replace('@'+k+'@',v)
    Path('V3.3-视觉PPO对照.html').write_text(template,encoding='utf8')
if __name__=='__main__':main()
