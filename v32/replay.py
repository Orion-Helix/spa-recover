"""Render an offline, script-free viewer containing the actual device screenshots."""
import base64,json,html
from pathlib import Path
from check import test,read,out

def img(p):
    return 'data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()
def esc(value):
    return html.escape(str(value))
def fmt(p):
    return '无效' if p is None else f'({p[0]}, {p[1]})'

def make():
    test()
    metrics=read('test/metrics.json')
    rows=read('test/episodes.json')
    tr=read('train.json')
    panels=[]
    queue=sorted(rows,key=lambda r:(not r['fault'],not r['success'],r['layout'],-r['goal']))
    for name in ('extended','calibrated'):
        if not (out/name/'legacy/metrics.json').exists():continue
        extra=sorted(read(name+'/legacy/episodes.json'),key=lambda r:(not r['fault'],r['layout'],-r['goal']))
        extra[0]['section']=name
        queue+=extra
    for e in queue:
        old=e['layout']<2
        first=not panels or 'section' in e
        if old and first:
            name=e['section']
            other=read(name+'/legacy/metrics.json')
            transfer=read('extended/v31_transfer.json')['counts']
            heading=('V3.1 · 未用旧版截图训练' if name=='extended' else 'V3.1 · 加入旧版示范后')
            intro=(f"第一版模型在旧版截图上能说对 12 个按钮名称，坐标全部落空。补充新版中间高度示范后，旧版静态命中 {transfer['hit']} / 12。"
                   if name=='extended' else '用 6 张旧版历史截图配成 12 条示范做监督校准。这一组只衡量已知界面回归，不计入留出测试。')
            recovery=(f"触发后恢复 {other['recovered']} / {other['triggered']}" if other['triggered'] else '没有点中目标，未触发误触，恢复率不适用')
            review=''
            if (out/name/'recheck.json').exists():
                data=read(name+'/recheck.json')
                review=f"同一权重重测新版的固定截图，坐标命中 {data['hits']} / {data['n']}。"
            panels.append(f"""<h2>{heading}</h2><p>{intro}正常提交 {other['normal']} / 4，误触组完成 {other['injected']} / 4。{recovery}。{review}</p>""")
        frames=[]
        for step in e['events']:
            xy=step['executed']
            req=step['requested']
            wrong=req!=xy
            marker=''
            if xy:marker=f'<span style="left:{xy[0]/7.2:.2f}%;top:{xy[1]/12.8:.2f}%"></span>'
            if wrong and req:marker+=f'<span class="req" style="left:{req[0]/7.2:.2f}%;top:{req[1]/12.8:.2f}%"></span>'
            note=('注入误触' if wrong else '模型点击') if xy else '停止'
            label=f"{step['t']+1}　{note}"
            frames.append(f"""<figure><div class="phone"><img alt="{label}" src="{img(step['image'])}">{marker}</div>
            <figcaption><b>{label}</b><br>请求 {fmt(req)}<br>执行 {fmt(xy)}</figcaption>
            <details class="raw"><summary>模型原文</summary><code>{esc(step['raw'])}</code></details></figure>""")
        end=Path(e['events'][-1]['image']).with_name('end.png')
        frames.append(f"""<figure><div class="phone"><img alt="实际终态" src="{img(end)}"></div>
        <figcaption><b>终态核验</b><br>SKU {esc(e['state']['sku'] or '—')}<br>清单数量 {e['state']['qty']}</figcaption></figure>""")
        cond='强制误触' if e['fault'] else '正常'
        status='通过' if e['success'] else '失败'
        if e['fault'] and e['fired_at'] is None:status+=' · 未触发'
        panels.append(f"""<details class="trial" {'open' if first else ''}><summary>布局 {e['layout']+1 if old else e['layout']-19}　·　{e['goal']} mL　·　{cond}
        <b class="{'pass' if e['success'] else 'fail'}">{status}</b></summary>
        <div class="strip">{''.join(frames)}</div></details>""")
    chart=''.join(f"<tr><td>{s['epoch']}</td><td>{s['steps']}</td><td>{s['valid_nll']:.4f}</td><td>{s['valid_hits']} / 24</td><td>{s['peak_gib']:.2f} GiB</td></tr>" for s in tr['epochs'])
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SPA Recover · 视觉点击实测</title>
    <style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f5f7f7;color:#183647;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}}
    main{{max-width:1130px;margin:auto;padding:30px 4% 75px}}h1{{font-size:clamp(25px,4vw,38px);line-height:1.25;margin:13px 0}}
    header{{color:#126c65;letter-spacing:1px;font-weight:600}}p{{color:#425d6b;margin:8px 0 14px}}h2{{font-size:21px;margin:25px 0 6px}}
    .scores{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:20px 0}}
    .scores div{{padding:14px 18px;background:#113949;color:#e1e9e9;border-radius:12px}}strong{{display:block;color:white;font-size:26px}}
    .trial{{background:white;border:1px solid #d8e2e6;border-radius:12px;padding:13px 18px;margin:9px 0}}
    summary{{cursor:pointer;font-weight:600}}summary b{{float:right}}.pass{{color:#10665c}}.fail{{color:#ab4821}}
    .strip{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}}figure{{margin:15px 0 0}}img{{display:block;width:100%;border-radius:14px}}
    .phone{{position:relative}}.phone span{{position:absolute;border-radius:50%;width:22px;height:22px;transform:translate(-50%,-50%);background:#ec5b2a7d;border:3px solid #fc5924;box-shadow:0 0 0 2px white}}
    .phone .req{{background:#3573f584;border-color:#3573f5}}figcaption{{margin:8px 0;font-variant-numeric:tabular-nums}}.raw{{font-size:13px;color:#206966}}code{{overflow-wrap:anywhere}}
    table{{border-collapse:collapse;width:100%;background:white;white-space:nowrap}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #e0ecea}}
    @media(max-width:730px){{.strip,.scores{{grid-template-columns:repeat(2,minmax(0,1fr))}}.trial{{padding:10px;font-size:13px}}.scores div{{padding:10px}}}}
    </style><main><header>SPA RECOVER　/　V3.2　/　ANDROID 13</header>
    <h1>模型看到误触后，下一步点哪里？</h1>
    <p>Qwen2.5-VL-3B-Instruct + LoRA。每次只传入当前手机截图和目标文字。橙圈标注执行坐标，蓝圈标注被测试器替换的原始请求。截图来自本机模拟器，标记只在此页面绘制。</p>
    <div class="scores"><div>正常完成<strong>{metrics['normal']} / 8</strong></div><div>误触组完成<strong>{metrics['injected']} / 8</strong></div>
    <div>触发后恢复<strong>{metrics['recovered']} / {metrics['triggered']}</strong></div><div>两组均通过<strong>{metrics['paired']} / 8</strong></div></div>
    <p>同一个留出商品，四种布局、两种容量。每回合最多四步。误触组首次点中目标时，测试器实际点击另一容量。三步内重新选对且清单校验通过才算恢复。</p>
    {''.join(panels)}
    <h2>第一版训练与选模</h2><p>96 条训练示范，24 条验证示范。验证集单步点击命中由基座 {tr['hits_before']} / 24 变为 {tr['best_hits']} / 24，重载第 {tr['best_epoch']} 轮的适配器。下表是验证集，不与上方闭环用例混算。</p>
    <div style="overflow:auto"><table><tr><th>轮次</th><th>累计步数</th><th>验证 NLL</th><th>命中</th><th>峰值显存</th></tr>{chart}</table></div>
    <p>这是自建应用的功能测试，训练中见过相同的四种几何布局。无法由此推断跨应用、任意屏幕或通用手机控制能力。</p></main></html>"""
    Path('视觉纠错回放.html').write_text(page,encoding='utf8')
if __name__=='__main__':make()
