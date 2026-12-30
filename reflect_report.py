"""从打包的两次实测重算表 4、表 5 和逐题变化。只读本地数据。"""
import argparse
import json
from html import escape
from pathlib import Path

from reflect import ARCHIVE, Trace, extra, readings, outputs
from metrics import measure, fault
from rsi import START, signature


def table(head, body):
    def row(values, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in values)+'</tr>'
    return ('<div><table><thead>'+row(head,'th')+'</thead><tbody>'+
            ''.join(row(r,'td') for r in body)+'</tbody></table></div>')


def compare_cases(rows, before, after):
    gains, losses = [], []
    for r, p, q in zip(rows, before, after):
        a, b = (fault(r, x)=='correct' for x in (p,q))
        if a != b:
            (gains if b else losses).append(r['id'])
    return gains, losses


def build(archive):
    if not archive.is_file():
        raise FileNotFoundError("请先运行 data_prep.py 或指定 --archive")
    rows = list(map(json.loads, Path('run/items.jsonl').read_bytes().splitlines()))
    load = lambda name: json.loads((ARCHIVE/name).read_bytes())
    history = load('reflect/policy.json')
    summary = load('reflect/summary.json')
    gate = [r for r in rows if r['split']=='gate']
    first = load('flash/readings.json')['first']
    raw = [first[str(r['id'])] for r in gate]
    retained = outputs(gate,raw)
    trace = Trace(ARCHIVE/'reflect')
    scores, details = [], []
    for h in history['rounds']:
        t = h['round']
        candidate = readings(gate,trace,'gate'+str(t),h['proposal'])
        pred = outputs(gate,candidate)
        m = measure(gate,pred)
        if m != h['score']:
            raise ValueError('验收分数不符')
        good,bad = compare_cases(gate,retained,pred)
        print('第',t,'轮 改对',good,'改错',bad)
        scores.append([t,len(h['errors']),len(good),len(bad),m['false_n'],
                       format(m['joint'],'.2%'),'通过' if h['accepted'] else '回滚'])
        changes = [[r['id'],r['label'],a['score'],b['score'],p['label'],q['label']]
                   for r,a,b,p,q in zip(gate,raw,candidate,retained,pred)
                   if p['label']!=q['label'] or fault(r,p)!=fault(r,q)]
        plan = h['proposal']
        details.append(f'<details><summary>第 {t} 轮的反思、核查步骤与改判记录</summary>'+
                       '<p>'+escape('、'.join(h['reasons']))+'</p>'+
                       '<h3>反思原文</h3><p>'+escape(h['diagnosis']['diagnosis'])+
                       '</p><h3>候选指令</h3><p>'+escape(plan['procedure'])+'</p><ol>'+
                       ''.join('<li>'+escape(memo)+'</li>' for memo in plan['memory'])+
                       '</ol>'+table(['题号','标注','原分数','新分数','原判','候选'],changes)+'</details>')
        if h['accepted']:
            retained,raw = pred,candidate

    fresh = extra(archive,rows)
    state = load('flash/frozen.json')['G3']
    raw = readings(fresh,trace,'control',{})
    base = outputs(fresh,raw)
    breakdown = []
    for k in [1,2,3]:
        for active in [False,True]:
            policy = dict(START,limit=k,memory=state['memory'] if active else {})
            pred = outputs(fresh,raw,policy)
            m = measure(fresh,pred)
            if (k,active) in [(1,False),(3,True)]:
                ref = summary['fresh']['metrics']['G3' if active else 'G0']
                if any(ref[x]!=v for x,v in m.items()):
                    raise ValueError('新题得分不符')
            line = [k,'开' if active else '关',format(m['macro'],'.2%'),m['joint_n'],
                    m['pred_n'],m['false_n'],format(m['joint'],'.2%')]
            breakdown.append(line)
            print(*line,'相对基线的改对与改错题号',compare_cases(fresh,base,pred))
    changes = [[r['id'],r['label'],a['score'],str(p['sentences']),str(q['sentences']),
                '减分后弃答' if signature(r,a) in state['memory'] else '补齐引文']
               for r,a,p,q in zip(fresh,raw,base,pred) if fault(r,p)!=fault(r,q)]
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>模型反思与新题验证</title>
<style>body{max-width:880px;margin:36px auto;padding:0 20px;font:16px/1.75 system-ui,sans-serif;color:#1b3445}
h1,h2{line-height:1.35}h2{margin-top:34px}small,summary{color:#075e6b;font-weight:600}
details{border-bottom:1px solid #ccdbdd;padding:10px 0}summary{cursor:pointer}
div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 12px;text-align:center}th{background:#204b60;color:white}tr:nth-child(even){background:#edf5f6}
</style><small>SciFact　/　DeepSeek Flash　/　第二阶段</small>
<h1>模型会反思，判断会更可靠吗？</h1>
<p>模型生成了三版核查提示。每版都纠正了题 585，也都改错了题 1374。三轮均回滚，最终 G5 复用基线。下方可展开查看模型原文。</p>
<h2>45 道验收题上的三次尝试</h2>
<p>基线联合 F1 为 56.25%，15 道证据不足题中有 7 次无据断言。改对和改错均以联合命中或正确弃答为准。每轮另用 12 道反馈题提炼经验。</p>""" + table(
        ['轮次','反馈错题','改对','改错','无据断言','联合 F1','验收'],scores) + ''.join(details) + """
<h2>60 道新题上的冻结策略</h2>
<p>以下只改变引用上限与第一阶段 G3 的减分规则。每行使用同一组初读结果。联合 F1 等于两倍命中篇数除以报出篇数与 44 篇标注文献之和。无据断言的分母为 20。</p>""" + table(
        ['上限（句）','减分','宏 F1','命中篇数','报出篇数','无据断言','联合 F1'],breakdown) + """
<h2>G3 与基线之间正误发生变化的题</h2>
<p>引文索引从 0 开始。题 237、628 从 55 分降到 35 分，低于断言阈值 50。只有两例，仍需检验误撤正确答案的风险。</p>""" + table(
        ['题号','标注','初读分数','基线引文','G3 引文','变化'],changes) + '</html>\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path('run/data.tar.gz'))
    page=build(parser.parse_args().archive)
    result=Path('run/reflect_report.html')
    result.write_text(page,encoding='utf8')
    print(result)
