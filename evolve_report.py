"""读取 G6 的实测存档，重算每一版相对上一版改了哪些题。"""
import argparse
import json
from html import escape
from pathlib import Path
from evolve import ARCHIVE, INITIAL, Block, Trace, dataset, fault, readings
from reflect_report import table

def transitions(block,states):
    rows=[]
    prior=None
    for i,state in enumerate(states):
        ps,m,adj=block.run(state)
        changed=[]
        if prior is not None:
            for r,p,q in zip(block.rows,prior,ps):
                if p!=q:
                    changed.append(f"{r['id']} ({fault(r,p)} → {fault(r,q)})")
        rows.append([i,format(m['joint'],'.2%'),format(m['macro'],'.2%'),m['joint_n'],
                     m['pred_n'],m['false_n'],m['abstain_n'],'、'.join(changed) or '—'])
        print(*rows[-1])
        prior=ps
    return table(['轮次','联合 F1','宏 F1','命中','报出','无据断言','过度拒答','相对上轮变化'],rows)

def generate(archive):
    src=ARCHIVE/'evolve'
    record=json.loads((src/'policy.json').read_bytes())
    trace=Trace(src)
    _,gate,test=dataset(archive)
    first=json.loads((ARCHIVE/'flash/readings.json').read_bytes())['first']
    board=Block(gate,[first[str(r['id'])] for r in gate],trace,'gate')
    holdout=Block(test,readings(test,trace,'g6-holdout',{}),trace,'holdout')
    states=[INITIAL]+[h['after'] for h in record['rounds']]
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>五轮更新记录</title>
<style>body{max-width:1060px;margin:3em auto;padding:0 18px;font:16px/1.7 system-ui;color:#183649}
h2{margin-top:1.6em}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
div{overflow:auto}th,td{padding:8px;text-align:center}th{background:#18465b;color:white;white-space:nowrap}
tr:nth-child(even){background:#edf4f5}td:last-child{max-width:330px;text-align:left}
summary{cursor:pointer;color:#006663;font-weight:bold}details{border-bottom:1px solid #ccdadd;padding:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<small>SciFact　/　G6　/　DEEPSEEK FLASH</small>
<h1>五轮更新中，智能体保留了什么？</h1>
<p>固定首句，改变是否断言。每轮比较 A 全局阈值、B 局部经验、C 复核提示。上一轮保留的状态用于下一批反馈题和三个候选的起点。点击各轮可查模型原文和验收理由。</p>
<h2>45 道验收题</h2>"""
    html+=transitions(board,states)
    for h in record['rounds']:
        options=[]
        for k,x in h['options'].items():
            m=x['score']
            reason='、'.join(x['reasons']) or ('保留' if h['choice']==k else '合格，未胜出')
            options.append([k,format(m['joint'],'.2%'),m['false_n'],m['abstain_n'],reason])
        html+=f'<details><summary>第 {h["round"]} 轮　{h["choice"] or "保持原版本"}</summary>'
        html+=table(['候选','联合 F1','无据断言','过度拒答','决定'],options)
        html+='<h3>反思和三项提案</h3><pre>'+escape(json.dumps(h["plan"],ensure_ascii=False,indent=2))+'</pre>'
        html+='<h3>本轮结束后的实际状态</h3><pre>'+escape(json.dumps(h["after"],ensure_ascii=False,indent=2))+'</pre></details>'
    html+='<h2>60 道未参与更新的留出题</h2><p>以下结果均在第五轮冻结之后计算。表中多轮数据来自同一批题。样本来自 SciFact 训练集未使用的来源组，各类各 20 道。</p>'
    html+=transitions(holdout,states)
    last=states[-1]
    variants=[("基线",INITIAL),("基线只改阈值",dict(INITIAL,threshold=last['threshold'])),
              ("最终版本关闭经验",dict(last,memory={})),("最终版本关闭复核",dict(last,review="")),
              ("最终版本恢复初始阈值",dict(last,threshold=50)),("最终版本",last)]
    base=holdout.run(INITIAL)[0]
    comparisons=[]
    for name,state in variants:
        ps,m,_=holdout.run(state)
        row=[name,format(m['joint'],'.2%'),m['joint_n'],m['false_n'],m['abstain_n'],
             sum(a!=b for a,b in zip(base,ps))]
        comparisons.append(row)
        print(*row)
    html+='<h2>冻结后的单项对照</h2><p>使用相同的初读和已存复核分数，只改一项。第六批复核缺一项返回值，整批九题复核调整归零。所有样本均计分。</p>'
    html+=table(['配置','联合 F1','完整命中','无据断言','过度拒答','相对基线预测变化数'],comparisons)
    html+='<p>correct 表示联合命中或正确弃答，unsupported 表示无据断言，abstain 表示过度拒答，retrieval_miss 表示漏检，incomplete 表示引文不全，polarity 表示方向错误，wrong_doc 表示选错文献。</p></html>'
    return html

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,default=Path("run/data.tar.gz"))
    Path("run/evolve_report.html").write_text(generate(ap.parse_args().archive),encoding="utf-8")
