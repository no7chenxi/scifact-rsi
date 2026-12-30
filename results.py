"""从本轮的日志生成可打印的实验附页，不依赖绘图库或网络。"""
from html import escape
import json
from pathlib import Path

def table(head,rows):
    def row(tag,values):
        return '<tr>'+''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in values)+'</tr>'
    return '<table>'+row('th',head)+''.join(row('td',x) for x in rows)+'</table>'

def generate(out):
    load=lambda n:json.loads((out/n).read_text(encoding="utf-8"))
    summary,logs = load("summary.json"),load("iterations.json")
    data=summary['metrics']
    status = "DeepSeek Flash 非思考模式" if summary["mode"]=="flash" else "离线词面规则 · 未调用语言模型"
    rows=[]
    names=["G0 基线","G1 经验表","G2 执行规则","G3 联合更新","G4 单题复核"]
    for title in names:
        m=data[title[:2]]
        rows.append([title]+[f'{m[k]:.2%}' for k in ('macro','evidence','joint','false','abstain')]+[m["invalid"]])
    main=table(["组别","宏 F1","证据 F1","联合 F1","无据断言","过度拒答","格式异常"],rows)
    steps=[v for v in logs if v["group"]=='G3']
    def point(series):
        return ' '.join(f'{66+175*i},{166-v/scale*130:.2f}' for i,v in enumerate(series))
    start=steps[0]["baseline"]["joint"]
    a=[start]+[v["bundle"]["gate"]["joint"] for v in steps]
    b=[start]+[v["retained"]["joint"] for v in steps]
    scale=max(max(a),max(b),0.05)*1.10
    axis=''.join(f'<text x="53" y="{171-i*65}" text-anchor="end">{scale*i/2:.1%}</text><path d="M62 {166-i*65}H613" stroke="#ccc"/>' for i in range(3))
    labels=''.join(f'<text x="{66+175*i}" y="189" text-anchor="middle">第 {i} 轮</text>' for i in range(4))
    traces=''
    for vals,color,dash in [(b,"#10526a","none"),(a,"#995524","6,4")]:
        traces+=f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}" points="{point(vals)}"/>'
    graph=f'<svg viewBox="0 0 650 200" width="100%">{axis}{labels}{traces}</svg>'
    rows=[]
    for i,s in enumerate(steps,1):
        c=s["choice"]
        action={"limit":"仅调整句数","threshold":"仅调整阈值","bundle":"整组保留","rollback":"回滚"}.get(c,"更新局部经验")
        rows.append([i,f"{a[i]:.2%}",f"{b[i]:.2%}",action,"、".join(s['bundle']['reasons']) or "通过"])
    history=table(["轮次","整组候选","保留版本","处理","整组未通过原因"],rows)
    s=data['G3']
    v=summary['vs_G0']['G4']
    delta=(s["joint"]-data["G0"]["joint"])*100
    err=s['errors']
    footer=(f"G3 与 G0 的联合 F1 相差 {delta:+.2f} 个百分点。G3 有 {s['joint_n']} 篇联合命中，"
       f"共报出 {s['pred_n']} 篇，标注共 {s['gold_n']} 篇。无据断言 {s['false_n']}/{s['nei_n']}，"
       f"过度拒答 {s['abstain_n']}/{s['available_n']}。检索漏失 {err.get('retrieval_miss',0)} 题。"
       f"按证据完整且方向正确或正确弃答计，G4 对比 G0 改对 {v['fixed']} 题，改错 {v['lost']} 题。")
    html=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>SciFact 实验结果</title>
<style>@page{{size:A4;margin:17mm}}body{{font:14px/1.55 Arial,'PingFang SC',sans-serif;max-width:720px;margin:auto;color:#172630}}
h1{{font-size:24px;margin:6px 0}}h2{{font-size:17px;margin:16px 0 4px}}p{{margin:7px 0}}th{{background:#e2edf2}}td,th{{padding:5px 3px;border-bottom:1px solid #cbd5dc;text-align:center}}table{{border-collapse:collapse;width:100%;font-size:13px}}small{{color:#465b63}}svg{{font-size:13px}}@media print{{body{{font-size:13px}}}}</style>
<small>深度学习　/　科研事实验证　/　{status}</small><h1>固定检索下的三轮自主更新</h1>
<p>反馈 36 题，验收 45 题，评测 90 题。所有组使用同一批候选摘要。</p>
<h2>冻结后评测</h2>{main}<p>{footer}</p>
<h2>G3 验收集联合 F1</h2><small>蓝色实线为保留版本，棕色虚线为整组候选。第 0 轮为基线。</small>{graph}
{history}<p>验收只保留达到条件的修改，因此实线按设计不会下降。是否迁移到新题须看上方评测表。检索漏失仍计入端到端联合 F1，过度拒答只按有证据可见的题计。</p>
<small>记录见 iterations.json、predictions.csv 及 frozen.json　·　样本指纹 {summary['items_sha256'][:16]}</small></html>"""
    (out/'report.html').write_text(html,encoding='utf-8')

if __name__=='__main__':
    import sys
    generate(Path(sys.argv[1]))
