"""重查被保留的每一步影响了哪些题，区分改判、引文补齐和撤回错误引文。"""
import json
from pathlib import Path
from rsi import predict, signature
from metrics import joint, fault, measure

def diagnose():
    sample=Path('run/items.jsonl')
    directory=Path(__file__).resolve().parent/'examples'/'flash'
    load=lambda name:json.loads((directory/name).read_text(encoding='utf-8'))
    rows=[json.loads(line) for line in sample.read_text(encoding='utf-8').splitlines()]
    raw=load('readings.json')['first']
    records=[h for h in load('iterations.json') if h['group']=='G3']
    states=load('frozen.json')
    for split in ('gate','eval'):
        block=[r for r in rows if r['split']==split]
        print('验收集' if split=='gate' else '评测集')
        for h in records:
            print('轮次',h['round'],h['choice'])
            for r in block:
                a=raw[str(r['id'])]
                p,q=[predict(r,a,h[k]) for k in ('before','after')]
                if p['label']!=q['label'] or joint(r,p)!=joint(r,q):
                    print(' ',r['id'],p['label'],p['sentences'],'→',q['label'],q['sentences'],
                          fault(r,p),'→',fault(r,q))
    for key in states['G3']['memory']:
        print(key,'在评测集匹配的题号',[r['id'] for r in block if signature(r,raw[str(r['id'])])==key])
    def predict_all(state):
        return [predict(r,raw[str(r['id'])],state) for r in block]
    g0,g2,g3=[predict_all(states[k]) for k in ('G0','G2','G3')]
    print('G0 与 G3 立场变化数',sum(a['label']!=b['label'] for a,b in zip(g0,g3)))
    print('G2 与 G3 预测差异数',sum(a!=b for a,b in zip(g2,g3)))
    # 不更新记忆或阈值，只扩大引用上限。仅在冻结后做归因分析。
    for k in (1,2,3):
        p=predict_all(dict(states['G0'],limit=k))
        m=measure(block,p)
        print('固定引用上限',k,'联合 F1',format(m['joint'],'.2%'),'报出总句数',sum(len(v['sentences']) for v in p))

if __name__=='__main__':
    diagnose()
