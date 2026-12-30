"""独立重放三轮决策并核对报告数字。只读数据和模型输出，不请求接口。"""
from pathlib import Path
import argparse
import json
import csv
import hashlib
from rsi import learn, predict, START
from metrics import measure, fault

def verify(root,mode,example=False):
    out=(Path(__file__).resolve().parent/"examples" if example else root)/mode
    read=lambda name:json.loads((out/name).read_text(encoding="utf8"))
    rows=[json.loads(x) for x in (root/"items.jsonl").read_text(encoding="utf8").splitlines()]
    work=[r for r in rows if r["split"]!="eval"]
    test=[r for r in rows if r["split"]=="eval"]
    source=read("readings.json")
    raw,review=({int(i):v for i,v in source[k].items()} for k in ("first","second"))
    logs,states,summary=read("iterations.json"),read("frozen.json"),read("summary.json")
    assert summary["mode"]==mode
    assert summary["items_sha256"]==hashlib.sha256((root/"items.jsonl").read_bytes()).hexdigest()
    assert len(rows)==171 and len(work)==81 and len(test)==90
    assert set(raw)=={r["id"] for r in rows} and set(review)=={r["id"] for r in test}
    assert len(logs)==9 and states["G0"]==states["G4"]==START
    for g in ("G1","G2","G3"):
        kept,history=learn(work,{r['id']:raw[r['id']] for r in work},g)
        assert kept==states[g] and history==[h for h in logs if h['group']==g],g
    with (out/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        lines=list(csv.DictReader(f))
    assert len(lines)==5*len(test)
    baseline={}
    for g in ("G0","G1","G2","G3","G4"):
        pred=[]
        matched=total=labels=0
        changed=[]
        for r,line in zip(test,[x for x in lines if x["group"]==g]):
            a=(review if g=="G4" else raw)[r["id"]]
            p=predict(r,a,states[g])
            assert (int(line["id"]),line["gold"],line["label"],line["doc"],json.loads(line["sentences"]))==(
                r["id"],r["label"],p["label"],str(p["doc"] or ""),p["sentences"])
            pred.append(p)
            err=fault(r,p)
            assert line["error"]==err
            if g=="G0":
                baseline[r["id"]]=err
            if (err=="correct")!=(baseline[r["id"]]=="correct"):
                changed.append((r["id"],baseline[r["id"]],err))
            good={i for group in r['gold'].get(str(p["doc"]),[]) for i in group}
            matched+=len(set(p["sentences"]) & good)
            total+=len(p["sentences"])
            labels+=int(p["label"]==r["label"])
        assert len(pred)==len(test)
        m=measure(test,pred)
        assert summary["metrics"][g]["invalid"]==sum(
            (review if g=="G4" else raw)[r["id"]].get("invalid",False) for r in test)
        if g!="G0":
            assert summary["vs_G0"][g]=={
                "fixed":sum(y=="correct" for _,x,y in changed),
                "lost":sum(x=="correct" for _,x,y in changed)}
        assert all(v==summary["metrics"][g][k] for k,v in m.items())
        print(g,"判断正确",labels,"/",len(test),"引文命中",matched,"/",total,"相对基线的正误变化",changed)
    print("三轮状态、450 条逐题预测与五组汇总核对通过。")

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("核查时请勿关闭 Python 断言")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["offline","flash"],default="offline")
    parser.add_argument("--run",type=Path,default=Path("run"))
    parser.add_argument("--example",action="store_true",help="用随仓库提供的阅读输出复核，无需 API 密钥。")
    a=parser.parse_args()
    verify(a.run,a.mode,a.example)
