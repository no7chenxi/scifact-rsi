"""先锁定控制策略，再读留出集。只有 --mode flash 才调用收费接口。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from llm import Client
from results import generate
from metrics import measure, fault
from reader import read
from rsi import START, learn, predict

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def collect(rows,client,prior=None):
    raw = {}
    for i,r in enumerate(rows,1):
        cid = r["id"]
        key = ("review-" if prior else "read-")+str(cid)
        raw[cid] = read(r["claim"],r["docs"],key,client,prior[cid] if prior else None)
        if client and (i%10==0 or i==len(rows)):
            print(key, i, "/", len(rows), client.summary(),flush=True)
    return raw

def run(root,mode):
    file = root/"items.jsonl"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    meta = json.loads((root/"data_summary.json").read_text(encoding="utf-8"))
    if digest!=meta["items_sha256"]:
        raise ValueError("样本哈希不符，停止实验")
    rows = [json.loads(s) for s in file.read_text(encoding="utf-8").splitlines()]
    work = [r for r in rows if r["split"] in ("learn","gate")]
    test = [r for r in rows if r["split"]=="eval"]
    if len(set(r["id"] for r in rows))!=len(rows) or len(work)!=81 or len(test)!=90:
        raise ValueError("数据划分不合要求")
    out = root/mode
    out.mkdir(parents=True,exist_ok=True)
    client = Client(root, check_key=True) if mode=="flash" else None
    raw = collect(work,client)
    states,history = {"G0":START},[]
    for group in ("G1","G2","G3"):
        states[group],log = learn(work,raw,group)
        history.extend(log)
        print(group, [("保留" if v["accepted"] else "回滚") for v in log],states[group],flush=True)
    states["G4"] = START
    write(out/"iterations.json",history)
    write(out/"frozen.json",states)
    raw.update(collect(test,client))
    review = collect(test,client,raw)
    write(out/"readings.json",dict(first=raw,second=review))
    results,details = {},[]
    for group,state in states.items():
        predictions = []
        for r in test:
            a = (review if group=="G4" else raw)[r["id"]]
            p = predict(r,a,state)
            predictions.append(p)
            details.append(dict(group=group,id=r["id"],gold=r["label"],**p,
                                error=fault(r,p),invalid=int(a.get("invalid",False))))
        results[group] = measure(test,predictions)
        results[group]["invalid"] = sum(d["invalid"] for d in details if d["group"]==group)
    with (out/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        names = ["group","macro","evidence","joint","false","abstain","invalid"]
        w = csv.DictWriter(f,fieldnames=names,extrasaction="ignore")
        w.writeheader()
        for g,m in results.items():
            w.writerow(dict(m,group=g))
    changes = {}
    for g in list(states)[1:]:
        pairs = [(a["error"]=="correct",b["error"]=="correct")
                 for a,b in zip(details[:len(test)],[x for x in details if x["group"]==g])]
        changes[g] = dict(fixed=pairs.count((False,True)),lost=pairs.count((True,False)))
    result = dict(mode=mode,items_sha256=digest,metrics=results,vs_G0=changes,
                  usage=client.summary() if client else None)
    write(out/"summary.json",result)
    print((out/"scores.csv").read_text(encoding="utf-8-sig"))
    generate(out)
    if client:
        client.status('已完成，结果保存在 flash/report.html。')
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("offline","flash"),default="offline")
    parser.add_argument("--run",type=Path,default=Path("run"))
    args = parser.parse_args()
    try:
        run(args.run,args.mode)
    except (RuntimeError,ValueError,OSError) as e:
        raise SystemExit(str(e))
