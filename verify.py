"""一次离线重放三个阶段，并独立核对 G6 的状态传递、选优和对照。"""
import argparse
import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

import audit
import reflect
from data_prep import load, source_groups
from evolve import ARCHIVE, INITIAL, Block, Trace, dataset, evolve, evaluate, readings


def require(ok, message):
    if not ok:
        raise ValueError(message)


def splits(batches, gate, test, groups, previous, dev):
    blocks = batches + [gate, test]
    require(list(map(len, blocks)) == [12]*5+[45,60], "划分数量不符")
    ids = [r["id"] for rows in blocks for r in rows]
    require(len({groups[i] for i in ids}) == len(ids), "反馈、验收或留出题来源重复")
    require(not ({groups[i] for i in ids} & {groups[r["id"]] for r in dev}),
            "G6 使用了开发集来源")
    old = {groups[r["id"]] for r in previous}
    require(not (old & {groups[r["id"]] for rows in batches[3:]+[test] for r in rows}),
            "新增题重复使用了旧来源")


def choose(scores, current, baseline):
    # 不调用训练时的 select 或 verdict。联合 F1 的严格上升用整数交叉相乘核对。
    def eligible(m):
        return (not m["invalid"] and m["false_n"] <= current["false_n"]
                and m["abstain_n"] <= baseline["abstain_n"]+1
                and m["joint_n"]*(current["gold_n"]+current["pred_n"]) >
                current["joint_n"]*(m["gold_n"]+m["pred_n"]))
    def order(k):
        m=scores[k]
        return (-2*m["joint_n"]/(m["gold_n"]+m["pred_n"]),m["false_n"],
                m["abstain_n"],-m["macro"])
    return min((k for k in scores if eligible(scores[k])),key=order,default=None)


def chain(record):
    require(len(record["rounds"])==5,"轮次不全")
    state=INITIAL
    current=record["base"]
    for t,h in enumerate(record["rounds"],1):
        require(h["round"]==t and h["before"]==state,f"第 {t} 轮没有继承上轮状态")
        opts=h["options"]
        require(set(opts)==set("ABC"),"候选不全")
        for name,field in zip("ABC",("threshold","memory","review")):
            candidate=opts[name]["state"]
            diff={k for k in state if candidate[k]!=state[k]}
            require(diff=={field},"候选未按约定修改单项")
        choice=choose({n:x["score"] for n,x in opts.items()},current,record["base"])
        require(h["choice"]==choice,f"第 {t} 轮选择不符")
        if choice:
            state,current=opts[choice]["state"],opts[choice]["score"]
        require(h["after"]==state and h["retained"]==current,"保留或回滚错误")
    require(state==record["frozen"],"冻结状态不符")


def run(archive):
    if not __debug__:
        raise RuntimeError("请勿使用 -O 禁用第一阶段的断言")
    require(archive.is_file(),"请先运行 python3 data_prep.py")
    root=Path("run")
    def read(name):
        return json.loads((ARCHIVE/name).read_bytes())
    with redirect_stdout(StringIO()):
        audit.verify(root,"flash",True)
        reflect.main(root,archive,False)
    print("前两阶段重放一致，各 450 条预测。")
    batches,gate,test=dataset(archive)
    train,dev,_=load(archive)
    previous=list(map(json.loads,(root/"items.jsonl").read_bytes().splitlines()))
    splits(batches,gate,test,source_groups(train+dev),previous,dev)
    print("G6 来源隔离通过，反馈 60 题、验收 45 题、留出 60 题。")
    first=read("flash/readings.json")["first"]
    trace=Trace(ARCHIVE/"evolve")
    record=evolve(batches,gate,trace,first)
    saved=read("evolve/policy.json")
    chain(saved)
    require(record==saved,"原始输出与策略日志不符")
    require(not any(k.startswith("g6-holdout") for k in trace.seen),"冻结前调用留出题")
    result=evaluate(test,record,trace)
    require(trace.seen==set(trace.items) and result==read("evolve/results.json"),
            "G6 请求或评测记录不符")
    print("15 个候选、五次选择、冻结状态及 360 条预测核对通过。")
    # 以下只做事后诊断，绝不将结论写回冻结版本。
    replay=Trace(ARCHIVE/"evolve")
    def block(rows,key):
        raw=([first[str(x["id"])] for x in rows] if str(rows[0]["id"]) in first
             else readings(rows,replay,"g6-"+key,{}))
        return Block(rows,raw,replay,key)
    for i,(rows,h) in enumerate(zip(batches,record["rounds"]),1):
        b=block(rows,"train"+str(i))
        pred,m,adj=b.run(h["before"])
        base=b.run(INITIAL)[0]
        changed=sum(x!=y for x,y in zip(pred,base))
        print(f"反馈批 {i} 相对初始版改判 {changed} 题，复核非零 {sum(v!=0 for v in adj)} 题，格式异常 {m['invalid']}")
    board=block(gate,"gate")
    scores={v:board.run(dict(INITIAL,threshold=v))[1] for v in range(30,91,5)}
    threshold=choose(scores,record["base"],record["base"]) or INITIAL["threshold"]
    print("事后单阈值对照，验收集选出",threshold)
    holdout=block(test,"holdout")
    last=record["frozen"]
    for name,state in [("初始",INITIAL),("单阈值",dict(INITIAL,threshold=threshold)),
                       ("仅改成最终阈值",dict(INITIAL,threshold=last["threshold"])),
                       ("去掉经验",dict(last,memory={})),("去掉复核",dict(last,review="")),
                       ("最终",last)]:
        ps,m,adj=holdout.run(state)
        print(name,"联合 F1 %.2f%%"%(m["joint"]*100),"命中、报出、无据、过拒",
              m["joint_n"],m["pred_n"],m["false_n"],m["abstain_n"])
    for i,r in enumerate(test):
        if r["id"] in (346,989):
            row=next(x for x in result["predictions"] if x["round"]==5 and x["id"]==r["id"])
            print("题",r["id"],"初读",row["raw_score"],"经验",last["memory"].get(row["feature"],0),
                  "复核",adj[i],"阈值",last["threshold"],"判断",ps[i]["label"],"标注",r["label"])
    print("三个阶段通过重放。重放验证存档的内部一致性，不证明外部服务的调用来源。")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("run/data.tar.gz"))
    run(parser.parse_args().archive)
