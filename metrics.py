"""计数和验收逻辑与候选生成分离。固定数据上以整数比较错误数量。"""
from collections import Counter

def div(a,b):
    return a/b if b else 0.0

def hit(row):
    return any(str(d["id"]) in row["gold"] for d in row["docs"])

def joint(row,p):
    return p["label"]==row["label"] and any(
        set(g).issubset(p["sentences"][:3]) for g in row["gold"].get(str(p["doc"]),[]))

def fault(row,p):
    if row["label"]=="NEI":
        return "correct" if p["label"]=="NEI" else "unsupported"
    if not hit(row):
        return "retrieval_miss"
    if p["label"]=="NEI":
        return "abstain"
    if str(p["doc"]) not in row["gold"]:
        return "wrong_doc"
    if p["label"] != row["label"]:
        return "polarity"
    return "correct" if joint(row,p) else "incomplete"

def measure(rows,preds):
    if not rows or len(rows)!=len(preds):
        raise ValueError("样本与预测未对齐")
    counts = Counter()
    faults = Counter()
    for r,p in zip(rows,preds):
        y, z = r["label"], p["label"]
        counts["g"+y] += 1
        counts["p"+z] += 1
        counts["t"+y] += int(y==z)
        counts["hits"] += hit(r)
        counts["gold"] += len(r["gold"])
        counts["pred"] += z!="NEI"
        counts["joint"] += joint(r,p)
        faults[fault(r,p)] += 1
        # 按论断、文档、句号的三元组计数，合并备选金标句，独立于立场。
        cited = {(str(p["doc"]),i) for i in p["sentences"]}
        gold = {(d,i) for d,sets in r["gold"].items() for g in sets for i in g}
        counts["gs"] += len(gold)
        counts["ps"] += len(cited)
        counts["ts"] += len(gold & cited)
    # 按生成存档时的顺序累加，避免 Python 3.12 起 sum 的浮点舍入差异。
    macro = 0.0
    for y in ("SUPPORT", "CONTRADICT", "NEI"):
        macro += div(2*counts["t"+y], counts["g"+y] + counts["p"+y])
    macro /= 3
    return dict(n=len(rows), macro=macro, evidence=div(2*counts["ts"],counts["gs"]+counts["ps"]),
                joint=div(2*counts["joint"],counts["gold"]+counts["pred"]),
                false=div(faults["unsupported"],counts["gNEI"]),
                abstain=div(faults["abstain"],counts["hits"]),
                false_n=faults["unsupported"], abstain_n=faults["abstain"],
                nei_n=counts["gNEI"], available_n=counts["hits"], errors=dict(faults),
                joint_n=counts["joint"], gold_n=counts["gold"], pred_n=counts["pred"])

def verdict(old,new,base):
    issues = []
    if new["false_n"] > old["false_n"]:
        issues.append("无依据断言增加")
    if new["joint"] <= old["joint"]:
        issues.append("联合 F1 未严格提高")
    if new["abstain_n"] > base["abstain_n"] + 1:
        issues.append("过度拒答比基线多于 1 条")
    return issues
