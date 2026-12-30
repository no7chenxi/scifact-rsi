"""受约束的更新。改变行为的状态只含两个全局参数和一张局部纠错表。"""
from collections import Counter
from copy import deepcopy
from metrics import measure, verdict, fault
from reader import coverage

START = {"threshold": 50, "limit": 1, "memory": {}}
EMPTY = {"doc": None, "label": "NEI", "sentences": []}

def signature(r,a):
    """经验按可观测特征取用，键中没有题号、答案和原文。"""
    if not a["sentences"]:
        return "empty"
    doc = next(d for d in r["docs"] if d["id"]==a["doc"])
    line = doc["sentences"][a["sentences"][0]]
    band = min(4,a["score"]//20)
    overlap = "strong" if coverage(r["claim"],line)>=0.5 else "weak"
    return f'{a["label"]}/{band}/{overlap}'

def predict(row,a,state):
    if not a["sentences"]:
        return EMPTY.copy()
    action = state["memory"].get(signature(row,a))
    delta = {"caution":-20, "restore":20}.get(action,0)
    if a["score"]+delta < state["threshold"]:
        return EMPTY.copy()
    label = a["label"]
    if action=="reverse":
        label = "SUPPORT" if label=="CONTRADICT" else "CONTRADICT"
    limit = 3 if action=="expand" else state["limit"]
    return dict(doc=a["doc"], label=label, sentences=a["sentences"][:limit])

def evaluate(rows,raw,state):
    return measure(rows,[predict(r,raw[r["id"]],state) for r in rows])

def propose(rows,raw,state,group):
    """只根据当轮反馈生成更新。先试局部经验，再拟合全局控制参数。"""
    new = deepcopy(state)
    changes = Counter()
    examples = []
    for r in rows:
        a = raw[r["id"]]
        p = predict(r,a,state)
        e = fault(r,p)
        if e=="correct":
            continue
        action = dict(unsupported="caution",wrong_doc="caution",incomplete="expand",
                      polarity="reverse",abstain="restore").get(e)
        if action and a["sentences"]:
            changes[signature(r,a),action] += 1
        examples.append(dict(id=r["id"],error=e,signature=signature(r,a),action=action))
    # 同一轮只提一份候选。排序平手优先少作断言与少改动。
    def quality(s):
        m = evaluate(rows,raw,s)
        return (m["joint"],-m["false_n"],m["evidence"],m["macro"])
    if group in ("G1","G3"):
        for (key,action),_ in changes.most_common():
            trial = deepcopy(new)
            if trial["memory"].get(key)==action:
                continue
            # 已有经验若诱发相反错误，则先忘记旧规则。
            if key in trial["memory"]:
                del trial["memory"][key]
            else:
                trial["memory"][key] = action
            if quality(trial)>quality(new):
                new = trial
    if group in ("G2","G3"):
        variants = [dict(new,threshold=t,limit=k) for t in range(30,81,10) for k in (1,2,3)]
        new = max([new]+variants,key=quality)
    return new,examples

def split_changes(old,new):
    """整组失败时拆分更新。各备选版本相对旧版只动一处。"""
    for param in ("threshold","limit"):
        if old[param] != new[param]:
            yield param, {**old,param:new[param]}
    for k in sorted(set(old["memory"]) | set(new["memory"])):
        if old["memory"].get(k)!=new["memory"].get(k):
            trial = deepcopy(old)
            if k in new["memory"]:
                trial["memory"][k] = new["memory"][k]
            else:
                del trial["memory"][k]
            yield "memory:"+k,trial

def learn(rows,raw,group):
    gate = [r for r in rows if r["split"]=="gate"]
    state = deepcopy(START)
    base = old = evaluate(gate,raw,state)
    history = []
    for t in (1,2,3):
        batch = [r for r in rows if r["split"]=="learn" and r["round"]==t]
        candidate,errors = propose(batch,raw,state,group)
        score = evaluate(gate,raw,candidate)
        issues = verdict(old,score,base)
        bundle = dict(state=candidate,gate=score,reasons=issues)
        trials,choice = [],"bundle"
        pieces = list(split_changes(state,candidate))
        if issues and len(pieces)>1:
            for name,trial in pieces:
                m = evaluate(gate,raw,trial)
                failures = verdict(old,m,base)
                trials.append(dict(name=name,state=trial,gate=m,reasons=failures))
                if not failures and (issues or m["joint"]>score["joint"]):
                    candidate,score,issues,choice = trial,m,[],name
        kept = state if issues else candidate
        history.append(dict(group=group,round=t,feedback_ids=[r["id"] for r in batch],
                    bundle=bundle,trials=trials,choice=choice if not issues else "rollback",
                    failures=errors,before=state,proposal=candidate,after=kept,
                    baseline=base,previous=old,gate=score,accepted=not issues,
                    reasons=issues,retained=old if issues else score))
        state, old = kept, history[-1]["retained"]
    return state,history
