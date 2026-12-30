"""SciFact 小样本划分与固定 BM25 检索。只用标准库，首次运行会下载官方数据。"""
import argparse
import hashlib
import json
import math
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
SEED = 20261227
LABELS = ("CONTRADICT", "SUPPORT", "NEI")
K, K1, B = 3, 1.2, 0.75


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as response:
            raw = response.read()
        if digest(raw) != SHA256:
            raise ValueError("官方压缩包哈希不符，未保存。请确认数据版本。")
        path.write_bytes(raw)
    if digest(path.read_bytes()) != SHA256:
        raise ValueError(f"{path} 校验失败，请检查下载是否完整。")
    # 仅读取需要的三个成员，不在磁盘解包。
    with tarfile.open(path, "r:gz") as archive:
        def read(name):
            with archive.extractfile(f"data/{name}.jsonl") as lines:
                return [json.loads(line) for line in lines]

        return read("claims_train"), read("claims_dev"), read("corpus")


def source_groups(rows):
    """共享被引论文、或论断文本相同（忽略大小写和标点）时合并，含传递关系。"""
    parents = {}

    def find(k):
        while k in parents:
            k = parents[k]
        return k

    for r in rows:
        keys = r["cited_doc_ids"] + [re.sub(r"\W+", " ", r["claim"].lower()).strip()]
        for key in keys[1:]:
            a, b = find(keys[0]), find(key)
            if a != b:
                parents[b] = a
    return {r["id"]: find(r["cited_doc_ids"][0]) for r in rows}


def label(row):
    labels = {e["label"] for ev in row["evidence"].values() for e in ev}
    if len(labels) > 1:
        raise ValueError("同一题存在相反标注，无法使用单一论断标签。")
    return next(iter(labels), "NEI")


def sample(train, dev, seed):
    groups = source_groups(train + dev)
    blocked = {groups[r["id"]] for r in dev}
    pool = [r for r in train if groups[r["id"]] not in blocked]
    taken = set()
    selected = []

    def draw(rows, split, n, rnd=0):
        # 哈希排序固定抽样，不依赖 Python 版本、检索得分或模型表现。
        def order(r):
            return digest(f"{seed}:{r['id']}".encode())

        batch = []
        for target in LABELS:
            candidates = sorted((r for r in rows if label(r) == target), key=order)
            for _ in range(n):
                r = next(r for r in candidates if groups[r["id"]] not in taken)
                taken.add(groups[r["id"]])
                batch.append(r)
        for r in sorted(batch, key=order):
            gold = {doc: [e["sentences"] for e in ev] for doc, ev in r["evidence"].items()}
            selected.append(dict(id=r["id"], split=split, round=rnd, claim=r["claim"],
                                 label=label(r), gold=gold))

    for rnd in (1, 2, 3):
        draw(pool, "learn", 4, rnd)
    draw(pool, "gate", 15)
    draw(dev, "eval", 30)
    return selected, len(pool)


def build_retriever(corpus):
    """按标题和完整摘要建倒排索引。查询仅使用 claim 文本，不提供被引论文编号。"""
    def tokenize(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    docs, lengths, postings = {}, {}, defaultdict(list)
    for r in corpus:
        i = r["doc_id"]
        docs[i] = dict(id=i, title=r["title"], sentences=r["abstract"])
        tokens = tokenize(" ".join([r["title"]] + r["abstract"]))
        lengths[i] = len(tokens)
        for token, tf in Counter(tokens).items():
            postings[token].append((i, tf))
    n = len(docs)
    avg = sum(lengths.values()) / n

    def retrieve(claim):
        scores = defaultdict(float)
        for token in sorted(set(tokenize(claim))):
            hits = postings.get(token, [])
            idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = 1 - B + B * lengths[i] / avg
                scores[i] += idf * tf * (K1 + 1) / (tf + K1 * norm)
        best = sorted(docs, key=lambda i: (-scores.get(i, 0), i))[:K]
        return [docs[i] for i in best]

    return retrieve


def report(rows):
    # 按题计数。命中至少一篇含标注证据的摘要；NEI 没有标注证据，故排除。
    eligible = [r for r in rows if r["gold"]]
    hits = sum(any(str(d["id"]) in r["gold"] for d in r["docs"]) for r in eligible)
    return dict(n=len(rows), labels=Counter(r["label"] for r in rows),
                eligible=len(eligible), hits=hits, hit_at_3=hits / len(eligible))


def prepare(out, archive, seed):
    out.mkdir(parents=True, exist_ok=True)
    train, dev, corpus = load(archive)
    rows, pool_size = sample(train, dev, seed)
    retrieve = build_retriever(corpus)
    for r in rows:
        r["docs"] = retrieve(r["claim"])
    content = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    raw = content.encode("utf-8")
    path = out / "items.jsonl"
    if path.exists() and digest(path.read_bytes()) != digest(raw):
        raise ValueError("目录已包含不同样本，请指定新 --out 目录以免混用实验。")
    path.write_bytes(raw)
    summary = dict(url=URL, archive_sha256=SHA256, items_sha256=digest(raw), seed=seed,
                   n_train=len(train), n_dev=len(dev), n_docs=len(corpus),
                   train_after_excluding_dev_groups=pool_size, bm25=dict(k1=K1, b=B, top_k=K))
    for split in ("learn", "gate", "eval"):
        summary[split] = report([r for r in rows if r["split"] == split])
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (out / "data_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--archive", type=Path, help="可指定已下载的原版 data.tar.gz")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    prepare(args.out, args.archive or args.out / "data.tar.gz", args.seed)
