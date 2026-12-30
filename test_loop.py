"""完全离线的闭环和信息隔离测试。"""
from copy import deepcopy
import unittest
from rsi import START,learn,predict,propose,signature
from data_prep import source_groups

def example(cid,split,rnd):
    return dict(id=cid,claim="Alpha effect",docs=[dict(id=cid,sentences=["Alpha effect","Result"])],
                label="SUPPORT",gold={str(cid):[[1]]},split=split,round=rnd)

class TestLoop(unittest.TestCase):
    def setUp(self):
        self.rows=[example(i,"learn",i) for i in (1,2,3)]+[example(4,"gate",0)]
        self.raw={i:dict(doc=i,score=75,label="SUPPORT",sentences=[0,1]) for i in range(1,5)}

    def test_memory_transfer(self):
        state,h=learn(self.rows,self.raw,"G1")
        self.assertTrue(state["memory"])
        self.assertTrue(h[0]["accepted"])
        self.assertEqual(state["limit"],1)
        self.assertEqual(h[1]["before"],h[0]["after"])
        self.assertFalse(h[1]["accepted"])
        self.assertEqual(h[1]["after"],h[1]["before"])
        self.assertEqual(predict(self.rows[3],self.raw[4],state)["sentences"],[0,1])
        self.assertEqual(START["memory"],{})

    def test_no_eval_dependency(self):
        first=learn(self.rows,self.raw,"G3")
        trap=example(5,"eval",0)
        del trap["label"],trap["gold"]
        self.assertEqual(first,learn(self.rows+[trap],self.raw,"G3"))

    def test_roll_back_wrong_experience(self):
        self.rows[-1]["gold"]={"4":[[0]]}
        for group in ("G1","G2","G3"):
            state,h=learn(self.rows,self.raw,group)
            self.assertEqual(state,START)
            self.assertFalse(any(r["accepted"] for r in h))

    def test_answer_does_not_use_gold_label(self):
        q=deepcopy(self.rows[0])
        del q["label"],q["gold"]
        self.assertEqual(predict(q,self.raw[1],START),predict(self.rows[0],self.raw[1],START))

    def test_source_overlap_is_transitive(self):
        rows=[dict(id=i,claim=s,cited_doc_ids=ds) for i,s,ds in
              [(1,"a",[7]),(2,"b",[7,8]),(3,"c",[8]),(4,"C.",[9])]]
        self.assertEqual(len(set(source_groups(rows).values())),1)
