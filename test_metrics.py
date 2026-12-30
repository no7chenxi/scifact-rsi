"""离线玩具样本，覆盖评估、策略验收与引用校验。"""
import unittest
from unittest.mock import Mock

from metrics import hit, joint, measure, verdict
from reader import read


DOCS = [dict(id=7, title="Alpha", sentences=["A", "B", "C", "D", "E"])]
ROW = dict(label="SUPPORT", gold={"7": [[0, 1], [3]]}, docs=DOCS)
NEI = dict(label="NEI", gold={}, docs=DOCS)
ANSWER = dict(label="SUPPORT", doc=7, score=90, sentences=[0, 1])
SKIP = dict(label="NEI", doc=None, score=0, sentences=[])


class MetricTests(unittest.TestCase):
    def test_macro_matches_archived_addition_order(self):
        # 三类的 F1 分别为 4/8、2/3 和 2/5。重放时需要精确匹配存档。
        negative = dict(ROW, label="CONTRADICT")
        reject = dict(ANSWER, label="CONTRADICT")
        rows = [ROW, negative, NEI, ROW, ROW, ROW, ROW, ROW]
        preds = [ANSWER, reject, SKIP, ANSWER, reject, SKIP, SKIP, SKIP]
        self.assertEqual(measure(rows, preds)["macro"], (4/8 + 2/3 + 2/5) / 3)

    def test_joint_requires_one_complete_rationale_in_first_three(self):
        self.assertTrue(joint(ROW, ANSWER))
        self.assertTrue(joint(ROW, dict(ANSWER, sentences=[3])))
        self.assertFalse(joint(ROW, dict(ANSWER, sentences=[0, 2])))
        self.assertFalse(joint(ROW, dict(ANSWER, sentences=[0, 2, 4, 1])))
        self.assertFalse(joint(ROW, dict(ANSWER, doc=8)))
        self.assertFalse(joint(ROW, dict(ANSWER, label="CONTRADICT")))

    def test_joint_f1_counts_all_gold_documents(self):
        row = dict(ROW, gold={"7": [[0, 1]], "8": [[1]]})
        stats = measure([row, NEI], [ANSWER, SKIP])
        self.assertEqual((stats["joint_n"], stats["gold_n"], stats["pred_n"]), (1, 2, 1))
        self.assertAlmostEqual(stats["joint"], 2/3)
        self.assertAlmostEqual(stats["evidence"], 4/5)

    def test_correct_evidence_wrong_stance(self):
        stats = measure([ROW], [dict(ANSWER, label="CONTRADICT")])
        self.assertEqual(stats["errors"], {"polarity": 1})
        self.assertEqual(stats["joint"], 0)
        self.assertAlmostEqual(stats["evidence"], 4/5)

    def test_retrieval_miss_excluded_from_false_abstentions(self):
        miss = dict(ROW, docs=[{"id": 8}])
        stats = measure([ROW, ROW, miss, NEI], [SKIP, ANSWER, SKIP, SKIP])
        self.assertEqual(stats["errors"]["retrieval_miss"], 1)
        self.assertEqual((stats["abstain_n"], stats["available_n"]), (1, 2))
        self.assertEqual(stats["abstain"], 0.5)

    def test_hit_accepts_any_gold_document_in_candidates(self):
        row = dict(ROW, gold={"5": [[0]], "7": [[1]]})
        self.assertTrue(hit(dict(row, docs=[{"id": 9}, {"id": 8}, {"id": 7}])))
        self.assertFalse(hit(dict(row, docs=[{"id": 9}, {"id": 8}, {"id": 6}])))
        self.assertFalse(hit(NEI))

    def test_unsupported_rate_only_uses_nei_denominator(self):
        stats = measure([NEI, NEI, ROW], [ANSWER, SKIP, ANSWER])
        self.assertEqual((stats["false_n"], stats["nei_n"]), (1, 2))
        self.assertEqual(stats["false"], 0.5)

    def test_gate_compares_with_incumbent_and_original_baseline(self):
        base = dict(false_n=4, joint=0.4, abstain_n=1)
        old = dict(false_n=2, joint=0.5, abstain_n=2)
        new = dict(old, joint=0.6)
        self.assertEqual(verdict(old, new, base), [])
        for change in [dict(false_n=3), dict(joint=0.5), dict(abstain_n=3)]:
            with self.subTest(change=change):
                self.assertTrue(verdict(old, dict(new, **change), base))


class ReaderTests(unittest.TestCase):
    def test_invalid_references_are_rejected(self):
        for change in [dict(doc=999), dict(sentences=[True]), dict(sentences=[1.9]),
                       dict(sentences="12"),dict(sentences=[0,1,2,3]), dict(sentences=[-1]), dict(sentences=[0, 5])]:
            with self.subTest(change=change):
                client = Mock()
                client.ask.return_value = dict(ANSWER, **change)
                self.assertEqual(read("Alpha", DOCS, "test", client), dict(SKIP, invalid=True))

    def test_reader_does_not_receive_gold(self):
        client = Mock()
        client.ask.return_value = ANSWER
        self.assertEqual(read("Alpha", DOCS, "test", client), ANSWER)
        prompt = client.ask.call_args.args[1]
        self.assertNotIn('"gold"', prompt)
        self.assertNotIn('"label"', prompt)


if __name__ == "__main__":
    unittest.main()
