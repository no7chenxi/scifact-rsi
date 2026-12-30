"""对存档副本故意引入错误，确保检查能发现断开的反馈链。"""
import json
import unittest
from verify import ARCHIVE, chain, splits


class TestRecordedRun(unittest.TestCase):
    def setUp(self):
        self.log=json.loads((ARCHIVE/"evolve/policy.json").read_bytes())

    def test_real_chain(self):
        chain(self.log)

    def test_disconnect(self):
        self.log["rounds"][2]["before"]["memory"].clear()
        with self.assertRaisesRegex(ValueError,"继承"):
            chain(self.log)

    def test_weaker_eligible_alternative(self):
        self.log["rounds"][2]["choice"]="B"
        with self.assertRaisesRegex(ValueError,"选择"):
            chain(self.log)

    def test_fake_fifth_update(self):
        self.log["rounds"][4]["after"]["threshold"]=60
        with self.assertRaisesRegex(ValueError,"回滚"):
            chain(self.log)

    def test_wrong_frozen(self):
        self.log["frozen"]["review"]=""
        with self.assertRaisesRegex(ValueError,"冻结"):
            chain(self.log)

    def test_same_source_different_ids(self):
        rows=[dict(id=i) for i in range(165)]
        batches=[rows[i:i+12] for i in range(0,60,12)]
        groups={i:i for i in range(165)}
        groups[164]=groups[0]
        with self.assertRaisesRegex(ValueError,"来源重复"):
            splits(batches,rows[60:105],rows[105:],groups,[],[])
