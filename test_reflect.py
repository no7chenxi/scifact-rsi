import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from reflect import Trace, evolve, sanitize, feedback, readings, outputs

def example(i,split="gate",rnd=0):
    return dict(id=i,split=split,round=rnd,claim="Example",
                docs=[dict(id=2,title="Example",sentences=["Background","Finding"])],
                label="SUPPORT",gold={"2":[[1]]})

def guess(i):
    return dict(doc=2,label="SUPPORT",sentences=[i],score=90)

class TestReflect(unittest.TestCase):
    def test_ward(self):
        for bad in [None,[],['a','b','c'],'text']:
            with self.assertRaises(ValueError):
                sanitize(dict(procedure='check',memory=bad))

    def test_single_citation(self):
        self.assertEqual(outputs([example(1)],[dict(guess(0),sentences=[0,1])])[0]['sentences'],[0])

    def test_no_gold_on_read(self):
        c=Mock()
        c.ask.return_value=guess(1)
        readings([example(1)],c,'new',dict(procedure='check carefully',memory=['rule']))
        sys,prompt=c.ask.call_args.args[:2]
        self.assertIn("check carefully",sys)
        for field in ['"gold"','"label"','"reference"','"split"']:
            self.assertNotIn(field,prompt)

    def test_retain_then_rollback(self):
        class Bot:
            def ask(self,sys,prompt,key,limit):
                if key.startswith('diagnosis'):return dict(diagnosis="miscitation",lessons=["check"])
                if key.startswith('plan'):return dict(procedure=key,memory=["check"])
                if key.startswith('learn'):
                    assert 'plan1' in sys and 'plan2' not in sys
                return guess(int(key.startswith("gate1")))
        rows=[example(i,'learn',i) for i in (1,2,3)]+[example(4)]
        result=evolve(rows,{str(r["id"]):guess(0) for r in rows},Bot())
        self.assertEqual([s['accepted'] for s in result['rounds']],[True,False,False])
        self.assertEqual(result['frozen']['procedure'],'plan1')

    def test_replay_checks_prompt(self):
        with TemporaryDirectory() as path:
            d=Path(path)
            c=Mock()
            c.ask.return_value=guess(1)
            record=Trace(d,c)
            record.ask('system','prompt','k',20)
            record.handle.close()
            self.assertEqual(Trace(d).ask('system','prompt','k',20),guess(1))
            with self.assertRaises(ValueError):
                Trace(d).ask('system','changed','k',20)
