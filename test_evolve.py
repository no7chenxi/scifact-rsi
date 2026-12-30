import json
import unittest
from unittest.mock import Mock
from evolve import INITIAL, Block, decide, edits, select, signature
from test_reflect import example, guess

class TestEvolution(unittest.TestCase):
    def test_inherit_and_isolate(self):
        key="SUPPORT/3/weak"
        previous=dict(INITIAL,memory={'SUPPORT/4/weak':-5})
        plan=dict(memory=dict(feature=key,delta=-15),threshold=60,review="Compare")
        opts=edits(previous,plan,{key})
        self.assertEqual(opts['B']['memory'],{'SUPPORT/4/weak':-5,key:-15})
        self.assertEqual(opts['A']['memory'],previous['memory'])
        self.assertNotIn(key,previous['memory'])
        self.assertEqual(opts['C']['threshold'],50)

    def test_score_and_one_sentence(self):
        r=example(1)
        a=dict(guess(1),score=60,sentences=[1,0])
        p=dict(INITIAL,memory={signature(r,a):-15})
        self.assertEqual(decide(r,a,p,0)['label'],'NEI')
        self.assertEqual(decide(r,a,p,5)['sentences'],[1])
        self.assertEqual(decide(r,dict(a,sentences=[]),p,20)['label'],'NEI')

    def test_reviewer_sees_no_labels(self):
        bot=Mock()
        bot.ask.return_value=dict(deltas=[-10])
        block=Block([example(1)],[guess(1)],bot,'test')
        for _ in range(2):
            self.assertEqual(block.review('check'),([-10],False))
        bot.ask.assert_called_once()
        self.assertEqual(set(json.loads(bot.ask.call_args.args[1])[0]),
                         {'claim','sentence','score','direction'})

    def test_reject_bad_shape(self):
        bot=Mock()
        bot.ask.return_value=dict(deltas=[-25])
        block=Block([example(1)],[guess(1)],bot,'test')
        self.assertTrue(block.run(dict(INITIAL,review="check"))[1]["invalid"])

    def test_strict_gate(self):
        base=dict(false_n=5,abstain_n=0,macro=.55,joint=.55,invalid=False)
        options=dict(A=dict(score=dict(base,joint=.65,abstain_n=2)),
                     B=dict(score=dict(base,joint=.62,false_n=6)),
                     C=dict(score=dict(base,joint=.55)))
        self.assertIsNone(select(options,base,base))
        options['C']['score']['joint']=.56
        self.assertEqual(select(options,base,base),'C')

    def test_tie_break(self):
        base=dict(false_n=5,abstain_n=0,macro=.55,joint=.55,invalid=False)
        opts=dict(A=dict(score=dict(base,joint=.6)),B=dict(score=dict(base,joint=.6,false_n=4)))
        self.assertEqual(select(opts,base,base),'B')
