import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock
import llm

SECRET='test-only-secret'
class TestAdapter(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="llmtest_")
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.mock=MagicMock()
        self.reply=self.mock.return_value.getresponse.return_value
        self.reply.status=200
        self.result={'usage':{'prompt_tokens':500,'completion_tokens':200},
                     'choices':[{'finish_reason':'stop','message':{'content':'{"ok": true}', 'reasoning_content':'invisible-only'}}]}
        self.reply.read.side_effect=lambda:json.dumps(self.result).encode()
        self.env=MagicMock(return_value=SECRET)
        self.pw=MagicMock(return_value=SECRET)
        for name, obj in [('http.client.HTTPSConnection',self.mock),('os.getenv',self.env),('getpass.getpass',self.pw)]:
            p=patch(name,obj)
            p.start()
            self.addCleanup(p.stop)
        self.c=llm.Client(self.root)
        self.env.assert_not_called()
        self.pw.assert_not_called()
    def ask(self,k='a'):
        return self.c.ask('system','classify: 科研',k)
    def test_cache(self):
        self.assertEqual(self.ask(),{'ok':True})
        self.assertEqual(self.mock.call_args.args,('api.deepseek.com',))
        method, url, body, headers=self.mock.return_value.request.call_args.args
        self.assertEqual((method,url),("POST","/chat/completions"))
        self.assertEqual(headers['Authorization'],'Bearer '+SECRET)
        self.assertEqual(json.loads(body)['thinking']['type'],'disabled')
        self.assertEqual(json.loads(body)['max_tokens'],300)
        self.assertEqual(json.loads(body)['temperature'],0)
        self.assertEqual(self.c.summary()['spent_cny'],0.0026)
        self.c=llm.Client(self.root)
        self.env.reset_mock()
        self.assertEqual(self.ask(),{'ok':True})
        self.env.assert_not_called()
        self.pw.assert_not_called()
        self.mock.assert_called_once()
        self.assertEqual(self.ask('b'),{'ok':True})
        self.assertEqual(self.c.ask('system','classify: 科研2','a'),{'ok':True})
        self.assertEqual(self.c.ask('system','classify: 科研2','a',400),{'ok':True})
        self.assertEqual(self.c.summary()['requests'],4)
        for f in self.root.rglob('*'):
            if f.is_file():
                for s in [SECRET,'invisible-only','科研']:
                    self.assertNotIn(s,f.read_text())
    def test_budget(self):
        with patch.object(llm,'LIMIT',4800):
            self.ask()
            with self.assertRaisesRegex(RuntimeError,'预算'):
                self.ask('b')
            self.mock.assert_called_once()
        self.assertEqual(self.c.summary()['pending'],0)
    def test_timeout(self):
        self.mock.return_value.getresponse.side_effect=TimeoutError
        with self.assertRaises(RuntimeError):
            self.ask()
        self.mock.assert_called_once()
        self.c=llm.Client(self.root)
        self.assertEqual(self.c.summary()['pending'],1)
        self.assertGreater(self.c.summary()['reserved_cny'],0.0024)
        self.assertEqual(list(self.c.cache.iterdir()),[])
    def test_redirect(self):
        self.reply.status=302
        with self.assertRaisesRegex(RuntimeError,'302'):
            self.ask()
        self.mock.assert_called_once()
        self.assertEqual(self.c.summary()['pending'],1)
    def test_content_error(self):
        self.result['choices'][0]['message']['content']='[]'
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual(self.c.summary()['settled'],1)
        self.assertEqual(list(self.c.cache.iterdir()),[])
    def test_truncated(self):
        self.result['choices'][0]['finish_reason']='length'
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual(self.c.summary()['settled'],1)
        self.assertEqual(list(self.c.cache.iterdir()),[])
    def test_auth_retry_without_inference(self):
        self.env.return_value='sk-invalid-example'
        self.pw.return_value='Bearer sk-second-example'
        self.c=llm.Client(self.root,check_key=True)
        with patch("llm.auth_status",side_effect=[401,200]) as check, patch("builtins.print"):
            self.ask()
            self.assertEqual(check.call_count,2)
        self.assertEqual(self.c.summary()["requests"],1)
        self.assertEqual(self.mock.call_count,1)
        self.assertEqual(self.mock.return_value.request.call_args.args[3]["Authorization"],"Bearer sk-second-example")
        for f in self.root.rglob('*'):
            if f.is_file():
                self.assertNotIn("sk-",f.read_text())

    def test_masked_input_and_cancel(self):
        self.env.return_value="sk-masked***"
        self.pw.return_value=""
        self.c=llm.Client(self.root,check_key=True)
        with self.assertRaisesRegex(RuntimeError,"取消"), patch('builtins.print'):
            self.ask()
        self.mock.assert_not_called()
        self.assertFalse(self.c.log.exists())

    def test_model_endpoint(self):
        self.reply.status=401
        self.assertEqual(llm.auth_status(SECRET),401)
        self.assertEqual(self.mock.return_value.request.call_args.args,('GET','/models'))

    def test_hidden_input(self):
        self.env.return_value=''
        self.ask()
        self.ask('b')
        self.pw.assert_called_once()
    def test_invalid_ledger(self):
        self.c.log.write_text('{')
        with self.assertRaises(RuntimeError):
            llm.Client(self.root)
    def test_impossible_usage(self):
        self.result['usage']['prompt_tokens']=-5
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual(self.c.summary()['pending'],1)

if __name__=='__main__':
    unittest.main()
