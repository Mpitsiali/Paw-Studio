import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from idle import Idle, stop
import models


class TimerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.idle = Idle(lambda: self.now)
        self.stop = Mock()

    def test_warning_cancel_stop(self):
        self.now = 540
        self.assertEqual(self.idle.left(), 60)
        self.idle.touch()
        self.now += 599
        self.idle.tick(self.stop)
        self.stop.assert_not_called()
        self.now += 1
        self.idle.tick(self.stop)
        self.stop.assert_called_once()
        self.assertFalse(self.idle.begin())

    def test_busy_and_grace_period(self):
        self.assertTrue(self.idle.begin())
        self.assertFalse(self.idle.begin())
        self.now = 7200
        self.idle.tick(self.stop)
        self.idle.finish()
        self.idle.tick(self.stop)
        self.stop.assert_not_called()
        self.assertEqual(self.idle.left(), 600)

    def test_failed_stop_retries(self):
        self.now = 600
        self.stop.side_effect = IOError
        self.idle.tick(self.stop)
        self.assertIn('failed', self.idle.notice)
        self.now += 45
        self.idle.tick(self.stop)
        self.assertEqual(self.stop.call_count, 2)

    @patch.dict('os.environ', RUNPOD_API_KEY='fake', RUNPOD_POD_ID='example')
    @patch('idle.requests.post')
    def test_stop_request(self, post):
        stop()
        post.assert_called_once_with('https://api.runpod.io/v2/pods/example/action',
                                     headers={'Authorization':'Bearer fake'},
                                     json={'action':'stop'}, timeout=15)


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root/'model'
        lock = root/'manifest'
        self.sha = hashlib.sha256(b'abcdef').hexdigest()
        lock.write_text(json.dumps([['model', 'test', 6, self.sha]]))
        self.enterContext(patch.multiple(models, ROOT=root, LOCK=lock))
        self.get = self.enterContext(patch('models.requests.get'))
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 206
        self.response.headers = {'Content-Range':'bytes 3-5/6'}
        self.response.iter_content.return_value = [b'def']

    def test_resume_then_skip(self):
        self.path.with_suffix('.part').write_bytes(b'abc')
        models.prepare(Mock())
        self.assertEqual(self.get.call_args.kwargs['headers']['Range'], 'bytes=3-')
        self.assertEqual(self.path.read_bytes(), b'abcdef')
        models.prepare(Mock())
        self.get.assert_called_once()

    def test_existing_without_marker_and_corruption(self):
        self.path.write_bytes(b'abcdef')
        models.prepare(Mock())
        self.get.assert_not_called()
        self.path.write_bytes(b'xxxxxx')
        self.assertFalse(models.valid(self.path, 6, self.sha))

    def test_ignored_range(self):
        self.path.with_suffix('.part').write_bytes(b'abc')
        self.response.status_code = 200
        self.response.iter_content.return_value = [b'abcdef']
        models.prepare(Mock())
        self.assertEqual(self.path.read_bytes(), b'abcdef')
