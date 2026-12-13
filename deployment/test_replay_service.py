import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from starlette.testclient import TestClient
from replay_service import create_app


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.assets = self.root / 'research'
        self.assets.mkdir()
        (self.assets / 'clip').mkdir()
        self.data = b'0123456789abcdef'
        (self.assets / 'clip/video.mp4').write_bytes(self.data)
        (self.assets / 'clip/replay.html').write_text('<html>fixture</html>')
        (self.assets / 'clip/hidden.mp4').write_bytes(b'not allowed')
        self.manifest = self.root / 'manifest.json'
        self.entries = [{'path': name, 'sha256': hashlib.sha256((self.assets / name).read_bytes()).hexdigest()} for name in ('clip/video.mp4','clip/replay.html')]

    def app(self, entries=None):
        self.manifest.write_text(json.dumps({'schema':'courtvision_deployment_replay_v1','files':self.entries if entries is None else entries}))
        return create_app(self.assets, self.manifest)

    def test_health_and_empty(self):
        with TestClient(self.app([])) as c:
            self.assertEqual(c.get('/_health').status_code, 200)
            self.assertEqual(c.get('/clip/video.mp4').status_code, 404)

    def test_html_and_range(self):
        with TestClient(self.app()) as c:
            self.assertEqual(c.get('/clip/replay.html').status_code, 200)
            r = c.get('/clip/video.mp4', headers={'Range':'bytes=2-5'})
            self.assertEqual((r.status_code, r.content, r.headers['content-range']), (206, b'2345', 'bytes 2-5/16'))
            self.assertEqual(c.head('/clip/video.mp4').status_code, 200)

    def test_unlisted(self):
        with TestClient(self.app()) as c:
            for p in ('/clip/hidden.mp4','/clip/','/manifest.json','/clip/%2e%2e/manifest.json','/clip/video.mp4/extra'):
                self.assertEqual(c.get(p).status_code, 404)

    def test_checksum(self):
        (self.assets / 'clip/video.mp4').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.app()

    def test_duplicate_and_traversal(self):
        for entries in (self.entries * 2, [{'path':'../manifest.json','sha256':'0'*64}]):
            with self.assertRaises(ValueError): self.app(entries)

    def test_symlink(self):
        p = self.assets / 'clip/video.mp4'
        p.unlink()
        outside = self.root / 'outside.mp4'
        outside.write_bytes(self.data)
        p.symlink_to(outside)
        with self.assertRaises(ValueError): self.app()

if __name__ == '__main__': unittest.main(verbosity=2)
