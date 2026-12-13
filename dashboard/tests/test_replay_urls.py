"""New URL contract only; standard library, no assets or servers."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_urls import browser_replay_url, replay_base_url, ENV


class ReplayURLTests(unittest.TestCase):
    def test_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(browser_replay_url("private/clip.html"), "http://127.0.0.1:8766/private/clip.html")

    def test_https_gateway(self):
        with patch.dict(os.environ, {ENV: "https://courtvision.example/replay/"}):
            self.assertEqual(browser_replay_url("private/clip.html"), "https://courtvision.example/replay/private/clip.html")

    def test_loopback_gateway(self):
        with patch.dict(os.environ, {ENV: "http://127.0.0.1:8080/replay"}):
            self.assertEqual(browser_replay_url("private/clip name.html"), "http://127.0.0.1:8080/replay/private/clip%20name.html")

    def test_invalid_bases(self):
        for value in ("", "http://example.org/replay/", "https://example.org/", "//example.org/replay/", "https://user:pw@example.org/replay/", "https://example.org/replay/?x=1", "https://example.org/replay/#x", "https://example.org/replay/../", "https://example.org:99999/replay/", "https://example.org/replay/\n", "https://example.org/replay/%2e%2e"):
            with self.subTest(value=value), patch.dict(os.environ, {ENV: value}):
                with self.assertRaises(ValueError):
                    replay_base_url()

    def test_invalid_paths(self):
        with patch.dict(os.environ, {}, clear=True):
            for value in ("../clip.html", "/clip.html", "//elsewhere/clip.html", "http://elsewhere/clip.html", "private/../clip.html", "private//clip.html", "private/%2e%2e/clip.html", "private/clip.html?x=1", "private/clip.html#x", "private/clip.mp4", "private\\clip.html", None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    browser_replay_url(value)

    def test_both_renderer_paths(self):
        with patch.dict(os.environ, {ENV: "https://courtvision.example/replay/"}):
            for path in ("courtvision_unified_dashboard_14_8_4/courtvision_replay_18_2_4_clip.html", "courtvision_professional_dashboard_14_7_2/courtvision.html"):
                self.assertEqual(browser_replay_url(path), "https://courtvision.example/replay/" + path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
