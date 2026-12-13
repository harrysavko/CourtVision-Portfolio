"""Routing only: private derivatives never replace the authoritative registry."""
from types import SimpleNamespace

import match_registry as mr
import selection_ui as su


def clip(cid="clip_a", replay="private/one.html", kind="research", private=True):
    return SimpleNamespace(id=cid, replay=replay, kind=kind, private=private,
                           match_name="Test match", rally_label="Rally 1",
                           identity_verified=True)


def make(root, c):
    target = root / "private" / f"courtvision_replay_18_2_4_{c.id}.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text("fixture")
    return target


def test_unified_selected_clip_only(tmp_path):
    a, b = clip(), clip("clip_b", "private/two.html")
    target = make(tmp_path, a)
    assert su.unified_replay_path(a, tmp_path) == target.relative_to(tmp_path).as_posix()
    assert su.unified_replay_path(b, tmp_path) is None
    other = make(tmp_path, b)
    assert su.unified_replay_path(b, tmp_path) == other.relative_to(tmp_path).as_posix()
    assert a.replay == "private/one.html"
    target.unlink()
    assert su.unified_replay_path(a, tmp_path) is None


def test_unified_rejects_unsafe_and_public(tmp_path):
    make(tmp_path, clip())
    for c in (clip("../clip_a"), clip(replay="../one.html"), clip(private=False),
              clip(kind="baseline"), clip(replay=None), clip(replay="private/one.mp4"),
              mr.synthetic_clip()):
        assert su.unified_replay_path(c, tmp_path) is None


def test_unified_rejects_symlink(tmp_path):
    target = make(tmp_path, clip())
    target.unlink()
    external = tmp_path / "other.html"
    external.write_text("fixture")
    target.symlink_to(external)
    assert su.unified_replay_path(clip(), tmp_path) is None


def test_replay_iframe_switch_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("COURTVISION_RESEARCH_ROOT", str(tmp_path))
    a, b = clip(), clip("clip_b", "private/two.html")
    make(tmp_path, a)
    urls = []
    monkeypatch.setattr(su.st, "iframe", lambda url, **kw: urls.append(url))
    for name in ("title", "subheader", "caption", "warning"):
        monkeypatch.setattr(su.st, name, lambda *args, **kw: None)
    su.render_research_clip(a, "Rally Replay")
    su.render_research_clip(b, "Rally Replay")
    make(tmp_path, b)
    su.render_research_clip(b, "Rally Replay")
    assert urls == [
        "http://127.0.0.1:8766/private/courtvision_replay_18_2_4_clip_a.html",
        "http://127.0.0.1:8766/private/two.html",
        "http://127.0.0.1:8766/private/courtvision_replay_18_2_4_clip_b.html",
    ]
