"""Tests for shared match and rally selection."""

import json

import pytest

import match_registry as mr


def research_clip(match_id="match1", rally=1):
    return {
        "match_id": match_id,
        "match_name": f"Test {match_id}",
        "tournament": "Test tournament",
        "rally": rally,
        "players": ["Competitor A", "Competitor B"],
        "identity_mapping": {"near": None, "far": None},
        "identity_verified": False,
        "kind": "research",
        "private": True,
        "replay": f"replays/{match_id}_{rally}.html",
        "movement": f"analytics/{match_id}_{rally}/movement.json",
    }


def write_registry(tmp_path, clips):
    path = tmp_path / "match_registry.json"

    path.write_text(json.dumps({
        "schema_version": 1,
        "clips": clips,
    }))

    return path


@pytest.fixture
def registry(tmp_path):
    return mr.load_registry(write_registry(tmp_path, {
        "m1r1": research_clip("match1", 1),
        "m1r2": research_clip("match1", 2),
        "m2r1": research_clip("match2", 1),
    }))


def test_public_fallback(tmp_path):
    clips = mr.load_registry(tmp_path / "missing.json")

    assert list(clips) == ["synthetic"]
    assert not clips["synthetic"].private
    assert clips["synthetic"].replay is None


def test_unique_matches(registry):
    assert mr.match_ids(registry) == [
        "match1", "match2", "synthetic"
    ]


def test_rallies_are_filtered(registry):
    rallies = mr.rallies_for_match(registry, "match1")

    assert [c.id for c in rallies] == ["m1r1", "m1r2"]


def test_valid_selection_persists(registry):
    clip = mr.select_clip(registry, "match1", "m1r2")

    assert clip.id == "m1r2"


def test_switching_match_resets_rally(registry):
    clip = mr.select_clip(registry, "match2", "m1r2")

    assert clip.id == "m2r1"


def test_unknown_match_is_rejected(registry):
    with pytest.raises(ValueError, match="Unknown match"):
        mr.select_clip(registry, "unknown")


def test_duplicate_rally_is_rejected(tmp_path):
    path = write_registry(tmp_path, {
        "one": research_clip(),
        "two": research_clip(),
    })

    with pytest.raises(ValueError, match="Duplicate"):
        mr.load_registry(path)


def test_unverified_names_are_not_used(registry):
    clip = registry["m1r1"]

    assert clip.player_label("near") == "Near player"
    assert clip.player_label("far") == "Far player"


def test_verified_names_are_used(tmp_path):
    entry = research_clip()

    entry["identity_verified"] = True
    entry["identity_mapping"] = {
        "near": "Competitor A",
        "far": "Competitor B",
    }

    path = write_registry(tmp_path, {"one": entry})
    clip = mr.load_registry(path)["one"]

    assert clip.player_label("near") == "Competitor A"
    assert clip.player_label("far") == "Competitor B"


def test_invalid_verified_mapping_rejected(tmp_path):
    entry = research_clip()
    entry["identity_verified"] = True

    path = write_registry(tmp_path, {"one": entry})

    with pytest.raises(ValueError, match="identity mapping"):
        mr.load_registry(path)


def test_missing_movement_is_supported(tmp_path):
    entry = research_clip()
    entry["movement"] = None

    path = write_registry(tmp_path, {"one": entry})
    clip = mr.load_registry(path)["one"]

    assert clip.movement is None
    assert clip.replay is not None


def test_private_research_cannot_be_public(tmp_path):
    entry = research_clip()
    entry["private"] = False

    path = write_registry(tmp_path, {"one": entry})

    with pytest.raises(ValueError, match="privacy"):
        mr.load_registry(path)


@pytest.mark.parametrize("path", [
    "../private.mp4",
    "/private/footage.mp4",
    "https://example.com/video.mp4",
])
def test_unsafe_asset_paths_are_rejected(path):
    with pytest.raises(ValueError, match="Unsafe"):
        mr.relative_path(path)


def test_inconsistent_match_metadata_rejected(tmp_path):
    first = research_clip(rally=1)
    second = research_clip(rally=2)
    second["match_name"] = "Different match"

    path = write_registry(tmp_path, {
        "one": first,
        "two": second,
    })

    with pytest.raises(ValueError, match="Inconsistent"):
        mr.load_registry(path)
