"""Central match and rally selection for CourtVision.

Loads registry metadata without importing Streamlit or running inference.
Private research and original ETL datasets remain separate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Clip:
    id: str
    match_id: str
    match_name: str
    tournament: str | None
    rally: int
    players: tuple[str, str]
    kind: str
    private: bool
    dataset_id: str | None
    replay: str | None
    movement: str | None
    identity_mapping: dict
    identity_verified: bool

    @property
    def rally_label(self) -> str:
        return f"Rally {self.rally}"

    def player_label(self, player_id: str | int) -> str:
        key = str(player_id)

        if self.identity_verified:
            name = self.identity_mapping.get(key)
            if name:
                return name

        if key == "near":
            return "Near player"
        if key == "far":
            return "Far player"

        return f"Player {key}"


def synthetic_clip() -> Clip:
    return Clip(
        id="synthetic",
        match_id="synthetic",
        match_name="Synthetic demo",
        tournament=None,
        rally=1,
        players=("Player 1", "Player 2"),
        kind="synthetic",
        private=False,
        dataset_id="synthetic",
        replay=None,
        movement=None,
        identity_mapping={},
        identity_verified=False,
    )


def relative_path(value):
    if value is None:
        return None

    if not isinstance(value, str) or not value:
        raise ValueError("Asset path must be a nonempty string")

    path = PurePosixPath(value)

    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
        or "?" in value
        or "#" in value
    ):
        raise ValueError(f"Unsafe asset path: {value}")

    return value


def parse_clip(clip_id: str, raw: dict) -> Clip:
    kind = raw["kind"]

    if kind not in {"synthetic", "baseline", "research"}:
        raise ValueError(f"{clip_id}: unknown dataset kind")

    rally = raw["rally"]

    if type(rally) is not int or rally < 1:
        raise ValueError(f"{clip_id}: invalid rally number")

    players = raw["players"]

    if (
        not isinstance(players, list)
        or len(players) != 2
        or not all(isinstance(p, str) and p.strip() for p in players)
        or len(set(players)) != 2
    ):
        raise ValueError(f"{clip_id}: expected two distinct players")

    private = raw["private"]

    if type(private) is not bool or private != (kind != "synthetic"):
        raise ValueError(f"{clip_id}: invalid privacy setting")

    mapping = raw.get("identity_mapping", {})
    verified = raw.get("identity_verified", False)

    if not isinstance(mapping, dict) or type(verified) is not bool:
        raise ValueError(f"{clip_id}: invalid identity metadata")

    if verified:
        keys = {"near", "far"} if kind == "research" else {"1", "2"}

        if (
            set(mapping) != keys
            or set(mapping.values()) != set(players)
        ):
            raise ValueError(f"{clip_id}: invalid verified identity mapping")

    dataset_id = raw.get("dataset_id")

    if kind in {"baseline", "synthetic"} and not dataset_id:
        raise ValueError(f"{clip_id}: missing ETL dataset ID")

    if kind == "research" and dataset_id is not None:
        raise ValueError(f"{clip_id}: unexpected ETL dataset ID")

    if kind == "synthetic" and (
        clip_id != "synthetic"
        or raw["match_id"] != "synthetic"
        or dataset_id != "synthetic"
        or raw.get("replay") is not None
        or raw.get("movement") is not None
    ):
        raise ValueError("Invalid synthetic dataset configuration")

    return Clip(
        id=clip_id,
        match_id=raw["match_id"],
        match_name=raw["match_name"],
        tournament=raw.get("tournament"),
        rally=rally,
        players=tuple(players),
        kind=kind,
        private=private,
        dataset_id=dataset_id,
        replay=relative_path(raw.get("replay")),
        movement=relative_path(raw.get("movement")),
        identity_mapping=dict(mapping),
        identity_verified=verified,
    )


def load_registry(path: Path) -> dict[str, Clip]:
    """Load the private registry, or use the public synthetic fallback."""

    path = Path(path)

    if not path.exists():
        return {"synthetic": synthetic_clip()}

    raw = json.loads(path.read_text())

    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported match registry schema")

    clips = {
        clip_id: parse_clip(clip_id, entry)
        for clip_id, entry in raw["clips"].items()
    }

    clips.setdefault("synthetic", synthetic_clip())

    seen = set()
    metadata = {}

    for clip in clips.values():
        key = (clip.match_id, clip.rally)

        if key in seen:
            raise ValueError(f"Duplicate match/rally: {key}")

        seen.add(key)

        signature = (
            clip.match_name,
            clip.tournament,
            clip.players,
            clip.kind,
        )

        previous = metadata.setdefault(clip.match_id, signature)

        if previous != signature:
            raise ValueError(f"Inconsistent match metadata: {clip.match_id}")

    return clips


def match_ids(clips: dict[str, Clip]) -> list[str]:
    """Return unique match IDs in registry order."""

    return list(dict.fromkeys(c.match_id for c in clips.values()))


def rallies_for_match(
    clips: dict[str, Clip],
    match_id: str,
) -> list[Clip]:
    """Return only rallies belonging to the requested match."""

    return sorted(
        (c for c in clips.values() if c.match_id == match_id),
        key=lambda c: c.rally,
    )


def select_clip(
    clips: dict[str, Clip],
    match_id: str,
    requested_clip_id: str | None = None,
) -> Clip:
    """Keep a valid rally selection or reset to the selected match's first rally."""

    rallies = rallies_for_match(clips, match_id)

    if not rallies:
        raise ValueError(f"Unknown match: {match_id}")

    return next(
        (c for c in rallies if c.id == requested_clip_id),
        rallies[0],
    )
