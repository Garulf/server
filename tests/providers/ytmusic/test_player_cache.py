"""Test the disk cache for the player scripts preprocessed by yt-dlp."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from music_assistant.providers.ytmusic import player_cache
from music_assistant.providers.ytmusic.player_cache import (
    CHALLENGE_PROVIDER_MODULE,
    EJS_MODULE,
    MAX_CACHED_PLAYERS,
    PLAYER_CACHE_DIR,
    prepare_player_cache,
)

CACHE_SECTION = "challenge-solver"
CURRENT_VERSION_DIR = "yt-dlp-2026.12.12_ejs-0.9.0"


@pytest.fixture
def solver() -> SimpleNamespace:
    """Return a stand-in for yt-dlp's EJSBaseJCP class."""
    return SimpleNamespace(_ENABLE_PREPROCESSED_PLAYER_CACHE=False, _CACHE_SECTION=CACHE_SECTION)


@pytest.fixture
def yt_dlp_modules(solver: SimpleNamespace) -> Iterator[dict[str, Any]]:
    """Stand in for the yt-dlp modules the player cache looks at."""
    modules: dict[str, Any] = {
        EJS_MODULE: SimpleNamespace(EJSBaseJCP=solver),
        "yt_dlp.version": SimpleNamespace(__version__="2026.12.12"),
        "yt_dlp_ejs": SimpleNamespace(version="0.9.0"),
        CHALLENGE_PROVIDER_MODULE: SimpleNamespace(),
    }
    player_cache._use_loaded_players.cache_clear()
    with patch.dict("sys.modules", modules):
        yield modules
    player_cache._use_loaded_players.cache_clear()


def _store_player(section_dir: Path, name: str, modified_at: int) -> Path:
    """Store a preprocessed player with the given modification time."""
    section_dir.mkdir(parents=True, exist_ok=True)
    player = section_dir / f"{name}.json"
    player.write_text("{}")
    os.utime(player, (modified_at, modified_at))
    return player


@pytest.mark.usefixtures("yt_dlp_modules")
def test_enables_the_player_cache_in_a_directory_per_version(
    solver: SimpleNamespace, tmp_path: Path
) -> None:
    """The flag is turned on and the directory names both versions."""
    cache_dir = prepare_player_cache(str(tmp_path))

    assert solver._ENABLE_PREPROCESSED_PLAYER_CACHE is True
    assert cache_dir == tmp_path / PLAYER_CACHE_DIR / CURRENT_VERSION_DIR


@pytest.mark.parametrize(
    "missing", ["ejs module", "ejs package", "solver class", "flag", "cache section"]
)
def test_missing_private_api_is_harmless(
    yt_dlp_modules: dict[str, Any],
    solver: SimpleNamespace,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    missing: str,
) -> None:
    """Without the private API yt-dlp is left alone and only a debug message is logged."""
    old_version = tmp_path / PLAYER_CACHE_DIR / "yt-dlp-2026.11.01_ejs-0.8.0"
    old_version.mkdir(parents=True)
    absent_modules: dict[str, Any] = {}
    if missing == "ejs module":
        absent_modules[EJS_MODULE] = None
    elif missing == "ejs package":
        absent_modules["yt_dlp_ejs"] = None
    elif missing == "solver class":
        del yt_dlp_modules[EJS_MODULE].EJSBaseJCP
    elif missing == "flag":
        del solver._ENABLE_PREPROCESSED_PLAYER_CACHE
    else:
        del solver._CACHE_SECTION

    with (
        patch.dict("sys.modules", absent_modules),
        caplog.at_level(logging.DEBUG, logger="music_assistant"),
    ):
        assert prepare_player_cache(str(tmp_path)) is None

    assert not getattr(solver, "_ENABLE_PREPROCESSED_PLAYER_CACHE", False)
    assert old_version.is_dir()
    assert [record.levelno for record in caplog.records] == [logging.DEBUG]


@pytest.mark.usefixtures("yt_dlp_modules")
def test_cache_works_without_the_long_lived_solver(
    solver: SimpleNamespace, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A yt-dlp that the long-lived solver does not fit still caches its players."""
    with (
        patch.dict("sys.modules", {CHALLENGE_PROVIDER_MODULE: None}),
        caplog.at_level(logging.DEBUG, logger="music_assistant"),
    ):
        assert prepare_player_cache(str(tmp_path)) is not None
        assert prepare_player_cache(str(tmp_path)) is not None

    assert solver._ENABLE_PREPROCESSED_PLAYER_CACHE is True
    assert len(caplog.records) == 1


@pytest.mark.usefixtures("yt_dlp_modules")
def test_rotation_keeps_the_newest_players(tmp_path: Path) -> None:
    """Only the newest preprocessed players stay."""
    section_dir = tmp_path / PLAYER_CACHE_DIR / CURRENT_VERSION_DIR / CACHE_SECTION
    # the names sort the other way around, so only the age can decide
    players = [
        _store_player(section_dir, f"player{99 - age}", modified_at=1000 - age)
        for age in range(MAX_CACHED_PLAYERS + 3)
    ]

    prepare_player_cache(str(tmp_path))

    assert set(section_dir.iterdir()) == set(players[:MAX_CACHED_PLAYERS])


@pytest.mark.usefixtures("yt_dlp_modules")
def test_removes_other_versions_and_nothing_else(tmp_path: Path) -> None:
    """Directories of other versions go, everything that is not one of them stays."""
    root = tmp_path / PLAYER_CACHE_DIR
    old_ytdlp = _store_player(root / "yt-dlp-2026.11.01_ejs-0.9.0" / CACHE_SECTION, "player", 1)
    old_ejs = _store_player(root / "yt-dlp-2026.12.12_ejs-0.8.0" / CACHE_SECTION, "player", 1)
    current = _store_player(root / CURRENT_VERSION_DIR / CACHE_SECTION, "player", 1)
    sigfuncs = _store_player(root / CURRENT_VERSION_DIR / "youtube-sigfuncs", "spec", 1)
    unrelated_dir = _store_player(root / "something-else", "file", 1)
    unrelated_file = _store_player(root, "yt-dlp-notes", 1)
    outside = _store_player(tmp_path / "yt-dlp-2026.11.01_ejs-0.9.0", "player", 1)

    prepare_player_cache(str(tmp_path))

    assert not old_ytdlp.parent.parent.exists()
    assert not old_ejs.parent.parent.exists()
    for kept in (current, sigfuncs, unrelated_dir, unrelated_file, outside):
        assert kept.is_file()


@pytest.mark.usefixtures("yt_dlp_modules")
def test_tolerates_players_deleted_by_another_lookup(tmp_path: Path) -> None:
    """A player that vanishes while it is inspected or deleted does not fail the lookup."""
    section_dir = tmp_path / PLAYER_CACHE_DIR / CURRENT_VERSION_DIR / CACHE_SECTION
    players = [
        _store_player(section_dir, f"player{age}", modified_at=1000 - age)
        for age in range(MAX_CACHED_PLAYERS + 2)
    ]
    real_stat = Path.stat
    real_unlink = Path.unlink

    def _stat(path: Path, **kwargs: Any) -> os.stat_result:
        if path == players[0]:
            real_unlink(path, missing_ok=True)
        return real_stat(path, **kwargs)

    def _unlink(path: Path, missing_ok: bool = False) -> None:
        real_unlink(path, missing_ok=True)
        real_unlink(path, missing_ok=missing_ok)

    with patch.object(Path, "stat", _stat), patch.object(Path, "unlink", _unlink):
        assert prepare_player_cache(str(tmp_path)) is not None

    assert set(section_dir.iterdir()) == set(players[1 : MAX_CACHED_PLAYERS + 1])
