"""
Disk cache for the YouTube player scripts that yt-dlp preprocessed.

Parsing the player script takes most of a stream lookup. yt-dlp can keep the parsed result, but
ships that switched off because it never deletes the (large) files, so that is done here.
"""

import importlib
import logging
import shutil
from contextlib import suppress
from functools import cache
from pathlib import Path

from music_assistant.constants import MASS_LOGGER_NAME

LOGGER = logging.getLogger(f"{MASS_LOGGER_NAME}.ytmusic")

EJS_MODULE = "yt_dlp.extractor.youtube.jsc._builtin.ejs"
CHALLENGE_PROVIDER_MODULE = "music_assistant.providers.ytmusic.challenge_provider"
PLAYER_CACHE_DIR = "ytmusic_players"
VERSION_DIR_PREFIX = "yt-dlp-"
# about 4 MB each: the stable and fast profiles use different player variants, and YouTube
# serves the previous player next to the current one while it rolls out an update
MAX_CACHED_PLAYERS = 6


def prepare_player_cache(cache_path: str) -> Path | None:
    """
    Let yt-dlp cache preprocessed players and return the directory to use as its cachedir.

    Does blocking I/O, so call it from a thread. Returns None if the installed yt-dlp does not
    support this, in which case its options should stay as they are.

    :param cache_path: The cache directory of the server.
    """
    try:
        solver = importlib.import_module(EJS_MODULE).EJSBaseJCP
        supported = hasattr(solver, "_ENABLE_PREPROCESSED_PLAYER_CACHE")
        section: str = solver._CACHE_SECTION
        version_dir = _loaded_version_dir()
    except (ImportError, AttributeError) as err:
        LOGGER.debug("yt-dlp has no usable cache for preprocessed players: %s", err)
        return None
    if not supported:
        LOGGER.debug("yt-dlp has no option to cache preprocessed players")
        return None
    root = Path(cache_path) / PLAYER_CACHE_DIR
    _remove_other_versions(root, version_dir)
    _keep_newest_files(root / version_dir / section, MAX_CACHED_PLAYERS)
    solver._ENABLE_PREPROCESSED_PLAYER_CACHE = True
    _use_loaded_players()
    return root / version_dir


@cache
def _use_loaded_players() -> None:
    """Let yt-dlp solve its challenges with the long-lived solver, if it still fits."""
    try:
        importlib.import_module(CHALLENGE_PROVIDER_MODULE)
    except (ImportError, AttributeError, TypeError, AssertionError) as err:
        # registering relies on private classes, and yt-dlp works without it
        LOGGER.debug("yt-dlp can not use the long-lived challenge solver: %s", err)


def _loaded_version_dir() -> str:
    """Return the directory name for the yt-dlp and yt-dlp-ejs versions loaded in this process."""
    # an upgrade only applies after a restart, so the installed version can be a newer one
    ytdlp_version = importlib.import_module("yt_dlp.version").__version__
    ejs_version = importlib.import_module("yt_dlp_ejs").version
    return f"{VERSION_DIR_PREFIX}{ytdlp_version}_ejs-{ejs_version}"


def _remove_other_versions(root: Path, current: str) -> None:
    """Remove the directories that belong to other versions."""
    for path in _list_directory(root):
        if path.name != current and path.name.startswith(VERSION_DIR_PREFIX) and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _keep_newest_files(directory: Path, keep: int) -> None:
    """Delete all but the most recently written files, other lookups may do the same meanwhile."""
    modified_at: dict[Path, int] = {}
    for path in _list_directory(directory):
        with suppress(OSError):
            modified_at[path] = path.stat().st_mtime_ns
    for path in sorted(modified_at, key=modified_at.__getitem__, reverse=True)[keep:]:
        with suppress(OSError):
            path.unlink()


def _list_directory(directory: Path) -> list[Path]:
    """Return the entries of a directory, or none if it can't be read."""
    try:
        return list(directory.iterdir())
    except OSError:
        return []
