"""Tests for persistent encoded playback and provider-specific budgets."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from music_assistant_models.config_entries import ConfigActionResult
from music_assistant_models.enums import ContentType, StreamType
from music_assistant_models.media_items import AudioFormat, ProviderMapping, Track
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.controllers.config.providers import ProviderConfigMixin
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.disk_cache import AudioDiskCache, CachedInput
from music_assistant.controllers.streams.track_store import Entry, Limits, TrackKey, TrackStore
from music_assistant.helpers.process import check_output
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from pathlib import Path

    from music_assistant.controllers.streams.controller import StreamsController

INSTANCE = "ytmusic--abc"
FORMAT = AudioFormat(content_type=ContentType.M4A, sample_rate=48000)
BODY = b"encoded" * 40000
UNLIMITED = Limits(10, 0)


def _write(store: TrackStore, key: TrackKey, age: int = 0) -> None:
    entry = Entry(5, time.time() - age, FORMAT, 10)
    assert store.reserve(key, entry, UNLIMITED)
    assert store.append(key, entry, b"audio")
    store.finish(key, entry, True)


def test_restart_expiration_and_isolation(tmp_path: Path) -> None:
    """An unlimited track survives restarts, but never crosses accounts or providers."""
    store = TrackStore(tmp_path, 20)
    key = TrackKey.create(INSTANCE, "alice", "track")
    _write(store, key, 365 * 86400)
    restored = TrackStore(tmp_path, 20)
    restored.load()
    entry = restored.lookup(key, UNLIMITED)
    assert entry is not None
    assert entry.audio_format == FORMAT
    assert not restored.lookup(TrackKey.create(INSTANCE, "bob", "track"), UNLIMITED)
    assert not restored.lookup(TrackKey.create("second", "alice", "track"), UNLIMITED)
    assert not restored.lookup(key, Limits(10, 86400))
    assert not list(tmp_path.iterdir())


def test_lru_and_pinned_readers(tmp_path: Path) -> None:
    """Apply both caps without interrupting an open reader."""
    store = TrackStore(tmp_path, 15)
    first, second, third = (TrackKey.create(INSTANCE, None, str(i)) for i in range(3))
    _write(store, first)
    _write(store, second)
    reader = store.open_track(first, UNLIMITED)
    assert reader
    with reader:
        _write(store, third)
        assert store.lookup(second, UNLIMITED) is None
        assert store.usage(INSTANCE) == 10
        _write(store, TrackKey.create("other", None, "1"))
        _write(store, TrackKey.create("other", None, "2"))
        assert store.lookup(first, UNLIMITED) is None
        assert reader.read() == b"audio"
    assert store.usage(INSTANCE, clear=True) == 5
    assert store.usage("other") == 10


def test_reservations_and_truncated_files(tmp_path: Path) -> None:
    """Skip competing and oversized writes, and discard truncated or cleared entries."""
    store = TrackStore(tmp_path, 10)
    key = TrackKey.create(INSTANCE, None, "item")
    other = TrackKey.create(INSTANCE, None, "other")
    entry = Entry(6, time.time(), FORMAT, 3)
    assert not store.reserve(key, entry, Limits(5, 0))
    assert store.reserve(key, entry, UNLIMITED)
    assert not store.reserve(key, entry, UNLIMITED)
    assert not store.reserve(other, entry, UNLIMITED)
    assert not store.append(key, entry, b"too long")
    store.finish(key, entry, True)
    assert not store.lookup(key, UNLIMITED)
    assert store.reserve(key, entry, UNLIMITED)
    store.usage(INSTANCE, clear=True)
    assert not store.append(key, entry, b"stream")
    store.finish(key, entry, True)
    assert not list(tmp_path.iterdir())


@dataclass
class AudioServer:
    """How the local audio server answers, and the Range header of each request it got."""

    status: int = 200
    content_range: str | None = None
    rejects_range: bool = False
    requested_ranges: list[str | None] = field(default_factory=list)


@pytest.fixture
def audio_server() -> AudioServer:
    """Provide an audio server that ignores the Range header."""
    return AudioServer()


@pytest.fixture
async def playback(
    tmp_path: Path, audio_server: AudioServer
) -> AsyncGenerator[tuple[MagicMock, MagicMock, StreamDetails]]:
    """Provide a local encoded response and an enabled provider."""

    async def handler(request: web.Request) -> web.Response:
        assert "signed=%2F" in request.raw_path
        requested_range = request.headers.get("Range")
        audio_server.requested_ranges.append(requested_range)
        if audio_server.rejects_range and requested_range:
            return web.Response(status=416)
        response = web.Response(status=audio_server.status, body=BODY, content_type="audio/mp4")
        if audio_server.content_range is not None:
            response.headers["Content-Range"] = audio_server.content_range
        return response

    app = web.Application()
    app.router.add_get("/audio", handler)
    async with TestServer(app) as server, ClientSession() as session:
        mass = MagicMock(cache_path=str(tmp_path), http_session=session)
        provider = MagicMock(spec=MusicProvider, instance_id=INSTANCE, account_id="account")
        provider.available = True
        provider.reuse_cached_track_details = True
        provider.config = MagicMock()
        provider.config.get_value.side_effect = {"provider_disk_cache": True}.get
        mass.get_provider.return_value = provider
        details = StreamDetails(
            provider=INSTANCE,
            item_id="video",
            audio_format=FORMAT,
            stream_type=StreamType.HTTP,
            path=f"{server.make_url('/audio')}?signed=%2F",
            duration=10,
        )
        provider.get_stream_details = AsyncMock(return_value=details)
        config = MagicMock()
        config.get_value.side_effect = {"disk_cache_enabled": True}.get
        cache = mass.streams.disk_cache = AudioDiskCache(mass)
        await cache.setup(config)
        yield mass, provider, details


async def _play(cache: AudioDiskCache, details: StreamDetails) -> None:
    source = await cache.resolve(details, 0)
    assert isinstance(source, AsyncGenerator)
    result = bytearray()
    async for chunk in source:
        result.extend(chunk)
    assert result == BODY


async def _assert_replays_from_disk(cache: AudioDiskCache, details: StreamDetails) -> None:
    source = await cache.resolve(details, 0)
    assert isinstance(source, CachedInput)
    with source.file:
        assert await asyncio.to_thread(source.file.read) == BODY


async def test_full_response_to_a_range_request_is_stored(
    playback: tuple[MagicMock, MagicMock, StreamDetails], audio_server: AudioServer
) -> None:
    """Store a response that ignores the requested range."""
    mass, _, details = playback
    cache = mass.streams.disk_cache
    await _play(cache, details)
    assert audio_server.requested_ranges == ["bytes=0-"]
    await _assert_replays_from_disk(cache, details)


async def test_partial_response_with_the_complete_file_is_stored(
    playback: tuple[MagicMock, MagicMock, StreamDetails], audio_server: AudioServer
) -> None:
    """Store a partial response whose range spans the whole file."""
    mass, _, details = playback
    cache = mass.streams.disk_cache
    audio_server.status = 206
    audio_server.content_range = f"bytes 0-{len(BODY) - 1}/{len(BODY)}"
    await _play(cache, details)
    await _assert_replays_from_disk(cache, details)
    assert audio_server.requested_ranges == ["bytes=0-"]


@pytest.mark.parametrize(
    "content_range",
    [
        pytest.param(f"bytes 0-{len(BODY) - 1}/{len(BODY) + 1}", id="ends early"),
        pytest.param(f"bytes 1-{len(BODY)}/{len(BODY) + 1}", id="starts late"),
        pytest.param(f"bytes 0-{len(BODY)}/{len(BODY) + 1}", id="differs from content length"),
        pytest.param(f"bytes 0-{len(BODY) - 1}/*", id="unknown total"),
        pytest.param(f"bytes */{len(BODY)}", id="unknown range"),
        pytest.param(f"bytes 0-{len(BODY) - 1}/{'9' * 5000}", id="oversized total"),
        pytest.param("bytes 0-x/y", id="not numeric"),
        pytest.param("", id="empty"),
        pytest.param(None, id="missing"),
    ],
)
async def test_partial_response_without_the_complete_file_only_plays(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
    audio_server: AudioServer,
    content_range: str | None,
) -> None:
    """Play a partial response that is not provably complete without storing it."""
    mass, _, details = playback
    cache = mass.streams.disk_cache
    audio_server.status = 206
    audio_server.content_range = content_range
    await _play(cache, details)
    assert await cache.usage(INSTANCE) == 0


async def test_rejected_range_is_requested_again_without_it(
    playback: tuple[MagicMock, MagicMock, StreamDetails], audio_server: AudioServer
) -> None:
    """Play and store a track of a server that refuses range requests."""
    mass, _, details = playback
    cache = mass.streams.disk_cache
    audio_server.rejects_range = True
    await _play(cache, details)
    assert audio_server.requested_ranges == ["bytes=0-", None]
    await _assert_replays_from_disk(cache, details)


async def test_repeat_skips_resolution_and_supports_seek(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """The source selector finds a track before asking YouTube for a signed URL."""
    mass, provider, details = playback
    cache = mass.streams.disk_cache
    audio = StreamsAudio(mass)
    await _play(cache, details)
    mapping = ProviderMapping(
        item_id="video", provider_domain="ytmusic", provider_instance=INSTANCE
    )
    track = Track(item_id="video", provider=INSTANCE, name="track", provider_mappings={mapping})
    hit = await audio._source_selection.request_streamdetails([(mapping, provider)], track)
    assert hit is not None
    assert hit.path is None
    provider.get_stream_details.assert_not_awaited()
    source, seek, _ = await audio._resolve_media_stream_source(hit, 3, [])
    assert isinstance(source, CachedInput)
    with source.file:
        assert seek == 3
        assert await asyncio.to_thread(source.file.read) == BODY
    await cache.usage(INSTANCE, clear=True)
    source, seek, _ = await audio._resolve_media_stream_source(hit, 3, [])
    assert source == details.path
    assert seek == 3
    provider.get_stream_details.assert_awaited_once()


async def test_disabled_bypass_and_reporting(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """Preserve reporting data, skip unsupported sources and honor both switches."""
    mass, provider, details = playback
    cache = mass.streams.disk_cache
    assert await cache.resolve(details, 3) is None
    details.extra_input_args = ["-headers", "X-Example: yes"]
    assert await cache.resolve(details, 0) is None
    details.extra_input_args = []
    await _play(cache, details)
    provider.reuse_cached_track_details = False
    mapping = ProviderMapping(
        item_id="video", provider_domain="ytmusic", provider_instance=INSTANCE
    )
    track = Track(item_id="video", provider=INSTANCE, name="track", provider_mappings={mapping})
    audio = StreamsAudio(mass)
    await audio._source_selection.request_streamdetails([(mapping, provider)], track)
    provider.get_stream_details.assert_awaited_once()
    provider.config.get_value.side_effect = {"provider_disk_cache": False}.get
    assert await cache.resolve(details, 0) is None
    provider.config.get_value.side_effect = {"provider_disk_cache": True}.get
    cache.enabled = False
    assert await cache.resolve(details, 0) is None


async def test_cancel_and_disk_failure(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """Closing a partial playback or losing disk space leaves no reusable bytes."""
    mass, _, details = playback
    cache = mass.streams.disk_cache
    source = await cache.resolve(details, 0)
    assert isinstance(source, AsyncGenerator)
    await anext(source)
    await source.aclose()
    assert await cache.usage(INSTANCE) == 0
    with patch.object(cache.store, "append", side_effect=OSError("disk full")):
        await _play(cache, details)
    assert await cache.usage(INSTANCE) == 0


@pytest.mark.usefixtures("ffmpeg_version_checked")
async def test_ffmpeg_cache_replay(
    playback: tuple[MagicMock, MagicMock, StreamDetails], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decode the same AAC audio from HTTP and an open cache descriptor, including a seek."""
    code, encoded = await check_output(
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=3:sample_rate=48000",
        "-c:a",
        "aac",
        "-movflags",
        "frag_keyframe+empty_moov",
        "-f",
        "mp4",
        "-",
    )
    assert code == 0
    monkeypatch.setattr(f"{__name__}.BODY", encoded)
    mass, provider, details = playback
    mass.loop = asyncio.get_running_loop()
    details.duration = 3
    details.allow_seek = True
    audio = StreamsAudio(mass)
    pcm = AudioFormat(content_type=ContentType.PCM_S16LE, sample_rate=48000, channels=2)

    async def decode(source: StreamDetails, position: int = 0) -> bytes:
        result = bytearray()
        async for chunk in audio._get_media_stream(source, pcm, position, None, 0.1):
            result.extend(chunk)
        return bytes(result)

    original = await decode(details)
    assert len(original) >= 3 * pcm.pcm_sample_size
    cache = mass.streams.disk_cache
    assert await cache.usage(INSTANCE) == len(encoded)
    hit = await cache.lookup(provider, details.item_id)
    assert hit is not None
    assert await decode(hit) == original
    seeked = await decode(hit, 2)
    assert 0.9 < len(seeked) / pcm.pcm_sample_size < 1.1


async def test_cache_settings_and_actions(
    streams_controller: StreamsController,
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """Default to one GiB, with the global switch off and YouTube selected."""
    with patch.dict("os.environ", MASS_DISK_CACHE_ENABLED="true"):
        enabled = {e.key: e.default_value for e in await streams_controller.get_config_entries()}
        assert enabled["disk_cache_enabled"] is True
    with patch.dict("os.environ", MASS_DISK_CACHE_ENABLED="false"):
        defaults = {e.key: e.default_value for e in await streams_controller.get_config_entries()}
    assert defaults["disk_cache_default_hours"] == 720
    assert defaults["disk_cache_default_mb"] == 1024
    assert defaults["disk_cache_total_mb"] == 10240
    assert defaults["disk_cache_enabled"] is False
    mass, provider, details = playback
    provider.manifest = MagicMock()
    provider.supported_features = set()
    provider.domain = "ytmusic"
    provider.is_streaming_provider = True
    controller = ProviderConfigMixin()
    controller.mass = mass
    entries = {e.key: e for e in controller._wrap_provider_config_entries(provider, ())}
    assert entries["provider_disk_cache"].default_value is True
    assert entries["disk_cache_prefetch"].default_value is True
    assert entries["disk_cache_prefetch"].depends_on == "provider_disk_cache"
    assert entries["disk_cache_mb"].default_value == 0
    assert entries["disk_cache_hours"].default_value == -1
    assert entries["disk_cache_hours"].parse_value(0) == 0
    provider.domain = "other"
    other = {e.key: e for e in controller._wrap_provider_config_entries(provider, ())}
    assert other["provider_disk_cache"].default_value is False
    assert other["disk_cache_prefetch"].default_value is False
    await _play(mass.streams.disk_cache, details)
    with patch.object(controller, "can_manage_provider", return_value=True):
        for action in ("disk_cache_usage", "disk_cache_clear"):
            result = await controller.invoke_provider_config_action(INSTANCE, action)
            assert isinstance(result, ConfigActionResult)
            assert result.translation_key == action
            assert result.translation_args == ["0.3"]
    assert await mass.streams.disk_cache.usage(INSTANCE) == 0


async def test_age_and_size_overrides(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """An explicit zero lifetime survives a shorter global policy and a reload."""
    mass, provider, details = playback
    cache = mass.streams.disk_cache
    provider.config.get_value.side_effect = {
        "provider_disk_cache": True,
        "disk_cache_hours": 0,
        "disk_cache_mb": 9,
    }.get
    await _play(cache, details)
    with patch(
        "music_assistant.controllers.streams.track_store.time.time",
        return_value=time.time() + 31 * 86400,
    ):
        assert await cache.lookup(provider, "video")
        provider.config.get_value.side_effect = {"provider_disk_cache": True}.get
        assert await cache.lookup(provider, "video") is None


async def test_each_track_expires_thirty_days_after_its_own_fetch(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """A replay refreshes eviction priority without renewing the track's lifetime."""
    mass, provider, details = playback
    cache = mass.streams.disk_cache
    start = time.time()
    day = 86400
    with patch(
        "music_assistant.controllers.streams.track_store.time.time", return_value=start
    ) as now:
        await _play(cache, details)
        now.return_value = start + day
        details.item_id = "second"
        await _play(cache, details)
        now.return_value = start + 30 * day - 1
        hit = await cache.lookup(provider, "video")
        assert hit is not None
        source = await cache.resolve(hit, 0)
        assert isinstance(source, CachedInput)
        source.file.close()
        now.return_value += 1
        assert await cache.lookup(provider, "video") is None
        assert await cache.lookup(provider, "second") is not None
        now.return_value += day
        assert await cache.lookup(provider, "second") is None


async def test_prefetch_uses_spare_capacity_for_uncached_tracks_only(
    playback: tuple[MagicMock, MagicMock, StreamDetails],
) -> None:
    """Require both cache switches, a free provider slot and a cacheable track."""
    mass, provider, details = playback
    cache = mass.streams.disk_cache
    provider.has_available_stream_slot = True
    settings = {"provider_disk_cache": True, "disk_cache_prefetch": True}
    provider.config.get_value.side_effect = settings.get
    assert cache.can_prefetch(details)
    for key in settings:
        settings[key] = False
        assert not cache.can_prefetch(details)
        settings[key] = True
    cache.enabled = False
    assert not cache.can_prefetch(details)
    cache.enabled = True
    provider.has_available_stream_slot = False
    assert not cache.can_prefetch(details)
    provider.has_available_stream_slot = True
    provider.available = False
    assert not cache.can_prefetch(details)
    provider.available = True
    details.seek_position = 5
    assert not cache.can_prefetch(details)
    details.seek_position = 0
    await _play(cache, details)
    hit = await cache.lookup(provider, details.item_id)
    assert hit is not None
    assert not cache.can_prefetch(hit)
    details.stream_type = StreamType.HLS
    assert not cache.can_prefetch(details)
