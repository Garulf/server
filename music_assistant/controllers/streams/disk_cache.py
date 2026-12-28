"""Shared cache for encoded HTTP tracks, before decoding or player processing."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import ClientTimeout
from music_assistant_models.enums import MediaType, StreamType
from music_assistant_models.errors import AudioError
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.controllers.streams.track_store import Entry, Limits, TrackKey, TrackStore
from music_assistant.helpers.aiohttp_client import encoded_request_url
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from typing import BinaryIO

    from aiohttp import ClientResponse
    from music_assistant_models.config_entries import CoreConfig

    from music_assistant import MusicAssistant

LOGGER = logging.getLogger(__name__)
DEFAULT_CACHE_HOURS = 30 * 24
MIB = 1024**2
CHUNK_SIZE = 128 * 1024


@dataclass
class CachedInput:
    """An open track that FFmpeg can seek through even after eviction."""

    file: BinaryIO


class AudioDiskCache:
    """Manage the server-wide budget and each provider's share of it."""

    def __init__(self, mass: MusicAssistant) -> None:
        """Initialize a disabled cache."""
        self.mass = mass
        self.store: TrackStore | None = None
        self.enabled = False
        self.default_size = 1024
        self.default_age = DEFAULT_CACHE_HOURS

    async def setup(self, config: CoreConfig) -> None:
        """Restore the disk index and apply the global settings."""
        self.enabled = False
        root = Path(self.mass.cache_path) / "encoded_tracks"
        capacity = cast("int", config.get_value("disk_cache_total_mb", 10240)) * MIB
        self.default_size = cast("int", config.get_value("disk_cache_default_mb", 1024))
        self.default_age = cast(
            "int", config.get_value("disk_cache_default_hours", DEFAULT_CACHE_HOURS)
        )
        enabled = config.get_value("disk_cache_enabled", False) is True
        if not enabled and not await asyncio.to_thread(root.exists):
            return
        try:
            if self.store:
                await asyncio.to_thread(self.store.resize, capacity)
            else:
                store = TrackStore(root, capacity)
                await asyncio.to_thread(store.load)
                self.store = store
        except OSError as err:
            LOGGER.warning("Audio disk cache unavailable: %s", err)
            return
        self.enabled = enabled

    async def usage(self, instance: str, *, clear: bool = False) -> int:
        """Return bytes used and reserved by a provider, optionally clearing them."""
        if not self.store:
            return 0
        return await asyncio.to_thread(self.store.usage, instance, clear=clear)

    async def lookup(self, provider: MusicProvider, item_id: str) -> StreamDetails | None:
        """Skip URL resolution only for providers that need no fresh playback data."""
        if not self.store or not (limits := self._limits(provider)):
            return None
        key = TrackKey.create(provider.instance_id, provider.account_id, item_id)
        try:
            entry = await asyncio.to_thread(self.store.lookup, key, limits)
        except OSError as err:
            LOGGER.debug("Cache lookup failed: %s", err)
            return None
        if entry is None:
            return None
        return StreamDetails(
            provider=provider.instance_id,
            item_id=item_id,
            audio_format=replace(entry.audio_format),
            duration=entry.duration,
            size=entry.size,
            stream_type=StreamType.HTTP,
            data=key,
            can_seek=True,
            allow_seek=True,
        )

    async def resolve(
        self, details: StreamDetails, seek_position: int
    ) -> CachedInput | AsyncGenerator[bytes] | None:
        """Open cached bytes or stream a single HTTP response through the cache."""
        if not self.enabled and not isinstance(details.data, TrackKey):
            return None
        provider = self.mass.get_provider(details.provider, return_unavailable=True)
        if not isinstance(provider, MusicProvider) or not provider.available:
            if isinstance(details.data, TrackKey):
                raise AudioError("Cached track provider is unavailable")
            return None
        limits = self._limits(provider)
        if not limits and not isinstance(details.data, TrackKey):
            return None
        item = details.item_id
        if not provider.reuse_cached_track_details:
            item = f"{item}:{details.audio_format.to_dict()}"
        key = TrackKey.create(provider.instance_id, provider.account_id, item)
        store = self.store
        if isinstance(details.data, TrackKey):
            if details.data != key:
                raise AudioError("Cached track account changed")
        elif not self._eligible(details):
            return None
        if limits and store:
            try:
                if source := await asyncio.to_thread(store.open_track, key, limits):
                    return CachedInput(source)
            except OSError as err:
                LOGGER.debug("Cache read failed: %s", err)
        if isinstance(details.data, TrackKey):
            # A preload can outlive the entry it found. Resolve again only at playback.
            fresh = await provider.get_stream_details(details.item_id, details.media_type)
            details.path = fresh.path
            details.data = fresh.data
            details.audio_format = fresh.audio_format
            details.size = fresh.size
            details.created_at = fresh.created_at
            details.expiration = fresh.expiration
            details.is_realtime = fresh.is_realtime
        if not limits or not store or seek_position or not self._eligible(details):
            return None
        return self._stream(store, key, limits, details)

    def can_prefetch(self, details: StreamDetails) -> bool:
        """Use spare capacity for an uncached track that will play from the start."""
        if (
            not self.enabled
            or not self.store
            or details.seek_position
            or not self._eligible(details)
        ):
            return False
        provider = self.mass.get_provider(details.provider, return_unavailable=True)
        return (
            isinstance(provider, MusicProvider)
            and provider.available
            and provider.config.get_value("provider_disk_cache") is True
            and provider.config.get_value("disk_cache_prefetch") is True
            and provider.has_available_stream_slot
        )

    def _limits(self, provider: MusicProvider) -> Limits | None:
        if not self.enabled or provider.config.get_value("provider_disk_cache") is not True:
            return None
        size = cast("int", provider.config.get_value("disk_cache_mb", 0)) or self.default_size
        hours = cast("int", provider.config.get_value("disk_cache_hours", -1))
        return Limits(size * MIB, (self.default_age if hours < 0 else hours) * 3600)

    @staticmethod
    def _eligible(details: StreamDetails) -> bool:
        return (
            details.media_type == MediaType.TRACK
            and details.stream_type == StreamType.HTTP
            and isinstance(details.path, str)
            and details.path.startswith(("https://", "http://"))
            and not details.extra_input_args
            and not details.decryption_key
            and not details.decoded_audio_format
            and not details.audio_format.content_type.is_pcm()
            and details.verify_ssl
        )

    async def _request(self, url: str) -> ClientResponse:
        timeout = ClientTimeout(total=None, sock_connect=15, sock_read=60)
        headers = {"Accept-Encoding": "identity"}
        # YouTube limits a request without a Range header to about twice the playback speed.
        response = await self.mass.http_session.get(
            encoded_request_url(url), timeout=timeout, headers=headers | {"Range": "bytes=0-"}
        )
        if response.status != 416:
            return response
        response.release()
        return await self.mass.http_session.get(
            encoded_request_url(url), timeout=timeout, headers=headers
        )

    @staticmethod
    def _has_complete_file(response: ClientResponse) -> bool:
        if not (size := response.content_length):
            return False
        if response.status == 206:
            content_range = response.headers.get("Content-Range", "")
            return content_range.lower() == f"bytes 0-{size - 1}/{size}"
        return response.status == 200

    async def _stream(
        self, store: TrackStore, key: TrackKey, limits: Limits, details: StreamDetails
    ) -> AsyncGenerator[bytes]:
        assert isinstance(details.path, str)
        async with await self._request(details.path) as response:
            if response.status >= 400:
                raise AudioError(f"Audio server returned HTTP {response.status}")
            entry = Entry(
                response.content_length or 0, time.time(), details.audio_format, details.duration
            )
            complete = False
            writing = False
            try:
                if (
                    self._has_complete_file(response)
                    and not response.content_type.startswith(("text/", "application/json"))
                    and not response.headers.get("Content-Encoding")
                ):
                    try:
                        writing = await asyncio.to_thread(store.reserve, key, entry, limits)
                    except OSError as err:
                        LOGGER.debug("Cannot create cache file: %s", err)
                async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                    if writing:
                        try:
                            writing = await asyncio.to_thread(store.append, key, entry, chunk)
                        except OSError as err:
                            LOGGER.debug("Cache write failed: %s", err)
                            writing = False
                    yield chunk
                complete = writing
            finally:
                try:
                    await asyncio.to_thread(store.finish, key, entry, complete)
                except OSError as err:
                    LOGGER.debug("Cannot finalize cache file: %s", err)
