"""
Plugs the long-lived challenge solver into yt-dlp.

Importing this module registers it, so only import it once yt-dlp is installed. It builds on
private yt-dlp classes, so expect the import to fail after a yt-dlp upgrade.
"""

from collections import defaultdict
from collections.abc import Iterator
from functools import partial
from typing import Any

from yt_dlp.extractor.youtube.jsc._builtin.ejs import EJSBaseJCP
from yt_dlp.extractor.youtube.jsc.provider import (
    JsChallengeProviderError,
    JsChallengeProviderRejectedRequest,
    JsChallengeProviderResponse,
    JsChallengeResponse,
    JsChallengeType,
    NChallengeOutput,
    SigChallengeOutput,
    register_preference,
    register_provider,
)

from .challenge_solver import CHALLENGE_SOLVER, ChallengeSolverError

# yt-dlp gives its own Deno provider 1000 and tries the highest first
PREFERENCE = 2000


@register_provider
class LoadedPlayerJCP(EJSBaseJCP):  # type: ignore[misc]
    """
    Solve challenges with a player that is already loaded.

    It rejects a player that yt-dlp has not preprocessed yet. yt-dlp then falls back to its own
    provider, which preprocesses the player and stores it in the cache this one reads.
    """

    PROVIDER_NAME = "loaded-player"
    BUG_REPORT_LOCATION = "https://github.com/Garulf/server/issues"
    JS_RUNTIME_NAME = "deno"

    def _real_bulk_solve(self, requests: list[Any]) -> Iterator[Any]:
        """Solve the challenges, grouped by the player they belong to."""
        requests_by_player: dict[str, list[Any]] = defaultdict(list)
        for request in requests:
            requests_by_player[request.input.player_url].append(request)
        for player_url, player_requests in requests_by_player.items():
            try:
                results = CHALLENGE_SOLVER.solve(
                    self.runtime_info.path,
                    player_url,
                    [
                        {"type": request.type.value, "values": request.input.challenges}
                        for request in player_requests
                    ],
                    partial(self.ie.cache.load, self._CACHE_SECTION, f"player:{player_url}"),
                )
            except ChallengeSolverError as err:
                raise JsChallengeProviderError(str(err), expected=True) from err
            if results is None:
                raise JsChallengeProviderRejectedRequest(
                    "The player is not preprocessed yet", expected=True
                )
            for request, result in zip(player_requests, results, strict=True):
                yield _to_response(request, result)


@register_preference(LoadedPlayerJCP)  # type: ignore[untyped-decorator]
def _prefer_loaded_player(_provider: Any, _requests: list[Any]) -> int:
    return PREFERENCE


def _to_response(request: Any, result: dict[str, Any]) -> Any:
    """Convert a result of the solver to the response yt-dlp expects."""
    if error := result.get("error"):
        return JsChallengeProviderResponse(
            request, None, JsChallengeProviderError(error, expected=True)
        )
    output_type = NChallengeOutput if request.type is JsChallengeType.N else SigChallengeOutput
    return JsChallengeProviderResponse(
        request, JsChallengeResponse(request.type, output_type(result["solutions"]))
    )
