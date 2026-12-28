"""Test the long-lived solver for YouTube's JavaScript challenges."""

import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from music_assistant.providers.ytmusic import challenge_solver
from music_assistant.providers.ytmusic.challenge_solver import ChallengeSolver, ChallengeSolverError

PLAYER = """
console.log("noise on stdout");
_result.n = (value) => value.split("").reverse().join("");
_result.sig = (value) => { if (value === "bad") throw new Error("broken"); return value + "!"; };
"""
N_CHALLENGE = {"type": "n", "values": ["abc", "xyz"]}
N_RESULT = {"solutions": {"abc": "cba", "xyz": "zyx"}}


@pytest.fixture
def deno() -> str:
    """Return the Deno executable that ships with the provider's requirements."""
    path = shutil.which("deno", path=str(Path(sys.executable).parent)) or shutil.which("deno")
    if path is None:
        pytest.skip("Deno is not installed")
    return path


@pytest.fixture
def solver() -> Iterator[ChallengeSolver]:
    """Return a solver that is stopped after the test."""
    solver = ChallengeSolver()
    yield solver
    solver.stop()


def test_loads_a_player_once(deno: str, solver: ChallengeSolver) -> None:
    """Later lookups reuse the process and the player it loaded."""
    get_player_code = MagicMock(return_value=PLAYER)

    assert solver.solve(deno, "player", [N_CHALLENGE], get_player_code) == [N_RESULT]
    first_process = solver._process
    assert solver.solve(deno, "player", [N_CHALLENGE], get_player_code) == [N_RESULT]

    assert solver._process is first_process
    get_player_code.assert_called_once_with()


def test_failing_challenge_keeps_the_other_results(deno: str, solver: ChallengeSolver) -> None:
    """A challenge the player can not solve is reported on its own."""
    challenges = [{"type": "sig", "values": ["bad"]}, N_CHALLENGE, {"type": "sig", "values": ["a"]}]

    results = solver.solve(deno, "player", challenges, lambda: PLAYER)

    assert results == [{"error": "Error: broken"}, N_RESULT, {"solutions": {"a": "a!"}}]


def test_unavailable_player_is_left_to_ytdlp(deno: str, solver: ChallengeSolver) -> None:
    """Without the code of the player there is no result, and it is asked for again later."""
    assert solver.solve(deno, "player", [N_CHALLENGE], lambda: None) is None
    assert solver.solve(deno, "player", [N_CHALLENGE], lambda: PLAYER) == [N_RESULT]


def test_drops_the_player_loaded_first(deno: str, solver: ChallengeSolver) -> None:
    """Only a few players stay loaded."""
    for number in range(5):
        solver.solve(deno, f"player{number}", [N_CHALLENGE], lambda: PLAYER)

    assert solver.solve(deno, "player4", [N_CHALLENGE], lambda: None) == [N_RESULT]
    assert solver.solve(deno, "player0", [N_CHALLENGE], lambda: None) is None


def test_broken_player_does_not_stop_the_process(deno: str, solver: ChallengeSolver) -> None:
    """A player that can not be loaded is an error for that player only."""
    with pytest.raises(ChallengeSolverError, match="SyntaxError"):
        solver.solve(deno, "broken", [N_CHALLENGE], lambda: "(((")

    assert solver.solve(deno, "player", [N_CHALLENGE], lambda: PLAYER) == [N_RESULT]


def test_recovers_from_a_killed_process(deno: str, solver: ChallengeSolver) -> None:
    """A process that died is replaced, and loads the player again."""
    solver.solve(deno, "player", [N_CHALLENGE], lambda: PLAYER)
    assert solver._process is not None
    solver._process.kill()
    solver._process.wait()

    assert solver.solve(deno, "player", [N_CHALLENGE], lambda: PLAYER) == [N_RESULT]


def test_hanging_player_is_killed(deno: str, solver: ChallengeSolver) -> None:
    """A player that never returns can not block the lookups after it."""
    with (
        patch.object(challenge_solver, "ANSWER_TIMEOUT", 3),
        pytest.raises(ChallengeSolverError, match="stopped answering"),
    ):
        solver.solve(deno, "hanging", [N_CHALLENGE], lambda: "for (;;) {}")

    assert solver._process is None
    assert solver.solve(deno, "player", [N_CHALLENGE], lambda: PLAYER) == [N_RESULT]


def test_player_has_no_access_to_the_host(deno: str, solver: ChallengeSolver) -> None:
    """The player runs without permissions."""
    code = '_result.n = () => Deno.readTextFileSync("/etc/hostname");'

    results = solver.solve(deno, "player", [N_CHALLENGE], lambda: code)

    assert results is not None
    assert "NotCapable" in results[0]["error"]


def test_missing_deno_is_an_error(solver: ChallengeSolver) -> None:
    """A Deno that can not be started is reported as a solver error."""
    with pytest.raises(ChallengeSolverError, match="did not start"):
        solver.solve("/nonexistent/deno", "player", [N_CHALLENGE], lambda: PLAYER)


def _provider_and_request() -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    """Return the yt-dlp provider module, a stand-in for its instance and an n request."""
    pytest.importorskip("yt_dlp.extractor.youtube.jsc._builtin.ejs")
    from yt_dlp.extractor.youtube.jsc.provider import (  # noqa: PLC0415
        JsChallengeRequest,
        JsChallengeType,
        NChallengeInput,
    )

    from music_assistant.providers.ytmusic import challenge_provider  # noqa: PLC0415

    provider = SimpleNamespace(
        runtime_info=SimpleNamespace(path="deno"), ie=MagicMock(), _CACHE_SECTION="section"
    )
    request = JsChallengeRequest(
        JsChallengeType.N, NChallengeInput(player_url="player", challenges=["abc"])
    )
    return challenge_provider, provider, request  # type: ignore[return-value]


def test_provider_reads_the_player_from_the_cache_of_ytdlp() -> None:
    """The provider answers yt-dlp and finds the player where yt-dlp stored it."""
    module, provider, request = _provider_and_request()
    with patch.object(module, "CHALLENGE_SOLVER") as solver:
        solver.solve.return_value = [{"solutions": {"abc": "cba"}}]
        (response,) = module.LoadedPlayerJCP._real_bulk_solve(provider, [request])

    assert response.request is request
    assert response.response.output.results == {"abc": "cba"}
    deno_path, player_url, challenges, get_player_code = solver.solve.call_args.args
    assert (deno_path, player_url) == ("deno", "player")
    assert challenges == [{"type": "n", "values": ["abc"]}]
    get_player_code()
    provider.ie.cache.load.assert_called_once_with("section", "player:player")


@pytest.mark.parametrize(
    ("outcome", "error"),
    [
        ({"return_value": None}, "JsChallengeProviderRejectedRequest"),
        ({"side_effect": ChallengeSolverError("gone")}, "JsChallengeProviderError"),
    ],
)
def test_provider_hands_over_to_ytdlp(outcome: dict[str, object], error: str) -> None:
    """Without an answer yt-dlp gets the error that makes it try its own provider."""
    module, provider, request = _provider_and_request()
    with (
        patch.object(module, "CHALLENGE_SOLVER", solve=MagicMock(**outcome)),
        pytest.raises(getattr(module, error)),
    ):
        list(module.LoadedPlayerJCP._real_bulk_solve(provider, [request]))
