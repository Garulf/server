"""
Long-lived process that solves the JavaScript challenges of YouTube stream URLs.

yt-dlp starts a new Deno process for every lookup and loads the whole player script into it to
solve a few short challenges. Here one process keeps the loaded players, for the whole server.
"""

import json
import logging
import subprocess
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from music_assistant.constants import MASS_LOGGER_NAME

LOGGER = logging.getLogger(f"{MASS_LOGGER_NAME}.ytmusic")

SOLVER_SCRIPT = Path(__file__).with_name("challenge_solver.js")
# loading a player takes a few seconds on a slow or busy host
ANSWER_TIMEOUT = 20.0
# no permissions are granted, as the script it runs comes from YouTube
DENO_OPTIONS = (
    "--no-prompt",
    "--no-remote",
    "--no-npm",
    "--no-config",
    "--no-lock",
    "--no-code-cache",
    "--v8-flags=--max-old-space-size=512",
)


class ChallengeSolverError(Exception):
    """The solver process could not answer."""


class ChallengeSolver:
    """Solve challenges in one Deno process that keeps the players it loaded."""

    def __init__(self) -> None:
        """Initialize the solver, its process starts with the first request."""
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None

    def solve(
        self,
        deno_path: str,
        player_url: str,
        challenges: list[dict[str, Any]],
        get_player_code: Callable[[], str | None],
    ) -> list[dict[str, Any]] | None:
        """
        Return a result for each group of challenges, or None without the code of the player.

        Blocks until the answer is in, so call it from a thread.

        :param deno_path: The Deno executable.
        :param player_url: The player the challenges belong to.
        :param challenges: Groups of a challenge type ("type") and its challenges ("values").
        :param get_player_code: Returns the preprocessed player if it is available. Only called
            when the process has not loaded this player yet.
        :raises ChallengeSolverError: When the process fails or takes too long.
        """
        request: dict[str, Any] = {"player_url": player_url, "challenges": challenges}
        with self._lock:
            answer = self._ask(deno_path, request)
            if answer.get("player_missing"):
                if not (player_code := get_player_code()):
                    return None
                answer = self._ask(deno_path, request | {"player_code": player_code})
        results: list[dict[str, Any]] | None = answer.get("results")
        if results is None or len(results) != len(challenges):
            raise ChallengeSolverError(answer.get("error") or "Unexpected answer")
        return results

    def stop(self) -> None:
        """Stop the process, the next request starts a new one."""
        with self._lock:
            self._stop_process()

    def _ask(self, deno_path: str, request: dict[str, Any]) -> dict[str, Any]:
        """Send one request and return its answer."""
        process = self._get_process(deno_path)
        assert process.stdin is not None  # for type checking
        assert process.stdout is not None  # for type checking
        # killing the process ends a read that would otherwise block forever
        watchdog = threading.Timer(ANSWER_TIMEOUT, process.kill)
        watchdog.start()
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            answer: dict[str, Any] = json.loads(process.stdout.readline())
        except (OSError, ValueError) as err:
            self._stop_process()
            raise ChallengeSolverError(f"The solver process stopped answering: {err}") from err
        finally:
            watchdog.cancel()
        return answer

    def _get_process(self, deno_path: str) -> subprocess.Popen[str]:
        """Return the running process, or start one."""
        if self._process is not None and self._process.poll() is None:
            return self._process
        self._stop_process()
        try:
            self._process = subprocess.Popen(  # noqa: S603
                [deno_path, "run", *DENO_OPTIONS, str(SOLVER_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
            )
        except OSError as err:
            raise ChallengeSolverError(f"The solver process did not start: {err}") from err
        LOGGER.debug("Started the YouTube challenge solver (pid %s)", self._process.pid)
        return self._process

    def _stop_process(self) -> None:
        """Kill the process if there is one."""
        if (process := self._process) is None:
            return
        self._process = None
        process.kill()
        # closing stdin flushes what the process never read
        with suppress(OSError):
            process.communicate()


CHALLENGE_SOLVER = ChallengeSolver()
