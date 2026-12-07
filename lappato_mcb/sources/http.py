# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/http.py
# ║ FUNCTION  Minimal blocking HTTP client (standard library urllib) shared by
# ║           the source adapters: User-Agent, timeout and the polite-pool
# ║           contact parameter all come from the [http] settings.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from ..foundation.settings import HttpSettings
from ..foundation.version import __version__


class HttpClient:
    """Blocking GET requests with the configured identity and timeout.

    Args:
        settings: The ``[http]`` section.
    """

    def __init__(self, settings: HttpSettings):
        self._settings = settings
        agent = settings.user_agent.format(version=__version__)
        self.user_agent = f"{agent} (mailto:{settings.mailto})" if settings.mailto else agent

    @property
    def mailto(self) -> str:
        """Contact e-mail for polite pools, or an empty string."""
        return self._settings.mailto

    def get(self, url: str, params: Mapping[str, Any] | None = None) -> bytes:
        """Fetch ``url`` with ``params`` URL-encoded; return the body bytes.

        Raises:
            urllib.error.URLError: Network failure or HTTP error status.
            TimeoutError: No answer within ``http.timeout_s``.
        """
        full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        request = urllib.request.Request(full, headers={"User-Agent": self.user_agent})
        with urllib.request.urlopen(request, timeout=self._settings.timeout_s) as response:
            return response.read()

    def get_json(self, url: str, params: Mapping[str, Any] | None = None) -> Any:
        """Fetch ``url`` and decode the body as JSON."""
        return json.loads(self.get(url, params).decode("utf-8", errors="replace"))


__all__ = ["HttpClient"]
