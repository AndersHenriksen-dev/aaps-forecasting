"""Read-only client for the Nightscout v3 API.

This is a class because it holds a network session and a short-lived token that it renews: state that belongs
together. Everything it returns is plain JSON documents, which `aapsml.lib.data.tables` turns into typed tables.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from aapsml.lib.shared.config import config_for

# A Nightscout document is free-form JSON from the uploader; it is only given structure in aapsml.lib.data.tables.
Document = dict[str, Any]


class ClientSettings(BaseModel):
    """How patiently to talk to the server."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timeout_s: float = Field(gt=0)
    retries: int = Field(ge=1)
    renew_token_before_s: float = Field(ge=0)


SETTINGS = config_for(__name__, ClientSettings)


class NightscoutClient:
    """Authenticated, retrying access to one Nightscout site."""

    def __init__(self, url: str, token: str) -> None:
        """Prepare a session; the access token is exchanged for a JWT on first use."""
        self.url = url.rstrip("/")
        self.token = token
        self.session = requests.Session()
        self._jwt: str | None = None
        self._jwt_expires = 0.0

    def _auth_header(self) -> dict[str, str]:
        if self._jwt is None or time.time() > self._jwt_expires - SETTINGS.renew_token_before_s:
            response = self.session.get(
                f"{self.url}/api/v2/authorization/request/{self.token}",
                timeout=SETTINGS.timeout_s,
            )
            response.raise_for_status()
            body = response.json()
            self._jwt, self._jwt_expires = str(body["token"]), float(body["exp"])
        return {"Authorization": f"Bearer {self._jwt}"}

    def get(self, path: str, params: dict[str, str | int] | None = None) -> Document:
        """GET a JSON document, renewing the token once on 401 and backing off on network errors."""
        for attempt in range(SETTINGS.retries):
            try:
                response = self.session.get(
                    f"{self.url}{path}",
                    params=params,
                    headers=self._auth_header(),
                    timeout=SETTINGS.timeout_s,
                )
                if response.status_code == 401 and attempt == 0:
                    self._jwt = None  # revoked or expired early: authenticate again once
                    continue
                response.raise_for_status()
                body: Document = response.json()
                return body
            except (requests.ConnectionError, requests.Timeout):
                if attempt == SETTINGS.retries - 1:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError(f"GET {path} failed after {SETTINGS.retries} attempts")

    def iter_modified_since(self, collection: str, since_ms: int, page_size: int) -> Iterator[list[Document]]:
        """Yield pages of documents ordered by server modification time.

        Paging on srvModified rather than on the record date means documents the uploader backfills out of
        chronological order are still picked up. The cursor uses $gte, so documents that share the boundary's
        srvModified are repeated rather than skipped; callers deduplicate on `identifier`.
        """
        cursor = since_ms
        seen_at_cursor: set[str] = set()
        while True:
            body = self.get(
                f"/api/v3/{collection}",
                {"limit": page_size, "sort": "srvModified", "srvModified$gte": cursor},
            )
            docs = [d for d in body.get("result", []) if d.get("identifier") not in seen_at_cursor]
            if not docs:
                return
            yield docs
            last = max(int(d["srvModified"]) for d in docs)
            at_last = {str(d["identifier"]) for d in docs if d["srvModified"] == last}
            seen_at_cursor = (seen_at_cursor | at_last) if last == cursor else at_last
            cursor = last


def client_from_env() -> NightscoutClient:
    """Build a client from NIGHTSCOUT_URL and NIGHTSCOUT_TOKEN in .env or the environment."""
    load_dotenv()
    url = os.environ.get("NIGHTSCOUT_URL", "").strip()
    token = os.environ.get("NIGHTSCOUT_TOKEN", "").strip()
    if not url or not token:
        raise SystemExit("Set NIGHTSCOUT_URL and NIGHTSCOUT_TOKEN in .env (see .env.example).")
    return NightscoutClient(url, token)
