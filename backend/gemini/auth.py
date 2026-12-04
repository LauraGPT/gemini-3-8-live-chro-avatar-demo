"""Short-lived ADC OAuth 2.0 bearer token provider for Google Cloud Gemini Enterprise Agent Platform."""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import threading

import google.auth
import google.auth.transport.requests

logger = logging.getLogger(__name__)

CLOUD_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
REFRESH_MARGIN_SECONDS = 180


class AdcTokenProvider:
    """Caches and proactively refreshes short-lived ADC OAuth2 bearer tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._creds = None
        self._detected_project: str | None = None

    def _ensure_token_sync(self) -> tuple[str, str | None]:
        with self._lock:
            if self._creds is None:
                self._creds, self._detected_project = google.auth.default(scopes=CLOUD_SCOPES)
            needs_refresh = (
                not self._creds.valid
                or self._creds.token is None
                or (
                    self._creds.expiry is not None
                    and (
                        self._creds.expiry.replace(tzinfo=None)
                        - dt.datetime.utcnow()
                    ).total_seconds()
                    < REFRESH_MARGIN_SECONDS
                )
            )
            if needs_refresh:
                self._creds.refresh(google.auth.transport.requests.Request())
                logger.info(
                    "Refreshed ADC short-lived token (expiry=%s UTC)",
                    self._creds.expiry,
                )
            return str(self._creds.token), self._detected_project

    async def get_token(self) -> str:
        token, _ = await asyncio.to_thread(self._ensure_token_sync)
        return token

    async def status(self) -> dict:
        token, proj = await asyncio.to_thread(self._ensure_token_sync)
        expiry_iso = (
            self._creds.expiry.isoformat() + "Z"
            if self._creds and self._creds.expiry
            else None
        )
        return {
            "authenticated": bool(token),
            "adc_project": proj,
            "token_expiry_utc": expiry_iso,
        }
