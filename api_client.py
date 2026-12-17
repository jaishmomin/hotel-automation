"""HTTP API client with rate limiting, defensive parsing, and safe POST semantics."""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any

import requests

from config import Config, VALID_ROOMS, ROOM_TYPE_RANK
from models import parse_hotel_time


logger = logging.getLogger("hotel.api")


class ApiError(Exception):
    """Base error for hotel API operations."""


class ApiRejectedError(ApiError):
    """Server explicitly rejected the request (4xx, excluding 429)."""

    def __init__(self, status_code: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.body = body

    def confirms_existing_reply(self) -> bool:
        """Only an explicit message-level acknowledgement confirms a reply."""
        detail = " ".join(self.message.casefold().split()).rstrip(".")
        return self.status_code in (400, 409) and detail in {
            "this message already has a reply", "message already has a reply",
            "message already answered", "message already replied to",
            "this message has already been answered", "this message has already been replied to",
            "already replied", "already answered", "duplicate reply",
        }


class UncertainPostOutcomeError(ApiError):
    """A mutating POST failed with timeout, connection error, or 5xx; outcome is unknown."""

    def __init__(self, endpoint: str, message: str, cause: Exception | None = None) -> None:
        super().__init__(f"Uncertain POST outcome on {endpoint}: {message}")
        self.endpoint = endpoint
        self.cause = cause


class SlidingWindowRateLimiter:
    """Thread-safe rate limiter guaranteeing requests stay strictly below 5 req/sec."""

    def __init__(self, max_per_second: float = 4.2, window_seconds: float = 1.05) -> None:
        self.max_per_second = min(4.8, max(0.5, max_per_second))
        self.window_seconds = window_seconds
        self.max_in_window = max(1, int(self.max_per_second))
        self.min_spacing = 1.0 / self.max_per_second
        self._timestamps: collections.deque[float] = collections.deque()
        self._last_request_at: float = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a request slot is available. Returns wait duration in seconds."""
        total_waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                    self._timestamps.popleft()

                wait_spacing = max(0.0, (self._last_request_at + self.min_spacing) - now)
                wait_window = 0.0
                if len(self._timestamps) >= self.max_in_window:
                    wait_window = max(0.0, (self._timestamps[0] + self.window_seconds) - now)

                wait_time = max(wait_spacing, wait_window)
                if wait_time <= 0.0005:
                    self._timestamps.append(now)
                    self._last_request_at = now
                    return total_waited

            time.sleep(wait_time)
            total_waited += wait_time


class HotelApiClient:
    """REST client for the simulated hotel API."""

    def __init__(
        self,
        config: Config,
        session: requests.Session | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.base_url = config.api_url.rstrip("/")
        self.timeout = config.request_timeout_seconds
        self._sleep = sleep_fn
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            max_per_second=config.max_requests_per_second
        )
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {config.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
        )
        self.last_hotel_time_raw: str | None = None
        self.last_hotel_time_min: int | None = None
        self.last_booking_report_time: str | None = None
        self.total_requests: int = 0
        self.total_errors: int = 0

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def _update_hotel_time(self, payload: dict[str, Any]) -> None:
        if "hotel_time" in payload and payload["hotel_time"] is not None:
            raw = str(payload["hotel_time"])
            self.last_hotel_time_raw = raw
            parsed = parse_hotel_time(payload["hotel_time"])
            if parsed is not None:
                self.last_hotel_time_min = parsed

    @staticmethod
    def _parse_retry_after(response: requests.Response, default_wait: float) -> float:
        header = response.headers.get("Retry-After")
        if header:
            try:
                return max(0.2, min(10.0, float(header)))
            except ValueError:
                pass
        return default_wait

    @staticmethod
    def _extract_error_message(response: requests.Response) -> str:
        try:
            data = response.json()
            if isinstance(data, dict):
                for key in ("error", "message", "detail", "reason"):
                    if key in data and data[key]:
                        return str(data[key])
            return str(data)
        except Exception:
            return response.text[:300] or f"HTTP {response.status_code}"

    def _get(self, path: str, params: dict[str, Any] | None = None, max_retries: int = 3) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            self.rate_limiter.acquire()
            self.total_requests += 1
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                self.total_errors += 1
                last_exc = exc
                backoff = min(4.0, 0.4 * (2 ** attempt))
                logger.warning("GET %s network error (attempt %d/%d): %s", path, attempt + 1, max_retries + 1, exc)
                if attempt < max_retries:
                    self._sleep(backoff)
                    continue
                raise ApiError(f"GET {path} failed after {max_retries + 1} attempts: {exc}") from exc

            if resp.status_code == 429:
                self.total_errors += 1
                wait = self._parse_retry_after(resp, default_wait=min(5.0, 1.0 * (attempt + 1)))
                logger.warning("GET %s hit HTTP 429; backing off %.2fs", path, wait)
                if attempt < max_retries:
                    self._sleep(wait)
                    continue
                raise ApiError(f"GET {path} rate-limited (429) repeatedly")

            if 500 <= resp.status_code < 600:
                self.total_errors += 1
                wait = min(4.0, 0.5 * (2 ** attempt))
                logger.warning("GET %s server error HTTP %d (attempt %d/%d)", path, resp.status_code, attempt + 1, max_retries + 1)
                if attempt < max_retries:
                    self._sleep(wait)
                    continue
                raise ApiError(f"GET {path} failed with HTTP {resp.status_code}")

            if 400 <= resp.status_code < 500:
                self.total_errors += 1
                msg = self._extract_error_message(resp)
                logger.warning("GET %s rejected HTTP %d: %s", path, resp.status_code, msg)
                raise ApiRejectedError(resp.status_code, msg)

            try:
                payload = resp.json()
            except ValueError as exc:
                self.total_errors += 1
                raise ApiError(f"GET {path} returned invalid JSON: {exc}") from exc

            if not isinstance(payload, dict):
                raise ApiError(f"GET {path} expected JSON object, got {type(payload).__name__}")

            self._update_hotel_time(payload)
            return payload

        raise ApiError(f"GET {path} failed unexpectedly: {last_exc}")

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Execute a mutating POST safely without blind retries on uncertain outcomes."""
        url = f"{self.base_url}{path}"

        for attempt in range(2):
            self.rate_limiter.acquire()
            self.total_requests += 1
            try:
                resp = self.session.post(url, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                self.total_errors += 1
                logger.error("POST %s failed with uncertain network error: %s", path, exc)
                raise UncertainPostOutcomeError(path, str(exc), cause=exc) from exc

            if resp.status_code == 429:
                # 429 occurs before handler execution; safe to back off once, else raise uncertain/error
                self.total_errors += 1
                wait = self._parse_retry_after(resp, default_wait=1.2)
                logger.warning("POST %s hit HTTP 429; waiting %.2fs", path, wait)
                if attempt == 0:
                    self._sleep(wait)
                    continue
                raise ApiError(f"POST {path} rate-limited (429) twice")

            if 500 <= resp.status_code < 600:
                self.total_errors += 1
                msg = self._extract_error_message(resp)
                logger.error("POST %s returned HTTP %d (uncertain outcome): %s", path, resp.status_code, msg)
                raise UncertainPostOutcomeError(path, f"HTTP {resp.status_code}: {msg}")

            if 400 <= resp.status_code < 500:
                self.total_errors += 1
                msg = self._extract_error_message(resp)
                try:
                    err_body = resp.json()
                except Exception:
                    err_body = None
                logger.warning("POST %s rejected HTTP %d: %s (body=%s)", path, resp.status_code, msg, err_body)
                raise ApiRejectedError(resp.status_code, msg, body=err_body)

            try:
                payload = resp.json()
            except ValueError as exc:
                self.total_errors += 1
                raise UncertainPostOutcomeError(path, f"2xx response had invalid JSON: {exc}", cause=exc) from exc

            if (not isinstance(payload, dict) or payload.get("ok") is False
                    or payload.get("success") is False or payload.get("error")):
                self.total_errors += 1
                raise UncertainPostOutcomeError(path, "invalid success payload")

            self._update_hotel_time(payload)
            return payload

        raise ApiError(f"POST {path} did not complete")

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """GET /status"""
        return self._get("/status")

    def get_rooms(self) -> tuple[str | None, list[dict[str, Any]]]:
        """GET /rooms -> (hotel_time, list of room dicts)."""
        payload = self._get("/rooms")
        rooms = self._extract_list(payload, candidate_keys=("rooms", "data", "items"))
        seen = set()
        occupants = set()
        for item in rooms:
            number = item.get("room")
            if (type(number) is not int or number not in VALID_ROOMS or number in seen
                    or item.get("floor") != number // 100 or not isinstance(item.get("type"), str)
                    or item["type"] not in ROOM_TYPE_RANK
                    or "occupied_by" not in item or not isinstance(item["occupied_by"], (str, type(None)))
                    or type(item.get("clean")) is not bool or type(item.get("cleaner_inside")) is not bool):
                raise ApiError("Invalid /rooms record")
            if item["occupied_by"]:
                if item["occupied_by"] in occupants:
                    raise ApiError("Conflicting occupancy in /rooms snapshot")
                occupants.add(item["occupied_by"])
            seen.add(number)
        if seen != set(VALID_ROOMS):
            raise ApiError("Incomplete /rooms snapshot")
        return payload.get("hotel_time"), rooms

    def get_bookings(self) -> tuple[str | None, list[dict[str, Any]]]:
        """Publish only a complete, consistent report. Events use a separate cursor."""
        for _ in range(2):
            records: dict[str, dict[str, Any]] = {}
            params = None
            report = pages = None
            cursors = set()
            expected = 1
            first_page = 1
            while True:
                payload = self._get("/bookings", params=params)
                batch = self._extract_list(payload, ("bookings", "data", "items"))
                ht = payload.get("hotel_time")
                if any(key in payload for key in ("page", "pages", "report_time")) or pages is not None:
                    page, total = payload.get("page"), payload.get("pages")
                    stamp = payload.get("report_time")
                    if params is None and page == 0:
                        first_page = expected = 0
                    if (type(page) is not int or type(total) is not int or total < 0
                            or page != expected or page >= first_page + max(1, total)
                            or (total == 0 and batch) or (total > 1 and not batch)
                            or parse_hotel_time(stamp) is None):
                        raise ApiError(f"Invalid booking report page (expected {expected})")
                    if pages is not None and (stamp != report or total != pages):
                        logger.warning("Booking report changed mid-fetch, discarding partial report")
                        break
                    report, pages = stamp, total
                for item in batch:
                    bid = str(item.get("booking_id") or item.get("id") or "")
                    if not bid or (bid in records and records[bid] != item):
                        raise ApiError("Missing or conflicting booking ID in report")
                    records[bid] = item
                if pages is not None:
                    if expected + 1 < first_page + pages:
                        expected += 1
                        params = {"page": expected}
                        continue
                else:
                    # Compatibility with unpaged and older cursor feeds.
                    cursor = payload.get("next", payload.get("next_after", payload.get("next_cursor")))
                    if cursor is not None:
                        if str(cursor) in cursors or not batch:
                            raise ApiError("Booking cursor stalled")
                        cursors.add(str(cursor))
                        params = {"after": cursor}
                        continue
                self.last_booking_report_time = report
                logger.info("Complete booking report at %s, pages=%d unique_bookings=%d",
                            report, pages if pages is not None else len(cursors) + 1, len(records))
                return ht, list(records.values())
        raise ApiError("Booking report changed twice during pagination")

    def get_events(self, after: int | str = 0) -> tuple[str | None, list[dict[str, Any]], int | str | None]:
        """GET /events?after=<cursor> -> (hotel_time, events, next_cursor)."""
        payload = self._get("/events", params={"after": after})
        events = self._extract_list(payload, candidate_keys=("events", "data", "items"))
        next_cursor = payload.get("next")
        if next_cursor is None:
            next_cursor = payload.get("next_after")
        return payload.get("hotel_time"), events, next_cursor

    def assign_room(self, booking_id: str, room: int) -> dict[str, Any]:
        """POST /assign"""
        logger.info("API POST /assign booking_id=%s room=%s", booking_id, room)
        return self._post("/assign", {"booking_id": booking_id, "room": room})

    def clean_room(self, room: int) -> dict[str, Any]:
        """POST /clean"""
        logger.info("API POST /clean room=%s", room)
        return self._post("/clean", {"room": room})

    def repair_room(self, room: int) -> dict[str, Any]:
        """POST /repair"""
        logger.info("API POST /repair room=%s", room)
        return self._post("/repair", {"room": room})

    def reply_message(
        self,
        message_id: str,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> dict[str, Any]:
        """POST /reply"""
        logger.info(
            "API POST /reply message_id=%s topics=%s escalate=%s",
            message_id,
            topics,
            escalate,
        )
        return self._post(
            "/reply",
            {
                "message_id": message_id,
                "text": text,
                "topics": topics,
                "escalate": bool(escalate),
            },
        )

    @staticmethod
    def _extract_list(payload: dict[str, Any], candidate_keys: tuple[str, ...]) -> list[dict[str, Any]]:
        for key in candidate_keys:
            value = payload.get(key)
            if isinstance(value, list):
                if not all(isinstance(item, dict) for item in value):
                    raise ApiError(f"Malformed records in {key}")
                return value
        raise ApiError(f"Missing response list for {candidate_keys[0]}")
