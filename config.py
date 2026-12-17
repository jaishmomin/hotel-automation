"""Configuration and domain constants for the hotel automation system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


# Hotel layout constants
FLOORS: tuple[int, ...] = (1, 2, 3, 4)
ROOMS_PER_FLOOR: int = 5
VALID_ROOMS: tuple[int, ...] = tuple(
    floor * 100 + unit for floor in FLOORS for unit in range(1, ROOMS_PER_FLOOR + 1)
)

ROOM_TYPE_RANK: dict[str, int] = {
    "single": 1,
    "double": 2,
    "family": 3,
}

ALLOWED_MESSAGE_TOPICS: tuple[str, ...] = (
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
)

# Operational limits and deadlines (in hotel minutes)
HOTEL_DAY_START_MIN: int = 6 * 60   # 06:00
HOTEL_DAY_END_MIN: int = 22 * 60    # 22:00

MAX_CLEANERS: int = 2
CLEANING_DURATION_MIN: int = 30
CLEANING_DEADLINE_MIN: int = 4 * 60  # 4 hotel hours

MAX_REPAIR_STAFF: int = 1
REPAIR_DURATION_MIN: int = 45
REPAIR_DEADLINE_MIN: int = 2 * 60    # 2 hotel hours

ARRIVAL_WAIT_DEADLINE_MIN: int = 30
MESSAGE_DEADLINE_MIN: int = 2 * 60   # 2 hotel hours
SAFETY_MESSAGE_DEADLINE_MIN: int = 30


@dataclass(frozen=True)
class Config:
    """Application configuration loaded from environment variables."""

    api_url: str = field(repr=False)
    api_key: str = field(repr=False)
    llm_api_key: str = field(default="", repr=False)
    llm_provider: str = "auto"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 4.0
    poll_interval_seconds: float = 1.2
    status_poll_interval_seconds: float = 6.0
    bookings_refresh_interval_seconds: float = 45.0
    rooms_refresh_interval_seconds: float = 6.0
    max_requests_per_second: float = 4.2
    request_timeout_seconds: float = 10.0
    log_level: str = "INFO"
    log_dir: Path = Path("logs")

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, require_api_key: bool = True) -> "Config":
        """Load configuration from .env and process environment."""
        load_dotenv(dotenv_path=env_path, override=False)

        api_url = os.getenv("HOTEL_API_URL", "").strip().rstrip("/")
        if require_api_key and not api_url.startswith(("https://", "http://")):
            raise ValueError("Set HOTEL_API_URL to the hotel API base URL in the local environment.")
        api_key = os.getenv("HOTEL_API_KEY", "").strip()
        if require_api_key and (not api_key or api_key == "YOUR_PRIVATE_KEY"):
            raise ValueError(
                "HOTEL_API_KEY is missing or still set to placeholder. "
                "Set HOTEL_API_KEY in your .env file or environment."
            )

        llm_api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
        llm_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
        llm_base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

        def _float_env(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        max_rps = min(4.8, max(0.5, _float_env("MAX_REQUESTS_PER_SECOND", 4.2)))
        poll_interval = max(0.25, _float_env("POLL_INTERVAL_SECONDS", 1.2))
        status_poll = max(1.0, _float_env("STATUS_POLL_INTERVAL_SECONDS", 6.0))
        rooms_poll = max(1.5, _float_env("ROOMS_REFRESH_INTERVAL_SECONDS", 6.0))
        bookings_poll = max(5.0, _float_env("BOOKINGS_REFRESH_INTERVAL_SECONDS", 45.0))
        llm_timeout = max(1.0, _float_env("LLM_TIMEOUT_SECONDS", 4.0))
        req_timeout = max(2.0, _float_env("REQUEST_TIMEOUT_SECONDS", 10.0))

        return cls(
            api_url=api_url,
            api_key=api_key,
            llm_api_key=llm_api_key,
            llm_provider=llm_provider,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_timeout_seconds=llm_timeout,
            poll_interval_seconds=poll_interval,
            status_poll_interval_seconds=status_poll,
            bookings_refresh_interval_seconds=bookings_poll,
            rooms_refresh_interval_seconds=rooms_poll,
            max_requests_per_second=max_rps,
            request_timeout_seconds=req_timeout,
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
            log_dir=Path(os.getenv("LOG_DIR", "logs")),
        )
