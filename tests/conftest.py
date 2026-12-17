"""Shared test fixtures for hotel automation unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from state_manager import HotelStateManager


@pytest.fixture
def test_config(tmp_path: Path) -> Config:
    return Config(
        api_url="https://example.test/api/hotel/v1",
        api_key="super_secret_test_key_12345",
        llm_api_key="",
        max_requests_per_second=4.5,
        request_timeout_seconds=2.0,
        log_dir=tmp_path / "logs",
    )


@pytest.fixture
def clean_state() -> HotelStateManager:
    state = HotelStateManager()
    state.update_hotel_time("08:00")
    return state


@pytest.fixture(autouse=True)
def offline_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed if a test accidentally selects a real hotel or LLM transport."""
    def forbidden(*args, **kwargs):
        pytest.fail("Network traffic is forbidden in offline tests")
    monkeypatch.setattr("requests.sessions.Session.request", forbidden)
