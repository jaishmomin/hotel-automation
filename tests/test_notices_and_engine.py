"""Tests for unexpected notice handling, manual control validation, and full engine cycle."""

from __future__ import annotations

from typing import Any

from config import Config
from guest_support import GuestSupportEngine
from housekeeping import HousekeepingManager
from main import HotelAutomationEngine
from manual_control import ManualController
from models import Booking, OperationalNotice
from notice_handler import NoticeHandler
from room_allocator import RoomAllocator
from state_manager import HotelStateManager


def test_unexpected_notice_floor_evacuation_blocks_and_relocates(clean_state: HotelStateManager) -> None:
    handler = NoticeHandler()
    clean_state.bookings["STAY_F3"] = Booking(
        booking_id="STAY_F3", guest="Carl", room_type="double", step_free=False, room=303, status="staying"
    )
    clean_state.rooms[303].occupied_by = "STAY_F3"

    notice = OperationalNotice(
        notice_id="notice-1",
        text="Water main burst on floor 3. Please evacuate all guests from floor 3 and close rooms 301-305 by 14:30.",
        received_at_min=13 * 60,
    )
    clean_state.notices["notice-1"] = notice
    handler.process_notice(clean_state, notice, use_llm=False)

    assert notice.deadline_min == 14 * 60 + 30
    for r in (301, 302, 303, 304, 305):
        assert clean_state.is_room_blocked(r)
    assert clean_state.bookings["STAY_F3"].relocation_required is True
    assert clean_state.bookings["STAY_F3"].relocation_deadline_min == 14 * 60 + 30

    # Allocator must now relocate STAY_F3 to a non-blocked clean suitable room
    allocator = RoomAllocator()
    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    assert len(plans) == 1
    assert plans[0].booking_id == "STAY_F3"
    assert plans[0].is_relocation is True
    assert plans[0].room // 100 != 3


def test_unexpected_notice_temporary_room_repair_with_expiry(clean_state: HotelStateManager) -> None:
    handler = NoticeHandler()
    notice = OperationalNotice(
        notice_id="notice-2",
        text="Room 204 heating pipe leak. Block room 204 until 16:00 and dispatch repair by 13:30.",
        received_at_min=12 * 60,
    )
    clean_state.notices["notice-2"] = notice
    handler.process_notice(clean_state, notice, use_llm=False)

    assert clean_state.is_room_blocked(204)
    assert clean_state.rooms[204].block_until_min == 16 * 60
    assert 204 in clean_state.repairs
    assert notice.deadline_min == 13 * 60 + 30


def test_manual_control_uses_same_validation(clean_state: HotelStateManager) -> None:
    class StubApi:
        def __init__(self) -> None:
            self.assigned: list[tuple[str, int]] = []
            self.cleaned: list[int] = []
            self.repaired: list[int] = []

        def assign_room(self, booking_id: str, room: int) -> dict[str, Any]:
            self.assigned.append((booking_id, room))
            return {"hotel_time": "08:05"}

        def clean_room(self, room: int) -> dict[str, Any]:
            self.cleaned.append(room)
            return {"hotel_time": "08:05"}

        def repair_room(self, room: int) -> dict[str, Any]:
            self.repaired.append(room)
            return {"hotel_time": "08:05"}

    api = StubApi()
    outputs: list[str] = []
    manual = ManualController(
        api_client=api,  # type: ignore[arg-type]
        state=clean_state,
        allocator=RoomAllocator(),
        housekeeping=HousekeepingManager(),
        support=GuestSupportEngine(),
        output_fn=outputs.append,
    )
    clean_state.bookings["B1"] = Booking(
        booking_id="B1", guest="Ada", room_type="single", step_free=True, status="arrived", arrived_at_min=480
    )

    # Attempt invalid assignment to floor 2 -> rejected by shared validation
    res_bad = manual.execute_command("assign B1 201")
    assert "ERROR" in res_bad
    assert api.assigned == []

    # Valid assignment to floor 1 -> succeeds
    res_ok = manual.execute_command("assign B1 101")
    assert "Assigned booking B1 -> room 101" in res_ok
    assert api.assigned == [("B1", 101)]

    # Attempt cleaning occupied room 101 -> rejected
    res_clean_occ = manual.execute_command("clean 101")
    assert "ERROR" in res_clean_occ
    assert api.cleaned == []


def test_end_to_end_mocked_scheduler_step(test_config: Config) -> None:
    """Simulate full initialize + run_step with paginated events, arrival, checkout, message, and notice."""

    class MockHotelApi:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []
            self.total_requests = 0
            self.total_errors = 0
            self.event_pages = {
                0: (
                    "09:00",
                    [
                        {
                            "event_id": "e1",
                            "type": "booking.created",
                            "occurred_at": "09:00",
                            "data": {"booking_id": "BK1", "guest": "Zoe", "room_type": "double", "step_free": True, "status": "confirmed"},
                        },
                        {
                            "event_id": "e2",
                            "type": "guest.arrived",
                            "occurred_at": "09:01",
                            "data": {"booking_id": "BK1"},
                        },
                    ],
                    2,
                ),
                2: (
                    "09:02",
                    [
                        {
                            "event_id": "e3",
                            "type": "message.received",
                            "occurred_at": "09:02",
                            "data": {"message_id": "MSG1", "booking_id": "BK1", "text": "Can we check in early? Also the window in room 205 is broken."},
                        },
                        {
                            "event_id": "e4",
                            "type": "notice",
                            "occurred_at": "09:03",
                            "data": {"text": "Room 104 closed for inspection until 12:00."},
                        },
                    ],
                    4,
                ),
                4: ("09:03", [], 4),
            }

        def get_status(self) -> dict[str, Any]:
            return {"hotel_time": "09:03", "finished": False}

        def get_rooms(self) -> tuple[str, list[dict[str, Any]]]:
            rooms = []
            for fl in (1, 2, 3, 4):
                for u in (1, 2, 3, 4, 5):
                    r = fl * 100 + u
                    rtype = "single" if u in (1, 2) else ("double" if u in (3, 4) else "family")
                    rooms.append({"room": r, "floor": fl, "type": rtype, "occupied_by": None, "clean": (r != 301), "cleaner_inside": False})
            return "09:00", rooms

        def get_bookings(self) -> tuple[str, list[dict[str, Any]]]:
            return "09:00", []

        def get_events(self, after: int | str = 0) -> tuple[str, list[dict[str, Any]], int]:
            return self.event_pages.get(int(after), ("09:03", [], int(after)))

        def assign_room(self, booking_id: str, room: int) -> dict[str, Any]:
            self.calls.append(("assign", (booking_id, room)))
            return {"hotel_time": "09:03"}

        def clean_room(self, room: int) -> dict[str, Any]:
            self.calls.append(("clean", room))
            return {"hotel_time": "09:03"}

        def repair_room(self, room: int) -> dict[str, Any]:
            self.calls.append(("repair", room))
            return {"hotel_time": "09:03"}

        def reply_message(self, message_id: str, text: str, topics: list[str], escalate: bool) -> dict[str, Any]:
            self.calls.append(("reply", (message_id, topics, escalate)))
            return {"hotel_time": "09:03"}

        def close(self) -> None:
            pass

    mock_api = MockHotelApi()
    engine = HotelAutomationEngine(config=test_config, api_client=mock_api, use_llm=False)  # type: ignore[arg-type]
    engine.initialize()
    engine.run_step()

    # BK1 needs step_free double -> 104 is blocked by notice, so BK1 MUST get 103 (not 104, not 105)!
    assign_calls = [c[1] for c in mock_api.calls if c[0] == "assign"]
    assert assign_calls == [("BK1", 103)]

    # Dirty room 301 should be dispatched to cleaner
    clean_calls = [c[1] for c in mock_api.calls if c[0] == "clean"]
    assert clean_calls == [301]

    # Broken window in 205 should be dispatched to repair
    repair_calls = [c[1] for c in mock_api.calls if c[0] == "repair"]
    assert repair_calls == [205]

    # Message replied with early_checkin and room_problem, escalate=False
    reply_calls = [c[1] for c in mock_api.calls if c[0] == "reply"]
    assert len(reply_calls) == 1
    mid, topics, escalate = reply_calls[0]
    assert mid == "MSG1"
    assert set(topics) >= {"early_checkin", "room_problem"}
    assert escalate is False


def test_engine_exits_when_day_finished_and_processes_multiple_notices(test_config: Config) -> None:
    from main import setup_logging

    log_path = setup_logging(test_config)

    class DayFinishApi:
        def __init__(self) -> None:
            self.status_calls = 0
            self.closed = False
            self.total_requests = 0
            self.total_errors = 0

        def get_status(self) -> dict[str, Any]:
            self.status_calls += 1
            return {"hotel_time": "22:00", "finished": self.status_calls >= 2}

        def get_rooms(self) -> tuple[str, list[dict[str, Any]]]:
            return "21:55", []

        def get_bookings(self) -> tuple[str, list[dict[str, Any]]]:
            return "21:55", []

        def get_events(self, after: int | str = 0) -> tuple[str, list[dict[str, Any]], int]:
            if int(after) == 0:
                return (
                    "21:56",
                    [
                        {"event_id": "n1", "type": "notice", "occurred_at": "21:55", "data": {"text": "Close room 201 by 22:00."}},
                        {"event_id": "n2", "type": "notice", "occurred_at": "21:56", "data": {"text": "Close room 202 by 22:00."}},
                    ],
                    2,
                )
            return "22:00", [], 2

        def repair_room(self, room: int) -> dict[str, Any]:
            return {"hotel_time": "12:41"}

        def close(self) -> None:
            self.closed = True

    api = DayFinishApi()
    fast_cfg = Config(
        api_url=test_config.api_url,
        api_key=test_config.api_key,
        poll_interval_seconds=0.05,
        log_dir=test_config.log_dir,
    )
    engine = HotelAutomationEngine(config=fast_cfg, api_client=api, use_llm=False)  # type: ignore[arg-type]
    engine.run(enable_manual=False)

    assert engine.state.day_finished is True
    assert api.closed is True
    assert engine.state.is_room_blocked(201)
    assert engine.state.is_room_blocked(202)
    assert all(n.processed for n in engine.state.notices.values())
    assert log_path.exists()
    assert "END-OF-DAY HOTEL OPERATIONS SUMMARY" in log_path.read_text(encoding="utf-8")


def test_practice_inspection_notice_relocates_cleans_and_holds_one_hour(clean_state: HotelStateManager) -> None:
    handler = NoticeHandler()
    allocator = RoomAllocator()
    hk = HousekeepingManager()

    clean_state.update_hotel_time("14:15")
    clean_state.bookings["OCC_305"] = Booking(
        booking_id="OCC_305", guest="Fam Guest", room_type="family", step_free=False, room=305, status="staying"
    )
    clean_state.bookings["OCC_402"] = Booking(
        booking_id="OCC_402", guest="Solo Guest", room_type="single", step_free=False, room=402, status="staying"
    )
    clean_state.rooms[305].occupied_by = "OCC_305"
    clean_state.rooms[402].occupied_by = "OCC_402"

    notice = OperationalNotice(
        notice_id="notice-1",
        text=(
            "A safety inspector is coming. Rooms 305 and 402 must be empty and clean at 17:15 "
            "and stay that way for one hour. Guests in those rooms need to be moved."
        ),
        received_at_min=14 * 60 + 15,
    )
    clean_state.notices["notice-1"] = notice
    handler.process_notice(clean_state, notice, use_llm=False)

    # Must NOT queue repairs merely because of "safety" or "inspector"
    assert 305 not in clean_state.repairs
    assert 402 not in clean_state.repairs

    # Must block assignments for 305/402 until 18:15 while ALLOWING cleaning
    assert notice.deadline_min == 17 * 60 + 15
    assert notice.hold_duration_min == 60
    assert notice.hold_until_min == 18 * 60 + 15
    assert clean_state.is_assignment_blocked(305)
    assert clean_state.is_assignment_blocked(402)
    assert not clean_state.is_cleaning_blocked(305)
    assert not clean_state.is_cleaning_blocked(402)

    # Must flag both occupants for relocation early enough for 30-min cleaning (16:45)
    assert clean_state.bookings["OCC_305"].relocation_required is True
    assert clean_state.bookings["OCC_402"].relocation_required is True
    assert clean_state.bookings["OCC_305"].relocation_deadline_min == 16 * 60 + 45

    # Relocate them via allocator (305/402 excluded from destinations)
    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    dests = {p.booking_id: p.room for p in plans}
    assert dests["OCC_305"] not in (305, 402)
    assert dests["OCC_402"] not in (305, 402)
    clean_state.mark_booking_assigned("OCC_305", dests["OCC_305"])
    clean_state.mark_booking_assigned("OCC_402", dests["OCC_402"])

    # Vacated rooms become dirty -> housekeeping must clean them despite assignment block!
    assert not clean_state.rooms[305].clean
    assert not clean_state.rooms[402].clean
    clean_plans = hk.plan_cleanings(clean_state, now_mon=10.0)
    assert {p.room for p in clean_plans} == {305, 402}

    # Simulate cleaning completion before 17:15 -> verified ready!
    clean_state.update_hotel_time("17:00")
    clean_state.rooms[305].clean = True
    clean_state.rooms[402].clean = True
    handler.sync_notices(clean_state)
    assert notice.verified_complete is True
    assert not notice.resolved

    # At 17:45 (inside 1-hour hold 17:15..18:15), rooms stay blocked
    clean_state.update_hotel_time("17:45")
    handler.sync_notices(clean_state)
    assert clean_state.is_assignment_blocked(305)
    assert not notice.resolved

    # At 18:15 (hold ended), restrictions release cleanly
    clean_state.update_hotel_time("18:15")
    handler.sync_notices(clean_state)
    assert not clean_state.is_assignment_blocked(305)
    assert not clean_state.is_assignment_blocked(402)
    assert notice.resolved is True


def test_uncertain_reply_503_and_504_recovery(test_config: Config) -> None:
    from api_client import ApiRejectedError, UncertainPostOutcomeError

    class UncertainReplyApi:
        def __init__(self) -> None:
            self.total_requests = 0
            self.total_errors = 0
            self.attempts: dict[str, int] = {"M104": 0, "M105": 0}
            self.events_sent = False

        def get_status(self) -> dict[str, Any]:
            return {"hotel_time": "12:40", "finished": False}

        def get_rooms(self) -> tuple[str, list[dict[str, Any]]]:
            return "12:40", []

        def get_bookings(self) -> tuple[str, list[dict[str, Any]]]:
            return "12:40", [{"booking_id": "B5710", "guest": "Zoe", "room_type": "double", "step_free": False, "room": 304, "status": "staying"}]

        def get_events(self, after: int | str = 0) -> tuple[str, list[dict[str, Any]], int]:
            if not self.events_sent:
                self.events_sent = True
                return (
                    "12:40",
                    [
                        {"event_id": "em1", "type": "message.received", "occurred_at": "12:37", "data": {"message_id": "M104", "booking_id": "B5710", "text": "La ducha no funciona."}},
                        {"event_id": "em2", "type": "message.received", "occurred_at": "12:38", "data": {"message_id": "M105", "booking_id": "B5710", "text": "Is parking available?"}},
                    ],
                    2,
                )
            return "12:40", [], 2

        def reply_message(self, message_id: str, text: str, topics: list[str], escalate: bool) -> dict[str, Any]:
            self.attempts[message_id] += 1
            if message_id == "M104":
                if self.attempts["M104"] == 1:
                    raise UncertainPostOutcomeError("/reply", "HTTP 504: timeout")
                # Duplicate rejection proves first 504 actually succeeded on server!
                raise ApiRejectedError(409, "Message already answered")
            if message_id == "M105":
                if self.attempts["M105"] == 1:
                    raise UncertainPostOutcomeError("/reply", "HTTP 503: unavailable")
                return {"hotel_time": "12:41"}
            return {"hotel_time": "12:41"}

        def repair_room(self, room: int) -> dict[str, Any]:
            return {"hotel_time": "12:41"}

        def close(self) -> None:
            pass

    api = UncertainReplyApi()
    engine = HotelAutomationEngine(config=test_config, api_client=api, use_llm=False)  # type: ignore[arg-type]
    engine.initialize()
    engine.run_step()

    # After first attempt: both marked uncertain with scheduled recovery
    assert engine.state.messages["M104"].reply_uncertain is True
    assert engine.state.messages["M105"].reply_uncertain is True

    # Simulate bounded recovery backoff elapsed
    engine.state.messages["M104"].next_recovery_at_real = 0.0
    engine.state.messages["M105"].next_recovery_at_real = 0.0
    engine.run_step()

    # M104 recovered via 409 duplicate rejection; M105 recovered via 200 OK
    assert engine.state.messages["M104"].replied is True
    assert engine.state.messages["M105"].replied is True
    assert api.attempts == {"M104": 2, "M105": 2}


def test_unknown_guest_arrival_triggers_immediate_bookings_recovery(test_config: Config) -> None:
    class RecoveryApi:
        def __init__(self) -> None:
            self.total_requests = 0
            self.total_errors = 0
            self.bookings_calls = 0
            self.assigned: list[tuple[str, int]] = []
            self.events_delivered = False

        def get_status(self) -> dict[str, Any]:
            return {"hotel_time": "13:48", "finished": False}

        def get_rooms(self) -> tuple[str, list[dict[str, Any]]]:
            rooms = []
            for fl in (1, 2, 3, 4):
                for u in (1, 2, 3, 4, 5):
                    r = fl * 100 + u
                    rtype = "single" if u in (1, 2) else ("double" if u in (3, 4) else "family")
                    rooms.append({"room": r, "floor": fl, "type": rtype, "occupied_by": None, "clean": True, "cleaner_inside": False})
            return "13:48", rooms

        def get_bookings(self) -> tuple[str, list[dict[str, Any]]]:
            self.bookings_calls += 1
            if self.bookings_calls == 1:
                return "13:40", []
            # Recovered on immediate refresh after guest.arrived!
            return "13:48", [
                {
                    "booking_id": "B5814",
                    "guest": "Priya Patel",
                    "room_type": "family",
                    "step_free": True,
                    "status": "expected",
                }
            ]

        def get_events(self, after: int | str = 0) -> tuple[str, list[dict[str, Any]], int]:
            if not self.events_delivered:
                self.events_delivered = True
                return (
                    "13:48",
                    [{"event_id": "e1", "type": "guest.arrived", "occurred_at": "13:48", "data": {"booking_id": "B5814"}}],
                    1,
                )
            return "13:48", [], 1

        def assign_room(self, booking_id: str, room: int) -> dict[str, Any]:
            self.assigned.append((booking_id, room))
            return {"hotel_time": "13:48"}

        def repair_room(self, room: int) -> dict[str, Any]:
            return {"hotel_time": "12:41"}

        def close(self) -> None:
            pass

    api = RecoveryApi()
    engine = HotelAutomationEngine(config=test_config, api_client=api, use_llm=False)  # type: ignore[arg-type]
    engine.initialize()
    engine.run_step()

    # Must recover family + step_free and assign 105 (NOT fabricated single -> 201)!
    assert api.bookings_calls == 2
    assert api.assigned == [("B5814", 105)]
