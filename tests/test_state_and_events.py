"""Tests for event-driven state updates, stale snapshots, duplicates, and pagination."""

from __future__ import annotations

from state_manager import HotelStateManager


def test_booking_changes_and_cancellations(clean_state: HotelStateManager) -> None:
    events = [
        {
            "event_id": "e1",
            "type": "booking.created",
            "occurred_at": "08:05",
            "data": {
                "booking_id": "BK1",
                "guest": "Jane",
                "room_type": "single",
                "step_free": False,
                "status": "confirmed",
                "arrival_time": "10:00",
            },
        },
        {
            "event_id": "e2",
            "type": "booking.changed",
            "occurred_at": "08:10",
            "data": {
                "booking_id": "BK1",
                "changes": {"room_type": "double", "step_free": True, "comment": "need ground floor"},
            },
        },
        {
            "event_id": "e3",
            "type": "booking.created",
            "occurred_at": "08:11",
            "data": {"booking_id": "BK2", "guest": "Bob", "room_type": "single", "status": "confirmed"},
        },
        {
            "event_id": "e4",
            "type": "booking.cancelled",
            "occurred_at": "08:15",
            "data": {"booking_id": "BK2"},
        },
    ]
    clean_state.ingest_events(events, next_cursor=4)

    assert clean_state.bookings["BK1"].room_type == "double"
    assert clean_state.bookings["BK1"].step_free is True
    assert clean_state.bookings["BK1"].comment == "need ground floor"
    assert clean_state.bookings["BK2"].status == "cancelled"
    assert clean_state.event_cursor == 4


def test_stale_booking_snapshot_never_overwrites_event_state(clean_state: HotelStateManager) -> None:
    clean_state.ingest_events(
        [
            {
                "event_id": "e1",
                "type": "booking.created",
                "occurred_at": "08:00",
                "data": {"booking_id": "BK10", "guest": "Sam", "room_type": "single", "status": "confirmed"},
            },
            {
                "event_id": "e2",
                "type": "booking.changed",
                "occurred_at": "08:30",
                "data": {"booking_id": "BK10", "room_type": "family", "step_free": True},
            },
            {
                "event_id": "e3",
                "type": "guest.arrived",
                "occurred_at": "08:45",
                "data": {"booking_id": "BK10"},
            },
        ],
        next_cursor=3,
    )

    # Stale hourly /bookings snapshot still says confirmed, single, step_free=False
    clean_state.apply_bookings_snapshot(
        "08:46",
        [
            {
                "booking_id": "BK10",
                "guest": "Sam",
                "room_type": "single",
                "step_free": False,
                "status": "confirmed",
            }
        ],
    )

    b = clean_state.bookings["BK10"]
    assert b.status == "arrived"
    assert b.room_type == "family"
    assert b.step_free is True


def test_duplicate_events_are_ignored_idempotently(clean_state: HotelStateManager) -> None:
    ev = {
        "event_id": "dup-1",
        "type": "guest.checked_out",
        "occurred_at": "09:00",
        "data": {"booking_id": "BK_X", "room": 201},
    }
    clean_state.rooms[201].occupied_by = "BK_X"
    first = clean_state.ingest_events([ev], next_cursor=1)
    second = clean_state.ingest_events([ev], next_cursor=1)

    assert len(first) == 1
    assert len(second) == 0
    assert clean_state.stats["duplicate_events_skipped"] == 1
    assert clean_state.rooms[201].clean is False


def test_checkout_marks_room_dirty_and_cleaning_finished_cleans_it(clean_state: HotelStateManager) -> None:
    clean_state.ingest_events(
        [
            {
                "event_id": "c1",
                "type": "guest.checked_out",
                "occurred_at": "09:00",
                "data": {"booking_id": "BK_9", "room": 103},
            }
        ],
        next_cursor=1,
    )
    assert clean_state.rooms[103].clean is False
    assert clean_state.rooms[103].dirty_since_min == 9 * 60

    clean_state.mark_cleaning_dispatched(103)
    assert clean_state.rooms[103].cleaner_inside is True

    clean_state.ingest_events(
        [
            {
                "event_id": "c2",
                "type": "cleaning.finished",
                "occurred_at": "09:30",
                "data": {"room": 103},
            }
        ],
        next_cursor=2,
    )
    assert clean_state.rooms[103].clean is True
    assert clean_state.rooms[103].cleaner_inside is False
    assert clean_state.rooms[103].dirty_since_min is None


def test_out_of_order_cancellation_tombstone_blocks_delayed_created(clean_state: HotelStateManager) -> None:
    # Real practice log sequence: B5834 cancelled@14:22 then delayed created@14:07
    clean_state.ingest_events(
        [
            {
                "event_id": "e_cancel",
                "type": "booking.cancelled",
                "occurred_at": "14:22",
                "data": {"booking_id": "B5834"},
            },
            {
                "event_id": "e_delayed_create",
                "type": "booking.created",
                "occurred_at": "14:07",
                "data": {
                    "booking_id": "B5834",
                    "guest": "Sam Xu",
                    "room_type": "single",
                    "children": 0,
                    "step_free": False,
                    "nights": 1,
                    "status": "expected",
                    "room": None,
                    "comment": "",
                    "arrival_time": "17:00",
                },
            },
        ],
        next_cursor=2,
    )
    b = clean_state.bookings["B5834"]
    assert b.status == "cancelled"
    assert b.guest == "Sam Xu"
    assert not b.is_upcoming()
    assert not b.is_waiting_for_room()


def test_partial_booking_changed_recovers_missing_fields_from_snapshot(clean_state: HotelStateManager) -> None:
    # Real practice log sequence: B5789 received partial booking.changed before booking record existed
    clean_state.ingest_events(
        [
            {
                "event_id": "e_chg",
                "type": "booking.changed",
                "occurred_at": "10:22",
                "data": {"booking_id": "B5789", "arrival_time": "12:00"},
            }
        ],
        next_cursor=1,
    )
    b = clean_state.bookings["B5789"]
    assert b.room_type is None
    assert b.step_free is None
    assert not b.has_known_requirements()
    assert clean_state.needs_immediate_booking_recovery is True

    # Later /bookings snapshot arrives with full requirements (still older arrival_time '11:00')
    clean_state.apply_bookings_snapshot(
        "11:00",
        [
            {
                "booking_id": "B5789",
                "guest": "Elena Kim",
                "room_type": "double",
                "step_free": True,
                "status": "expected",
                "arrival_time": "11:00",
            }
        ],
    )
    assert b.guest == "Elena Kim"
    assert b.room_type == "double"
    assert b.step_free is True
    assert b.arrival_time == "12:00"  # Event-updated arrival_time preserved!
    assert b.has_known_requirements()


def test_unknown_guest_arrival_recovered_by_delayed_booking_created(clean_state: HotelStateManager) -> None:
    clean_state.ingest_events(
        [
            {
                "event_id": "e_arr",
                "type": "guest.arrived",
                "occurred_at": "13:48",
                "data": {"booking_id": "B5814"},
            }
        ],
        next_cursor=1,
    )
    b = clean_state.bookings["B5814"]
    assert b.status == "arrived"
    assert not b.has_known_requirements()
    assert clean_state.needs_immediate_booking_recovery is True

    # Delayed booking.created arrives without downgrading arrived status
    clean_state.ingest_events(
        [
            {
                "event_id": "e_late_create",
                "type": "booking.created",
                "occurred_at": "13:40",
                "data": {
                    "booking_id": "B5814",
                    "guest": "Alex Chen",
                    "room_type": "family",
                    "step_free": False,
                    "status": "expected",
                },
            }
        ],
        next_cursor=2,
    )
    assert b.status == "arrived"
    assert b.guest == "Alex Chen"
    assert b.room_type == "family"
    assert b.step_free is False
    assert b.has_known_requirements()
