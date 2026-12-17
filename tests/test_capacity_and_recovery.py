"""Anonymized practice patterns and independent variations through the HTTP transport."""
import pytest

from offline_hotel import OfflineHotel, Response, booking, clock


def expected(bid, size, time, accessible=False, comment=""):
    return dict(booking(bid, size, accessible, comment=comment), arrival_time=time)


def limit_inventory(h, free):
    for number, row in h.rooms.items():
        if number not in free and not row["occupied_by"]:
            row["occupied_by"] = f"other-{number}"


@pytest.mark.parametrize("ordinary_floor", [2, 4])
def test_two_moves_then_overlapping_accessible_and_family_demand(test_config, monkeypatch, ordinary_floor):
    # Two ordinary doubles need moving. Another double is still being cleaned.
    start = ordinary_floor * 100
    targets = (start + 3, 304)
    being_cleaned = start + 4
    records = [
        booking("move-a", "double", room=targets[0]),
        booking("move-b", "double", room=targets[1]),
        expected("standard", "double", "2:30pm"),
        expected("mobility", "double", "17:05", comment="I cannot climb stairs."),
        expected("large", "family", "17:25"),
        dict(expected("child", "double", "17:35", True), children=1, nights=3),
        expected("small", "single", "20:00", True),
    ]
    h = OfflineHotel(test_config, monkeypatch, records, page_size=3)
    accessible = {r for r, row in h.rooms.items() if row["floor"] == 1 and row["type"] != "single"}
    upgrades = {r for r, row in h.rooms.items() if row["type"] == "family" and row["floor"] > 1}
    upgrades.remove(start + 5)
    limit_inventory(h, accessible | upgrades | {102, being_cleaned})
    h.rooms[being_cleaned]["clean"] = False
    h.advance(298)
    h.engine.initialize()
    h.tick()
    h.advance(18)
    h.emit("notice", text=f"Vacate rooms {targets[0]} and {targets[1]}. Both must be empty and clean by 17:16 for one hour.")
    h.tick()
    moves = h.actions("assign")
    assert {p["booking_id"] for p in moves} == {"move-a", "move-b"}
    assert sum(p["room"] in accessible for p in moves) == 1
    assert sum(p["room"] in upgrades for p in moves) == 1
    h.tick(12)
    for bid, minute in [("standard", 885), ("mobility", 1021), ("large", 1048), ("child", 1051), ("small", 1197)]:
        h.advance(minute - h.now)
        h.emit("guest.arrived", booking_id=bid)
        h.tick()
        assert h.guests[bid]["status"] == "in_house"
        if bid in ("mobility", "child"):
            assert h.guests[bid]["room"] in accessible
    assert h.guests["large"]["room"] in upgrades
    assert h.guests["standard"]["room"] == being_cleaned
    assert len(h.actions("assign")) == len(records)
    assert all(h.rooms[r]["clean"] and not h.rooms[r]["occupied_by"] for r in targets)
    assert next(iter(h.engine.state.notices.values())).outcome == "satisfied"


@pytest.mark.parametrize("mode", ["accessible", "comment", "cancelled", "unknown", "no_alternative"])
def test_current_double_vs_future_demand(test_config, monkeypatch, mode):
    later = expected("later", "double", "12:45", mode in ("accessible", "no_alternative"),
                     "Ground floor only" if mode == "comment" else "")
    if mode == "unknown":
        del later["step_free"]
    if mode == "cancelled":
        later["status"] = "cancelled"
    h = OfflineHotel(test_config, monkeypatch, [booking("now", "double"), later])
    limit_inventory(h, {104} if mode == "no_alternative" else {104, 305})
    h.emit("guest.arrived", booking_id="now", at=h.now - 29)
    h.engine.initialize()
    h.tick()
    destination = 305 if mode in ("accessible", "comment") else 104
    assert h.actions("assign") == [{"booking_id": "now", "room": destination}]


@pytest.mark.parametrize("safety", [False, True])
def test_reply_committed_before_timeout(test_config, monkeypatch, safety):
    h = OfflineHotel(test_config, monkeypatch, [booking("resident", room=301)])
    message = "The outlet is sparking." if safety else "The neighbors are shouting."
    h.emit("message.received", booking_id="resident", message_id="query", text=message)
    h.faults["reply"] = ["committed_504", Response(409, {"error": "This message already has a reply.",
                                                       "hotel_time": "09:12"})]
    h.engine.initialize()
    h.tick()
    state = h.engine.state
    msg = state.messages["query"]
    assert msg.reply_uncertain and not msg.replied
    h.tick(3)
    assert len(h.actions("reply")) == 1
    h.tick(9)
    assert msg.replied and not msg.reply_uncertain
    assert not msg.uncertain_reason and not msg.next_recovery_at_real
    assert not state.uncertain_actions
    assert msg.escalate == safety
    h.tick(60)
    assert len(h.actions("reply")) == 2 and len(h.replies) == 1
    assert len(h.actions("repair")) == int(safety)
    assert state.stats["messages_replied"] == 1
    assert state.stats["messages_escalated"] == int(safety)
    assert "Unreplied Messages        : []" in h.engine.render_end_of_day_summary()


@pytest.mark.parametrize("error", ["Booking conflict", "Another message already has a reply.",
                                  "Duplicate reply validation failed", "Already assigned"])
def test_other_conflicts_are_not_acknowledgements(test_config, monkeypatch, error):
    h = OfflineHotel(test_config, monkeypatch)
    h.emit("message.received", booking_id="guest", message_id="query", text="Is there parking?")
    h.faults["reply"] = ["before", Response(409, {"error": error})]
    h.engine.initialize()
    for delta in (0, 12, 45, 60):
        h.tick(delta)
    assert not h.engine.state.messages["query"].replied
    assert len(h.actions("reply")) == 2
    assert h.engine.state.stats["messages_replied"] == 0
    assert h.engine.state.uncertain_actions


def test_expired_wait_never_uses_new_capacity(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("waiting", "double", True), booking("new", "double", True)])
    limit_inventory(h, set())
    h.emit("guest.arrived", booking_id="waiting")
    h.engine.initialize()
    h.tick(29)
    assert len(h.engine.state.get_waiting_arrivals()) == 1
    h.rooms[103]["occupied_by"] = None
    h.emit("guest.arrived", booking_id="new")
    h.tick(1)
    assert h.actions("assign") == [{"booking_id": "new", "room": 103}]
    state = h.engine.state
    assert not state.get_waiting_arrivals()
    assert state.bookings["waiting"].status == "wait_expired"
    assert "waiting" in h.engine.render_end_of_day_summary()
    # A later report confirms departure. Neither a delayed arrival nor an old report can undo it.
    h.guests["waiting"]["status"] = "left"
    h.publish()
    h.engine._needs_bookings_refresh = True
    h.tick(1)
    assert state.bookings["waiting"].status == "left"
    h.emit("guest.arrived", booking_id="waiting", at=541)
    h.tick(1)
    state.apply_bookings_snapshot(clock(h.now), [booking("waiting")], "09:00")
    assert state.bookings["waiting"].status == "left"
    assert state.missed_arrivals == {"waiting": 570}
    assert "Unresolved Waiting Guests : []" in h.engine.render_end_of_day_summary()


def test_fresh_departure_beats_arrival_stale_report_does_not(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("early")])
    h.advance(8)
    h.emit("guest.arrived", booking_id="early")
    h.engine.initialize()
    state = h.engine.state
    departed = dict(booking("early"), status="left")
    state.apply_bookings_snapshot("09:10", [departed], "09:00")
    assert state.get_waiting_arrivals()
    state.apply_bookings_snapshot("09:11", [departed], "09:10")
    assert not state.get_waiting_arrivals()
    assert not state.missed_arrivals
    h.tick(40)
    assert not h.actions("assign")


def test_lost_assignment_confirmed_across_deadline(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("late")])
    h.emit("guest.arrived", booking_id="late", at=h.now - 28)
    h.faults["assign"] = ["after"]
    h.engine.initialize()
    h.tick()
    h.tick(5)
    assert len(h.actions("assign")) == 1
    assert h.engine.state.bookings["late"].is_active_stay()
    assert not h.engine.state.missed_arrivals


@pytest.mark.parametrize("ready_by_arrival", [True, False])
def test_only_count_cleaning_capacity_if_ready_by_arrival(test_config, monkeypatch, ready_by_arrival):
    eta = "10:00" if ready_by_arrival else "09:10"
    records = [booking("current", "double"), expected("future", "double", eta, True)]
    h = OfflineHotel(test_config, monkeypatch, records)
    # A smaller accessible room also exists. It cannot take either double booking.
    limit_inventory(h, {101, 103, 104, 405})
    h.rooms[104]["clean"] = False
    h.engine.initialize()
    h.tick()
    assert h.actions("clean") == [{"room": 104}]
    h.emit("guest.arrived", booking_id="current")
    h.tick(1)
    assert h.actions("assign") == [dict(booking_id="current", room=103 if ready_by_arrival else 405)]


def test_no_upgrade_when_guest_excludes_only_alternative(test_config, monkeypatch):
    records = [booking("now", "double", comment="Nothing above the second floor"),
               expected("future", "double", "11:00", True)]
    h = OfflineHotel(test_config, monkeypatch, records)
    limit_inventory(h, {104, 405})
    h.emit("guest.arrived", booking_id="now")
    h.engine.initialize()
    h.tick()
    assert h.actions("assign") == [dict(booking_id="now", room=104)]
    h.emit("guest.arrived", booking_id="future")
    h.tick(4)
    assert len(h.actions("assign")) == 1
    assert h.guests["future"]["room"] is None


def test_left_event_and_duplicate_are_terminal(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("gone")])
    h.emit("guest.arrived", booking_id="gone")
    h.advance(30)
    h.emit("guest.left", booking_id="gone")
    h.events.append(h.events[-1])
    h.engine.initialize()
    h.tick()
    assert h.engine.state.bookings["gone"].status == "left"
    assert not h.actions("assign")
    assert h.engine.state.missed_arrivals == {"gone": 570}


def test_late_report_does_not_restart_arrival_window(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [dict(booking("old"), status="arrived")])
    h.advance(40)
    h.engine.initialize()
    h.tick()
    assert not h.actions("assign")
    assert h.engine.state.missed_arrivals == {"old": 570}
