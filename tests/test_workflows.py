"""Exercise the production scheduler and HTTP adapter against an independent hotel."""
import pytest

from api_client import ApiError
from offline_hotel import OfflineHotel, Response, booking


def test_paging_and_delayed_metadata(test_config, monkeypatch):
    records = [booking(f"next-{i}") for i in range(17)]
    guest = booking("late", "double", True)
    h = OfflineHotel(test_config, monkeypatch, records + [guest])
    h.publish(records)
    h.emit("booking.changed", booking_id="late", arrival_time="9:25am")
    h.emit("guest.arrived", booking_id="late")
    h.engine.initialize()
    assert [p for _, _, path, p in h.calls if path == "bookings"] == [None, {"page": 2}, {"page": 3}]
    h.tick()
    h.tick(3)
    b = h.engine.state.bookings["late"]
    assert not h.actions("assign") and b.recovery_attempts >= 2 and b.assignment_blocker
    h.publish(records + [guest])
    h.tick(5)
    assert b.arrival_min == 565
    assert h.actions("assign") == [{"booking_id": "late", "room": b.room}]
    assert b.room in (103, 104, 105)
    assert b.is_active_stay() and not b.needs_recovery


def test_failed_page_never_published(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("a"), booking("b")], 1)
    h.faults["bookings", 2] = [Response(503, {"error": "retry"})] * 4
    with pytest.raises(ApiError):
        h.engine.initialize()
    assert not h.engine.state.bookings
    h.faults["bookings", 2] = [Response(200, dict(page=1, pages=2, report_time="09:00", bookings=[booking("a")]))]
    with pytest.raises(ApiError):
        h.client.get_bookings()
    h.faults["bookings", 2] = [Response(200, dict(page=2, pages=2, report_time="09:01", bookings=[booking("c")]))]
    h.engine.initialize()
    assert set(h.engine.state.bookings) == {"a", "b"}


def test_recovery_deadline_does_not_fabricate(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("unknown", "family")])
    h.publish([])
    h.emit("guest.arrived", booking_id="unknown")
    h.engine.initialize()
    for _ in range(8):
        h.tick(5)
    b = h.engine.state.bookings["unknown"]
    assert b.recovery_expired and b.room_type is b.step_free is None
    assert not h.actions("assign")
    assert h.engine.state.recovery_due(h.seconds) == []


def test_stale_report_delayed_change_and_tombstone(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("x"), booking("y")])
    h.engine.initialize()
    h.advance(12)
    h.emit("booking.changed", booking_id="x", changes=dict(step_free=True, room_type="family", comment=""))
    h.emit("booking.changed", at=544, booking_id="x", step_free=False, comment="Need floor 3")
    h.emit("booking.cancelled", booking_id="y")
    h.emit("guest.arrived", at=542, booking_id="y")
    h.emit("guest.arrived", booking_id="x")
    h.guests["x"].update(step_free=True, room_type="family")
    h.engine._needs_bookings_refresh = True
    h.tick()
    assert h.actions("assign") == [dict(booking_id="x", room=105)]
    assert not h.engine.state.bookings["x"].comment
    assert h.engine.state.bookings["y"].status == "cancelled"
    h.emit("guest.checked_out", booking_id="prior", at=545, room=105)
    h.tick(2)
    assert h.engine.state.rooms[105].occupied_by == "x"
    assert not h.actions("clean")


def test_simultaneous_arrivals_and_reservations(test_config, monkeypatch):
    reserved = booking("later", "double")
    reserved["room"] = 203
    h = OfflineHotel(test_config, monkeypatch, [
        booking("flex", "double"), booking("accessible", "double", True),
        booking("larger", comment="Another person is joining me. I need a larger bed on the third floor."),
    ])
    h.publish(list(h.guests.values()) + [reserved])
    for r, room in h.rooms.items():
        if r not in (103, 203, 204, 303):
            room["occupied_by"] = f"resident-{r}"
    for bid in h.guests:
        h.emit("guest.arrived", booking_id=bid)
    h.engine.initialize()
    h.tick()
    assert {p["booking_id"]: p["room"] for p in h.actions("assign")} == {
        "accessible": 103, "flex": 204, "larger": 303}
    h.tick(10)
    assert len(h.actions("assign")) == 3


@pytest.mark.parametrize("targets", [(203, 305), (104, 403)])
def test_inspection_end_to_end(test_config, monkeypatch, targets):
    a, b = targets
    records = [booking("resident-a", "double", a < 200, a),
               booking("resident-b", "family" if b % 10 == 5 else "double", False, b)]
    h = OfflineHotel(test_config, monkeypatch, records, 1)
    h.publish(records[:1])
    h.emit("notice", text=f"Rooms {a} and {b} must be empty and clean by 10:30 for 45 minutes.")
    h.engine.initialize()
    h.tick()
    assert len(h.actions("assign")) == 1
    assert h.actions("clean") == [{"room": a}]
    h.advance(4)
    h.publish()
    h.tick()
    assert len(h.actions("assign")) == 2
    assert [p["room"] for p in h.actions("clean")] == [a, b]
    assert not h.actions("repair")
    assert all(p["room"] not in targets for p in h.actions("assign"))
    assert h.engine.state.stats["relocations_made"] == 2
    n = next(iter(h.engine.state.notices.values()))
    for minute in (575, 630, 650, 674):
        h.tick(minute - h.now)
        assert n.verified_complete and not n.resolved
        for r in targets:
            assert h.rooms[r]["clean"] and not h.rooms[r]["occupied_by"]
            assert h.engine.state.is_assignment_blocked(r)
    h.tick(1)
    assert n.outcome == "satisfied" and n.expired and n.resolved
    assert all(not h.engine.state.is_assignment_blocked(r) for r in targets)
    assert len(h.actions("clean")) == 2


@pytest.mark.parametrize("violation", ["miss", "during_hold"])
def test_notice_failure_survives_expiration(test_config, monkeypatch, violation):
    h = OfflineHotel(test_config, monkeypatch)
    h.emit("notice", text="Room 202 must be empty and clean at 09:45 for 30 minutes.")
    h.engine.initialize()
    h.tick()
    n = next(iter(h.engine.state.notices.values()))
    if violation == "during_hold":
        h.tick(45)
        assert n.hold_verified
    h.rooms[202]["occupied_by"] = "unidentified"
    h.tick(46 if violation == "miss" else 5)
    assert n.outcome == "failed"
    h.rooms[202]["occupied_by"] = None
    h.tick(630 - h.now)
    assert n.expired and not n.resolved and n.failure_reason
    assert "outcome=failed" in h.engine.render_end_of_day_summary()
    assert not h.actions("assign")


@pytest.mark.parametrize("fault", ["before", "after", "reject"])
def test_assignment_outcomes(test_config, monkeypatch, fault):
    h = OfflineHotel(test_config, monkeypatch, [booking("incoming", "family")])
    h.emit("guest.arrived", booking_id="incoming")
    h.faults["assign"] = [fault]
    h.engine.initialize()
    h.tick()
    h.tick(5)
    assert len(h.actions("assign")) == (1 if fault == "after" else 2)
    if fault == "reject":
        assert h.actions("assign")[0]["room"] != h.actions("assign")[1]["room"]
    assert h.engine.state.bookings["incoming"].room == h.guests["incoming"]["room"]
    assert h.engine.state.bookings["incoming"].is_active_stay()
    assert not h.engine.state.uncertain_actions


def test_resources_safety_and_uncertainty(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("u",room=201), booking("v",room=302)])
    for r in (101, 205, 401):
        h.rooms[r]["clean"] = False
    h.emit("message.received", message_id="a", booking_id="u", text="The TV is broken.")
    h.emit("message.received", message_id="b", booking_id="v", text="My socket is sparking!")
    h.emit("message.received", message_id="c", booking_id="u", text="Please refund last night.")
    h.faults.update(clean=["after"], reply=["after"], repair=["after"])
    h.engine.initialize()
    h.tick()
    assert len(h.cleaning) == 2 and len(h.repairing) == 1
    assert h.actions("repair") == [{"room": 302}]
    assert h.replies["b"]["escalate"] and "safety" in h.replies["b"]["topics"]
    assert h.replies["c"]["escalate"] and "cannot authorize" in h.replies["c"]["text"]
    h.tick(12)
    assert len(h.actions("clean")) == 2
    assert all(m.replied for m in h.engine.state.messages.values())
    h.tick(19)
    assert len(h.actions("clean")) == 3
    h.tick(15)
    assert h.actions("repair") == [{"room": 302}, {"room": 201}]
    h.tick(45)
    assert all(r["clean"] for r in h.rooms.values())
    assert not h.engine.state.repairs and not h.engine.state.uncertain_actions
    assert len(h.engine.state.completed_repairs) == 2


def test_manual_pause_monitor_resume_and_exit(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("entry")])
    h.engine.initialize()
    manual = h.engine.manual
    manual.enqueue_command("pause")
    h.emit("guest.arrived", booking_id="entry")
    h.emit("notice", text="Do not enter room 102 until 10:00.")
    h.tick()
    assert not h.actions("assign") and "entry" in manual.execute_command("tasks")
    n = next(iter(h.engine.state.notices.values()))
    manual.execute_command("notice-ack " + n.notice_id)
    manual.execute_command("unblock 102")
    assert not n.resolved and h.engine.state.is_assignment_blocked(102)
    assert h.engine.state.is_cleaning_blocked(102)
    manual.enqueue_command("resume")
    h.tick(1)
    assert len(h.actions("assign")) == 1
    manual.enqueue_command("quit")
    h.tick()
    assert manual.flags.stop_requested


@pytest.mark.parametrize(("text", "floors", "size"), [
    ("Nothing above the second floor please", {1, 2}, "single"),
    ("Nothing above floor 2", {1, 2}, "single"),
    ("No lower than the third floor", {3, 4}, "single"),
    ("I must be on the second floor", {2}, "single"),
    ("Floor 3 only", {3}, "single"),
    ("I cannot use stairs", {1}, "single"),
    ("I can't climb the stairs and require a larger bed", {1}, "double"),
    ("I do not need step-free access", {1, 2, 3, 4}, "single"),
    ("Floor 2 or higher and at most the third floor. Need a double bed", {2, 3}, "double"),
    ("I prefer floor 3 or higher if possible", {1, 2, 3, 4}, "single"),
    ("An upgrade would be nice if possible", {1, 2, 3, 4}, "single"),
    ("Another guest is joining us and we require a bigger room", {1, 2, 3, 4}, "double"),
    ("We need a double room with a bigger bed than I booked", {1, 2, 3, 4}, "double"),
    ("Wheelchair required and floor 4 only", set(), "single"),
])
def test_constraints_at_http_boundary(test_config, monkeypatch, text, floors, size):
    h = OfflineHotel(test_config, monkeypatch, [booking("guest", comment=text)])
    h.emit("guest.arrived", booking_id="guest")
    h.engine.initialize()
    b = h.engine.state.bookings["guest"]
    eligible = {r for r in h.rooms if h.engine.allocator.validate_assignment(h.engine.state, b, r).ok}
    assert eligible == {r for r, row in h.rooms.items() if row["floor"] in floors
                        and (size == "single" or row["type"] != "single")}
    h.tick()
    if floors:
        assert h.actions("assign")[0]["room"] in eligible
    else:
        assert not h.actions("assign") and b.assignment_blocker


def test_staff_windows_and_overlapping_notices(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch)
    for r in (101, 201, 301):
        h.rooms[r]["clean"] = False
    h.emit("notice", text="One cleaner is unavailable until 09:15.")
    h.emit("notice", text="Do not clean room 101 until 09:25.")
    h.emit("notice", text="Room 101 closed until 10:00.")
    h.engine.initialize()
    h.tick()
    assert len(h.cleaning) == 1 and 101 not in h.cleaning
    assert h.engine.state.is_cleaning_blocked(101)
    h.tick(16)
    assert len(h.cleaning) == 2 and 101 not in h.cleaning
    h.tick(15)
    assert 101 in h.cleaning and h.engine.state.is_assignment_blocked(101)
    h.tick(30)
    assert not h.engine.state.is_assignment_blocked(101)


def test_repair_notice_deadline_and_hold(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch)
    h.emit("notice", text="Room 401 has a broken lock. Repair by 1:15 pm and block until 2:30 pm.")
    h.engine.initialize()
    h.tick()
    n = next(iter(h.engine.state.notices.values()))
    assert n.deadline_min == 795 and n.hold_until_min == 870
    assert h.actions("repair") == [{"room": 401}]
    h.tick(46)
    assert n.verified_complete and not n.resolved
    h.tick(209)
    h.tick(75)
    assert n.resolved and n.outcome == "satisfied"


def test_urgent_move_and_arrival_compete(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [
        booking("waiting", "double"), booking("moving", "double", room=203)])
    for r, rs in h.rooms.items():
        if r not in (203, 303):
            rs["occupied_by"] = f"resident-{r}"
    h.emit("guest.arrived", at=515, booking_id="waiting")
    h.emit("notice", text="Room 203 must be empty and clean by 09:30.")
    h.engine.initialize()
    h.tick()
    assert h.actions("assign") == [{"booking_id": "moving", "room": 303}]
    assert h.actions("clean") == [{"room": 203}]
    assert h.engine.state.bookings["waiting"].assignment_blocker


def test_missing_comment_in_versioned_report_blocks_action(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("partial", comment="Floor 4 only")])
    del h.report[0]["comment"]
    h.emit("guest.arrived", booking_id="partial")
    h.engine.initialize()
    h.tick()
    assert not h.actions("assign")
    h.advance(5)
    h.publish()
    h.tick()
    assert h.actions("assign")[0]["room"] // 100 == 4


def test_double_timeout_releases_worker_and_flags_review(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch)
    h.faults["repair"] = ["before", "before"]
    h.emit("notice", text="Room 401 has a broken lock. Fix by 12:30.")
    h.engine.initialize()
    h.tick()
    h.tick(51)
    h.emit("notice", text="Room 205 has a broken tap. Fix by 12:30.")
    h.tick(51)
    assert h.engine.state.repairs[401].status == "needs_review"
    assert [a["room"] for a in h.actions("repair")] == [401, 401, 205]


def test_malformed_room_snapshot_prevents_startup(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("g")])
    h.emit("guest.arrived", booking_id="g")
    h.rooms.pop(102)
    with pytest.raises(ApiError, match="Incomplete"):
        h.engine.initialize()
    assert not h.actions("assign")


def test_full_offline_day_and_shutdown(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("old", "family", room=305),
                                               booking("new", "double", True)])
    h.emit("guest.arrived", booking_id="new")
    h.emit("notice", text="Keep all family rooms on floor 3 empty and clean by 11:00 for one hour.")
    h.engine.initialize()
    h.tick()
    n = next(iter(h.engine.state.notices.values()))
    assert n.affected_rooms == {305}
    assert h.guests["new"]["room"] in (103, 104, 105)
    assert h.guests["old"]["room"] in (105, 205, 405)
    while h.now < 1320:
        if h.now == 600:
            h.emit("message.received", message_id="help", booking_id="new", text="My shower is broken.")
        if h.now == 900:
            r = h.guests["old"]["room"]
            h.rooms[r].update(clean=False, occupied_by=None)
            h.guests["old"].update(status="checked_out", room=None)
            h.emit("guest.checked_out", booking_id="old", room=r)
        if h.now % 60 == 0:
            h.publish()
        h.tick(5)
        if 660 <= h.now < 720:
            assert not h.rooms[305]["occupied_by"] and h.rooms[305]["clean"]
    assert h.engine.state.day_finished and n.outcome == "satisfied"
    assert len(h.actions("repair")) == len(h.actions("reply")) == 1
    assert len(h.actions("assign")) == len(h.actions("clean")) == 2
    assert all(r["clean"] for r in h.rooms.values())


def test_offline_cli_startup_with_listener(test_config, monkeypatch):
    import io
    import main

    h = OfflineHotel(test_config, monkeypatch)
    monkeypatch.setattr(main.Config, "from_env", lambda **kwargs: test_config)
    monkeypatch.setattr(main, "HotelApiClient", lambda config: h.client)
    monkeypatch.setattr("sys.stdin", io.StringIO("status\\n"))
    started = []
    start = main.ManualController.start_listener

    def observe(controller):
        start(controller)
        controller._thread.join(timeout=1)
        started.append(controller)

    monkeypatch.setattr(main.ManualController, "start_listener", observe)
    assert main.main(["--once", "--no-llm"]) == 0
    assert started and started[0]._queue.empty() and h.closed
    assert {path for _, _, path, _ in h.calls} == {"status", "rooms", "bookings", "events"}


def test_notice_with_unknown_target_needs_review(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch)
    h.emit("notice", text="Evacuate the west wing until 11:30.")
    h.engine.initialize()
    h.tick()
    n = next(iter(h.engine.state.notices.values()))
    assert n.outcome == "pending" and n.requires_manual_review
    h.tick(155)
    assert n.expired and n.outcome == "expired" and not n.resolved


def test_confirmation_lost_during_relocation(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("tenant", "double", room=403)])
    h.emit("notice", text="Room 403 must be empty and clean at 11:00 for 30 minutes.")
    h.faults["assign"] = ["after"]
    h.engine.initialize()
    h.tick()
    assert not h.actions("clean")
    h.tick(1)
    assert len(h.actions("assign")) == 1
    assert h.actions("clean") == [{"room": 403}]
    assert h.engine.state.stats["relocations_made"] == 1
    h.tick(31)
    h.tick(88)
    h.tick(30)
    assert next(iter(h.engine.state.notices.values())).outcome == "satisfied"


def test_rate_limiter_mixed_traffic_and_page_retry(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking(f"arr-{i}") for i in range(5)], 1)
    stamps = []
    acquire = h.client.rate_limiter.acquire

    def tracked():
        wait = acquire()
        stamps.append(h.seconds)
        return wait

    monkeypatch.setattr(h.client.rate_limiter, "acquire", tracked)
    h.faults["bookings", 2] = [Response(503, {"error": "transient"})]
    h.emit("guest.arrived", booking_id="arr-4")
    h.engine.initialize()
    h.tick()
    assert len(stamps) == len(h.calls) and len(h.actions("assign")) == 1
    assert all(t2 - t1 >= 1.0 for t1, t2 in zip(stamps, stamps[4:]))


def test_closure_allows_existing_guests_to_stay(test_config, monkeypatch):
    h = OfflineHotel(test_config, monkeypatch, [booking("tenant", room=201)])
    h.emit("notice", text="No new guests in room 201 until noon. Do not move guests already there.")
    h.engine.initialize()
    h.tick()
    assert h.engine.state.is_assignment_blocked(201)
    assert not h.actions("assign") and not h.actions("clean") and not h.actions("repair")
    assert h.rooms[201]["occupied_by"] == "tenant"
    h.tick(180)
    assert not h.engine.state.is_assignment_blocked(201)
