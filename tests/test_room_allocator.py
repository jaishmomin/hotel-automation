"""Tests for room allocation constraints, comment parsing, and non-greedy matching."""

from __future__ import annotations

from models import Booking
from room_allocator import RoomAllocator, parse_booking_constraints
from state_manager import HotelStateManager


def test_step_free_guest_allocation_floor_1_only(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    # Mark all floor-1 rooms dirty except 102
    for r in (101, 103, 104, 105):
        clean_state.rooms[r].clean = False

    b = Booking(booking_id="B1", guest="Alice", room_type="single", step_free=True, status="arrived", arrived_at_min=480)
    clean_state.bookings["B1"] = b

    # Floor 2 must be rejected for step_free
    assert not allocator.validate_assignment(clean_state, b, 201).ok
    assert allocator.validate_assignment(clean_state, b, 102).ok

    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    assert len(plans) == 1
    assert plans[0].room == 102


def test_room_size_restrictions_upgrade_allowed_downgrade_rejected(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    double_b = Booking(booking_id="B2", room_type="double", step_free=False, status="arrived", arrived_at_min=480)
    family_b = Booking(booking_id="B3", room_type="family", step_free=False, status="arrived", arrived_at_min=480)

    # Double cannot be put into single (201), CAN go to double (203) or family (205)
    assert not allocator.validate_assignment(clean_state, double_b, 201).ok
    assert allocator.validate_assignment(clean_state, double_b, 203).ok
    assert allocator.validate_assignment(clean_state, double_b, 205).ok

    # Family cannot be put into single (201) or double (203), CAN go to family (205)
    assert not allocator.validate_assignment(clean_state, family_b, 201).ok
    assert not allocator.validate_assignment(clean_state, family_b, 203).ok
    assert allocator.validate_assignment(clean_state, family_b, 205).ok


def test_dirty_occupied_cleaner_inside_and_blocked_rejection(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    b = Booking(booking_id="B4", room_type="single", step_free=False, status="arrived", arrived_at_min=480)

    clean_state.rooms[201].clean = False
    assert not allocator.validate_assignment(clean_state, b, 201).ok

    clean_state.rooms[202].occupied_by = "OTHER"
    assert not allocator.validate_assignment(clean_state, b, 202).ok

    clean_state.rooms[203].cleaner_inside = True
    assert not allocator.validate_assignment(clean_state, b, 203).ok

    clean_state.block_room(204, "maintenance", source="notice")
    assert not allocator.validate_assignment(clean_state, b, 204).ok


def test_guest_comment_interpretation_hard_vs_soft() -> None:
    # Hard step-free from natural language comment even if step_free=False
    b1 = Booking(booking_id="C1", room_type="single", step_free=False, comment="Travelling with wheelchair, cannot climb stairs")
    c1 = parse_booking_constraints(b1)
    assert c1.require_step_free is True
    assert c1.allowed_floors == {1}

    # Forbidden floor & mandatory floor range
    b2 = Booking(booking_id="C2", room_type="double", comment="Not on ground floor; floor 3 or higher please")
    c2 = parse_booking_constraints(b2)
    assert 1 in c2.forbidden_floors
    assert 2 in c2.forbidden_floors

    # Soft preference: quiet / high floor
    b3 = Booking(booking_id="C3", room_type="single", comment="Would prefer a quiet high floor room if possible")
    c3 = parse_booking_constraints(b3)
    assert c3.prefer_high_floor is True
    assert c3.prefer_quiet is True
    assert c3.allowed_floors is None

    # Forbidden specific room
    b4 = Booking(booking_id="C4", room_type="double", comment="Avoid room 203 due to previous issue")
    c4 = parse_booking_constraints(b4)
    assert 203 in c4.forbidden_rooms


def test_multiple_simultaneous_arrivals_non_greedy_matching(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    # Leave ONLY 101 (floor 1 single) and 201 (floor 2 single) clean
    for r in clean_state.rooms:
        if r not in (101, 201):
            clean_state.rooms[r].clean = False

    # Guest A arrives first and prefers low floor (not step_free)
    # Guest B arrives simultaneously and REQUIRES step_free
    b_a = Booking(
        booking_id="A",
        guest="Prefers Low",
        room_type="single",
        step_free=False,
        comment="prefer low floor",
        status="arrived",
        arrived_at_min=480,
    )
    b_b = Booking(
        booking_id="B",
        guest="Needs StepFree",
        room_type="single",
        step_free=True,
        status="arrived",
        arrived_at_min=481,
    )
    clean_state.bookings["A"] = b_a
    clean_state.bookings["B"] = b_b

    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    assigned = {p.booking_id: p.room for p in plans}
    assert assigned == {"A": 201, "B": 101}


def test_preserves_scarce_family_and_floor1_for_upcoming_bookings(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    # Upcoming step_free and family bookings later today
    clean_state.bookings["UP_SF"] = Booking(
        booking_id="UP_SF", room_type="single", step_free=True, status="confirmed", arrival_time="11:00", arrival_min=660
    )
    clean_state.bookings["UP_FAM"] = Booking(
        booking_id="UP_FAM", room_type="family", step_free=False, status="confirmed", arrival_time="12:00", arrival_min=720
    )

    # Arriving single guest (not step_free)
    arr = Booking(booking_id="ARR1", room_type="single", step_free=False, status="arrived", arrived_at_min=480)
    clean_state.bookings["ARR1"] = arr

    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    assert len(plans) == 1
    chosen = clean_state.rooms[plans[0].room]
    assert chosen.floor > 1
    assert chosen.room_type == "single"


def test_dynamic_room_restrictions_block_and_unblock(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()
    b = Booking(booking_id="B5", room_type="single", step_free=False, status="arrived", arrived_at_min=480)
    clean_state.bookings["B5"] = b

    # Block entire floor 2 except nothing, and block 101-405 except 301
    for r in clean_state.rooms:
        if r != 301:
            clean_state.block_room(r, "test block", source="notice", until_min=600)

    plans = allocator.plan_assignments(clean_state, now_mon=10.0)
    assert len(plans) == 1
    assert plans[0].room == 301

    # Advance clock past 10:00 (600) -> timed blocks auto-expire
    clean_state.update_hotel_time("10:05")
    assert not clean_state.is_room_blocked(201)


def test_unknown_booking_requirements_are_never_assigned_with_fabricated_defaults(
    clean_state: HotelStateManager,
) -> None:
    allocator = RoomAllocator()
    unknown_b = Booking(booking_id="UNK1", guest="", room_type=None, step_free=None, status="arrived", arrived_at_min=480)
    clean_state.bookings["UNK1"] = unknown_b

    assert not unknown_b.has_known_requirements()
    assert not allocator.validate_assignment(clean_state, unknown_b, 201).ok
    assert allocator.plan_assignments(clean_state, now_mon=10.0) == []


def test_practice_comments_bigger_bed_floor_range_and_wheelchair(clean_state: HotelStateManager) -> None:
    allocator = RoomAllocator()

    # 1. Hugo Rossi (B5820): single booking + "My sister is joining me now, so we need a bigger bed than I booked."
    hugo = Booking(
        booking_id="B5820",
        guest="Hugo Rossi",
        room_type="single",
        step_free=False,
        comment="My sister is joining me now, so we need a bigger bed than I booked.",
        status="arrived",
        arrived_at_min=480,
    )
    c_hugo = parse_booking_constraints(hugo)
    assert c_hugo.required_min_type == "double"
    assert not allocator.validate_assignment(clean_state, hugo, 201).ok
    assert allocator.validate_assignment(clean_state, hugo, 203).ok

    # 2. "Street noise keeps me awake, so please put us on floor 3 or higher."
    noise_guest = Booking(
        booking_id="B_NOISE",
        guest="Light Sleeper",
        room_type="single",
        step_free=False,
        comment="Street noise keeps me awake, so please put us on floor 3 or higher.",
        status="arrived",
        arrived_at_min=481,
    )
    c_noise = parse_booking_constraints(noise_guest)
    assert {1, 2}.issubset(c_noise.forbidden_floors)
    assert c_noise.prefer_quiet is True
    assert not allocator.validate_assignment(clean_state, noise_guest, 201).ok
    assert allocator.validate_assignment(clean_state, noise_guest, 301).ok

    # 3. Wheelchair preserved (B5838)
    yusuf = Booking(
        booking_id="B5838",
        guest="Yusuf Murphy",
        room_type="single",
        step_free=False,
        comment="My father uses a wheelchair.",
        status="arrived",
        arrived_at_min=482,
    )
    c_yusuf = parse_booking_constraints(yusuf)
    assert c_yusuf.require_step_free is True
    assert c_yusuf.allowed_floors == {1}

    # 4. Exact floor and max floor constraints
    exact_fl = Booking(
        booking_id="B_EX",
        room_type="double",
        step_free=False,
        comment="Put us on floor 2",
        status="arrived",
        arrived_at_min=483,
    )
    assert parse_booking_constraints(exact_fl).allowed_floors == {2}
    assert not allocator.validate_assignment(clean_state, exact_fl, 303).ok
    assert allocator.validate_assignment(clean_state, exact_fl, 203).ok

    max_fl = Booking(
        booking_id="B_MAX",
        room_type="single",
        step_free=False,
        comment="2nd floor or lower please",
        status="arrived",
        arrived_at_min=484,
    )
    assert {3, 4}.issubset(parse_booking_constraints(max_fl).forbidden_floors)
