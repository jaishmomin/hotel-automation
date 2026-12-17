"""Housekeeping scheduler and validator for the 2-cleaner hotel team."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config import CLEANING_DEADLINE_MIN, CLEANING_DURATION_MIN, ROOM_TYPE_RANK
from models import RoomState, format_hotel_time
from room_allocator import ValidationResult, parse_booking_constraints
from state_manager import HotelStateManager


logger = logging.getLogger("hotel.housekeeping")


@dataclass
class CleaningPlan:
    room: int
    priority_score: float
    reason: str


class HousekeepingManager:
    """Schedules cleaning dispatches within cleaner capacity and 4-hour deadlines."""

    def validate_clean_dispatch(self, state: HotelStateManager, room_no: int) -> ValidationResult:
        """Validate all rules before calling POST /clean."""
        reasons: list[str] = []
        if room_no not in state.rooms:
            return ValidationResult(False, [f"Invalid room number {room_no}"])

        rs = state.rooms[room_no]
        if state.reserved_room(room_no):
            reasons.append("Room has an uncertain operation")
        if rs.occupied_by is not None:
            reasons.append(f"Room {room_no} is occupied by {rs.occupied_by}")

        for b in state.bookings.values():
            if b.status == "staying" and b.room == room_no:
                reasons.append(f"Room {room_no} has staying guest {b.booking_id}")
                break

        if rs.clean:
            reasons.append(f"Room {room_no} is already clean")

        if rs.cleaner_inside or rs.cleaning_dispatched_min is not None:
            reasons.append(f"Room {room_no} already has a cleaner inside/dispatched")

        if state.is_cleaning_blocked(room_no):
            reasons.append(f"Room {room_no} is blocked from cleaning ({rs.block_reason or 'notice/manual'})")

        if state.active_cleaners_count() >= state.effective_max_cleaners:
            reasons.append(
                f"All {state.effective_max_cleaners} cleaners are currently busy"
            )

        return ValidationResult(ok=(len(reasons) == 0), reasons=reasons)

    def _room_serves_booking(self, rs: RoomState, booking) -> bool:
        if not booking.has_known_requirements():
            return False
        c = parse_booking_constraints(booking)
        if ROOM_TYPE_RANK[rs.room_type] < ROOM_TYPE_RANK[c.required_min_type]:
            return False
        if c.require_step_free and rs.floor != 1:
            return False
        if c.allowed_floors is not None and rs.floor not in c.allowed_floors:
            return False
        if rs.floor in c.forbidden_floors:
            return False
        if rs.room in c.forbidden_rooms:
            return False
        if c.required_room is not None and rs.room != c.required_room:
            return False
        return True

    def plan_cleanings(self, state: HotelStateManager, now_mon: float) -> list[CleaningPlan]:
        """Select up to available cleaner slots of highest-priority dirty rooms."""
        available_slots = state.effective_max_cleaners - state.active_cleaners_count()
        if available_slots <= 0:
            return []

        dirty_rooms = [
            rs
            for rs in state.get_dirty_rooms()
            if now_mon >= state.clean_cooldowns.get(rs.room, 0.0)
        ]
        if not dirty_rooms:
            return []

        waiting = state.get_waiting_arrivals() + state.get_relocation_candidates()
        upcoming = state.get_upcoming_bookings()

        # Count clean available rooms per capability to spot bottlenecks
        clean_free = [
            r
            for r in state.rooms.values()
            if r.clean
            and r.occupied_by is None
            and not r.cleaner_inside
            and not state.is_room_blocked(r.room)
            and r.room not in state.repairs
        ]

        scored: list[CleaningPlan] = []
        for rs in dirty_rooms:
            val = self.validate_clean_dispatch(state, rs.room)
            if not val.ok:
                continue

            dirty_since = rs.dirty_since_min if rs.dirty_since_min is not None else state.hotel_time_min
            deadline = dirty_since + CLEANING_DEADLINE_MIN
            notice_deadlines = [
                n.deadline_min
                for n in state.notices.values()
                if not n.resolved and not n.expired
                and n.require_clean
                and rs.room in n.affected_rooms
                and n.deadline_min is not None
            ]
            effective_deadline = min([deadline, *notice_deadlines])
            mins_left = effective_deadline - state.hotel_time_min

            score = 0.0
            reasons: list[str] = []

            if notice_deadlines:
                notice_dl = min(notice_deadlines)
                latest_safe_start = notice_dl - CLEANING_DURATION_MIN
                if state.hotel_time_min >= latest_safe_start - 15:
                    score += 12_000 - mins_left * 15
                else:
                    score += 6_000 - mins_left * 5
                reasons.append(f"notice clean due {format_hotel_time(notice_dl)}")

            # 1. Hard deadline protection (job takes 30 min, must finish within 240 min)
            if mins_left <= CLEANING_DURATION_MIN + 15:
                score += 10_000 - mins_left * 10
                reasons.append(f"urgent cleaning deadline {format_hotel_time(effective_deadline)}")
            elif mins_left <= 90:
                score += 2_000 - mins_left * 5
                reasons.append(f"approaching deadline {format_hotel_time(effective_deadline)}")
            else:
                # Mild EDF term
                score += max(0, 500 - mins_left)

            # 2. Needed right now by an arrived waiting guest
            for wb in waiting:
                if self._room_serves_booking(rs, wb):
                    # Extra boost if no clean room currently matches wb
                    has_clean_match = any(self._room_serves_booking(cr, wb) for cr in clean_free)
                    if not has_clean_match:
                        score += 8_000
                        reasons.append(f"unblocks waiting guest {wb.booking_id}")
                        break
                    else:
                        score += 500

            # 3. Needed by upcoming arrivals (within 90 mins or scarce capability)
            imminent_needed = 0
            future_needed = 0
            for ub in upcoming:
                if self._room_serves_booking(rs, ub):
                    if ub.arrival_min is not None and (ub.arrival_min - state.hotel_time_min) <= 90:
                        imminent_needed += 1
                    else:
                        future_needed += 1

            clean_matching_supply = sum(
                1 for cr in clean_free if cr.room_type == rs.room_type and (rs.floor != 1 or cr.floor == 1)
            )
            if imminent_needed > clean_matching_supply:
                score += 3_000 + (imminent_needed - clean_matching_supply) * 250
                reasons.append("needed for imminent arrival")
            elif future_needed > clean_matching_supply:
                score += 600

            # 4. Avoid cleaning a room while repair person is actively inside unless deadline critical
            if rs.repair_in_progress and mins_left > 60:
                score -= 1_500
                reasons.append("repair in progress")

            # 5. Scarcity tie-breaker (floor 1 & family rooms are precious)
            if rs.floor == 1:
                score += 80
            if rs.room_type == "family":
                score += 60
            elif rs.room_type == "double":
                score += 30

            if not reasons:
                reasons.append(f"dirty since {format_hotel_time(dirty_since)} (due {format_hotel_time(deadline)})")

            scored.append(CleaningPlan(room=rs.room, priority_score=score, reason=", ".join(reasons)))

        scored.sort(key=lambda p: (-p.priority_score, p.room))
        return scored[:available_slots]
