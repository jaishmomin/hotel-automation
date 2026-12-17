"""Event-driven local state manager with stale-snapshot and duplicate protection."""

from __future__ import annotations

import logging
import time
from typing import Any

from config import (
    ARRIVAL_WAIT_DEADLINE_MIN,
    CLEANING_DEADLINE_MIN,
    CLEANING_DURATION_MIN,
    HOTEL_DAY_START_MIN,
    MAX_CLEANERS,
    MAX_REPAIR_STAFF,
    MESSAGE_DEADLINE_MIN,
    REPAIR_DEADLINE_MIN,
    REPAIR_DURATION_MIN,
    VALID_ROOMS,
)
from models import (
    Booking,
    GuestMessage,
    OperationalNotice,
    RepairTask,
    RoomState,
    UncertainAction,
    format_hotel_time,
    is_valid_room,
    normalize_room_type,
    normalize_status,
    TERMINAL_BOOKING_STATUSES,
    parse_hotel_time,
)


logger = logging.getLogger("hotel.state")


class HotelStateManager:
    """Authoritative local state synchronized from events and snapshots."""

    def __init__(self) -> None:
        self.hotel_time_raw: str | None = None
        self.hotel_time_min: int = HOTEL_DAY_START_MIN
        self.day_finished: bool = False

        self.rooms: dict[int, RoomState] = {r: RoomState.default(r) for r in VALID_ROOMS}
        self.bookings: dict[str, Booking] = {}
        self.missed_arrivals: dict[str, int] = {}
        self.messages: dict[str, GuestMessage] = {}
        self.repairs: dict[int, RepairTask] = {}  # active/pending repair keyed by room
        self.completed_repairs: list[RepairTask] = []
        self.notices: dict[str, OperationalNotice] = {}

        self.processed_event_ids: set[str] = set()
        self.event_cursor: int | str = 0
        self._event_seq: int = 0
        self._notice_seq: int = 0
        self._logged_schemas: set[str] = set()
        self.needs_immediate_booking_recovery: bool = False

        self.last_rooms_min: int | None = None
        self.last_report_min: int | None = None
        self.uncertain_actions: list[UncertainAction] = []
        self.rejected_pairs: dict[tuple[str, int], float] = {}
        self.assign_cooldowns: dict[str, float] = {}  # booking_id -> monotonic timestamp
        self.clean_cooldowns: dict[int, float] = {}
        self.repair_cooldowns: dict[int, float] = {}

        # Dynamic resource overrides (e.g. from operational notices)
        self.max_cleaners_override: int | None = None
        self.max_repair_override: int | None = None
        self.forbidden_floors: set[int] = set()

        # Counters for end-of-day summary
        self.stats: dict[str, int] = {
            "events_processed": 0,
            "duplicate_events_skipped": 0,
            "assignments_made": 0,
            "relocations_made": 0,
            "cleanings_dispatched": 0,
            "cleanings_completed": 0,
            "repairs_dispatched": 0,
            "repairs_completed": 0,
            "messages_received": 0,
            "messages_replied": 0,
            "messages_escalated": 0,
            "notices_received": 0,
        }

    # ------------------------------------------------------------------
    # Time and status helpers
    # ------------------------------------------------------------------

    def update_hotel_time(self, raw_time: str | None) -> None:
        if not raw_time:
            return
        parsed = parse_hotel_time(raw_time)
        if parsed is not None and parsed >= self.hotel_time_min:
            self.hotel_time_raw = str(raw_time)
            self.hotel_time_min = parsed
            self._expire_timed_blocks()
            self._expire_waits()

    def _expire_waits(self) -> None:
        """Close the 30-minute check-in window without inventing a departure event."""
        for b in self.bookings.values():
            if not b.is_waiting_for_room() or b.arrived_at_min is None:
                continue
            deadline = b.arrived_at_min + ARRIVAL_WAIT_DEADLINE_MIN
            if self.hotel_time_min < deadline:
                continue
            if any(a.action_type == "assign" and a.target_id == b.booking_id for a in self.uncertain_actions):
                continue  # The server may already have placed the guest.
            b.status = "wait_expired"
            b.recovery_expired = not b.has_known_requirements()
            self._record_missed_arrival(b, deadline)

    def _record_missed_arrival(self, b: Booking, deadline: int) -> None:
        if b.booking_id not in self.missed_arrivals:
            self.missed_arrivals[b.booking_id] = deadline
            logger.warning("Arrival window expired for %s at %s. Last blocker: %s",
                           b.booking_id, format_hotel_time(deadline), b.assignment_blocker or "none recorded")

    def update_status(self, payload: dict[str, Any]) -> None:
        self.update_hotel_time(payload.get("hotel_time"))
        if "status" not in self._logged_schemas:
            self._logged_schemas.add("status")
            logger.debug("Initial /status payload: %s", payload)

        was_finished = self.day_finished
        for key in ("finished", "day_finished", "is_finished", "ended", "done", "day_over", "completed", "over"):
            if key in payload and isinstance(payload[key], bool) and payload[key]:
                self.day_finished = True
        for key in ("active", "running", "is_running"):
            if key in payload and isinstance(payload[key], bool) and not payload[key]:
                self.day_finished = True
        for key in ("status", "state", "phase", "day_status"):
            status_val = str(payload.get(key, "")).strip().lower()
            if status_val in ("finished", "ended", "completed", "closed", "done"):
                self.day_finished = True

        if self.day_finished and not was_finished:
            logger.info(
                "[%s] Simulation day reported finished by /status: %s",
                format_hotel_time(self.hotel_time_min),
                payload,
            )

    def _expire_timed_blocks(self) -> None:
        """Unblock rooms whose notice-driven block expiration time has passed."""
        for rs in self.rooms.values():
            for key, (_, until, _, _) in list(rs.restrictions.items()):
                if until is not None and self.hotel_time_min >= until:
                    self.unblock_room(rs.room, key)

    def _capacity(self, default: int, attr: str) -> int:
        return min([default] + [
            getattr(n, attr) for n in self.notices.values()
            if getattr(n, attr) is not None and not n.expired
            and (n.expires_at_min is None or self.hotel_time_min < n.expires_at_min)
        ])

    @property
    def effective_max_cleaners(self) -> int:
        if self.max_cleaners_override is not None:
            return max(0, self.max_cleaners_override)
        return self._capacity(MAX_CLEANERS, "cleaner_limit")

    @property
    def effective_max_repair_staff(self) -> int:
        if self.max_repair_override is not None:
            return max(0, self.max_repair_override)
        return self._capacity(MAX_REPAIR_STAFF, "repair_limit")

    def active_cleaners_count(self) -> int:
        count = 0
        for r in self.rooms.values():
            if r.cleaner_inside:
                count += 1
            elif r.cleaning_dispatched_min is not None and not r.clean:
                # Count recently dispatched cleaning jobs even before /rooms catches up
                count += 1
        return count + sum(
            1 for a in self.uncertain_actions if a.action_type == "clean"
            and not self.rooms[int(a.target_id)].cleaner_inside
        )

    def reserved_room(self, room: int) -> bool:
        return any(a.action_type in ("assign", "clean") and a.payload.get("room") == room
                   for a in self.uncertain_actions)


    def active_repairs_count(self) -> int:
        return sum(
            1
            for task in self.repairs.values()
            if task.status in ("in_progress", "uncertain")
        )

    def is_assignment_blocked(self, room: int) -> bool:
        rs = self.rooms.get(room)
        if not rs:
            return True
        if rs.assignment_blocked:
            return True
        if rs.floor in self.forbidden_floors:
            return True
        return False

    def is_cleaning_blocked(self, room: int) -> bool:
        rs = self.rooms.get(room)
        if not rs:
            return True
        if rs.cleaning_blocked:
            return True
        if rs.floor in self.forbidden_floors:
            return True
        return False

    def is_room_blocked(self, room: int) -> bool:
        """Backward-compatible alias for assignment restriction checks."""
        return self.is_assignment_blocked(room)

    def block_room(
        self,
        room: int,
        reason: str,
        source: str = "manual",
        until_min: int | None = None,
        block_assignments: bool = True,
        block_cleaning: bool = False,
    ) -> bool:
        if not is_valid_room(room):
            return False
        rs = self.rooms[room]
        rs.restrictions[source] = (reason, until_min, block_assignments, block_cleaning)
        self._combine_blocks(rs)
        return True

    @staticmethod
    def _combine_blocks(rs: RoomState) -> None:
        blocks = list(rs.restrictions.values())
        rs.assignment_blocked = any(x[2] for x in blocks)
        rs.cleaning_blocked = any(x[3] for x in blocks)
        rs.block_source = ",".join(rs.restrictions)
        rs.block_reason = " / ".join(x[0] for x in blocks)
        rs.block_until_min = max((x[1] for x in blocks), default=None) if all(x[1] is not None for x in blocks) else None

    def unblock_room(self, room: int, source: str = "manual") -> bool:
        if not is_valid_room(room):
            return False
        rs = self.rooms[room]
        rs.restrictions.pop(source, None)
        self._combine_blocks(rs)
        return True

    # ------------------------------------------------------------------
    # Snapshot ingestion (GET /rooms and GET /bookings)
    # ------------------------------------------------------------------

    def apply_rooms_snapshot(self, hotel_time: str | None, raw_rooms: list[dict[str, Any]]) -> None:
        stamp = parse_hotel_time(hotel_time)
        if stamp is not None and self.last_rooms_min is not None and stamp < self.last_rooms_min:
            return
        self.update_hotel_time(hotel_time)
        seen: set[int] = set()
        now_mon = time.monotonic()

        if raw_rooms and "rooms" not in self._logged_schemas:
            self._logged_schemas.add("rooms")
            logger.debug("Sample /rooms item (count=%d): %s", len(raw_rooms), raw_rooms[0])

        for item in raw_rooms:
            room_val = item.get("room")
            if room_val is None:
                continue
            try:
                room_no = int(room_val)
            except (TypeError, ValueError):
                continue
            if not is_valid_room(room_no):
                continue

            rs = self.rooms[room_no]
            if stamp is not None and stamp < (rs.occupancy_changed_min or 0):
                continue
            if not {"occupied_by", "clean", "cleaner_inside"} <= item.keys():
                continue
            seen.add(room_no)
            rs.observed_at_min = stamp or self.hotel_time_min
            if "floor" in item and item["floor"] is not None:
                try:
                    rs.floor = int(item["floor"])
                except (TypeError, ValueError):
                    pass
            if "type" in item and item["type"]:
                rs.room_type = normalize_room_type(item["type"], default=rs.room_type)

            occ = item.get("occupied_by")
            rs.occupied_by = str(occ) if occ not in (None, "") else None

            clean_val = bool(item.get("clean", rs.clean))
            cleaner_inside = bool(item.get("cleaner_inside", False))

            rs.clean = clean_val
            rs.cleaner_inside = cleaner_inside

            if rs.clean:
                rs.dirty_since_min = None
                rs.cleaning_dispatched_min = None
                rs.cleaning_expected_finish_min = None
            else:
                if rs.dirty_since_min is None:
                    rs.dirty_since_min = self.hotel_time_min
                # Clear stale local dispatch flag only if enough time passed and cleaner is not inside
                if (
                    not cleaner_inside
                    and rs.cleaning_dispatched_min is not None
                    and (self.hotel_time_min - rs.cleaning_dispatched_min) >= 2
                    and now_mon > self.clean_cooldowns.get(room_no, 0.0)
                ):
                    rs.cleaning_dispatched_min = None
                    rs.cleaning_expected_finish_min = None

        if seen:
            self.last_rooms_min = stamp or self.hotel_time_min
        self._reconcile_from_rooms(seen)
        self.reconcile_occupants(seen)

    def reconcile_occupants(self, seen: set[int] | None = None) -> None:
        """Physical occupancy takes precedence over an older booking report."""
        observed = [rs for rs in self.rooms.values() if rs.observed_at_min is not None
                    and (seen is None or rs.room in seen)]
        for rs in observed:
            if not rs.occupied_by:
                continue
            bid = rs.occupied_by
            b = self.bookings.setdefault(bid, Booking(bid, comment_known=False))
            if b.status in TERMINAL_BOOKING_STATUSES or (b.status_updated_at_min or 0) > rs.observed_at_min:
                continue
            if b.room != rs.room or b.status != "staying":
                self.missed_arrivals.pop(bid, None)
                b.status, b.room = "staying", rs.room
                b.status_updated_at_min = rs.observed_at_min
            b.needs_recovery = not b.has_known_requirements()
        observed_ids = {rs.room for rs in observed}
        for b in self.bookings.values():
            if b.is_active_stay() and b.room in observed_ids:
                rs = self.rooms[b.room]
                if rs.occupied_by != b.booking_id and rs.observed_at_min >= (b.status_updated_at_min or 0):
                    b.room = None
                    b.status = "unknown"
                    b.relocation_required = False

    def _reconcile_from_rooms(self, seen: set[int]) -> None:
        remaining: list[UncertainAction] = []
        for ua in self.uncertain_actions:
            if ua.reconciled:
                continue
            if ua.action_type in ("assign", "clean") and ua.payload.get("room") not in seen:
                remaining.append(ua)
                continue
            if ua.action_type == "assign":
                booking_id = str(ua.payload.get("booking_id", ""))
                room_no = int(ua.payload.get("room", 0))
                rs = self.rooms.get(room_no)
                if rs and rs.occupied_by == booking_id:
                    logger.info(
                        "Reconciled uncertain POST /assign: booking %s IS in room %d",
                        booking_id,
                        room_no,
                    )
                    self.mark_booking_assigned(booking_id, room_no)
                    ua.reconciled = True
                else:
                    if time.monotonic() < self.assign_cooldowns.get(booking_id, 0):
                        remaining.append(ua)
                        continue
                    logger.info("After cooldown, room %d still does not show %s. Re-evaluating assignment.",
                                room_no, booking_id)
                    self.assign_cooldowns.pop(booking_id, None)
                    ua.reconciled = True
            elif ua.action_type == "clean":
                room_no = int(ua.payload.get("room", 0))
                rs = self.rooms.get(room_no)
                if rs and (rs.cleaner_inside or rs.clean):
                    logger.info(
                        "Reconciled uncertain POST /clean: room %d cleaner_inside=%s clean=%s",
                        room_no,
                        rs.cleaner_inside,
                        rs.clean,
                    )
                    if rs.cleaner_inside and rs.cleaning_dispatched_min is None:
                        rs.cleaning_dispatched_min = self.hotel_time_min
                        rs.cleaning_expected_finish_min = self.hotel_time_min + CLEANING_DURATION_MIN
                    ua.reconciled = True
                else:
                    logger.info(
                        "Reconciled uncertain POST /clean: room %d has no cleaner inside; safe to retry",
                        room_no,
                    )
                    if rs:
                        rs.cleaning_dispatched_min = None
                        rs.cleaning_expected_finish_min = None
                    self.clean_cooldowns.pop(room_no, None)
                    if time.monotonic() - ua.attempted_at_real < 3:
                        remaining.append(ua)
                        continue
                    ua.reconciled = True
            else:
                remaining.append(ua)
        self.uncertain_actions = remaining

    def apply_bookings_snapshot(self, hotel_time: str | None, raw_bookings: list[dict[str, Any]],
                                report_time: str | None = None) -> None:
        self.update_hotel_time(hotel_time)
        stamp = parse_hotel_time(report_time)
        if stamp is not None:
            self.last_report_min = max(stamp, self.last_report_min or 0)
        for item in raw_bookings:
            bid = str(item.get("booking_id") or item.get("id") or "")
            if not bid:
                continue
            b = self._booking(bid)
            self._merge_fields(b, item, stamp if stamp is not None else -1, "report")
        self.reconcile_occupants()

    def _booking(self, bid: str) -> Booking:
        return self.bookings.setdefault(bid, Booking(bid, comment_known=False))

    def _merge_fields(self, b: Booking, item: dict[str, Any], stamp: int, source: str) -> None:
        """Order each field independently. A late create can fill gaps without undoing a change."""
        version = (stamp, {"report": 0, "create": 1, "arrival": 2, "change": 3}[source])
        fields = dict(item)
        if (source == "create" or (source == "report" and stamp == -1)) and "room_type" in item and "step_free" in item:
            # Legacy unversioned records and creation events can omit an optional comment.
            if not b.comment_known:
                fields.setdefault("comment", "")
        terminal = b.status in TERMINAL_BOOKING_STATUSES
        for key in ("guest", "room_type", "children", "step_free", "nights", "comment",
                    "arrival_time", "checkout_due", "status", "room"):
            if key not in fields or version < b.field_versions.get(key, (-2, 0)):
                continue
            value = fields[key]
            if key in ("status", "room"):
                if terminal or stamp < (b.status_updated_at_min if b.status_updated_at_min is not None else -1):
                    continue
                if b.status == "wait_expired" and (
                        key != "status" or normalize_status(value) not in TERMINAL_BOOKING_STATUSES):
                    continue
                if source in ("report", "create") and b.status in ("arrived", "staying"):
                    if not (source == "report" and key == "status" and stamp > (b.status_updated_at_min or 0)
                            and normalize_status(value) in TERMINAL_BOOKING_STATUSES):
                        continue
                if key == "room" and b.status == "staying" and source == "change":
                    # A room move needs corroboration from the physical room feed.
                    continue
                if key == "status":
                    value = normalize_status(value)
                    if value == "unknown" or (b.status in ("arrived", "staying") and
                            value != "staying" and value not in TERMINAL_BOOKING_STATUSES):
                        continue
                    if source != "report" or value in ("arrived", "staying") or value in TERMINAL_BOOKING_STATUSES:
                        b.status_updated_at_min = stamp
                    if value == "arrived" and b.arrived_at_min is None:
                        # A report already showing an arrival cannot restart the wait on download.
                        b.arrived_at_min = stamp if stamp >= 0 else self.hotel_time_min
                    if value in TERMINAL_BOOKING_STATUSES:
                        # Arrival and departure can be delivered together, before the next tick.
                        if b.is_waiting_for_room() and b.arrived_at_min is not None:
                            deadline = b.arrived_at_min + ARRIVAL_WAIT_DEADLINE_MIN
                            if stamp >= deadline:
                                self._record_missed_arrival(b, deadline)
                        b.relocation_required = False
                        b.room = None
                        terminal = True
                        if value == "cancelled":
                            b.cancelled_at_min = stamp
                elif value in (None, ""):
                    value = None
                else:
                    try:
                        value = int(value)
                    except (TypeError, ValueError):
                        continue
                    if not is_valid_room(value):
                        continue
            elif key == "room_type":
                value = normalize_room_type(value, default="")
                if not value:
                    continue
            elif key == "step_free":
                if type(value) is not bool:
                    continue
            elif key in ("children", "nights"):
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    continue
            elif key in ("arrival_time", "checkout_due"):
                if value is None and source != "change":
                    continue
                setattr(b, "arrival_min" if key == "arrival_time" else "checkout_due_min", parse_hotel_time(value))
            elif key == "comment":
                if value is None and source not in ("change", "report", "create"):
                    continue
                value = str(value or "")
                b.comment_known = True
            elif not value:
                continue
            setattr(b, key, value)
            b.field_versions[key] = version
            if source != "report":
                b.touched_fields.add(key)
        if source != "report":
            b.touched_by_event = True
            b.last_event_time_min = max(b.last_event_time_min or 0, stamp)
            b.last_event_seq = self._event_seq
        b.needs_recovery = not b.has_known_requirements()
        if not b.needs_recovery:
            b.recovery_attempts = 0
            b.next_recovery = 0.0
        elif source in ("change", "arrival") and not terminal:
            self.needs_immediate_booking_recovery = True

    def recovery_due(self, now: float) -> list[Booking]:
        due = []
        for b in self.bookings.values():
            if b.has_known_requirements() or not (b.is_waiting_for_room() or b.relocation_required):
                continue
            deadline = b.relocation_deadline_min if b.relocation_required else (
                (b.arrived_at_min or b.status_updated_at_min or self.hotel_time_min) + ARRIVAL_WAIT_DEADLINE_MIN)
            if deadline is not None and self.hotel_time_min >= deadline:
                if not b.recovery_expired:
                    logger.error("Booking %s recovery deadline missed, missing requirements", b.booking_id)
                    b.recovery_expired = True
                continue
            if now >= b.next_recovery:
                due.append(b)
        return due

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------

    def ingest_events(
        self,
        events: list[dict[str, Any]],
        next_cursor: int | str | None = None,
    ) -> list[dict[str, Any]]:
        """Process new events idempotently, returning list of newly applied event dicts."""
        applied: list[dict[str, Any]] = []
        for event in events:
            raw_id = event.get("event_id")
            if raw_id is not None:
                eid = str(raw_id)
                if eid in self.processed_event_ids:
                    self.stats["duplicate_events_skipped"] += 1
                    logger.debug("Skipping duplicate event_id=%s", eid)
                    continue
            self._apply_single_event(event)
            if raw_id is not None:
                self.processed_event_ids.add(eid)
            self.stats["events_processed"] += 1
            applied.append(event)

        if next_cursor is not None:
            self.event_cursor = next_cursor
        return applied

    def _apply_single_event(self, event: dict[str, Any]) -> None:
        self._event_seq += 1
        etype = str(event.get("type", "")).strip()
        occurred_raw = event.get("occurred_at")
        occurred_min = parse_hotel_time(occurred_raw)
        if occurred_min is not None:
            # Update clock monotonically if event timestamp is present
            if occurred_min > self.hotel_time_min:
                self.update_hotel_time(str(occurred_raw))
        event_time = occurred_min if occurred_min is not None else self.hotel_time_min

        data = event.get("data")
        if not isinstance(data, dict):
            data = {}

        logger.info("[%s] EVENT %s: %s", format_hotel_time(event_time), etype, data)

        if etype == "booking.created":
            self._handle_booking_created(data, event_time)
        elif etype == "booking.changed":
            self._handle_booking_changed(data, event_time)
        elif etype == "booking.cancelled":
            self._handle_booking_cancelled(data, event_time)
        elif etype == "guest.arrived":
            self._handle_guest_arrived(data, event_time)
        elif etype in ("guest.left", "guest.departed"):
            bid = data.get("booking_id") or data.get("id")
            self._handle_booking_changed({"booking_id": bid, "status": "left"}, event_time)
        elif etype == "guest.checked_out":
            self._handle_guest_checked_out(data, event_time)
        elif etype == "message.received":
            self._handle_message_received(data, event_time)
        elif etype == "cleaning.finished":
            self._handle_cleaning_finished(data, event_time)
        elif etype == "repair.finished":
            self._handle_repair_finished(data, event_time)
        elif etype == "notice":
            self._handle_notice_event(data, event_time)
        else:
            logger.warning("Unhandled event type '%s': %s", etype, data)

    def _handle_booking_created(self, data: dict[str, Any], event_time: int) -> None:
        payload = data.get("booking") if isinstance(data.get("booking"), dict) else data
        bid = payload.get("booking_id") or payload.get("id")
        if not bid:
            logger.warning("booking.created missing booking_id: %s", data)
            return
        self._merge_fields(self._booking(str(bid)), payload, event_time, "create")

    def _handle_booking_changed(self, data: dict[str, Any], event_time: int) -> None:
        bid = data.get("booking_id") or data.get("id")
        if bid:
            changes = data.get("changes") if isinstance(data.get("changes"), dict) else data
            self._merge_fields(self._booking(str(bid)), changes, event_time, "change")

    def _handle_booking_cancelled(self, data: dict[str, Any], event_time: int) -> None:
        bid = data.get("booking_id") or data.get("id")
        if not bid:
            return
        booking_id = str(bid)
        booking = self.bookings.get(booking_id)
        if booking is None:
            booking = Booking(
                booking_id=booking_id,
                status="cancelled",
                touched_by_event=True,
                touched_fields={"status"},
                cancelled_at_min=event_time,
                status_updated_at_min=event_time,
            )
            self.bookings[booking_id] = booking
        else:
            if booking.status == "checked_out" or event_time < (booking.status_updated_at_min or 0):
                return
            # A cancellation alone does not prove the physical room is vacant.
            booking.status = "cancelled"
            booking.room = None
            booking.relocation_required = False
            booking.cancelled_at_min = event_time
            booking.status_updated_at_min = event_time
            booking.touched_by_event = True
            booking.touched_fields.add("status")
        booking.last_event_time_min = event_time
        booking.last_event_seq = self._event_seq

    def _handle_guest_arrived(self, data: dict[str, Any], event_time: int) -> None:
        bid = data.get("booking_id") or data.get("id")
        if not bid:
            return
        booking_id = str(bid)
        booking = self._booking(booking_id)
        self._merge_fields(booking, {k: v for k, v in data.items() if k not in ("room", "status")},
                           event_time, "arrival")
        if booking.status == "arrived" and booking.arrived_at_min is not None:
            booking.arrived_at_min = min(booking.arrived_at_min, event_time)
            return
        if (booking.status in TERMINAL_BOOKING_STATUSES or booking.status in ("staying", "wait_expired")
                or event_time < (booking.status_updated_at_min or 0)
                or booking.arrived_at_min is not None):
            return
        booking.room = None
        booking.status = "arrived"
        booking.arrived_at_min = event_time
        booking.status_updated_at_min = event_time
        booking.touched_by_event = True
        booking.touched_fields.add("status")
        booking.last_event_time_min = event_time
        booking.last_event_seq = self._event_seq
        booking.needs_recovery = not booking.has_known_requirements()
        if booking.needs_recovery:
            self.needs_immediate_booking_recovery = True
            logger.warning(
                "[%s] GUEST ARRIVED WITH UNKNOWN REQUIREMENTS: booking=%s (triggering immediate booking recovery)",
                format_hotel_time(event_time),
                booking_id,
            )
        logger.info(
            "[%s] GUEST ARRIVED: booking=%s guest=%r type=%s step_free=%s deadline=%s",
            format_hotel_time(event_time),
            booking_id,
            booking.guest,
            booking.room_type,
            booking.step_free,
            format_hotel_time(event_time + ARRIVAL_WAIT_DEADLINE_MIN),
        )

    def _handle_guest_checked_out(self, data: dict[str, Any], event_time: int) -> None:
        bid = data.get("booking_id") or data.get("id")
        raw_room = data.get("room")
        room_no: int | None = None
        if raw_room not in (None, ""):
            try:
                room_no = int(raw_room)
            except (TypeError, ValueError):
                room_no = None

        if bid:
            booking_id = str(bid)
            booking = self.bookings.get(booking_id)
            if booking is None:
                booking = Booking(booking_id=booking_id, status="checked_out", touched_by_event=True)
                self.bookings[booking_id] = booking
            else:
                if booking.status == "cancelled" or event_time < (booking.status_updated_at_min or 0):
                    return
                if room_no is None:
                    room_no = booking.room
                booking.status = "checked_out"
                booking.room = None
                booking.relocation_required = False
                booking.touched_by_event = True
            booking.last_event_time_min = event_time
            booking.last_event_seq = self._event_seq

        if room_no is not None and is_valid_room(room_no):
            rs = self.rooms[room_no]
            if (rs.occupied_by and rs.occupied_by != str(bid)) or event_time < max(
                    rs.occupancy_changed_min or 0, rs.observed_at_min or 0, rs.cleaning_dispatched_min or 0):
                return
            rs.occupancy_changed_min = event_time
            rs.occupied_by = None
            rs.clean = False
            rs.dirty_since_min = event_time
            logger.info(
                "[%s] CHECKOUT: room %d is now DIRTY (clean deadline %s)",
                format_hotel_time(event_time),
                room_no,
                format_hotel_time(event_time + CLEANING_DEADLINE_MIN),
            )

    def _handle_message_received(self, data: dict[str, Any], event_time: int) -> None:
        mid = data.get("message_id") or data.get("id")
        if not mid:
            logger.warning("message.received missing message_id: %s", data)
            return
        message_id = str(mid)
        if message_id in self.messages:
            return

        booking_id = str(data.get("booking_id") or "")
        text = str(data.get("text") or "").strip()
        msg = GuestMessage(
            message_id=message_id,
            booking_id=booking_id,
            text=text,
            received_at_min=event_time,
            deadline_min=event_time + MESSAGE_DEADLINE_MIN,
        )
        self.messages[message_id] = msg
        self.stats["messages_received"] += 1

    def _handle_cleaning_finished(self, data: dict[str, Any], event_time: int) -> None:
        raw_room = data.get("room")
        if raw_room is None:
            return
        try:
            room_no = int(raw_room)
        except (TypeError, ValueError):
            return
        if not is_valid_room(room_no):
            return

        rs = self.rooms[room_no]
        if event_time < max(rs.dirty_since_min or 0, rs.cleaning_dispatched_min or 0):
            return
        rs.clean = True
        rs.cleaner_inside = False
        rs.dirty_since_min = None
        rs.cleaning_dispatched_min = None
        rs.cleaning_expected_finish_min = None
        self.clean_cooldowns.pop(room_no, None)
        self.uncertain_actions = [a for a in self.uncertain_actions
                                  if not (a.action_type == "clean" and a.target_id == str(room_no))]
        self.stats["cleanings_completed"] += 1
        logger.info("[%s] CLEANING FINISHED: room %d is now CLEAN", format_hotel_time(event_time), room_no)

    def _handle_repair_finished(self, data: dict[str, Any], event_time: int) -> None:
        raw_room = data.get("room")
        if raw_room is None:
            return
        try:
            room_no = int(raw_room)
        except (TypeError, ValueError):
            return
        if not is_valid_room(room_no):
            return

        rs = self.rooms[room_no]
        active = self.repairs.get(room_no)
        if event_time < max(rs.repair_dispatched_min or 0, active.reported_at_min if active else 0):
            return
        rs.repair_in_progress = False
        self.uncertain_actions = [a for a in self.uncertain_actions
                                  if not (a.action_type == "repair" and a.target_id == str(room_no))]
        rs.repair_dispatched_min = None
        rs.repair_expected_finish_min = None
        self.repair_cooldowns.pop(room_no, None)

        task = self.repairs.pop(room_no, None)
        if task is not None:
            task.status = "completed"
            task.completed_at_min = event_time
            self.completed_repairs.append(task)
        self.stats["repairs_completed"] += 1
        logger.info("[%s] REPAIR FINISHED: room %d repaired", format_hotel_time(event_time), room_no)

    def _handle_notice_event(self, data: dict[str, Any], event_time: int) -> None:
        text = str(data.get("text") or data.get("notice") or "").strip()
        self._notice_seq += 1
        notice_id = f"notice-{self._notice_seq}"
        notice = OperationalNotice(
            notice_id=notice_id,
            text=text,
            received_at_min=event_time,
        )
        self.notices[notice_id] = notice
        self.stats["notices_received"] += 1

    # ------------------------------------------------------------------
    # State transitions triggered by our own API calls
    # ------------------------------------------------------------------

    def mark_booking_assigned(self, booking_id: str, room_no: int) -> None:
        booking = self.bookings.get(booking_id)
        if booking is None:
            return

        self.missed_arrivals.pop(booking_id, None)
        old_room = booking.room
        was_staying = booking.status == "staying" and old_room is not None
        if old_room is not None and old_room != room_no and old_room in self.rooms:
            old_rs = self.rooms[old_room]
            if old_rs.occupied_by == booking_id:
                old_rs.occupancy_changed_min = self.hotel_time_min
                old_rs.occupied_by = None
                old_rs.clean = False
                if old_rs.dirty_since_min is None:
                    old_rs.dirty_since_min = self.hotel_time_min

        booking.room = room_no
        booking.status_updated_at_min = self.hotel_time_min
        booking.field_versions.update(status=(self.hotel_time_min, 4), room=(self.hotel_time_min, 4))
        booking.status = "staying"
        booking.relocation_required = False
        booking.relocation_reason = ""
        booking.relocation_deadline_min = None
        booking.touched_by_event = True
        self.assign_cooldowns.pop(booking_id, None)
        booking.assignment_blocker = ""

        rs = self.rooms[room_no]
        rs.occupied_by = booking_id
        rs.occupancy_changed_min = self.hotel_time_min

        if was_staying and old_room != room_no:
            self.stats["relocations_made"] += 1
        else:
            self.stats["assignments_made"] += 1

    def mark_cleaning_dispatched(self, room_no: int) -> None:
        rs = self.rooms[room_no]
        rs.cleaner_inside = True
        rs.cleaning_dispatched_min = self.hotel_time_min
        rs.cleaning_expected_finish_min = self.hotel_time_min + CLEANING_DURATION_MIN
        self.clean_cooldowns.pop(room_no, None)
        self.stats["cleanings_dispatched"] += 1

    def enqueue_repair(
        self,
        room_no: int,
        reason: str,
        safety_related: bool = False,
        reported_at_min: int | None = None,
        deadline_min: int | None = None,
        source_message_id: str | None = None,
        source_notice_id: str | None = None,
    ) -> RepairTask | None:
        """Add or escalate a repair task for a room without duplicating dispatches."""
        if not is_valid_room(room_no):
            return None
        rep_time = reported_at_min if reported_at_min is not None else self.hotel_time_min
        dl = deadline_min if deadline_min is not None else (rep_time + REPAIR_DEADLINE_MIN)

        existing = self.repairs.get(room_no)
        if existing is not None:
            # Escalate priority / tighten deadline if new report is more urgent, but do not duplicate
            if safety_related and not existing.safety_related:
                existing.safety_related = True
            if dl < existing.deadline_min:
                existing.deadline_min = dl
            if reason and reason not in existing.reason:
                existing.reason = f"{existing.reason}; {reason}"
            return existing

        task = RepairTask(
            room=room_no,
            reason=reason,
            reported_at_min=rep_time,
            deadline_min=dl,
            safety_related=safety_related,
            source_message_id=source_message_id,
            source_notice_id=source_notice_id,
        )
        self.repairs[room_no] = task
        return task

    def mark_repair_dispatched(self, room_no: int) -> None:
        rs = self.rooms[room_no]
        self.uncertain_actions = [a for a in self.uncertain_actions
                                  if not (a.action_type == "repair" and a.target_id == str(room_no))]
        rs.repair_in_progress = True
        rs.repair_dispatched_min = self.hotel_time_min
        rs.repair_expected_finish_min = self.hotel_time_min + REPAIR_DURATION_MIN
        if room_no in self.repairs:
            task = self.repairs[room_no]
            task.status = "in_progress"
            task.dispatched_at_min = self.hotel_time_min
        self.repair_cooldowns.pop(room_no, None)
        self.stats["repairs_dispatched"] += 1

    def confirm_existing_reply(self, message_id: str) -> None:
        # Use the original uncertain submission, never the text of a rejected retry.
        original = next((a.payload for a in self.uncertain_actions
                         if a.action_type == "reply" and a.target_id == message_id), {})
        self.mark_message_replied(message_id, original.get("topics", []),
                                  original.get("escalate", False), original.get("text", ""))
        logger.info("Hotel confirmed an existing reply for %s", message_id)

    def mark_message_replied(
        self,
        message_id: str,
        topics: list[str],
        escalate: bool,
        text: str,
    ) -> None:
        msg = self.messages.get(message_id)
        if msg is None:
            return
        self.uncertain_actions = [a for a in self.uncertain_actions
                                  if not (a.action_type == "reply" and a.target_id == message_id)]
        if msg.replied:
            return
        msg.replied = True
        msg.reply_uncertain = False
        msg.next_recovery_at_real = 0.0
        msg.uncertain_reason = ""
        msg.reply_topics = list(topics)
        msg.escalate = escalate
        msg.reply_text = text
        msg.replied_at_min = self.hotel_time_min
        self.stats["messages_replied"] += 1
        if escalate:
            self.stats["messages_escalated"] += 1

    def record_uncertain_post(
        self,
        action_type: str,
        target_id: str,
        payload: dict[str, Any],
        notes: str = "",
    ) -> None:
        now_mon = time.monotonic()
        self.uncertain_actions = [a for a in self.uncertain_actions
                                  if (a.action_type, a.target_id) != (action_type, target_id)]
        self.uncertain_actions.append(
            UncertainAction(
                action_type=action_type,
                target_id=target_id,
                payload=dict(payload),
                attempted_at_real=now_mon,
                hotel_time_min=self.hotel_time_min,
                notes=notes,
            )
        )
        if action_type == "assign":
            self.assign_cooldowns[target_id] = now_mon + 3.0
        elif action_type == "clean":
            self.clean_cooldowns[int(target_id)] = now_mon + 3.0
        elif action_type == "repair":
            room_no = int(target_id)
            self.repair_cooldowns[room_no] = now_mon + 8.0
            if room_no in self.repairs:
                task = self.repairs[room_no]
                task.status = "uncertain"
                task.uncertain_since_min = self.hotel_time_min
                task.uncertain_attempts += 1
        elif action_type == "reply":
            msg = self.messages.get(target_id)
            if msg:
                msg.reply_uncertain = True
                msg.uncertain_attempts += 1
                msg.uncertain_reason = notes
                # Bounded backoff before recovery probe (10s, 20s)
                msg.next_recovery_at_real = now_mon + (10.0 * msg.uncertain_attempts)

    def reconcile_uncertain_repairs(self) -> None:
        """Recover repairs whose POST /repair outcome was uncertain if repair.finished never came."""
        for task in self.repairs.values():
            if task.status not in ("uncertain", "in_progress"):
                continue
            started = task.uncertain_since_min if task.status == "uncertain" else task.dispatched_at_min
            if started is None or self.hotel_time_min - started < REPAIR_DURATION_MIN + 5:
                continue
            if task.status == "uncertain" and task.uncertain_attempts < 2:
                logger.warning("Re-opening uncertain repair for room %d after expected finish", task.room)
                task.status = "pending"
                self.repair_cooldowns.pop(task.room, None)
            else:
                # The staff slot is no longer reserved past the expected finish plus grace.
                # Keep the task visible and don't automatically replay an accepted repair.
                task.status = "needs_review"
                self.rooms[task.room].repair_in_progress = False
                logger.error("[!] Repair room %d missing completion event, requires review", task.room)

    def get_recoverable_uncertain_messages(self, now_mon: float) -> list[GuestMessage]:
        """Return uncertain messages eligible for bounded recovery verification."""
        recoverable = [
            m
            for m in self.messages.values()
            if not m.replied
            and m.reply_uncertain
            and m.uncertain_attempts <= 2
            and now_mon >= m.next_recovery_at_real
        ]
        recoverable.sort(key=lambda m: (m.deadline_min, m.received_at_min, m.message_id))
        return recoverable

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_waiting_arrivals(self) -> list[Booking]:
        """Return arrived guests waiting for a room, ordered by earliest arrival deadline."""
        self._expire_waits()  # Also covers late arrivals and freshly reconciled POSTs.
        waiting = [b for b in self.bookings.values() if b.is_waiting_for_room()]
        waiting.sort(key=lambda b: (b.arrived_at_min or 0, b.booking_id))
        return waiting

    def get_relocation_candidates(self) -> list[Booking]:
        """Return staying guests that must be relocated due to operational notices/hazards."""
        candidates = [
            b
            for b in self.bookings.values()
            if b.is_active_stay() and b.relocation_required
        ]
        candidates.sort(key=lambda b: (b.relocation_deadline_min or 9999, b.booking_id))
        return candidates

    def get_upcoming_bookings(self) -> list[Booking]:
        """Return confirmed/upcoming bookings not yet arrived or cancelled."""
        upcoming = [b for b in self.bookings.values() if b.is_upcoming()]
        upcoming.sort(key=lambda b: (b.arrival_min if b.arrival_min is not None else 9999, b.booking_id))
        return upcoming

    def get_pending_messages(self) -> list[GuestMessage]:
        """Return unreplied guest messages sorted by earliest response deadline."""
        pending = [
            m
            for m in self.messages.values()
            if not m.replied and not m.reply_uncertain
        ]
        pending.sort(key=lambda m: (m.deadline_min, m.received_at_min, m.message_id))
        return pending

    def get_dirty_rooms(self) -> list[RoomState]:
        """Return unoccupied, clean-eligible, dirty rooms not currently being cleaned."""
        dirty = [
            rs
            for rs in self.rooms.values()
            if not rs.clean
            and not rs.cleaner_inside
            and rs.cleaning_dispatched_min is None
            and rs.occupied_by is None
            and not self.is_cleaning_blocked(rs.room)
        ]
        return dirty
