"""Domain models and hotel-time helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from config import ROOM_TYPE_RANK, VALID_ROOMS


_HHMM_RE = re.compile(r"(?:^|[T\s])(\d{1,2}):(\d{2})(?::(\d{2}))?")


def parse_hotel_time(value: Any) -> int | None:
    """Parse a hotel timestamp/time string into integer minutes since 00:00.

    Accepts formats like:
    - "06:15", "6:15", "14:30:00"
    - "2026-01-01T14:30:00Z", "2026-01-01 14:30:00+00:00"
    - int/float (already minutes since midnight)
    Returns None if unparseable.
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)

    text = str(value).strip()
    if not text:
        return None

    clock12 = re.fullmatch(r"(\d{1,2})(?::(\d{2})(?::\d{2})?)?\s*([ap])\.?m\.?", text, re.I)
    if clock12:
        h, m = int(clock12[1]), int(clock12[2] or 0)
        if 1 <= h <= 12 and m < 60:
            return (h % 12 + (12 if clock12[3].lower() == "p" else 0)) * 60 + m
        return None

    # Try ISO datetime first if 'T' or '-' is present
    if "T" in text or (len(text) > 8 and "-" in text):
        try:
            iso_norm = text.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_norm)
            return dt.hour * 60 + dt.minute
        except ValueError:
            pass

    match = _HHMM_RE.search(text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return hour * 60 + minute

    return None


def format_hotel_time(minutes: int | None) -> str:
    """Format minutes since midnight as HH:MM."""
    if minutes is None:
        return "??:??"
    clamped = max(0, minutes)
    hours, mins = divmod(clamped, 60)
    return f"{hours:02d}:{mins:02d}"


def room_floor(room_number: int) -> int:
    """Return floor number (1..4) for a valid room number."""
    return room_number // 100


def room_type_from_number(room_number: int) -> str:
    """Infer room type from room number unit digit."""
    unit = room_number % 10
    if unit in (1, 2):
        return "single"
    if unit in (3, 4):
        return "double"
    if unit == 5:
        return "family"
    raise ValueError(f"Invalid room unit for room {room_number}")


def normalize_room_type(value: Any, default: str = "single") -> str:
    """Normalize room type strings like 'Single', 'double', 'FAMILY'."""
    if not value:
        return default
    norm = str(value).strip().lower()
    if norm in ROOM_TYPE_RANK:
        return norm
    if "fam" in norm:
        return "family"
    if "doub" in norm or "twin" in norm or "queen" in norm or "king" in norm:
        return "double"
    if "sing" in norm:
        return "single"
    return default


def normalize_status(value: Any) -> str:
    status = str(value or "unknown").strip().lower()
    return {"in_house": "staying", "canceled": "cancelled",
            "departed": "left", "left_unassigned": "left", "no_show": "left"}.get(status, status)


TERMINAL_BOOKING_STATUSES = {"checked_out", "cancelled", "left", "expired"}


def is_valid_room(room_number: int) -> bool:
    """Return True if room_number is one of the 20 hotel rooms."""
    return room_number in VALID_ROOMS


@dataclass
class BookingConstraints:
    """Parsed constraints and preferences derived from a booking's comment and fields."""

    required_min_type: str = "single"
    require_step_free: bool = False
    allowed_floors: set[int] | None = None
    forbidden_floors: set[int] = field(default_factory=set)
    required_room: int | None = None
    forbidden_rooms: set[int] = field(default_factory=set)
    preferred_floors: set[int] = field(default_factory=set)
    prefer_high_floor: bool = False
    prefer_low_floor: bool = False
    prefer_quiet: bool = False
    prefer_upgrade: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class RoomState:
    """Current physical and operational state of one hotel room."""

    room: int
    floor: int
    room_type: str
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False

    # Local tracking fields
    dirty_since_min: int | None = None
    cleaning_dispatched_min: int | None = None
    cleaning_expected_finish_min: int | None = None
    repair_in_progress: bool = False
    repair_dispatched_min: int | None = None
    repair_expected_finish_min: int | None = None
    assignment_blocked: bool = False
    cleaning_blocked: bool = False
    block_reason: str = ""
    block_until_min: int | None = None
    observed_at_min: int | None = None
    occupancy_changed_min: int | None = None
    restrictions: dict[str, tuple[str, int | None, bool, bool]] = field(default_factory=dict)
    block_source: str = ""  # "manual" | "notice" | "maintenance"

    @property
    def blocked(self) -> bool:
        return self.assignment_blocked

    @blocked.setter
    def blocked(self, value: bool) -> None:
        self.assignment_blocked = value

    @classmethod
    def default(cls, room_number: int) -> "RoomState":
        return cls(
            room=room_number,
            floor=room_floor(room_number),
            room_type=room_type_from_number(room_number),
        )


@dataclass
class Booking:
    """Local authoritative representation of a booking (None means unknown)."""

    booking_id: str
    guest: str = ""
    room_type: str | None = None
    children: int | None = None
    step_free: bool | None = None
    nights: int | None = None
    status: str = "unknown"  # unknown, expected, confirmed, arrived, staying, checked_out, cancelled
    room: int | None = None
    comment: str = ""
    arrival_time: str | None = None
    arrival_min: int | None = None
    checkout_due: str | None = None
    checkout_due_min: int | None = None

    # Operational metadata
    arrived_at_min: int | None = None
    relocation_required: bool = False
    relocation_reason: str = ""
    relocation_deadline_min: int | None = None

    # Event ordering / stale-snapshot / tombstone protection
    touched_by_event: bool = False
    touched_fields: set[str] = field(default_factory=set)
    cancelled_at_min: int | None = None
    status_updated_at_min: int | None = None
    last_event_time_min: int | None = None
    last_event_seq: int = 0
    needs_recovery: bool = False

    field_versions: dict[str, tuple[int, int]] = field(default_factory=dict)
    comment_known: bool = True
    recovery_attempts: int = 0
    next_recovery: float = 0.0
    recovery_expired: bool = False
    assignment_blocker: str = ""

    def __post_init__(self) -> None:
        self.status = normalize_status(self.status)

    def has_known_requirements(self) -> bool:
        """True only when mandatory allocation requirements are actually known."""
        return self.room_type in ROOM_TYPE_RANK and type(self.step_free) is bool and self.comment_known

    def is_waiting_for_room(self) -> bool:
        """True if guest has arrived and still needs a room assigned."""
        return self.status == "arrived" and self.room is None

    def is_active_stay(self) -> bool:
        """True if guest is currently staying in a room."""
        return self.status == "staying" and self.room is not None

    def is_upcoming(self) -> bool:
        """True if booking is expected to arrive later today."""
        return self.status in ("expected", "confirmed", "booked", "pending", "reserved")


@dataclass
class GuestMessage:
    """Inbound guest message and reply tracking."""

    message_id: str
    booking_id: str
    text: str
    received_at_min: int
    deadline_min: int
    replied: bool = False
    reply_uncertain: bool = False
    uncertain_attempts: int = 0
    next_recovery_at_real: float = 0.0
    uncertain_reason: str = ""
    reply_topics: list[str] = field(default_factory=list)
    escalate: bool = False
    reply_text: str = ""
    replied_at_min: int | None = None


@dataclass
class RepairTask:
    """Maintenance task for a hotel room."""

    room: int
    reason: str
    reported_at_min: int
    deadline_min: int
    safety_related: bool = False
    source_message_id: str | None = None
    source_notice_id: str | None = None
    status: str = "pending"  # pending, in_progress, uncertain, completed
    dispatched_at_min: int | None = None
    completed_at_min: int | None = None
    uncertain_since_min: int | None = None
    uncertain_attempts: int = 0


@dataclass
class OperationalNotice:
    """Unexpected operational notice received via the event stream."""

    notice_id: str
    text: str
    received_at_min: int
    deadline_min: int | None = None
    deadline_raw: str | None = None
    hold_duration_min: int | None = None
    hold_until_min: int | None = None
    affected_rooms: set[int] = field(default_factory=set)
    affected_floors: set[int] = field(default_factory=set)
    prevent_new_assignments: bool = False
    relocate_occupants: bool = False
    require_empty: bool = False
    require_clean: bool = False
    block_cleaning: bool = False
    block_entry: bool = False
    require_repair: bool = False
    safety_related: bool = False
    is_inspection: bool = False
    verified_complete: bool = False
    requirements_met_at_min: int | None = None
    action_summary: list[str] = field(default_factory=list)
    auto_handled: bool = False
    requires_manual_review: bool = False
    acknowledged: bool = False
    resolved: bool = False
    outcome: str = "pending"  # pending, in_progress, satisfied, failed, expired
    failure_reason: str = ""
    expired: bool = False
    hold_verified: bool = False
    cleaner_limit: int | None = None
    repair_limit: int | None = None
    processed: bool = False
    expires_at_min: int | None = None


@dataclass
class UncertainAction:
    """Tracks a POST action whose network/server outcome was uncertain."""

    action_type: str  # "assign" | "clean" | "repair" | "reply"
    target_id: str    # booking_id, room str, or message_id
    payload: dict[str, Any]
    attempted_at_real: float
    hotel_time_min: int | None
    reconciled: bool = False
    notes: str = ""
