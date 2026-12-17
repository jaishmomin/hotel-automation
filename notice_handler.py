"""Generalized operational notice interpreter, planner, and lifecycle tracker."""

from __future__ import annotations

import logging
import re
from typing import Any

from config import CLEANING_DURATION_MIN, Config, REPAIR_DURATION_MIN, VALID_ROOMS
from llm_helper import LLMClient
from models import OperationalNotice, format_hotel_time, is_valid_room, parse_hotel_time, room_type_from_number
from state_manager import HotelStateManager


logger = logging.getLogger("hotel.notice")

_ROOM_RANGE_RE = re.compile(r"\brooms?\s+(\d{3})\s*(?:-|to|through)\s*(\d{3})\b", re.IGNORECASE)
_ROOM_LIST_RE = re.compile(r"\b([1-4]0[1-5])\b")
_FLOOR_NUM_RE = re.compile(
    r"\b(?:floors?\s*([1-4](?:\s*(?:,|and|&)\s*[1-4])*)|(1st|2nd|3rd|4th|first|second|third|fourth|ground)\s+floor)\b",
    re.IGNORECASE,
)
_TIME_24H_RE = re.compile(
    r"\b(by|before|until|till|at|deadline[:\s]*)\s*(\d{1,2}:\d{2})\b",
    re.IGNORECASE,
)
_TIME_12H_RE = re.compile(
    r"\b(by|before|until|till|at)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
    re.IGNORECASE,
)
_REL_MINUTES_RE = re.compile(
    r"\b(?:within|in)\s+(\d+|one|two|three|four|half\s+an?)\s*(minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_HOLD_DURATION_RE = re.compile(
    r"\b(?:stay\s+(?:that\s+way|empty|clean|clear|vacant|closed)|keep\s+(?:them|it|rooms?)?\s*(?:that\s+way|empty|clean|clear|closed)|hold\s+for|for)\s+"
    r"(\d+|one|two|three|four|an?|half\s+an?)\s*(minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_UNTIL_TIME_RE = re.compile(
    r"\buntil\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
    re.IGNORECASE,
)

_FLOOR_WORDS = {
    "1st": 1, "first": 1, "ground": 1,
    "2nd": 2, "second": 2,
    "3rd": 3, "third": 3,
    "4th": 4, "fourth": 4,
}

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "half a": 0.5, "half an": 0.5,
}


def _qty_to_float(token: str) -> float | None:
    t = token.strip().lower()
    if t in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[t])
    try:
        return float(t)
    except ValueError:
        return None


def _parse_time_token(token: str) -> int | None:
    token = token.strip().lower()
    m12 = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$", token)
    if m12:
        hr = int(m12.group(1))
        mn = int(m12.group(2) or 0)
        ampm = m12.group(3)
        if ampm == "pm" and hr < 12:
            hr += 12
        elif ampm == "am" and hr == 12:
            hr = 0
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            return hr * 60 + mn
    return parse_hotel_time(token)


class NoticeHandler:
    """Detects, interprets, executes, and verifies operational notices across their lifecycle."""

    def __init__(self, config: Config | None = None, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.llm_client = llm_client or (LLMClient(config) if config else None)
        self._warned_windows: set[str] = set()

    def process_notice(
        self,
        state: HotelStateManager,
        notice: OperationalNotice,
        use_llm: bool = True,
    ) -> OperationalNotice:
        """Analyze notice, build structured requirements, execute immediate actions, and alert."""
        self._extract_deadline_and_holding(notice)
        self._extract_targets(notice)

        llm_data: dict[str, Any] | None = None
        if use_llm and self.llm_client and self.llm_client.is_available():
            llm_data = self._try_llm_parse(notice, state.hotel_time_min)

        if llm_data:
            self._merge_llm_findings(notice, llm_data)

        self._classify_requirements(notice, llm_data)
        self._apply_requirements_to_state(state, notice)
        self.print_prominent_alert(notice, state.hotel_time_min)
        return notice

    def _extract_deadline_and_holding(self, notice: OperationalNotice) -> None:
        text = re.sub(r"\bnoon\b", "12:00", notice.text, flags=re.I)

        # Relative duration ("within 60 minutes", "within 2 hours")
        rel = _REL_MINUTES_RE.search(text)
        if rel:
            qty = _qty_to_float(rel.group(1))
            unit = rel.group(2).lower()
            if qty is not None:
                delta = int(round(qty * 60)) if unit.startswith("h") else int(round(qty))
                notice.deadline_min = notice.received_at_min + delta
                notice.deadline_raw = rel.group(0)

        # Absolute 24h ("by 15:00", "before 14:30", "at 17:15", "until 16:00")
        action_deadlines: list[tuple[int, str]] = []
        fallback_deadlines: list[tuple[int, str]] = []
        for m24 in _TIME_24H_RE.finditer(text):
            if re.match(r"\s*(?:am|pm)\b", text[m24.end():], re.I):
                continue
            prep = m24.group(1).strip().lower()
            parsed = parse_hotel_time(m24.group(2))
            if parsed is not None:
                if prep.startswith(("until", "till")):
                    fallback_deadlines.append((parsed, m24.group(2)))
                else:
                    action_deadlines.append((parsed, m24.group(2)))

        # Absolute 12h ("by 3pm", "at 5:15 pm")
        for m12 in _TIME_12H_RE.finditer(text):
            prep = m12.group(1).strip().lower()
            hr = int(m12.group(2))
            mn = int(m12.group(3) or 0)
            ampm = m12.group(4).lower()
            if ampm == "pm" and hr < 12:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
            if 0 <= hr <= 23 and 0 <= mn <= 59:
                parsed_12 = hr * 60 + mn
                if prep.startswith(("until", "till")):
                    fallback_deadlines.append((parsed_12, m12.group(0)))
                else:
                    action_deadlines.append((parsed_12, m12.group(0)))

        if action_deadlines:
            earliest = min(action_deadlines, key=lambda x: x[0])
            notice.deadline_min, notice.deadline_raw = earliest
        elif fallback_deadlines:
            notice.hold_until_min = notice.expires_at_min = min(fallback_deadlines)[0]

        # Explicit holding duration ("stay that way for one hour", "keep empty for 90 minutes")
        hold_m = _HOLD_DURATION_RE.search(text)
        if hold_m:
            qty = _qty_to_float(hold_m.group(1))
            unit = hold_m.group(2).lower()
            if qty is not None:
                hold_mins = int(round(qty * 60)) if unit.startswith("h") else int(round(qty))
                notice.hold_duration_min = hold_mins
                anchor = notice.deadline_min if notice.deadline_min is not None else notice.received_at_min
                notice.hold_until_min = anchor + hold_mins
                notice.expires_at_min = notice.hold_until_min

        # Explicit expiry ("until 16:00")
        until_m = _UNTIL_TIME_RE.search(text)
        if until_m:
            exp = _parse_time_token(until_m.group(1))
            if exp is not None and exp > notice.received_at_min:
                notice.expires_at_min = exp
                if notice.hold_until_min is None:
                    notice.hold_until_min = exp

    def _extract_targets(self, notice: OperationalNotice) -> None:
        text = notice.text

        for m in _ROOM_RANGE_RE.finditer(text):
            start_r, end_r = int(m.group(1)), int(m.group(2))
            if start_r <= end_r:
                for r in range(start_r, end_r + 1):
                    if is_valid_room(r):
                        notice.affected_rooms.add(r)

        for m in _ROOM_LIST_RE.finditer(text):
            r = int(m.group(1))
            if is_valid_room(r):
                notice.affected_rooms.add(r)

        for m in _FLOOR_NUM_RE.finditer(text):
            if m.group(1):
                for d in re.findall(r"[1-4]", m.group(1)):
                    notice.affected_floors.add(int(d))
            elif m.group(2):
                fl = _FLOOR_WORDS.get(m.group(2).lower())
                if fl:
                    notice.affected_floors.add(fl)

        lower = text.lower()
        types = {t for t in ("family", "double", "single") if t + " rooms" in lower}
        if types and not notice.affected_floors:
            notice.affected_rooms.update(r for r in VALID_ROOMS if room_type_from_number(r) in types)
        for fl in notice.affected_floors:
            for r in VALID_ROOMS:
                if r // 100 == fl and (not types or room_type_from_number(r) in types):
                    notice.affected_rooms.add(r)

    def _try_llm_parse(self, notice: OperationalNotice, current_min: int) -> dict[str, Any] | None:
        assert self.llm_client is not None
        system_prompt = (
            "You extract structured operational requirements from hotel notices. Return ONLY valid JSON.\n"
            "Rooms: 101-105 (floor 1), 201-205 (floor 2), 301-305 (floor 3), 401-405 (floor 4).\n"
            "IMPORTANT: Do NOT infer repair_required merely from 'safety' or 'inspector'. "
            "Only set repair_required=true if something is physically broken, leaking, faulty, or explicitly needs repair.\n"
            "Return JSON keys:\n"
            "- deadline_hhmm: string or null\n"
            "- hold_duration_minutes: int or null\n"
            "- hold_until_hhmm: string or null\n"
            "- affected_rooms: list of int\n"
            "- affected_floors: list of int\n"
            "- prevent_new_assignments: bool\n"
            "- relocate_occupants: bool\n"
            "- require_empty: bool\n"
            "- require_clean: bool\n"
            "- block_cleaning: bool\n"
            "- repair_required: bool\n"
            "- safety_related: bool\n"
            "- is_inspection: bool\n"
            "- max_cleaners: int or null\n"
            "- requires_manual_review: bool"
        )
        ctx = f"current_hotel_time={format_hotel_time(current_min)}"
        return self.llm_client.extract_json("operational_notice", system_prompt, notice.text, context_text=ctx)

    def _merge_llm_findings(self, notice: OperationalNotice, llm_data: dict[str, Any]) -> None:
        if notice.deadline_min is None and llm_data.get("deadline_hhmm"):
            dl = parse_hotel_time(llm_data["deadline_hhmm"])
            if dl is not None:
                notice.deadline_min = dl
                notice.deadline_raw = str(llm_data["deadline_hhmm"])

        if notice.hold_duration_min is None and isinstance(llm_data.get("hold_duration_minutes"), int):
            hd = llm_data["hold_duration_minutes"]
            if 0 < hd <= 720:
                notice.hold_duration_min = hd
                anchor = notice.deadline_min if notice.deadline_min is not None else notice.received_at_min
                notice.hold_until_min = anchor + hd
                notice.expires_at_min = notice.hold_until_min

        if notice.hold_until_min is None and llm_data.get("hold_until_hhmm"):
            exp = parse_hotel_time(llm_data["hold_until_hhmm"])
            if exp is not None and exp > notice.received_at_min:
                notice.hold_until_min = exp
                notice.expires_at_min = exp

        for r in llm_data.get("affected_rooms") or []:
            try:
                rno = int(r)
                if is_valid_room(rno):
                    notice.affected_rooms.add(rno)
            except (TypeError, ValueError):
                pass
        for fl in llm_data.get("affected_floors") or []:
            try:
                fno = int(fl)
                if 1 <= fno <= 4:
                    notice.affected_floors.add(fno)
                    for r in VALID_ROOMS:
                        if r // 100 == fno:
                            notice.affected_rooms.add(r)
            except (TypeError, ValueError):
                pass

    def _classify_requirements(self, notice: OperationalNotice, llm_data: dict[str, Any] | None) -> None:
        lower = notice.text.lower()

        notice.is_inspection = bool(re.search(r"\b(?:inspector|inspection|audit)\b", lower))

        # Relocation / evacuation phrases
        must_relocate = bool(
            re.search(
                r"\b(?:evacuate|vacate|relocate|move\s+(?:all\s+)?guests|guests?.{0,35}(?:need|must|have)\s+to\s+be\s+moved|"
                r"must\s+be\s+(?:empty|vacant|cleared)|clear\s+(?:the\s+)?(?:floor|rooms?)|must\s+leave)\b",
                lower,
            )
        ) or any(
            kw in lower
            for kw in ("power outage", "water shutoff", "water shut off", "no water", "gas leak", "smoke", "fire", "uninhabitable", "flooding", "fumigat", "toxic")
        )

        # Empty / clean requirements
        require_empty = must_relocate or bool(re.search(r"\b(?:must\s+be\s+empty|stay\s+empty|keep\s+empty|kept\s+empty|vacant)\b", lower))
        require_clean = bool(
            re.search(r"\b(?:clean|deep\s+clean|sanitize|sanitise|re-?clean|spotless)\b", lower)
        )

        # Assignment block (do not assign new guests)
        is_closure = bool(re.search(r"\bblock(?:ed|ing)?\b", lower)) or any(
            kw in lower
            for kw in (
                "closed", "close ", "out of service", "unavailable", "do not use",
                "do not assign", "off-limits", "off limits", "no new guests",
                "no check-in", "quarantine", "shut down", "shutdown", "outage",
                "shutoff", "shut off", "restrict", "isolate", "stay that way",
            )
        )

        # Cleaning block ONLY when entering room is unsafe/forbidden
        block_cleaning = any(
            kw in lower
            for kw in ("do not enter", "no entry", "quarantine", "toxic", "fumigat", "gas leak", "biohazard", "unsafe to enter")
        )

        # Repair requirement ONLY for physical damage/faults/maintenance (NEVER "safety" or "inspector")
        explicit_fault = bool(
            re.search(
                r"\b(?:repair|fix|broken|malfunction|faulty|damaged|burst|pipe\s+leak|water\s+leak|leaking|heating\s+pipe|"
                r"electrical\s+(?:fault|issue|problem)|outage|maintenance\s+(?:work|required|needed))\b",
                lower,
            )
        )

        # Physical safety hazard (NOT mere mention of "safety inspector")
        physical_hazard = any(
            kw in lower
            for kw in ("hazard", "unsafe", "evacuate", "gas", "fire", "smoke", "flood", "toxic", "electrical fault", "spark")
        )

        entry_ban = any(x in lower for x in ("do not enter", "no entry", "unsafe to enter", "off limits", "off-limits"))
        if re.search(r"\b(?:do not|don't|no|stop|suspend)\s+clean(?:ing)?\b", lower):
            require_clean = False
            block_cleaning = True
        if re.search(r"\b(?:keep|leave|remain|stay|be|kept)\b.{0,35}\b(?:empty|vacant|unoccupied)\b", lower):
            require_empty = True
        notice.relocate_occupants = must_relocate or require_empty
        notice.require_empty = require_empty
        notice.require_clean = require_clean
        notice.prevent_new_assignments = bool(notice.affected_rooms) and (
            entry_ban or is_closure or must_relocate or require_empty or notice.hold_duration_min is not None
        )
        notice.block_entry = entry_ban or (block_cleaning and require_empty)
        notice.block_cleaning = block_cleaning or entry_ban
        if re.search(r"\b(?:no|do not|don't|without)\s+(?:repairs?|fix)\b", lower):
            explicit_fault = False
        notice.require_repair = explicit_fault and bool(notice.affected_rooms) and not notice.affected_floors
        notice.safety_related = physical_hazard

        if llm_data:
            if llm_data.get("prevent_new_assignments") and notice.affected_rooms:
                notice.prevent_new_assignments = True
            if llm_data.get("relocate_occupants") and notice.affected_rooms:
                notice.relocate_occupants = True
                notice.require_empty = True
            if llm_data.get("require_empty") and notice.affected_rooms:
                notice.require_empty = True
            if llm_data.get("require_clean") and notice.affected_rooms:
                notice.require_clean = True
            if llm_data.get("block_cleaning"):
                notice.block_cleaning = True
            if llm_data.get("repair_required") and explicit_fault and notice.affected_rooms:
                notice.require_repair = True

        # A closure can apply exclusively to new arrivals. Avoid moving residents
        # on a negated instruction, including if an optional model over-interprets it.
        if re.search(r"\b(?:do not|don't|no need to|must not)\s+(?:move|relocate|evacuate)\b|"
                     r"\b(?:existing|current)\s+(?:guests|occupants)\s+(?:can|may|should)\s+(?:stay|remain)\b", lower):
            if re.search(r"\b(?:must be|keep|remain)\s+(?:empty|vacant)\b", lower):
                notice.requires_manual_review = True
            notice.relocate_occupants = notice.require_empty = False

    def _apply_requirements_to_state(self, state: HotelStateManager, notice: OperationalNotice) -> None:
        lower = notice.text.lower()
        actions: list[str] = []

        # Staff capacity changes if explicitly stated
        for role, attr, capacity in (("cleaner", "cleaner_limit", 2), ("repair", "repair_limit", 1)):
            match = re.search(rf"\b(only\s+)?(no|zero|one|two|\d+)\s+{role}(?:s| staff| person| technician)?\b"
                              r"(?:\s+(?:is |are )?(sick|unavailable|away|off|available))?", lower)
            if match and (match[1] or match[3] or match[2] in ("no", "zero")):
                count = int(_qty_to_float(match[2]) or 0)
                if match[3] in ("sick", "unavailable", "away", "off"):
                    count = capacity - count
                limit = min(capacity, max(0, count))
                setattr(notice, attr, limit)
                actions.append(f"Limited {role} capacity to {limit}")
        if notice.require_empty or notice.relocate_occupants:
            notice.prevent_new_assignments = notice.relocate_occupants = True
        if (notice.require_empty and notice.deadline_min is not None and notice.hold_until_min is None
                and not any(word in lower for word in ("close", "out of service", "off-limits", "no entry", "do not enter"))):
            notice.expires_at_min = notice.deadline_min + 1

        # Determine effective block expiry (after hold period if one exists, else explicit expires_at_min)
        block_until = notice.hold_until_min or notice.expires_at_min

        # 1. Assignment / cleaning restrictions
        if (notice.prevent_new_assignments or notice.block_cleaning) and notice.affected_rooms:
            reason = f"Notice {notice.notice_id}: {notice.text[:80]}"
            for rno in sorted(notice.affected_rooms):
                state.block_room(
                    rno,
                    reason=reason,
                    source=notice.notice_id,
                    until_min=block_until,
                    block_assignments=notice.prevent_new_assignments,
                    block_cleaning=notice.block_cleaning,
                )
            actions.append(
                f"Restricted rooms {sorted(notice.affected_rooms)} (assignment_block={notice.prevent_new_assignments}) "
                f"(cleaning_allowed={not notice.block_cleaning}, until={format_hotel_time(block_until)})"
            )

        if notice.relocate_occupants and notice.affected_rooms:
            self._flag_occupants(state, notice)
            actions.append("Reconcile affected occupants and relocate to compatible rooms")

        # 3. Repairs (only when genuinely needed)
        if notice.require_repair and notice.affected_rooms:
            dl = notice.deadline_min or (notice.received_at_min + 120)
            for rno in sorted(notice.affected_rooms):
                state.enqueue_repair(
                    room_no=rno,
                    reason=f"Notice {notice.notice_id}: {notice.text[:100]}",
                    safety_related=notice.safety_related,
                    reported_at_min=notice.received_at_min,
                    deadline_min=dl,
                    source_notice_id=notice.notice_id,
                )
            actions.append(f"Queued repairs for rooms {sorted(notice.affected_rooms)}")

        # A clean snapshot cannot demonstrate a newly requested sanitation task.
        if any(kw in lower for kw in ("deep clean", "sanitize", "sanitise", "re-clean", "reclean")):
            notice.requires_manual_review = True

        # 5. Schedule summary for clean/empty verification
        if notice.require_clean and notice.affected_rooms:
            latest_clean = notice.deadline_min - CLEANING_DURATION_MIN if notice.deadline_min is not None else None
            actions.append(
                f"Verify empty & clean by {format_hotel_time(notice.deadline_min)} "
                f"(latest clean start {format_hotel_time(latest_clean)})"
            )

        notice.action_summary = actions
        notice.auto_handled = bool(actions)
        notice.requires_manual_review |= not actions
        notice.outcome = "in_progress" if actions else "pending"

    @staticmethod
    def _flag_occupants(state: HotelStateManager, n: OperationalNotice) -> None:
        deadline = n.deadline_min or n.hold_until_min or (n.received_at_min + 60)
        if n.require_clean:
            deadline -= CLEANING_DURATION_MIN
        for room in sorted(n.affected_rooms):
            rs = state.rooms[room]
            if not rs.occupied_by:
                continue
            b = state.bookings.get(rs.occupied_by)
            if b is None:
                b = state._booking(rs.occupied_by)
                b.status, b.room, b.needs_recovery = "staying", room, True
            if not b.is_active_stay() or b.room != room:
                continue
            if not b.relocation_required or deadline < (b.relocation_deadline_min or 9999):
                b.relocation_required = True
                b.relocation_reason = n.notice_id
                b.relocation_deadline_min = deadline

    def identify_occupants(self, state: HotelStateManager) -> None:
        for b in state.bookings.values():
            if b.relocation_reason in state.notices:
                b.relocation_required = False
                b.relocation_reason = ""
                b.relocation_deadline_min = None
        for n in state.notices.values():
            if (n.relocate_occupants and not n.expired and not n.resolved
                    and (n.expires_at_min is None or state.hotel_time_min < n.expires_at_min)):
                self._flag_occupants(state, n)

    @staticmethod
    def _fail(n: OperationalNotice, reason: str) -> None:
        if n.outcome != "failed":
            n.outcome = "failed"
            n.failure_reason = reason
            n.requires_manual_review = True
            logger.error("[!] NOTICE %s FAILED: %s", n.notice_id, reason)

    def sync_notices(self, state: HotelStateManager) -> None:
        """Expiration releases restrictions. Only evidence of compliance can establish success."""
        self.identify_occupants(state)
        now = state.hotel_time_min
        for n in state.notices.values():
            if n.expired or n.resolved:
                continue
            dl = n.deadline_min
            end = n.hold_until_min or n.expires_at_min
            active_hold = end is not None and now < end and (dl is None or now >= dl)
            rooms = [state.rooms[r] for r in sorted(n.affected_rooms)]
            occupied = [r.room for r in rooms if n.require_empty and r.occupied_by]
            dirty = [r.room for r in rooms if n.require_clean and (not r.clean or r.cleaner_inside)]
            repairs = [r.room for r in rooms if n.require_repair and r.room in state.repairs]
            unknown = [r.room for r in rooms if state.reserved_room(r.room)]
            if state.last_rooms_min is not None:
                unknown.extend(r.room for r in rooms if r.observed_at_min != state.last_rooms_min)
            pending = f"occupied={occupied}, dirty={dirty}, repairs={repairs}, uncertain={unknown}"
            ready = n.auto_handled and not (occupied or dirty or repairs or unknown)
            if n.requires_manual_review and n.outcome != "failed":
                ready = False
            if ready and not n.verified_complete:
                n.requirements_met_at_min = now
                logger.info("[%s] NOTICE %s verified ready", format_hotel_time(now), n.notice_id)
            n.verified_complete = ready
            if dl is not None and now >= dl and (
                    not ready or n.requirements_met_at_min is None or n.requirements_met_at_min > dl):
                self._fail(n, f"Missed deadline {format_hotel_time(dl)}. {pending}")
            if active_hold:
                if not ready and (n.hold_verified or dl is not None):
                    self._fail(n, f"Holding period violation at {format_hotel_time(now)}. {pending}")
                n.hold_verified |= ready
            if not ready and n.outcome != "failed":
                jobs = len(set(occupied + dirty)) if n.require_clean else 0
                slots = state.effective_max_cleaners
                finishes = sorted(max(0, (r.cleaning_expected_finish_min or now + CLEANING_DURATION_MIN) - now)
                                  for r in state.rooms.values() if r.cleaner_inside)
                free = [0] * max(0, slots - len(finishes)) + finishes
                waiting_jobs = max(0, jobs - sum(r.cleaner_inside for r in rooms))
                clean_time = max([0] + [(r.cleaning_expected_finish_min or now + CLEANING_DURATION_MIN) - now
                                        for r in rooms if r.cleaner_inside])
                for _ in range(waiting_jobs):
                    if not slots:
                        clean_time = 9999
                        break
                    free.sort()
                    free[-slots] += CLEANING_DURATION_MIN
                    clean_time = max(clean_time, free[-slots])
                work = max(clean_time, len(repairs) * REPAIR_DURATION_MIN)
                missing = any(not state.bookings[state.rooms[r].occupied_by].has_known_requirements()
                              for r in occupied if state.rooms[r].occupied_by in state.bookings)
                risk = "recovery" if missing else "deadline"
                if (missing or n.requires_manual_review or (dl is not None and dl - now <= work + 20)):
                    key = f"{n.notice_id}:{risk}"
                    if key not in self._warned_windows:
                        self._warned_windows.add(key)
                        logger.warning("[!] NOTICE %s AT RISK by %s: %s. Check metadata and staff capacity",
                                       n.notice_id, format_hotel_time(dl), pending)
            if end is not None and now >= end:
                n.expired = True
                for r in rooms:
                    state.unblock_room(r.room, n.notice_id)
                if n.outcome == "failed":
                    continue
                if not n.auto_handled or n.requires_manual_review:
                    n.outcome = "expired"
                    logger.error("[!] NOTICE %s expired without verification", n.notice_id)
                    continue
                if not ready or (n.hold_until_min is not None and not n.hold_verified):
                    self._fail(n, f"Unverified at expiry. {pending}")
                    continue
                n.outcome, n.resolved = "satisfied", True
            elif end is None and ready and n.outcome != "failed" and (
                    not n.prevent_new_assignments and not n.block_cleaning
                    and n.cleaner_limit is None and n.repair_limit is None):
                n.outcome, n.resolved = "satisfied", True

    @staticmethod
    def print_prominent_alert(notice: OperationalNotice, current_min: int) -> None:
        """Render a high-visibility terminal alert containing the complete notice."""
        dl_str = format_hotel_time(notice.deadline_min) if notice.deadline_min is not None else "unspecified"
        rem_str = (
            f"{max(0, notice.deadline_min - current_min)} hotel min"
            if notice.deadline_min is not None
            else "n/a"
        )
        hold_str = (
            format_hotel_time(notice.hold_until_min or notice.expires_at_min)
            if (notice.hold_until_min or notice.expires_at_min) is not None
            else "none"
        )
        flags = []
        if notice.prevent_new_assignments:
            flags.append("block_assign")
        if notice.relocate_occupants:
            flags.append("relocate")
        if notice.require_empty:
            flags.append("empty")
        if notice.require_clean:
            flags.append("clean")
        if notice.require_repair:
            flags.append("repair")
        if notice.is_inspection:
            flags.append("inspection")

        border = "=" * 78
        lines = [
            "",
            border,
            f"  [!] OPERATIONAL NOTICE RECEIVED ({notice.notice_id}) at {format_hotel_time(current_min)}",
            border,
            f"  FULL NOTICE : {notice.text}",
            f"  DEADLINE    : {dl_str} (remaining: {rem_str}) | HOLD UNTIL: {hold_str}",
            f"  TARGETS     : rooms={sorted(notice.affected_rooms)} floors={sorted(notice.affected_floors)}",
            f"  REQUIREMENTS: {', '.join(flags) if flags else 'UNCLEAR - MANUAL REVIEW NEEDED'}",
            f"  AUTO ACTIONS: {'; '.join(notice.action_summary) if notice.action_summary else 'NONE (manual action required)'}",
            f"  MANUAL CHECK: {'REQUIRED' if notice.requires_manual_review else 'Optional'}",
            border,
            "",
        ]
        logger.warning("\n".join(lines))
