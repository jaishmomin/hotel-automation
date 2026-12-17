"""Constraint-based, non-greedy room allocation engine with comment interpretation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from config import ROOM_TYPE_RANK, VALID_ROOMS, ARRIVAL_WAIT_DEADLINE_MIN, HOTEL_DAY_END_MIN
from llm_helper import LLMClient
from models import Booking, BookingConstraints, RoomState, normalize_room_type
from state_manager import HotelStateManager


logger = logging.getLogger("hotel.allocator")

_SPECIFIC_ROOM_REQ_RE = re.compile(
    r"(?:must\s+(?:be|have)|only|specifically|request(?:ing)?|need|put\s+(?:me|us)\s+in)\s+room\s+(\d{3})\b",
    re.IGNORECASE,
)
_FORBIDDEN_ROOM_RE = re.compile(
    r"(?:not|no|avoid|never|away\s+from|except)\s+room\s+(\d{3})\b",
    re.IGNORECASE,
)
_FLOOR = re.compile(
    r"\b(?:floor\s*([1-4])|([1-4](?:st|nd|rd|th)|first|second|third|fourth|ground|top)\s+floor)\b"
)
_SOFT = re.compile(r"\b(?:prefer(?:red|s)?|ideally|would like|would love|if possible|if available|nice to have)\b")
_HARD = re.compile(r"\b(?:must|only|need(?:s|ed)?|require[sd]?|have to|put (?:me|us)|exactly|essential)\b")

_FLOOR_WORD_MAP: dict[str, int] = {
    "1": 1, "1st": 1, "first": 1, "ground": 1,
    "2": 2, "2nd": 2, "second": 2,
    "3": 3, "3rd": 3, "third": 3,
    "4": 4, "4th": 4, "fourth": 4, "top": 4,
}


def _optional(clause: str) -> bool:
    return bool(_SOFT.search(clause) and not _HARD.search(clause))


def _parse_floors(c: BookingConstraints, text: str) -> None:
    for clause in re.split(r"[.;!?\n]|\b(?:but|and)\b", text):
        for m in _FLOOR.finditer(clause):
            fl = _FLOOR_WORD_MAP[m[1] or m[2]]
            before = re.sub(r"\bthe\s*$", "", clause[:m.start()]).strip()
            after = clause[m.end():].strip()
            allowed = {fl}
            if re.search(r"(?:nothing above|not above|no higher than|no more than|at most|maximum|max|up to|or below)$", before) or re.match(r"or (?:below|lower|less)\b", after):
                allowed = set(range(1, fl + 1))
            elif re.search(r"(?:nothing below|not below|no lower than|at least|minimum|min|from)$", before) or re.match(r"or (?:higher|above|more)\b|\+", after):
                allowed = set(range(fl, 5))
            elif re.search(r"\b(?:above|higher than)$", before):
                allowed = set(range(fl + 1, 5))
            elif re.search(r"\b(?:below|lower than)$", before):
                allowed = set(range(1, fl))
            elif re.search(r"(?:not(?: on)?|no|avoid|never|away from|except)$", before):
                allowed = {1, 2, 3, 4} - {fl}
            elif not (_HARD.search(clause) or _SOFT.search(clause) or before.endswith("on")
                      or re.search(r"\b(?:please|exactly)\b", clause)):
                continue
            if _optional(clause):
                c.preferred_floors.update(allowed)
            elif allowed == {fl}:
                c.allowed_floors = allowed if c.allowed_floors is None else c.allowed_floors & allowed
            else:
                c.forbidden_floors.update({1, 2, 3, 4} - allowed)
            c.notes.append(f"floor options {sorted(allowed)}")
    if "not ground" in text or "away from ground" in text:
        c.forbidden_floors.add(1)


def parse_booking_constraints(
    booking: Booking,
    llm_client: LLMClient | None = None,
) -> BookingConstraints:
    """Interpret booking fields and natural-language comment into hard constraints and soft preferences."""
    base_type = normalize_room_type(booking.room_type, default="single") if booking.room_type else "single"
    constraints = BookingConstraints(
        required_min_type=base_type,
        require_step_free=bool(booking.step_free),
    )
    if constraints.require_step_free:
        constraints.allowed_floors = {1}

    comment = (booking.comment or "").strip()
    if not comment:
        return constraints

    lower = re.sub(r"\s+", " ", comment.lower().replace("’", "'"))
    clauses = re.split(r"[.;!?\n]|\b(?:but|and)\b", lower)
    for clause in clauses:
        if re.search(r"\b(?:no need for|do not need|don't need|no longer (?:need|require)|not using)\b", clause):
            continue
        if re.search(r"\b(?:step[- ]?free|wheelchair|accessible|no (?:stairs|steps)|mobility|crutches|walker|"
                     r"(?:can(?:not|'t)|unable to|avoid|trouble|difficulty|struggle with).{0,24}(?:stairs|steps))\b", clause):
            if _optional(clause):
                constraints.preferred_floors.add(1)
            else:
                constraints.require_step_free = True
                constraints.allowed_floors = {1}
                constraints.notes.append("step-free access required")

    # 2. Forbidden rooms / required room
    for match in _FORBIDDEN_ROOM_RE.finditer(comment):
        rno = int(match.group(1))
        constraints.forbidden_rooms.add(rno)
        constraints.notes.append(f"forbidden room {rno}")

    req_room_match = _SPECIFIC_ROOM_REQ_RE.search(comment)
    if req_room_match:
        rno = int(req_room_match.group(1))
        if rno in VALID_ROOMS and not _optional(lower):
            constraints.required_room = rno
            constraints.notes.append(f"required room {rno}")

    _parse_floors(constraints, lower)

    if any(p in lower for p in ("high floor", "upper floor", "top floor", "nice view", "good view")):
        if any(("high floor" in x or "upper floor" in x) and _HARD.search(x) for x in clauses):
            constraints.forbidden_floors.add(1)
        constraints.prefer_high_floor = True
        constraints.notes.append("prefers high floor")

    if any(p in lower for p in ("low floor", "lower floor")):
        constraints.prefer_low_floor = True
        constraints.notes.append("prefers low floor")

    if any(p in lower for p in ("quiet", "light sleeper", "away from noise", "peaceful", "street noise", "keeps me awake")):
        constraints.prefer_quiet = True
        constraints.notes.append("prefers quiet room")

    # Measure relative upgrades against the booked size exactly once.
    rank = ROOM_TYPE_RANK[base_type]
    for clause in clauses:
        if re.search(r"\b(?:no longer|not joining|don't need|do not need|no need|won't be joining)\b", clause):
            continue
        larger = re.search(r"\b(?:(?:bigger|larger|more spacious) (?:bed|room)|upgrade(?:d)?|more space)\b", clause)
        extra = re.search(r"\b(?:joining (?:me|us)|is joining|coming with (?:me|us)|two of us|"
                          r"(?:2|two) (?:adults|guests|people)|for two|(?:additional|extra|another) "
                          r"(?:guest|person|adult|occupant))\b", clause)
        explicit = re.search(r"\b(family|double|queen|twin|king)[ -](room|bed)\b", clause)
        if _optional(clause):
            constraints.prefer_upgrade |= bool(larger or explicit)
            continue
        if explicit and _HARD.search(clause):
            rank = max(rank, 3 if explicit[1] == "family" else 2)
        if extra:
            rank = max(rank, 2)
        if larger:
            if _HARD.search(clause) or extra or "than i booked" in clause:
                rank = max(rank, min(3, ROOM_TYPE_RANK[base_type] + 1))
            else:
                constraints.prefer_upgrade = True
    constraints.required_min_type = {1: "single", 2: "double", 3: "family"}[rank]
    if rank > ROOM_TYPE_RANK[base_type]:
        constraints.notes.append(f"minimum capacity {constraints.required_min_type}")
    if any(p in lower for p in ("crib", "cot", "baby bed", "extra bed", "spacious")):
        constraints.prefer_upgrade = True

    # 7. Optional cached LLM extraction (strictly additive — cannot relax deterministic constraints)
    if llm_client is not None and llm_client.is_available():
        _enrich_constraints_from_llm(constraints, booking, llm_client)

    return constraints


def _enrich_constraints_from_llm(
    constraints: BookingConstraints,
    booking: Booking,
    llm_client: LLMClient,
) -> None:
    system_prompt = (
        "Extract hotel room constraints from a guest booking comment. Return ONLY valid JSON.\n"
        "Valid room types: single, double, family. Valid floors: 1, 2, 3, 4.\n"
        "Return JSON keys:\n"
        "- min_room_type: 'single'|'double'|'family'|null\n"
        "- require_step_free: bool\n"
        "- min_floor: int (1-4) or null\n"
        "- max_floor: int (1-4) or null\n"
        "- exact_floor: int (1-4) or null\n"
        "- forbidden_floors: list of int\n"
        "- prefer_quiet: bool\n"
        "- prefer_high_floor: bool\n"
        "- prefer_upgrade: bool"
    )
    ctx = f"booked_room_type={booking.room_type}, booked_step_free={booking.step_free}, children={booking.children}"
    parsed = llm_client.extract_json("booking_comment", system_prompt, booking.comment, context_text=ctx)
    if not parsed:
        return

    llm_type = normalize_room_type(parsed.get("min_room_type"), default="")
    if llm_type in ROOM_TYPE_RANK and ROOM_TYPE_RANK[llm_type] > ROOM_TYPE_RANK[constraints.required_min_type]:
        constraints.required_min_type = llm_type
        constraints.notes.append(f"LLM min_room_type={llm_type}")

    if parsed.get("require_step_free") and not constraints.require_step_free:
        constraints.notes.append("LLM step-free")
        constraints.require_step_free = True
        constraints.allowed_floors = {1} if constraints.allowed_floors is None else (constraints.allowed_floors & {1})

    min_fl = parsed.get("min_floor")
    if isinstance(min_fl, int) and 2 <= min_fl <= 4:
        for f in range(1, min_fl):
            constraints.forbidden_floors.add(f)

    max_fl = parsed.get("max_floor")
    if isinstance(max_fl, int) and 1 <= max_fl <= 3:
        for f in range(max_fl + 1, 5):
            constraints.forbidden_floors.add(f)

    exact_fl = parsed.get("exact_floor")
    if isinstance(exact_fl, int) and 1 <= exact_fl <= 4:
        constraints.allowed_floors = {exact_fl} if constraints.allowed_floors is None else (constraints.allowed_floors & {exact_fl})

    for f in parsed.get("forbidden_floors") or []:
        if isinstance(f, int) and 1 <= f <= 4:
            constraints.forbidden_floors.add(f)

    if parsed.get("prefer_quiet"):
        constraints.prefer_quiet = True
    if parsed.get("prefer_high_floor"):
        constraints.prefer_high_floor = True
    if parsed.get("prefer_upgrade"):
        constraints.prefer_upgrade = True


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str]


@dataclass
class PlannedAssignment:
    booking_id: str
    room: int
    score_cost: int
    reason: str
    is_relocation: bool = False


class RoomAllocator:
    """Validates and computes optimal non-greedy room assignments."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def _constraints(self, booking: Booking) -> BookingConstraints:
        return parse_booking_constraints(booking, llm_client=self.llm_client)

    def validate_assignment(
        self,
        state: HotelStateManager,
        booking: Booking,
        room_no: int,
        allow_relocation: bool = False,
    ) -> ValidationResult:
        """Check all deterministic business constraints before calling POST /assign."""
        reasons: list[str] = []

        if room_no not in state.rooms:
            return ValidationResult(False, [f"Invalid room number {room_no}"])

        if not booking.has_known_requirements():
            reasons.append(
                f"Booking {booking.booking_id} requirements are unknown (room_type={booking.room_type}, step_free={booking.step_free})"
            )

        rs = state.rooms[room_no]

        if booking.status not in ("arrived", "staying") or booking.cancelled_at_min is not None:
            reasons.append(f"Booking not eligible for check-in ({booking.status})")
        if booking.status == "staying" and (booking.room == room_no or booking.room is None
                or state.rooms[booking.room].occupied_by != booking.booking_id):
            reasons.append("Relocation requires a confirmed occupant and a different room")
        if state.reserved_room(room_no) or any(a.action_type == "assign" and a.target_id == booking.booking_id
                                               for a in state.uncertain_actions):
            reasons.append("Assignment or room operation awaiting reconciliation")
        if booking.status == "staying" and not allow_relocation and booking.room != room_no:
            reasons.append(f"Booking is already staying in room {booking.room}")

        if rs.occupied_by is not None and rs.occupied_by != booking.booking_id:
            reasons.append(f"Room {room_no} is occupied by {rs.occupied_by}")

        # Check local booking map in case another staying booking references this room
        for other in state.bookings.values():
            if other.booking_id != booking.booking_id and (other.is_active_stay() or other.is_upcoming()) and other.room == room_no:
                reasons.append(f"Room {room_no} is assigned or reserved for {other.booking_id}")
                break

        if not rs.clean:
            reasons.append(f"Room {room_no} is dirty")

        if rs.cleaner_inside or rs.cleaning_dispatched_min is not None:
            reasons.append(f"Cleaner is currently inside/dispatched to room {room_no}")

        if rs.repair_in_progress or room_no in state.repairs:
            reasons.append(f"Room {room_no} has an active/pending repair")

        if state.is_assignment_blocked(room_no):
            reasons.append(f"Room {room_no} is blocked from assignments ({rs.block_reason or 'notice/manual'})")

        if not booking.has_known_requirements():
            return ValidationResult(False, reasons)
        reasons.extend(self._requirement_violations(rs, self._constraints(booking)))
        return ValidationResult(ok=not reasons, reasons=reasons)

    @staticmethod
    def _requirement_violations(rs: RoomState, constraints: BookingConstraints) -> list[str]:
        """Share hard requirements between prospective matches and final validation."""
        room_no = rs.room
        reasons: list[str] = []
        if ROOM_TYPE_RANK[rs.room_type] < ROOM_TYPE_RANK[constraints.required_min_type]:
            reasons.append(
                f"Room {room_no} ({rs.room_type}) is smaller than required ({constraints.required_min_type})"
            )

        if constraints.require_step_free and rs.floor != 1:
            reasons.append(f"Guest requires step-free access (floor 1), room {room_no} is on floor {rs.floor}")

        if constraints.allowed_floors is not None and rs.floor not in constraints.allowed_floors:
            reasons.append(
                f"Room {room_no} floor {rs.floor} violates allowed floors {sorted(constraints.allowed_floors)}"
            )

        if rs.floor in constraints.forbidden_floors:
            reasons.append(f"Room {room_no} floor {rs.floor} is forbidden by booking comment")

        if room_no in constraints.forbidden_rooms:
            reasons.append(f"Room {room_no} is excluded by booking comment")

        if constraints.required_room is not None and room_no != constraints.required_room:
            reasons.append(f"Booking specifically requires room {constraints.required_room}")

        return reasons

    @staticmethod
    def _compute_scarcity_context(available: list[RoomState],
                                  future: list[tuple[Booking, BookingConstraints]]) -> dict[str, int]:
        """Keep the original soft tie-breakers on the same supply as the matching graph."""
        return {
            "upcoming_step_free": sum(c.require_step_free for _, c in future),
            "upcoming_family": sum(c.required_min_type == "family" for _, c in future),
            "upcoming_double": sum(c.required_min_type == "double" for _, c in future),
            "free_clean_floor1": sum(r.floor == 1 for r in available),
            "free_clean_family": sum(r.room_type == "family" for r in available),
            "free_clean_double": sum(r.room_type == "double" for r in available),
        }

    def _score_pair(
        self,
        state: HotelStateManager,
        booking: Booking,
        rs: RoomState,
        scarcity: dict[str, int],
    ) -> tuple[int, str]:
        """Lower cost is better. Strongly preserves floor-1 and larger room types."""
        constraints = self._constraints(booking)
        reasons: list[str] = []
        cost = 0

        # 1. Room-type upgrade penalty (minimize unnecessary upgrades)
        req_rank = ROOM_TYPE_RANK[constraints.required_min_type]
        room_rank = ROOM_TYPE_RANK[rs.room_type]
        upgrade_tiers = room_rank - req_rank
        if upgrade_tiers == 0:
            reasons.append("exact size match")
        elif upgrade_tiers == 1:
            base_pen = 45
            if rs.room_type == "family":
                # Family rooms are very scarce (only 4 in hotel)
                base_pen = 90 + max(0, scarcity["upcoming_family"] - scarcity["free_clean_family"] + 1) * 40
            elif rs.room_type == "double":
                base_pen = 45 + max(0, scarcity["upcoming_double"] - scarcity["free_clean_double"] + 1) * 15
            if constraints.prefer_upgrade:
                base_pen = max(5, base_pen - 35)
            cost += base_pen
            reasons.append(f"1-tier upgrade ({constraints.required_min_type}->{rs.room_type})")
        else:
            # single -> family (2-tier upgrade)
            base_pen = 160 + max(0, scarcity["upcoming_family"] - scarcity["free_clean_family"] + 1) * 50
            if constraints.prefer_upgrade:
                base_pen = max(20, base_pen - 40)
            cost += base_pen
            reasons.append(f"2-tier upgrade ({constraints.required_min_type}->{rs.room_type})")

        # 2. Preserve floor-1 (step-free) rooms for guests who need them
        if rs.floor == 1 and not constraints.require_step_free:
            floor1_pen = 60 + max(0, scarcity["upcoming_step_free"] - scarcity["free_clean_floor1"] + 1) * 50
            if constraints.prefer_low_floor or 1 in constraints.preferred_floors:
                floor1_pen = max(15, floor1_pen - 25)
            cost += floor1_pen
            reasons.append("preserve floor-1 penalty")
        elif rs.floor == 1 and constraints.require_step_free:
            source = "booking" if booking.step_free else "comment"
            if "LLM step-free" in constraints.notes:
                source = "comment (LLM)"
            reasons.append(f"step-free floor-1 match from {source}")

        # 3. Soft comment preferences
        if constraints.preferred_floors:
            if rs.floor in constraints.preferred_floors:
                cost -= 20
                reasons.append(f"preferred floor {rs.floor}")
            else:
                cost += 12

        if constraints.prefer_high_floor:
            # Floor 4 best (-18), floor 3 (-12), floor 2 (-4), floor 1 (+15)
            high_adj = {4: -18, 3: -12, 2: -4, 1: 15}[rs.floor]
            cost += high_adj

        if constraints.prefer_low_floor:
            # Prefer floor 2 (-12) over floor 1 if not step-free (since floor 1 is scarce), floor 3 (+6), floor 4 (+14)
            low_adj = {1: -8 if constraints.require_step_free else 0, 2: -12, 3: 6, 4: 14}[rs.floor]
            cost += low_adj

        if constraints.prefer_quiet:
            # Upper floors tend to be quieter than floor 1 lobby; avoid rooms near active repairs on same floor
            quiet_adj = {4: -14, 3: -10, 2: -3, 1: 12}[rs.floor]
            cost += quiet_adj
            same_floor_repair = any(
                (r // 100) == rs.floor and abs(r - rs.room) <= 1
                for r in state.repairs
            )
            if same_floor_repair:
                cost += 40
                reasons.append("near active repair")

        # Children soft preference: slightly prefer larger room if children > 0 and family isn't scarce
        if (booking.children or 0) > 0 and rs.room_type == "family" and constraints.required_min_type != "family":
            cost -= 10

        return cost, ", ".join(reasons) if reasons else "valid match"

    def plan_assignments(self, state: HotelStateManager, now_mon: float) -> list[PlannedAssignment]:
        """Compute globally optimal non-greedy room assignments for waiting arrivals and urgent relocations."""
        waiting = state.get_waiting_arrivals()
        relocations = state.get_relocation_candidates()

        # Filter out bookings currently in uncertain-POST cooldown
        candidates: list[tuple[Booking, bool]] = []
        for b in waiting:
            if now_mon >= state.assign_cooldowns.get(b.booking_id, 0.0):
                candidates.append((b, False))
            else:
                self._blocked(b, "Previous assignment awaiting confirmation")
        for b in relocations:
            if now_mon >= state.assign_cooldowns.get(b.booking_id, 0.0):
                candidates.append((b, True))

        if not candidates:
            return []

        reserved = {b.room for b in state.bookings.values() if b.is_active_stay() or b.is_upcoming()}
        supply = [rs for rs in sorted(state.rooms.values(), key=lambda r: r.room)
                  if rs.occupied_by is None and rs.room not in reserved
                  and not state.reserved_room(rs.room) and not state.is_room_blocked(rs.room)
                  and not rs.repair_in_progress and rs.room not in state.repairs]
        available_rooms = [
            rs for rs in supply if rs.clean and not rs.cleaner_inside and rs.cleaning_dispatched_min is None
        ]
        if not available_rooms:
            for b, _ in candidates:
                self._blocked(b, "No clean, unoccupied, unrestricted room available")
            return []

        # Forecast only known, unassigned bookings. No live room is blocked or preassigned.
        future = [(b, self._constraints(b)) for b in state.get_upcoming_bookings()
                  if b.room is None and b.has_known_requirements()
                  and (b.arrival_min is None or b.arrival_min < HOTEL_DAY_END_MIN)]
        scarcity = self._compute_scarcity_context(available_rooms, future)
        # An active cleaning can support a later guest, never a current assignment.
        forecast_rooms = available_rooms + [
            rs for rs in supply if rs.cleaner_inside and rs.cleaning_expected_finish_min is not None
            and rs.cleaning_expected_finish_min > state.hotel_time_min
        ]

        # Build min-cost max-flow graph:
        # Nodes:
        #   0: source
        #   1..G: guest candidates
        #   G+1..G+R: available rooms
        #   G+R+1: sink
        g_count = len(candidates) + len(future)
        r_count = len(forecast_rooms)
        source = 0
        sink = 1 + g_count + r_count
        num_nodes = sink + 1

        # Edge structure: [to, rev_idx, cap, cost]
        graph: list[list[list[int]]] = [[] for _ in range(num_nodes)]

        def add_edge(u: int, v: int, cap: int, cost: int) -> None:
            fwd_idx = len(graph[u])
            rev_idx = len(graph[v])
            graph[u].append([v, rev_idx, cap, cost])
            graph[v].append([u, fwd_idx, 0, -cost])

        # Base reward for seating a guest (huge negative cost so maximizing seated guests dominates,
        # weighted by urgency so guests closer to 30-min arrival deadline are prioritized if rooms are scarce)
        BASE_SEAT_REWARD = 100_000

        edge_metadata: dict[tuple[int, int], tuple[int, str]] = {}

        for gi, (booking, is_reloc) in enumerate(candidates):
            g_node = 1 + gi
            add_edge(source, g_node, 1, 0)

            elapsed = max(0, state.hotel_time_min - (booking.arrived_at_min or state.hotel_time_min))
            if not booking.has_known_requirements():
                self._blocked(booking, "Unknown requirements: " + ", ".join(
                    key for key, missing in (("room_type", not booking.room_type),
                                             ("step_free", booking.step_free is None),
                                             ("comment", not booking.comment_known)) if missing))
                continue
            # Compare latest safe starts for both types of work in hotel minutes.
            if is_reloc:
                slack = (booking.relocation_deadline_min or state.hotel_time_min + 60) - state.hotel_time_min
            else:
                slack = ARRIVAL_WAIT_DEADLINE_MIN - elapsed
            urgency_bonus = max(0, 40 - max(0, slack)) * 500 + (2000 if is_reloc else 0)
            has_valid_edge = False
            failures: set[str] = set()
            for ri, rs in enumerate(available_rooms):
                if state.rejected_pairs.get((booking.booking_id, rs.room), 0) > now_mon:
                    failures.add(f"Room {rs.room} recently rejected by hotel")
                    continue
                val = self.validate_assignment(state, booking, rs.room, allow_relocation=is_reloc)
                if not val.ok:
                    failures.update(val.reasons)
                    continue
                has_valid_edge = True
                pair_cost, reason = self._score_pair(state, booking, rs, scarcity)
                total_cost = pair_cost - BASE_SEAT_REWARD - urgency_bonus
                r_node = 1 + g_count + ri
                edge_metadata[(g_node, r_node)] = (pair_cost, reason)
                add_edge(g_node, r_node, 1, total_cost)

            # Fallback unseated edge (cost 0) so flow always pushes g_count and picks best subset
            add_edge(g_node, sink, 1, 0)
            if not has_valid_edge:
                self._blocked(booking, "No compatible destination. " + " | ".join(sorted(failures)[:3]))

        # Each upcoming guest can use one distinct compatible room. Maximizing these
        # matches outweighs a small upgrade cost, but never displaces a current guest.
        # Even all 20 forecast rewards together are below one current seat reward.
        for gi, (b, constraints) in enumerate(future, start=len(candidates) + 1):
            add_edge(source, gi, 1, 0)
            reward = 2000 + 500 * int(constraints.require_step_free)
            reward += 100 * ROOM_TYPE_RANK[constraints.required_min_type]
            for ri, rs in enumerate(forecast_rooms):
                if rs.cleaner_inside and (b.arrival_min is None or rs.cleaning_expected_finish_min > b.arrival_min):
                    continue
                if not self._requirement_violations(rs, constraints):
                    add_edge(gi, 1 + g_count + ri, 1, -reward)

        for ri in range(r_count):
            r_node = 1 + g_count + ri
            add_edge(r_node, sink, 1, 0)

        # Solve min-cost flow via Bellman-Ford / SPFA.
        INF = 10**15
        while True:
            dist = [INF] * num_nodes
            parent_node = [-1] * num_nodes
            parent_edge = [-1] * num_nodes
            in_queue = [False] * num_nodes

            dist[source] = 0
            queue = [source]
            in_queue[source] = True

            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                in_queue[u] = False
                for ei, (v, _rev, cap, cost) in enumerate(graph[u]):
                    if cap > 0 and dist[u] + cost < dist[v]:
                        dist[v] = dist[u] + cost
                        parent_node[v] = u
                        parent_edge[v] = ei
                        if not in_queue[v]:
                            queue.append(v)
                            in_queue[v] = True

            if dist[sink] >= 0:
                # No further negative-cost augmenting path (skipping unseated 0-cost paths suffices)
                break

            # Augment 1 unit of flow along shortest path
            curr = sink
            while curr != source:
                prev = parent_node[curr]
                ei = parent_edge[curr]
                rev = graph[prev][ei][1]
                graph[prev][ei][2] -= 1
                graph[curr][rev][2] += 1
                curr = prev

        # Emit current assignments only. Forecast edges disappear after this call.
        planned: list[PlannedAssignment] = []
        for gi, (booking, is_reloc) in enumerate(candidates):
            g_node = 1 + gi
            for v, _rev, cap, _cost in graph[g_node]:
                if 1 + g_count <= v < 1 + g_count + r_count and cap == 0:
                    ri = v - (1 + g_count)
                    rs = available_rooms[ri]
                    score_cost, reason = edge_metadata[(g_node, v)]
                    planned.append(
                        PlannedAssignment(
                            booking_id=booking.booking_id,
                            room=rs.room,
                            score_cost=score_cost,
                            reason=reason,
                            is_relocation=is_reloc,
                        )
                    )
                    break

        if planned:
            logger.debug("Allocation inventory clean=%s cleaning=%s current=%d upcoming=%d",
                         [r.room for r in available_rooms], [r.room for r in forecast_rooms if r.cleaner_inside],
                         len(candidates), len(future))
        chosen = {p.booking_id for p in planned}
        for gi, (b, _) in enumerate(candidates, 1):
            if b.booking_id in chosen:
                b.assignment_blocker = ""
            elif any(g == gi for g, _ in edge_metadata):
                self._blocked(b, "Compatible rooms needed by other higher-priority guests")
        return sorted(planned, key=lambda p: state.bookings[p.booking_id].relocation_deadline_min
                      or (state.bookings[p.booking_id].arrived_at_min or state.hotel_time_min) + ARRIVAL_WAIT_DEADLINE_MIN)

    @staticmethod
    def _blocked(b: Booking, reason: str) -> None:
        if b.assignment_blocker != reason:
            logger.warning("Cannot assign %s: %s", b.booking_id, reason)
            b.assignment_blocker = reason
