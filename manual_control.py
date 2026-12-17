"""Non-blocking terminal manual control interface sharing validation and API rate limits."""

from __future__ import annotations

import logging
import queue
import shlex
import sys
import threading
from dataclasses import dataclass
from typing import Callable

from api_client import ApiRejectedError, HotelApiClient, UncertainPostOutcomeError
from guest_support import GuestSupportEngine
from housekeeping import HousekeepingManager
from models import GuestMessage, format_hotel_time, is_valid_room
from room_allocator import RoomAllocator
from state_manager import HotelStateManager


logger = logging.getLogger("hotel.manual")


@dataclass
class ControlFlags:
    paused: bool = False
    stop_requested: bool = False


class ManualController:
    """Thread-safe stdin command queue and validated manual command executor."""

    def __init__(
        self,
        api_client: HotelApiClient,
        state: HotelStateManager,
        allocator: RoomAllocator,
        housekeeping: HousekeepingManager,
        support: GuestSupportEngine,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.api = api_client
        self.state = state
        self.allocator = allocator
        self.housekeeping = housekeeping
        self.support = support
        self.out = output_fn
        self.flags = ControlFlags()
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running = False

    def start_listener(self) -> None:
        """Start daemon thread reading operator commands from stdin if interactive."""
        if self._thread is not None:
            return
        if sys.stdin is None or sys.stdin.closed:
            return
        self._running = True
        self._thread = threading.Thread(target=self._stdin_loop, name="manual-stdin", daemon=True)
        self._thread.start()
        self.out("Manual control active. Type 'help' for commands.")

    def stop_listener(self) -> None:
        self._running = False

    def _stdin_loop(self) -> None:
        while self._running:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                # EOF reached
                break
            stripped = line.strip()
            if stripped:
                self._queue.put(stripped)

    def enqueue_command(self, line: str) -> None:
        if line.strip():
            self._queue.put(line.strip())

    def process_pending_commands(self) -> None:
        """Execute all queued manual commands on the main scheduler thread."""
        while True:
            try:
                cmd = self._queue.get_nowait()
            except queue.Empty:
                break
            self.execute_command(cmd)

    def execute_command(self, line: str) -> str:
        """Parse and execute a single manual command using shared validators and API client."""
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            msg = f"Invalid command syntax: {exc}"
            self.out(msg)
            return msg

        if not tokens:
            return ""

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in ("help", "?"):
            text = (
                "Commands:\n"
                "  status                     Show hotel summary, clock, and resource usage\n"
                "  rooms                      Show 20-room grid status\n"
                "  bookings [status]          List bookings (optional filter: arrived/staying/confirmed)\n"
                "  tasks                      Show pending arrivals, cleanings, repairs, messages, relocations\n"
                "  notices                    Show active and resolved operational notices\n"
                "  block <room> [reason]      Block a room from assignment/cleaning\n"
                "  unblock <room>             Unblock a room\n"
                "  assign <booking_id> <room> Assign or relocate booking (validated)\n"
                "  clean <room>               Dispatch cleaner to room (validated)\n"
                "  repair <room>              Dispatch repair person to room (validated)\n"
                "  reply <message_id> <text>  Send manual reply (validated topics/escalation)\n"
                "  notice-ack <notice_id>     Acknowledge a notice without ending enforcement\n"
                "  pause / resume             Pause or resume automated POST actions\n"
                "  quit / exit                Stop automation gracefully"
            )
            self.out(text)
            return text

        if cmd == "status":
            text = self._render_status()
            self.out(text)
            return text

        if cmd == "rooms":
            text = self._render_rooms()
            self.out(text)
            return text

        if cmd == "bookings":
            status_filter = args[0].lower() if args else None
            text = self._render_bookings(status_filter)
            self.out(text)
            return text

        if cmd == "tasks":
            text = self._render_tasks()
            self.out(text)
            return text

        if cmd == "notices":
            text = self._render_notices()
            self.out(text)
            return text

        if cmd == "block":
            if not args:
                return self._reply_err("Usage: block <room> [reason]")
            room_no = self._parse_room(args[0])
            if room_no is None:
                return self._reply_err(f"Invalid room number: {args[0]}")
            reason = " ".join(args[1:]) if len(args) > 1 else "Manual operator block"
            self.state.block_room(room_no, reason=reason, source="manual", block_cleaning=True)
            msg = f"Blocked room {room_no}: {reason}"
            logger.info("MANUAL %s", msg)
            self.out(msg)
            return msg

        if cmd == "unblock":
            if not args:
                return self._reply_err("Usage: unblock <room>")
            room_no = self._parse_room(args[0])
            if room_no is None:
                return self._reply_err(f"Invalid room number: {args[0]}")
            self.state.unblock_room(room_no)
            msg = f"Manual block removed for room {room_no}. Other restrictions remain in force."
            logger.info("MANUAL %s", msg)
            self.out(msg)
            return msg

        if cmd == "assign":
            if len(args) < 2:
                return self._reply_err("Usage: assign <booking_id> <room>")
            booking_id = args[0]
            room_no = self._parse_room(args[1])
            if room_no is None:
                return self._reply_err(f"Invalid room number: {args[1]}")
            return self._cmd_assign(booking_id, room_no)

        if cmd == "clean":
            if not args:
                return self._reply_err("Usage: clean <room>")
            room_no = self._parse_room(args[0])
            if room_no is None:
                return self._reply_err(f"Invalid room number: {args[0]}")
            return self._cmd_clean(room_no)

        if cmd == "repair":
            if not args:
                return self._reply_err("Usage: repair <room>")
            room_no = self._parse_room(args[0])
            if room_no is None:
                return self._reply_err(f"Invalid room number: {args[0]}")
            return self._cmd_repair(room_no)

        if cmd == "reply":
            if len(args) < 2:
                return self._reply_err("Usage: reply <message_id> <text>")
            message_id = args[0]
            text = " ".join(args[1:])
            return self._cmd_reply(message_id, text)

        if cmd == "notice-ack":
            if not args:
                return self._reply_err("Usage: notice-ack <notice_id>")
            nid = args[0]
            notice = self.state.notices.get(nid)
            if not notice:
                return self._reply_err(f"Unknown notice_id: {nid}")
            notice.acknowledged = True
            msg = f"Acknowledged notice {nid}"
            self.out(msg)
            return msg

        if cmd == "pause":
            self.flags.paused = True
            msg = "Automated actions PAUSED (event polling & alerts continue)."
            self.out(msg)
            return msg

        if cmd == "resume":
            self.flags.paused = False
            msg = "Automated actions RESUMED."
            self.out(msg)
            return msg

        if cmd in ("quit", "exit"):
            self.flags.stop_requested = True
            msg = "Shutdown requested."
            self.out(msg)
            return msg

        return self._reply_err(f"Unknown command '{cmd}'. Type 'help'.")

    def _reply_err(self, text: str) -> str:
        self.out(f"ERROR: {text}")
        return f"ERROR: {text}"

    @staticmethod
    def _parse_room(token: str) -> int | None:
        try:
            rno = int(token)
        except ValueError:
            return None
        return rno if is_valid_room(rno) else None

    def _cmd_assign(self, booking_id: str, room_no: int) -> str:
        booking = self.state.bookings.get(booking_id)
        if booking is None:
            return self._reply_err(f"Unknown booking_id: {booking_id}")

        allow_reloc = booking.status == "staying"
        val = self.allocator.validate_assignment(
            self.state, booking, room_no, allow_relocation=allow_reloc
        )
        if not val.ok:
            return self._reply_err(f"Validation failed: {'; '.join(val.reasons)}")

        try:
            self.api.assign_room(booking_id, room_no)
        except UncertainPostOutcomeError as exc:
            self.state.record_uncertain_post(
                "assign", booking_id, {"booking_id": booking_id, "room": room_no}, str(exc)
            )
            return self._reply_err(f"Uncertain POST outcome; will reconcile via /rooms: {exc}")
        except ApiRejectedError as exc:
            return self._reply_err(f"API rejected assign: {exc}")

        self.state.mark_booking_assigned(booking_id, room_no)
        msg = f"Assigned booking {booking_id} -> room {room_no}"
        logger.info("MANUAL %s", msg)
        self.out(msg)
        return msg

    def _cmd_clean(self, room_no: int) -> str:
        val = self.housekeeping.validate_clean_dispatch(self.state, room_no)
        if not val.ok:
            return self._reply_err(f"Validation failed: {'; '.join(val.reasons)}")

        try:
            self.api.clean_room(room_no)
        except UncertainPostOutcomeError as exc:
            self.state.record_uncertain_post("clean", str(room_no), {"room": room_no}, str(exc))
            return self._reply_err(f"Uncertain POST outcome; will reconcile via /rooms: {exc}")
        except ApiRejectedError as exc:
            return self._reply_err(f"API rejected clean: {exc}")

        self.state.mark_cleaning_dispatched(room_no)
        msg = f"Dispatched cleaner to room {room_no}"
        logger.info("MANUAL %s", msg)
        self.out(msg)
        return msg

    def _cmd_repair(self, room_no: int) -> str:
        val = self.support.validate_repair_dispatch(self.state, room_no)
        if not val.ok:
            return self._reply_err(f"Validation failed: {'; '.join(val.reasons)}")

        if room_no not in self.state.repairs:
            self.state.enqueue_repair(room_no, reason="Manual operator repair dispatch")

        try:
            self.api.repair_room(room_no)
        except UncertainPostOutcomeError as exc:
            self.state.record_uncertain_post("repair", str(room_no), {"room": room_no}, str(exc))
            return self._reply_err(f"Uncertain POST outcome for repair room {room_no}: {exc}")
        except ApiRejectedError as exc:
            return self._reply_err(f"API rejected repair: {exc}")

        self.state.mark_repair_dispatched(room_no)
        msg = f"Dispatched repair person to room {room_no}"
        logger.info("MANUAL %s", msg)
        self.out(msg)
        return msg

    def _cmd_reply(self, message_id: str, text: str) -> str:
        msg_obj = self.state.messages.get(message_id)
        if msg_obj is None:
            return self._reply_err(f"Unknown message_id: {message_id}")
        if msg_obj.replied:
            return self._reply_err(f"Message {message_id} was already replied to")

        analysis = self.support.classify_and_compose(self.state, msg_obj, use_llm=False)
        violation = self.support._reply_violates_guardrails(self.state, text, analysis.target_room)
        if violation:
            return self._reply_err(f"Reply blocked by safety/policy guardrail: {violation}")

        try:
            self.api.reply_message(
                message_id=message_id,
                text=text,
                topics=analysis.topics,
                escalate=analysis.escalate,
            )
        except UncertainPostOutcomeError as exc:
            self.state.record_uncertain_post(
                "reply",
                message_id,
                {"message_id": message_id, "text": text, "topics": analysis.topics, "escalate": analysis.escalate},
                str(exc),
            )
            return self._reply_err(f"Uncertain POST outcome for reply {message_id}: {exc}")
        except ApiRejectedError as exc:
            if exc.confirms_existing_reply():
                self.state.confirm_existing_reply(message_id)
                result = f"Hotel confirmed an existing reply for {message_id}"
                self.out(result)
                return result
            return self._reply_err(f"API rejected reply: {exc}")

        self.state.mark_message_replied(message_id, analysis.topics, analysis.escalate, text)
        out = f"Replied to {message_id} topics={analysis.topics} escalate={analysis.escalate}"
        logger.info("MANUAL %s", out)
        self.out(out)
        return out

    # ------------------------------------------------------------------
    # State Inspection Formatters
    # ------------------------------------------------------------------

    def _render_status(self) -> str:
        occ = sum(1 for r in self.state.rooms.values() if r.occupied_by)
        dirty = sum(1 for r in self.state.rooms.values() if not r.clean)
        blocked = sum(1 for r in self.state.rooms.values() if self.state.is_room_blocked(r.room))
        waiting = len(self.state.get_waiting_arrivals())
        pending_msgs = len([m for m in self.state.messages.values() if not m.replied])
        pending_repairs = len(self.state.repairs)
        active_notices = sum(1 for n in self.state.notices.values() if not n.resolved)
        return (
            f"Hotel Time: {format_hotel_time(self.state.hotel_time_min)} | "
            f"Paused: {self.flags.paused} | Finished: {self.state.day_finished}\n"
            f"Rooms: occupied={occ}/20 dirty={dirty} blocked={blocked} | "
            f"Cleaners busy={self.state.active_cleaners_count()}/{self.state.effective_max_cleaners} | "
            f"Repair busy={self.state.active_repairs_count()}/{self.state.effective_max_repair_staff}\n"
            f"Pending: waiting_arrivals={waiting} messages={pending_msgs} "
            f"repairs={pending_repairs} active_notices={active_notices}"
        )

    def _render_rooms(self) -> str:
        lines = [f"--- ROOMS at {format_hotel_time(self.state.hotel_time_min)} ---"]
        for rno in sorted(self.state.rooms):
            rs = self.state.rooms[rno]
            flags = []
            flags.append("CLEAN" if rs.clean else "DIRTY")
            if rs.occupied_by:
                flags.append(f"OCC={rs.occupied_by}")
            if rs.cleaner_inside:
                flags.append("CLEANER_INSIDE")
            if rs.repair_in_progress:
                flags.append("REPAIRING")
            if self.state.is_room_blocked(rno):
                flags.append(f"BLOCKED({rs.block_reason[:25]})")
            lines.append(f"  {rs.room} (F{rs.floor} {rs.room_type:6s}): {' | '.join(flags)}")
        return "\n".join(lines)

    def _render_bookings(self, status_filter: str | None = None) -> str:
        lines = [f"--- BOOKINGS ({status_filter or 'all'}) ---"]
        for b in sorted(self.state.bookings.values(), key=lambda x: x.booking_id):
            if status_filter and b.status != status_filter:
                continue
            lines.append(
                f"  {b.booking_id}: {b.guest or '?'} | {b.status} | type={b.room_type} "
                f"step_free={b.step_free} room={b.room} arr={b.arrival_time} comment={b.comment!r}"
            )
        if len(lines) == 1:
            lines.append("  (none)")
        return "\n".join(lines)

    def _render_tasks(self) -> str:
        lines = [f"--- PENDING TASKS at {format_hotel_time(self.state.hotel_time_min)} ---"]
        for b in self.state.get_waiting_arrivals():
            dl = (b.arrived_at_min or self.state.hotel_time_min) + 30
            lines.append(f"  [ARRIVAL] {b.booking_id} ({b.guest}) type={b.room_type} step_free={b.step_free} due {format_hotel_time(dl)}")
        for b in self.state.get_relocation_candidates():
            lines.append(f"  [RELOCATE] {b.booking_id} from room {b.room} due {format_hotel_time(b.relocation_deadline_min)}")
        for rs in self.state.get_dirty_rooms():
            dl = (rs.dirty_since_min or self.state.hotel_time_min) + 240
            lines.append(f"  [CLEAN] room {rs.room} due {format_hotel_time(dl)}")
        for t in self.state.repairs.values():
            lines.append(
                f"  [REPAIR] room {t.room} status={t.status} safety={t.safety_related} due {format_hotel_time(t.deadline_min)} ({t.reason[:50]})"
            )
        for m in self.state.messages.values():
            if not m.replied:
                flag = "UNCERTAIN" if m.reply_uncertain else "PENDING"
                lines.append(f"  [MSG:{flag}] {m.message_id} ({m.booking_id}) due {format_hotel_time(m.deadline_min)}: {m.text[:60]}")
        if len(lines) == 1:
            lines.append("  (no pending tasks)")
        return "\n".join(lines)

    def _render_notices(self) -> str:
        lines = ["--- OPERATIONAL NOTICES ---"]
        for n in self.state.notices.values():
            status = n.outcome.upper() + (" / EXPIRED" if n.expired else "") + (" / REVIEW" if n.requires_manual_review else "")
            lines.append(
                f"  [{status}] {n.notice_id} @ {format_hotel_time(n.received_at_min)} "
                f"(due {format_hotel_time(n.deadline_min)}): {n.text} {n.failure_reason}"
            )
            if n.action_summary:
                lines.append(f"      actions: {'; '.join(n.action_summary)}")
        if len(lines) == 1:
            lines.append("  (no notices received)")
        return "\n".join(lines)
