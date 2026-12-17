"""Main scheduler, event loop, logging setup, and end-of-day summary."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from api_client import (
    ApiError,
    ApiRejectedError,
    HotelApiClient,
    UncertainPostOutcomeError,
)
from config import Config, HOTEL_DAY_END_MIN
from guest_support import GuestSupportEngine, MessageAnalysis
from housekeeping import HousekeepingManager
from llm_helper import LLMClient
from manual_control import ManualController
from models import format_hotel_time
from notice_handler import NoticeHandler
from room_allocator import RoomAllocator
from state_manager import HotelStateManager


logger = logging.getLogger("hotel.main")


class SecretRedactingFilter(logging.Filter):
    """Ensure API keys never appear in terminal or file logs."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self.secrets = [s for s in secrets if s and len(s) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.secrets:
            return True
        msg = record.getMessage()
        masked = msg
        if record.exc_info:
            import traceback
            masked += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = record.exc_text = None
        for sec in self.secrets:
            if sec in masked:
                masked = masked.replace(sec, "***REDACTED***")
        if masked != msg:
            record.msg = masked
            record.args = ()
        return True


def setup_logging(config: Config) -> Path:
    """Configure console + file logging with secret redaction."""
    config.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = config.log_dir / f"hotel_{stamp}.log"

    root = logging.getLogger()
    level = getattr(logging, config.log_level, logging.INFO)
    # Keep root at DEBUG so file_handler captures full diagnostics while console obeys LOG_LEVEL
    root.setLevel(logging.DEBUG)
    logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
    root.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    redactor = SecretRedactingFilter([config.api_key, config.llm_api_key, config.api_url])

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    console.addFilter(redactor)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    file_handler.addFilter(redactor)

    root.addHandler(console)
    root.addHandler(file_handler)
    return log_path


class HotelAutomationEngine:
    """Coordinates polling, event processing, prioritized actions, and manual overrides."""

    def __init__(
        self,
        config: Config,
        api_client: HotelApiClient,
        state: HotelStateManager | None = None,
        allocator: RoomAllocator | None = None,
        housekeeping: HousekeepingManager | None = None,
        support: GuestSupportEngine | None = None,
        notice_handler: NoticeHandler | None = None,
        use_llm: bool = True,
    ) -> None:
        self.config = config
        self.api = api_client
        self.state = state or HotelStateManager()
        self.llm_client = LLMClient(config) if use_llm else None
        self.allocator = allocator or RoomAllocator(llm_client=self.llm_client)
        self.housekeeping = housekeeping or HousekeepingManager()
        self.support = support or GuestSupportEngine(config=config, llm_client=self.llm_client)
        self.notice_handler = notice_handler or NoticeHandler(config=config, llm_client=self.llm_client)
        self.use_llm = use_llm

        self.manual = ManualController(
            api_client=self.api,
            state=self.state,
            allocator=self.allocator,
            housekeeping=self.housekeeping,
            support=self.support,
        )

        self._analyses: dict[str, MessageAnalysis] = {}
        self._last_status_poll: float = 0.0
        self._last_rooms_poll: float = 0.0
        self._last_bookings_poll: float = 0.0
        self._last_summary_log: float = 0.0
        self._needs_rooms_refresh: bool = True
        self._needs_bookings_refresh: bool = True

    def initialize(self) -> None:
        """Fetch initial status, rooms, bookings, and initial events."""
        status_payload = self.api.get_status()
        self.state.update_status(status_payload)
        self._last_status_poll = time.monotonic()
        logger.info("Initial /status response: %s", status_payload)

        if self.state.day_finished:
            return
        rt, rooms = self.api.get_rooms()
        self.state.apply_rooms_snapshot(rt, rooms)
        self._last_rooms_poll = time.monotonic()
        self._needs_rooms_refresh = False

        self._refresh_bookings()
        self._drain_events()
        logger.info(
            "[%s] Initialized: %d rooms, %d bookings, event_cursor=%s",
            format_hotel_time(self.state.hotel_time_min),
            len(self.state.rooms),
            len(self.state.bookings),
            self.state.event_cursor,
        )

    def _refresh_bookings(self) -> None:
        bt, bookings = self.api.get_bookings()
        self.state.apply_bookings_snapshot(bt, bookings, getattr(self.api, "last_booking_report_time", None))
        self._last_bookings_poll = time.monotonic()
        self._needs_bookings_refresh = False
        self.state.needs_immediate_booking_recovery = False

    def _sync_clock(self) -> None:
        self.state.update_hotel_time(getattr(self.api, "last_hotel_time_min", None))

    def _drain_events(self) -> None:
        """Fetch all available paginated events from GET /events?after=<cursor>."""
        for _ in range(25):
            ht, events, next_cursor = self.api.get_events(after=self.state.event_cursor)
            self.state.update_hotel_time(ht)

            prev_cursor = self.state.event_cursor
            applied = self.state.ingest_events(events, next_cursor=next_cursor)
            for ev in applied:
                etype = ev.get("type")
                data = ev.get("data") or {}
                if etype == "message.received":
                    mid = str(data.get("message_id") or data.get("id") or "")
                    msg = self.state.messages.get(mid)
                    if msg is not None and mid not in self._analyses:
                        analysis = self.support.classify_and_compose(
                            self.state, msg, use_llm=self.use_llm
                        )
                        self.support.sync_message_side_effects(self.state, msg, analysis)
                        self._analyses[mid] = analysis
                elif etype in ("guest.arrived", "guest.checked_out", "cleaning.finished", "booking.cancelled", "booking.changed"):
                    self._needs_rooms_refresh = True

            for notice in self.state.notices.values():
                if not notice.processed:
                    self.notice_handler.process_notice(
                        self.state, notice, use_llm=self.use_llm
                    )
                    notice.processed = True
                    self._needs_rooms_refresh = True

            if not events or next_cursor is None or next_cursor == prev_cursor:
                break

    def run_step(self) -> None:
        """Execute one full scheduler cycle (poll -> reconcile -> prioritize -> act)."""
        now_mon = time.monotonic()

        # 1. Drain manual operator commands first
        self.manual.process_pending_commands()
        if self.manual.flags.stop_requested:
            return

        # 2. Check simulation status (throttled during mid-day, frequent near 22:00)
        near_day_end = self.state.hotel_time_min >= (HOTEL_DAY_END_MIN - 15)
        if near_day_end or (now_mon - self._last_status_poll) >= self.config.status_poll_interval_seconds:
            try:
                status_payload = self.api.get_status()
                self.state.update_status(status_payload)
                self._last_status_poll = now_mon
            except ApiError as exc:
                logger.error("Status poll failed: %s", exc)
                if isinstance(exc, ApiRejectedError) and exc.status_code == 410:
                    self.state.day_finished = True

        if self.state.day_finished:
            return

        # 3. Drain all new events (handles pagination, duplicates, and hotel_time updates)
        try:
            self._drain_events()
        except ApiError as exc:
            logger.error("Event poll failed: %s", exc)
            if isinstance(exc, ApiRejectedError) and exc.status_code == 410:
                self.state.day_finished = True
            return

        # 4. Refresh /rooms when due or needed for reconciliation
        has_uncertain_room_post = any(
            not ua.reconciled and ua.action_type in ("assign", "clean")
            for ua in self.state.uncertain_actions
        )
        if (
            self._needs_rooms_refresh
            or has_uncertain_room_post
            or any(not n.expired and not n.resolved and n.affected_rooms
                   for n in self.state.notices.values())
            or (now_mon - self._last_rooms_poll) >= self.config.rooms_refresh_interval_seconds
        ):
            try:
                rt, rooms = self.api.get_rooms()
                self.state.apply_rooms_snapshot(rt, rooms)
                self._last_rooms_poll = now_mon
                self._needs_rooms_refresh = False
            except ApiError as exc:
                logger.error("Rooms poll failed: %s", exc)
                if isinstance(exc, ApiRejectedError) and exc.status_code == 410:
                    self.state.day_finished = True
                    return
                self._needs_rooms_refresh = True
                if not self.manual.flags.paused:
                    self._process_messages(time.monotonic())
                return

        # Bind new physical occupants before choosing which missing records to recover.
        self.notice_handler.identify_occupants(self.state)
        now_mon = time.monotonic()
        due = self.state.recovery_due(now_mon)
        if (self._needs_bookings_refresh or self.state.needs_immediate_booking_recovery or due
                or now_mon - self._last_bookings_poll >= self.config.bookings_refresh_interval_seconds):
            self.state.needs_immediate_booking_recovery = False
            try:
                self._refresh_bookings()
            except ApiError as exc:
                logger.error("Bookings poll failed: %s", exc)
                if isinstance(exc, ApiRejectedError) and exc.status_code == 410:
                    self.state.day_finished = True
                    return
                self._last_bookings_poll = time.monotonic()
            finally:
                for b in due:
                    if not b.has_known_requirements():
                        b.recovery_attempts += 1
                        b.next_recovery = time.monotonic() + min(5, 2 ** min(3, b.recovery_attempts - 1))

        self.notice_handler.sync_notices(self.state)
        self.state.reconcile_uncertain_repairs()

        if self.manual.flags.paused:
            return

        # 7. Prioritized automated operations
        for stage in (self._process_messages, self._process_allocations,
                      self._process_repairs, self._process_housekeeping):
            try:
                stage(time.monotonic())
            except ApiError as exc:
                logger.error("Operation %s interrupted: %s", stage.__name__, exc)
            if self.state.day_finished:
                return

        # 8. Periodic unresolved task visibility log
        if (now_mon - self._last_summary_log) >= 20.0:
            self._log_unresolved_tasks()
            self._last_summary_log = now_mon

    def _process_messages(self, now_mon: float) -> None:
        queue = list(self.state.get_pending_messages()) + list(
            self.state.get_recoverable_uncertain_messages(now_mon)
        )
        for msg in queue:
            is_recovery = msg.reply_uncertain
            analysis = self._analyses.get(msg.message_id)
            if analysis is None or (analysis.target_room is None and not is_recovery and "room_problem" in analysis.topics):
                analysis = self.support.classify_and_compose(self.state, msg, use_llm=self.use_llm)
                self.support.sync_message_side_effects(self.state, msg, analysis)
                self._analyses[msg.message_id] = analysis
            if is_recovery:
                prior = next((a.payload for a in self.state.uncertain_actions
                              if a.action_type == "reply" and a.target_id == msg.message_id), None)
                if prior:
                    analysis.reply_text, analysis.topics, analysis.escalate = prior["text"], prior["topics"], prior["escalate"]

            try:
                self.api.reply_message(
                    message_id=msg.message_id,
                    text=analysis.reply_text,
                    topics=analysis.topics,
                    escalate=analysis.escalate,
                )
            except UncertainPostOutcomeError as exc:
                logger.error("Uncertain reply outcome for %s (attempt %d): %s", msg.message_id, msg.uncertain_attempts + 1, exc)
                self.state.record_uncertain_post(
                    "reply",
                    msg.message_id,
                    {
                        "message_id": msg.message_id,
                        "text": analysis.reply_text,
                        "topics": analysis.topics,
                        "escalate": analysis.escalate,
                    },
                    str(exc),
                )
                if msg.uncertain_attempts > 2:
                    logger.warning(
                        "[!] OPERATOR ALERT: Message %s remains UNCERTAIN after bounded recovery attempts; inspect/reply manually.",
                        msg.message_id,
                    )
                continue
            except ApiRejectedError as exc:
                if exc.status_code == 410:
                    self.state.day_finished = True
                    return
                if exc.confirms_existing_reply():
                    self.state.confirm_existing_reply(msg.message_id)
                else:
                    logger.error("Reply rejected for %s: %s", msg.message_id, exc)
                    if is_recovery:
                        msg.uncertain_attempts = 3
                        logger.error("[!] Reply %s requires manual intervention", msg.message_id)
                continue

            self._sync_clock()
            self.state.mark_message_replied(
                msg.message_id, analysis.topics, analysis.escalate, analysis.reply_text
            )
            prefix = "RECOVERED & REPLIED" if is_recovery else "REPLIED"
            logger.info(
                "[%s] %s %s (booking=%s) topics=%s escalate=%s | %s",
                format_hotel_time(self.state.hotel_time_min),
                prefix,
                msg.message_id,
                msg.booking_id,
                analysis.topics,
                analysis.escalate,
                analysis.reply_text,
            )

    def _process_allocations(self, now_mon: float) -> None:
        planned = self.allocator.plan_assignments(self.state, now_mon)
        for plan in planned:
            booking = self.state.bookings.get(plan.booking_id)
            if booking is None:
                continue
            if plan.is_relocation:
                self.notice_handler.identify_occupants(self.state)
                if not booking.relocation_required:
                    continue
            val = self.allocator.validate_assignment(
                self.state, booking, plan.room, allow_relocation=plan.is_relocation
            )
            if not val.ok:
                logger.warning("Skipping invalid planned assignment %s -> %d: %s", plan.booking_id, plan.room, val.reasons)
                continue

            try:
                self.api.assign_room(plan.booking_id, plan.room)
            except UncertainPostOutcomeError as exc:
                logger.error("Uncertain assign outcome %s -> %d: %s", plan.booking_id, plan.room, exc)
                self.state.record_uncertain_post(
                    "assign",
                    plan.booking_id,
                    {"booking_id": plan.booking_id, "room": plan.room},
                    str(exc),
                )
                self._needs_rooms_refresh = True
                continue
            except ApiRejectedError as exc:
                if exc.status_code == 410:
                    self.state.day_finished = True
                    return
                logger.error("API rejected assign %s -> %d: %s", plan.booking_id, plan.room, exc)
                booking.assignment_blocker = f"Room {plan.room} rejected (HTTP {exc.status_code})"
                self.state.rejected_pairs[plan.booking_id, plan.room] = time.monotonic() + 8
                self._needs_rooms_refresh = True
                continue

            self._sync_clock()
            self.state.mark_booking_assigned(plan.booking_id, plan.room)
            if plan.is_relocation:
                self._needs_rooms_refresh = True
            kind = "RELOCATED" if plan.is_relocation else "ASSIGNED"
            logger.info(
                "[%s] %s booking=%s (%s) -> room %d (%s)",
                format_hotel_time(self.state.hotel_time_min),
                kind,
                plan.booking_id,
                booking.guest or "guest",
                plan.room,
                plan.reason,
            )

    def _process_repairs(self, now_mon: float) -> None:
        task = self.support.plan_next_repair(self.state, now_mon)
        if task is None:
            return

        try:
            self.api.repair_room(task.room)
        except UncertainPostOutcomeError as exc:
            logger.error("Uncertain repair outcome for room %d: %s", task.room, exc)
            self.state.record_uncertain_post("repair", str(task.room), {"room": task.room}, str(exc))
            return
        except ApiRejectedError as exc:
            if exc.status_code == 410:
                self.state.day_finished = True
                return
            logger.error("API rejected repair for room %d: %s", task.room, exc)
            return

        self._sync_clock()
        self.state.mark_repair_dispatched(task.room)
        logger.info(
            "[%s] REPAIR DISPATCHED: room %d (safety=%s, due=%s) reason=%s",
            format_hotel_time(self.state.hotel_time_min),
            task.room,
            task.safety_related,
            format_hotel_time(task.deadline_min),
            task.reason,
        )

    def _process_housekeeping(self, now_mon: float) -> None:
        plans = self.housekeeping.plan_cleanings(self.state, now_mon)
        for plan in plans:
            val = self.housekeeping.validate_clean_dispatch(self.state, plan.room)
            if not val.ok:
                continue

            try:
                self.api.clean_room(plan.room)
            except UncertainPostOutcomeError as exc:
                logger.error("Uncertain clean outcome for room %d: %s", plan.room, exc)
                self.state.record_uncertain_post("clean", str(plan.room), {"room": plan.room}, str(exc))
                self._needs_rooms_refresh = True
                continue
            except ApiRejectedError as exc:
                if exc.status_code == 410:
                    self.state.day_finished = True
                    return
                logger.error("API rejected clean for room %d: %s", plan.room, exc)
                self._needs_rooms_refresh = True
                continue

            self._sync_clock()
            self.state.mark_cleaning_dispatched(plan.room)
            logger.info(
                "[%s] CLEANER DISPATCHED: room %d (%s)",
                format_hotel_time(self.state.hotel_time_min),
                plan.room,
                plan.reason,
            )

    def _log_unresolved_tasks(self) -> None:
        waiting = self.state.get_waiting_arrivals()
        dirty = self.state.get_dirty_rooms()
        pending_repairs = [t for t in self.state.repairs.values() if t.status != "completed"]
        unreplied = [m for m in self.state.messages.values() if not m.replied]
        active_notices = [n for n in self.state.notices.values() if not n.resolved]

        if waiting or dirty or pending_repairs or unreplied or active_notices:
            logger.info(
                "[%s] UNRESOLVED TASKS: waiting_guests=%d dirty_rooms=%d repairs=%d unreplied_msgs=%d active_notices=%d",
                format_hotel_time(self.state.hotel_time_min),
                len(waiting),
                len(dirty),
                len(pending_repairs),
                len(unreplied),
                len(active_notices),
            )

    def render_end_of_day_summary(self) -> str:
        """Build a comprehensive end-of-day operational summary."""
        s = self.state.stats
        waiting = self.state.get_waiting_arrivals()
        dirty = [r.room for r in self.state.rooms.values() if not r.clean]
        pending_repairs = list(self.state.repairs.values())
        unreplied = [m.message_id for m in self.state.messages.values() if not m.replied]
        unresolved_notices = [n.notice_id for n in self.state.notices.values() if not n.resolved]

        border = "=" * 72
        lines = [
            "",
            border,
            "  END-OF-DAY HOTEL OPERATIONS SUMMARY",
            border,
            f"  Final Hotel Time        : {format_hotel_time(self.state.hotel_time_min)}",
            f"  Simulation Day Finished : {self.state.day_finished}",
            f"  Events Processed        : {s['events_processed']} (duplicates skipped: {s['duplicate_events_skipped']})",
            f"  Room Assignments        : {s['assignments_made']} (relocations: {s['relocations_made']})",
            f"  Cleanings               : dispatched={s['cleanings_dispatched']} completed={s['cleanings_completed']}",
            f"  Repairs                 : dispatched={s['repairs_dispatched']} completed={s['repairs_completed']}",
            f"  Guest Messages          : received={s['messages_received']} replied={s['messages_replied']} escalated={s['messages_escalated']}",
            f"  Operational Notices     : {s['notices_received']}",
            f"  API Requests / Errors   : {self.api.total_requests} / {self.api.total_errors}",
            "-" * 72,
            f"  Unresolved Waiting Guests : {[b.booking_id for b in waiting]}",
            f"  Missed arrival deadlines  : {len(self.state.missed_arrivals)}",
            *[f"  Missed {bid} at {format_hotel_time(dl)} ({self.state.bookings[bid].status}) "
              f"{self.state.bookings[bid].assignment_blocker}"
              for bid, dl in self.state.missed_arrivals.items()],
            f"  Remaining Dirty Rooms     : {dirty}",
            f"  Unfinished Repairs        : {[f'{t.room}({t.status})' for t in pending_repairs]}",
            f"  Unreplied Messages        : {unreplied}",
            f"  Unresolved Notices        : {unresolved_notices}",
            *[f"  {n.notice_id} outcome={n.outcome} expired={n.expired} {n.failure_reason}"
              for n in self.state.notices.values()],
            *[f"  Waiting {b.booking_id} : {b.assignment_blocker or 'pending'}" for b in waiting],
            f"  Uncertain operations      : {len(self.state.uncertain_actions)}",
            border,
        ]
        return "\n".join(lines)

    def run(self, enable_manual: bool = True, once: bool = False) -> None:
        """Run the continuous scheduler until simulation day ends or user exits."""
        if enable_manual:
            self.manual.start_listener()

        try:
            for attempt in range(3):
                try:
                    self.initialize()
                    break
                except ApiError as exc:
                    if attempt == 2 or isinstance(exc, ApiRejectedError):
                        raise
                    logger.warning("Retrying startup after incomplete initialization: %s", exc)
                    time.sleep(1)
            if once:
                self.run_step()
                return

            while not self.state.day_finished and not self.manual.flags.stop_requested:
                tick_start = time.monotonic()
                try:
                    self.run_step()
                except Exception:
                    logger.exception("Unhandled error in scheduler tick; continuing loop safely")
                if self.state.day_finished or self.manual.flags.stop_requested:
                    break
                elapsed = time.monotonic() - tick_start
                sleep_for = max(0.05, self.config.poll_interval_seconds - elapsed)
                time.sleep(sleep_for)
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self.manual.stop_listener()
            summary = self.render_end_of_day_summary()
            logger.info(summary)
            self.api.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Hotel Operations Automation")
    parser.add_argument("--env", default=None, help="Path to .env file")
    parser.add_argument("--once", action="store_true", help="Run a single scheduler cycle and exit")
    parser.add_argument("--no-manual", action="store_true", help="Disable interactive stdin commands")
    parser.add_argument("--no-llm", action="store_true", help="Disable optional LLM enrichment")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.from_env(env_path=args.env, require_api_key=True)
    log_path = setup_logging(config)
    logger.info("Logging initialized at %s", log_path)

    api_client = HotelApiClient(config)
    engine = HotelAutomationEngine(
        config=config,
        api_client=api_client,
        use_llm=(not args.no_llm),
    )
    engine.run(enable_manual=(not args.no_manual), once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
