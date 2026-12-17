# Intelligent Hotel Operations Automation

Autonomous, event-driven Python application for operating a simulated 20-room hotel across a simulated day (`06:00`–`22:00`) via a rate-limited REST API.

## Architecture

- [`config.py`](config.py): Loads `.env` configuration (`HOTEL_API_URL`, `HOTEL_API_KEY`, optional LLM settings) and defines domain constants (20 rooms, 2 cleaners, 1 repair person, SLA deadlines).
- [`models.py`](models.py): Domain dataclasses (`RoomState`, `Booking`, `GuestMessage`, `RepairTask`, `OperationalNotice`, `BookingConstraints`, `UncertainAction`) and hotel-time parsers (`HH:MM` or ISO timestamps).
- [`api_client.py`](api_client.py): Persistent `requests.Session`, bearer authentication, thread-safe `SlidingWindowRateLimiter` (< 5 req/s), transient retries for `GET`, and no blind retries on uncertain `POST` outcomes (`UncertainPostOutcomeError`).
- [`state_manager.py`](state_manager.py): Event-driven local state with paginated event cursor, duplicate `event_id` filtering, stale hourly `/bookings` snapshot protection, timed room block expiration, and reconciliation of uncertain `POST` calls against live `/rooms` snapshots.
- [`room_allocator.py`](room_allocator.py): Natural-language booking comment parser (distinguishing hard constraints from soft preferences), deterministic constraint validator, and exact Min-Cost Max-Flow room matching that preserves floor-1 (`step_free`) and larger room types (`family`, `double`) for upcoming bookings and simultaneous arrivals.
- [`housekeeping.py`](housekeeping.py): Manages the 2-cleaner team (30-min cleanings, 4-hour SLA), prevents occupied/duplicate dispatches, and prioritizes rooms that unblock waiting or imminent arrivals before general EDF deadlines.
- [`guest_support.py`](guest_support.py): Multi-label classifier covering all 8 allowed topics, strict refund/safety escalation (`escalate=true`), safety-30m SLA enforcement, reply guardrails (never promises refunds, never claims uncompleted actions), optional LLM enrichment, and prioritized 1-person repair queue (45-min repairs, 2-hour SLA, safety first).
- [`notice_handler.py`](notice_handler.py): Immediate detection and high-visibility terminal alerting for `notice` events, deadline/expiry parsing, dynamic room blocking, guest relocation flagging, repair/cleaning queuing, optional LLM parsing with deterministic validation, and manual-review flagging.
- [`manual_control.py`](manual_control.py): Non-blocking background stdin command listener sharing the exact same validators and rate-limited API client.
- [`main.py`](main.py): Main scheduler loop, secret-redacting logging to console + `logs/`, and end-of-day summary report.

## Setup

Requires **Python 3.11+**.

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
   ```
   Set the base URL and private key in your local `.env` file.
   ```ini
   HOTEL_API_URL=<your private hotel API base URL>
   HOTEL_API_KEY=YOUR_PRIVATE_KEY
   ```
   Optional LLM variables (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`) can also be configured; the program operates fully deterministically without them.

## Running

Start the autonomous controller (only when you are ready to run a practice or final simulation day):

```powershell
python main.py
```

Useful CLI flags:
- `--once`: Run initialization + a single scheduler tick and exit.
- `--no-manual`: Disable interactive stdin command listener.
- `--no-llm`: Force deterministic NLP/rule-based interpretation even if `LLM_API_KEY` is set.
- `--env PATH`: Specify an alternate `.env` path.

### Interactive Manual Commands

While running, type any of these commands in the terminal:
- `help`: List commands.
- `status`: Show hotel clock, room counts, staff usage, and pending task counts.
- `rooms`: Print all 20 rooms with occupancy, cleanliness, and blocks.
- `bookings [status]`: List bookings (`arrived`, `staying`, `confirmed`, etc.).
- `tasks`: List waiting arrivals, relocations, dirty rooms, repairs, and pending messages.
- `notices`: List operational notices and automated actions taken.
- `block <room> [reason]` / `unblock <room>`: Dynamically block or unblock a room.
- `assign <booking_id> <room>`: Manually assign or relocate a booking (validated).
- `clean <room>` / `repair <room>`: Manually dispatch cleaning or repair (validated).
- `reply <message_id> <text>`: Manually reply to a message (validated).
- `notice-ack <notice_id>`: Acknowledge a notice while monitoring continues.
- `pause` / `resume`: Pause or resume automated `POST` mutations while continuing event polling.
- `quit` / `exit`: Stop gracefully and print the end-of-day summary.

## Testing

Run the automated unit test suite (uses mocked API responses; does not touch the live API):

```powershell
pytest -v
```

## Booking reports and recovery

The client reads the first booking report without a page parameter. Numbered reports
continue with the page parameter. A changed report timestamp triggers one fresh
download. Failed or inconsistent pages never replace the last complete report.
The event stream separately uses the after cursor. Room snapshots must contain all
20 rooms with valid occupancy, cleaner and cleanliness information.

The controller maps in_house to staying and reconciles physical occupancy after
both room and booking snapshots. An arrival or a required move with missing
requirements triggers shared report retries, spaced up to five real seconds apart
until the operational deadline. Normal periodic reports continue afterward.
The allocator skips unknown requirements and logs the blocking reason.

## Notices and operator checks

Use the notices, tasks, rooms and status commands to inspect progress. Acknowledging
a notice does not release its restrictions. Manual room blocks and individual
notice blocks expire independently. The summary retains failures after expiry.
Readiness is verified from observations, so changes between polls may go undetected.
Unrecognized instructions and special sanitation requests require operator review.

## Offline verification

Run the entire suite from this directory with Python 3.11 or later.

```powershell
python -m pytest -q
```

The offline HTTP fixture in tests/offline_hotel.py owns its room, booking, event,
staff and message state. Tests drive the production client and scheduler through
synthetic workflows, including failures before and after server commits. Test
fixtures reject real Requests traffic. These checks cannot certify a live score.

For a manually monitored practice with deterministic interpretation, use
`python main.py --no-llm` after confirming the practice environment is selected.
The CLI uses the supplied environment. Neither --once nor --no-llm is a dry run.
