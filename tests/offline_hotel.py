"""Offline HTTP transport. Server state and business checks are independent of the controller."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from urllib.parse import urlsplit

import requests

from api_client import HotelApiClient
from main import HotelAutomationEngine


def clock(minute):
    return f"{minute // 60:02}:{minute % 60:02}"


def booking(bid, size="single", accessible=False, room=None, comment=""):
    return dict(booking_id=bid, room_type=size, step_free=accessible, comment=comment,
                children=0, nights=2, status="in_house" if room else "expected", room=room)


@dataclass
class Response:
    status_code: int
    body: dict
    headers = {}

    def json(self):
        return deepcopy(self.body)


class OfflineHotel:
    """One virtual second per hotel minute. Tests advance time explicitly."""
    def __init__(self, config, monkeypatch, records=(), page_size=8):
        self.now = 540
        self.seconds = 1000.0
        monkeypatch.setattr("time.monotonic", lambda: self.seconds)
        monkeypatch.setattr("time.sleep", self._wait)
        self.headers = {}
        self.page_size = page_size
        self.rooms = {
            100 * f + u: dict(room=100 * f + u, floor=f, type=size, occupied_by=None,
                              clean=True, cleaner_inside=False)
            for f in range(1, 5)
            for u, size in enumerate(("single", "single", "double", "double", "family"), 1)
        }
        self.guests = {b["booking_id"]: deepcopy(b) for b in records}
        for b in self.guests.values():
            if b["room"]:
                self.rooms[b["room"]]["occupied_by"] = b["booking_id"]
        self.publish()
        self.events = []
        self.calls = []
        self.cleaning = {}
        self.repairing = {}
        self.replies = {}
        self.faults = {}
        self.closed = False
        self.client = HotelApiClient(config, session=self, sleep_fn=self._wait)
        self.engine = HotelAutomationEngine(config, self.client, use_llm=False)

    def _wait(self, seconds):
        self.seconds += seconds + 0.00001

    def publish(self, records=None):
        self.report = deepcopy(list(self.guests.values()) if records is None else list(records))
        self.stamp = clock(self.now)

    def emit(self, kind, at=None, **data):
        self.events.append(dict(event_id=f"event-{len(self.events)}", type=kind,
                                occurred_at=clock(self.now if at is None else at), data=data))
        if kind == "guest.arrived":
            self.guests[data["booking_id"]]["status"] = "arrived"

    def advance(self, minutes):
        self.now += minutes
        self.seconds += minutes
        for kind, jobs in (("cleaning", self.cleaning), ("repair", self.repairing)):
            for room, finish in list(jobs.items()):
                if finish <= self.now:
                    del jobs[room]
                    if kind == "cleaning":
                        self.rooms[room].update(clean=True, cleaner_inside=False)
                    self.emit(kind + ".finished", at=finish, room=room)

    def tick(self, minutes=0):
        self.advance(minutes)
        self.engine.run_step()

    def actions(self, endpoint):
        return [body for _, method, path, body in self.calls if method == "POST" and path == endpoint]

    def get(self, url, params=None, timeout=None):
        path = urlsplit(url).path.split("/")[-1]
        self.calls.append((self.now, "GET", path, deepcopy(params)))
        body = dict(hotel_time=clock(self.now))
        if path == "bookings":
            page = (params or {}).get("page", 1)
            assert params is None or params == {"page": page}
            fault = self.faults.get((path, page), [])
            if fault:
                return fault.pop(0)
            start = (page - 1) * self.page_size
            body.update(page=page, pages=max(1, ceil(len(self.report) / self.page_size)),
                        report_time=self.stamp, bookings=self.report[start:start + self.page_size])
        elif path == "rooms":
            body.update(rooms=list(self.rooms.values()))
        elif path == "status":
            body.update(finished=self.now >= 1320, ends_at="22:00")
        elif path == "events":
            offset = params["after"]
            batch = self.events[offset:offset + 2]
            body.update(events=batch, next=offset + len(batch))
        else:
            raise AssertionError(path)
        return Response(200, body)

    def post(self, url, json, timeout=None):
        path = urlsplit(url).path.split("/")[-1]
        self.calls.append((self.now, "POST", path, deepcopy(json)))
        faults = self.faults.get(path, [])
        fault = faults.pop(0) if faults else None
        if isinstance(fault, Response):
            return fault
        if fault == "before":
            return Response(503, {"error": "unavailable"})
        if fault == "reject":
            return Response(409, {"error": "conflict"})
        r = json.get("room")
        room = self.rooms.get(r)
        if path == "assign":
            guest = self.guests[json["booking_id"]]
            assert set(json) == {"room", "booking_id"}
            assert guest["status"] in ("arrived", "in_house")
            assert not room["occupied_by"] and room["clean"] and not room["cleaner_inside"]
            assert r not in self.repairing
            sizes = ["single", "double", "family"]
            assert sizes.index(guest["room_type"]) <= sizes.index(room["type"])
            assert not guest["step_free"] or room["floor"] == 1
            if guest["room"]:
                self.rooms[guest["room"]].update(occupied_by=None, clean=False)
            room["occupied_by"] = guest["booking_id"]
            guest.update(status="in_house", room=r)
        elif path == "clean":
            assert set(json) == {"room"}
            assert not room["occupied_by"] and not room["clean"] and not room["cleaner_inside"]
            assert len(self.cleaning) < 2
            self.cleaning[r] = self.now + 30
            room["cleaner_inside"] = True
        elif path == "repair":
            assert not self.repairing
            self.repairing[r] = self.now + 45
        elif path == "reply":
            assert set(json) == {"message_id", "text", "topics", "escalate"}
            mid = json["message_id"]
            if mid in self.replies:
                return Response(409, {"error": "Message already answered"})
            self.replies[mid] = deepcopy(json)
        else:
            raise AssertionError(path)
        if fault == "committed_504":
            return Response(504, {"error": "The hotel system took too long to answer."})
        if fault == "after":
            raise requests.Timeout("lost response after commit")
        return Response(200, {"hotel_time": clock(self.now)})

    def close(self):
        self.closed = True
