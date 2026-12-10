"""so101_route.Bridge over real HTTP: a timeout bounds the whole request.

A local server answers in the ways a struggling bridge can: at once, with an error body,
after a delay, trickling a chunked body, or by dropping the connection. A timed-out
request is a BridgeTimeout; any other failure is a plain RouteAbort.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "so101-calibration" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from so101_route import Bridge, BridgeTimeout, RouteAbort  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        verb = self.path.rsplit("/", 1)[-1]
        self.server.received.append(verb)
        if verb == "reset":
            time.sleep(0.05)
            linger = struct.pack("ii", 1, 0)  # close with RST: a dropped connection
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
            self.rfile.close()
            self.wfile.close()  # (they hold the socket open otherwise)
            self.connection.close()
            self.close_connection = True
            return
        if verb == "late":
            time.sleep(1.0)
        if verb in ("trickle", "trickle_close"):  # headers at once, then a chunk every 0.1 s
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            if verb == "trickle_close":
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            try:
                for part in ('{"ok"', ": true", ', "code"', ': "0"', ', "data"', ": {}}"):
                    time.sleep(0.1)
                    self.wfile.write(f"{len(part):x}\r\n{part}\r\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                self.close_connection = True
            return
        if verb == "eof_close":  # Connection: close without Content-Length or chunked
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                self.wfile.write(b'{"ok": ')
                self.wfile.flush()
                time.sleep(0.6)
                self.wfile.write(b"true}")
                self.wfile.flush()
            except OSError:
                pass
            return
        status, body = (400, {"ok": False, "code": "INVALID_PARAMS"}) if verb == "bad" else (
            200, {"ok": True, "code": "0", "data": {"verb": verb}})  # fmt: skip
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except OSError:
            self.close_connection = True


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    srv.received = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture(scope="module")
def url(server):
    return f"http://127.0.0.1:{server.server_address[1]}"


def _timed(fn):
    start = time.monotonic()
    try:
        return fn(), time.monotonic() - start
    except Exception as e:  # noqa: BLE001
        return e, time.monotonic() - start


def test_an_answer_and_an_error_body_come_back(url):
    bridge = Bridge(url)
    assert bridge.call("hello")["data"] == {"verb": "hello"}
    assert bridge.call("bad")["code"] == "INVALID_PARAMS"  # the bridge's errors are JSON
    assert bridge.call_with_timeout(0.5, "hello")["ok"]


def test_a_trickled_body_cannot_outlast_the_timeout(url):
    """Every chunk arrives within 0.25 s of the last, but the whole answer takes 0.6 s: a
    per-read timeout accepted it at 0.53 s."""
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.25, "trickle"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.4


def test_a_late_answer_times_out(url):
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.25, "late"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.4


def test_a_dropped_connection_is_not_a_timeout(url):
    got, took = _timed(lambda: Bridge(url).call_with_timeout(5.0, "reset"))
    assert isinstance(got, RouteAbort) and not isinstance(got, BridgeTimeout), got
    assert took < 1.0


def test_no_bridge_is_not_a_timeout():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here once closed
    got, _ = _timed(lambda: Bridge(f"http://127.0.0.1:{port}").call_with_timeout(2.0, "x"))
    assert isinstance(got, RouteAbort) and not isinstance(got, BridgeTimeout), got


def test_a_trickled_body_with_connection_close_cannot_outlast_the_timeout(url):
    """With Connection: close, http.client hands the socket to the response and clears
    conn.sock: the deadline timer must still shut down the response's live socket."""
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.25, "trickle_close"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.4


def test_an_eof_delimited_connection_close_body_cannot_outlast_the_timeout(url):
    """When Connection: close has no Content-Length or chunking, shutting down the socket
    makes resp.read() return partial bytes cleanly: that is still a BridgeTimeout."""
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.25, "eof_close"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.4


def test_a_timeout_during_connect_sends_no_request(server, url, monkeypatch):
    """If DNS outlasts the budget, the caller returns at the deadline (not when DNS
    finally finishes) and no POST is sent once the lookup completes."""
    real_getaddrinfo = socket.getaddrinfo
    dns_done = threading.Event()

    def slow_getaddrinfo(*args, **kwargs):
        try:
            time.sleep(0.30)
            return real_getaddrinfo(*args, **kwargs)
        finally:
            dns_done.set()

    monkeypatch.setattr(socket, "getaddrinfo", slow_getaddrinfo)
    before = len(server.received)
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.12, "never_sent"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.22
    assert dns_done.wait(1.0)
    time.sleep(0.05)  # give the abandoned worker a chance to finish cleanup
    assert "never_sent" not in server.received[before:]


def test_a_slow_connect_override_still_returns_at_the_deadline(server, url, monkeypatch):
    """Even when socket.create_connection itself is slow, connect is still bounded by the
    request deadline and sends no POST after it."""
    real_create = socket.create_connection
    connect_done = threading.Event()

    def slow_create(*args, **kwargs):
        try:
            time.sleep(0.30)
            return real_create(*args, **kwargs)
        finally:
            connect_done.set()

    monkeypatch.setattr(socket, "create_connection", slow_create)
    before = len(server.received)
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.12, "never_sent_conn"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.22
    assert connect_done.wait(1.0)
    time.sleep(0.05)
    assert "never_sent_conn" not in server.received[before:]


def test_slow_dns_during_point_at_dwell_keeps_the_lease_and_finishes_at_rest(monkeypatch):
    """A 1.0 s lease and 0.35 s dwell over real HTTP: a 1.0 s DNS stall on a read during
    the dwell used to drag the dwell to 1.35 s, expire the lease, and leave torque on."""
    pytest.importorskip("numpy")
    import point_at as pa
    from so101_route import NS, Session
    from test_so101_calibration_motion import FakeBridge

    fake = FakeBridge(clock=time.monotonic)
    fake_lock = threading.Lock()
    powered_reads = 0
    stall_next_dns = threading.Event()
    stalled_once = threading.Event()

    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            nonlocal powered_reads
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            verb = self.path.rsplit("/", 1)[-1]
            with fake_lock:
                reply = fake.call(verb, **(payload.get("args") or {}))
                if verb == f"{NS}.get_joint_state" and fake.torque:
                    powered_reads += 1
                    # 1: confirm hold, 2: first dwell check -> stall the next dwell read's DNS
                    if powered_reads == 2:
                        stall_next_dns.set()
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except OSError:
                self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), BridgeHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    bridge_url = f"http://127.0.0.1:{srv.server_address[1]}"

    real_getaddrinfo = socket.getaddrinfo

    def slow_dwell_dns(*args, **kwargs):
        if stall_next_dns.is_set() and not stalled_once.is_set():
            stalled_once.set()
            time.sleep(1.0)
        return real_getaddrinfo(*args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", slow_dwell_dns)
    monkeypatch.setattr(pa, "settle", lambda s: None)
    monkeypatch.setattr(pa, "POLL_S", 0.05)

    dwell_spans: list[tuple[float, float]] = []
    real_dwell = pa._dwell

    def timed_dwell(*args, **kwargs):
        start = time.monotonic()
        try:
            return real_dwell(*args, **kwargs)
        finally:
            dwell_spans.append((start, time.monotonic()))

    monkeypatch.setattr(pa, "_dwell", timed_dwell)

    try:
        session = Session.connect(Bridge(bridge_url, timeout_s=5.0))
        with session.leased("test", ttl_s=1.0):
            plan = pa.plan_point_at(
                session,
                x=0.2,
                y=-0.03,
                z_table_m=0.0,
                table={"status": "clear", "clear_down_to_m": 0.0091},
                dwell_s=0.35,
            )
            pa._execute(session, plan, 0.0)
    finally:
        srv.shutdown()

    assert stalled_once.is_set()
    (start, end), = dwell_spans
    assert end - start < 0.6  # ended at the 0.35 s deadline, not dragged to 1.35 s
    assert fake.lapses == 0
    assert not fake.torque  # returned to rest and powered off cleanly


def test_a_non_positive_timeout_sends_no_request(server, url):
    before = len(server.received)
    got, took = _timed(lambda: Bridge(url).call_with_timeout(0.0, "zero_budget"))
    assert isinstance(got, BridgeTimeout), got
    assert took < 0.1
    assert "zero_budget" not in server.received[before:]


def test_an_answer_completed_after_the_deadline_is_a_timeout(server, url, monkeypatch):
    """The timer and the last byte can race: an answer the clock says came after the
    deadline is refused even though it is complete."""
    import so101_route

    before = len(server.received)
    monkeypatch.setattr(
        so101_route.time,
        "monotonic",
        lambda: 100.0 if len(server.received) == before else 200.0,
    )
    with pytest.raises(BridgeTimeout, match="after"):
        Bridge(url).call_with_timeout(5.0, "hello")
