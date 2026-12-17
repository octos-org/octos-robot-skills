"""Moving the SO-101 through the so-arm101 bridge for Parts B and C of the calibration skill.

All hardware access goes through the bridge's HTTP tools (``/tools/<verb>``); nothing here
opens the serial port. A route is a list of joint-space legs that is checked before any
motion (joint margins and the node's TCP floor along every leg, with this skill's copy of
the node's kinematics), and then run leg by leg: each leg is planned by the node
(``plan_joint_state``) and only then moved (``move_to_joint_state``). From the torque
request to the end everything runs inside ``Session.guarded()``: any failure or Ctrl-C sends
``stop``, and the abort says whether the node confirmed the hold (otherwise: use the
hardware e-stop). The route never improvises a recovery move.

Inside ``Session.leased()`` the arm is leased from the node (``robot.acquire_control``):
every command that powers, moves or plans for the arm carries the lease's token, and the
node refuses the arm's motion commands from anyone else until the lease is released.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import so101_kinematics as kin

NS = "vendor.lerobot.so101"
PLAN_VERBS = (f"{NS}.plan_joint_state", f"{NS}.plan_named")
ACQUIRE, RELEASE = "robot.acquire_control", "robot.release_control"
REST_TOLERANCE_DEG = 5.0  # Google's rest_tolerance_deg


class RouteAbort(RuntimeError):
    """The route stopped before its end; the arm is holding (or was never moved)."""


class BridgeTimeout(RouteAbort):
    """The bridge did not answer the whole request within its timeout (as opposed to a
    connection that failed or dropped, which is a plain RouteAbort)."""


class ReadDeadline(RouteAbort):
    """A state read under Session.read_deadline could not start, or answer, before it."""


class Bridge:
    """Minimal client for the so-arm101 bridge's HTTP tools."""

    def __init__(self, base_url: str = "http://127.0.0.1:8773", timeout_s: float = 40.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def call(self, verb: str, **args: Any) -> dict[str, Any]:
        return self.call_with_timeout(self.timeout_s, verb, **args)

    def call_with_timeout(self, timeout_s: float, verb: str, **args: Any) -> dict[str, Any]:
        """``call`` with ``timeout_s`` for the WHOLE request: DNS lookup, connecting,
        sending, the headers and the body share one deadline (a per-read socket timeout
        would let an answer that trickles in outlast it, and synchronous ``getaddrinfo``
        would block past it). Connecting runs on a daemon thread waited on up to the
        deadline; once connected, a timer shuts down the socket at the deadline — even
        after ``Connection: close`` hands the socket to the response and clears
        ``conn.sock``. BridgeTimeout if the answer is not complete by then; RouteAbort
        for any other failure."""
        if not (timeout_s > 0):
            raise BridgeTimeout(
                f"bridge at {self.base_url} did not answer {verb} within {timeout_s:.2f} s"
            )
        deadline = time.monotonic() + timeout_s
        url = urllib.parse.urlsplit(self.base_url)
        kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = kind(url.hostname or "127.0.0.1", url.port, timeout=timeout_s)
        # Keep the connected socket alongside conn: on Connection: close, getresponse()
        # clears conn.sock while resp.fp still reads from that same socket.
        lock = threading.Lock()
        done = False
        timed_out = False
        abandoned = False
        connect_finished = False
        connect_err: BaseException | None = None
        active_sock: socket.socket | None = None

        def is_expired() -> bool:
            with lock:
                return timed_out or abandoned

        if conn._create_connection is _REAL_CREATE_CONNECTION:
            conn._create_connection = _bounded_create_connection(deadline, is_expired)

        def on_timeout() -> None:
            nonlocal timed_out
            with lock:
                if done:
                    return
                timed_out = True
                targets: list[socket.socket] = []
                if conn.sock is not None:
                    targets.append(conn.sock)
                if active_sock is not None and active_sock is not conn.sock:
                    targets.append(active_sock)
            for s in targets:
                _shut_socket(s)

        connected = threading.Event()

        def do_connect() -> None:
            nonlocal active_sock, connect_err, connect_finished
            try:
                conn.connect()
            except BaseException as e:  # noqa: BLE001 - relayed to caller thread
                with lock:
                    connect_finished = True
                    was_abandoned = abandoned
                    if not was_abandoned:
                        connect_err = e
                if was_abandoned:
                    _close_quietly(conn)
            else:
                with lock:
                    connect_finished = True
                    was_abandoned = abandoned
                    if not was_abandoned:
                        active_sock = conn.sock
                if was_abandoned:
                    _close_quietly(conn)
            finally:
                connected.set()

        timer = threading.Timer(timeout_s, on_timeout)
        timer.daemon = True
        timer.start()
        threading.Thread(target=do_connect, daemon=True).start()
        resp: http.client.HTTPResponse | None = None
        try:
            connected.wait(timeout_s)
            with lock:
                if not connect_finished:
                    abandoned = True
                    timed_out = True
                    we_abandoned = True
                    sock_to_shut = conn.sock
                    err = None
                    sock = None
                    expired = True
                else:
                    we_abandoned = False
                    sock_to_shut = None
                    err = connect_err
                    sock = active_sock
                    expired = timed_out
            if sock_to_shut is not None:
                _shut_socket(sock_to_shut)
            if we_abandoned:
                raise BridgeTimeout(
                    f"bridge at {self.base_url} did not answer {verb} within {timeout_s:.2f} s"
                )
            if err is not None:
                raise err
            remaining = deadline - time.monotonic()
            if expired or remaining <= 0:
                raise BridgeTimeout(
                    f"bridge at {self.base_url} did not answer {verb} within {timeout_s:.2f} s"
                )
            if sock is not None:
                sock.settimeout(remaining)
            conn.request("POST", f"{url.path}/tools/{verb}", body=json.dumps({"args": args}),
                         headers={"Content-Type": "application/json"})  # fmt: skip
            resp = conn.getresponse()
            raw = resp.read()
        except BridgeTimeout:
            raise
        except (OSError, http.client.HTTPException) as e:
            with lock:
                expired = timed_out
            if expired or time.monotonic() >= deadline or isinstance(e, TimeoutError):
                raise BridgeTimeout(
                    f"bridge at {self.base_url} did not answer {verb} within {timeout_s:.2f} s"
                ) from e
            raise RouteAbort(f"bridge at {self.base_url} not reachable: {e}") from e
        finally:
            with lock:
                done = True
                if connect_finished and not abandoned:
                    owner_should_close = True
                    sock_to_shut = None
                else:
                    abandoned = True
                    owner_should_close = False
                    sock_to_shut = conn.sock if not connect_finished else None
            timer.cancel()
            if sock_to_shut is not None:
                _shut_socket(sock_to_shut)
            if resp is not None:
                resp.close()
            if owner_should_close:
                conn.close()
        with lock:
            expired = timed_out
        if expired:
            raise BridgeTimeout(
                f"bridge at {self.base_url} did not answer {verb} within {timeout_s:.2f} s"
            )
        if time.monotonic() > deadline:  # complete, but only after the deadline
            raise BridgeTimeout(
                f"bridge at {self.base_url} answered {verb} after {timeout_s:.2f} s"
            )
        try:
            return json.loads(raw)  # the bridge answers errors with a JSON body too
        except ValueError as e:
            raise RouteAbort(f"bridge at {self.base_url} sent no JSON for {verb}: {e}") from e


_REAL_CREATE_CONNECTION = socket.create_connection


def _bounded_create_connection(
    deadline: float,
    is_expired: Callable[[], bool],
) -> Callable[..., socket.socket]:
    """Like ``socket.create_connection``, but re-checks ``deadline`` after DNS and before
    each address so a slow lookup never opens a late TCP socket or outlasts the budget."""

    def create(
        address: tuple[str, int],
        timeout: float | None = None,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        host, port = address
        err: OSError | None = None
        for res in socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM):
            remaining = deadline - time.monotonic()
            if is_expired() or remaining <= 0:
                raise TimeoutError("timed out before connecting")
            af, socktype, proto, _, sa = res
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                sock.settimeout(remaining)
                if source_address:
                    sock.bind(source_address)
                sock.connect(sa)
                return sock
            except OSError as e:
                err = e
                if sock is not None:
                    sock.close()
        if err is not None:
            raise err
        raise OSError("getaddrinfo returns an empty list")

    return create


def _close_quietly(conn: http.client.HTTPConnection) -> None:
    try:
        conn.close()
    except OSError:
        pass


def _shut_socket(sock: socket.socket) -> None:
    """End any blocking I/O on ``sock`` at once."""
    try:
        # Use socket.socket.shutdown directly so SSLSocket doesn't mutate _sslobj
        # from the timer thread while the request thread is still reading.
        if isinstance(sock, socket.socket):
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        else:
            sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


@dataclass
class Leg:
    label: str
    goal: dict[str, float]  # body joints (deg) + gripper (percent open)
    speed_deg_s: float


@dataclass
class Session:
    """What the route needs to know about the connected node and arm."""

    bridge: Any
    arm: str
    rest: dict[str, float]
    bounds: dict[str, list[float]]
    margin_deg: float
    floor_m: float | None
    log: list[dict[str, Any]] = field(default_factory=list)
    # True only after an enable_torque reply that was ok. Any later torque request clears it
    # first, so a failed or partial request (enable or disable) leaves the state unknown.
    torque_confirmed: bool = False
    torque_unknown_because: str = "torque was never enabled by this route"
    # The verbs a lease covers (the node's advert), or None if the node grants no lease.
    leased_verbs: frozenset[str] | None = None
    lease_id: str | None = None  # set inside leased()
    last_move: dict[str, Any] = field(default_factory=dict)  # data of run_leg's last move
    lease_ttl_s: float | None = None
    # When the lease was last renewed (monotonic, taken when the request was sent): by
    # acquiring it, by a motion command the node accepted, or by renew_lease().
    lease_renewed_at: float | None = None
    # While set (point_at's go): before each state read the lease is renewed if it was last
    # renewed this long ago, and no read or renewal waits longer than read_cap_s.
    renew_every_s: float | None = None
    read_cap_s: float | None = None
    # While set: no state read starts after this monotonic time, and none may run past it.
    read_deadline: float | None = None
    read_deadline_what: str = ""
    # The capabilities connect() read (one tool call makes one Session, so they are current)
    capabilities: dict[str, Any] | None = None

    @classmethod
    def connect(cls, bridge: Any, arm: str | None = None) -> Session:
        caps = bridge.call("robot.get_capabilities")
        if not caps.get("ok"):
            raise RouteAbort(f"robot.get_capabilities failed: {caps.get('msg')}")
        data = caps["data"]
        verbs = {c["verb"] for c in data.get("commands", [])}
        if not set(PLAN_VERBS) <= verbs:
            raise RouteAbort(
                "the connected so-arm101 node has no planning commands (plan_joint_state); "
                "upgrade the node before running the calibration motions"
            )
        arms = data["arms"]
        if arm is None:
            if len(arms) != 1:
                raise RouteAbort(f"choose an arm with --arm: {sorted(arms)}")
            arm = next(iter(arms))
        if arm not in arms:
            raise RouteAbort(f"unknown arm {arm!r}; available: {sorted(arms)}")
        limits = data.get("limits", {})
        control = data.get("control")
        leased_verbs = None
        if isinstance(control, dict) and {ACQUIRE, RELEASE} <= verbs:
            leased_verbs = frozenset(control.get("gated") or ()) | set(PLAN_VERBS)
        return cls(
            bridge=bridge,
            arm=arm,
            rest=dict(data["named_poses"]["rest"]),
            bounds={j: list(b) for j, b in arms[arm]["bounds"].items()},
            margin_deg=float(limits.get("joint_margin_deg", 5.0)),
            floor_m=limits.get("tcp_floor_m"),
            leased_verbs=leased_verbs,
            capabilities=data,
        )

    # -- the motion lease -----------------------------------------------------

    def call(self, verb: str, **args: Any) -> dict[str, Any]:
        """A bridge call that carries the lease's token when it covers ``verb``. A motion
        command the node accepts renews the lease there (plans do not)."""
        leased = self.lease_id is not None and verb in (self.leased_verbs or ())
        if leased:
            args["lease_id"] = self.lease_id
        sent = time.monotonic()
        r = self.bridge.call(verb, **args)
        if leased and verb not in PLAN_VERBS and r.get("ok"):
            self.lease_renewed_at = sent
        return r

    def _timed_call(self, timeout_s: float | None, verb: str, **args: Any) -> dict[str, Any]:
        timed = getattr(self.bridge, "call_with_timeout", None)
        if timeout_s is not None and timed is not None:
            return timed(timeout_s, verb, **args)
        return self.bridge.call(verb, **args)

    @contextmanager
    def leased(self, holder: str, ttl_s: float) -> Iterator[None]:
        """Own the arm for the block: acquire a lease, release it however the block ends.

        Refuses (RouteAbort, nothing done) when the node grants no lease or another caller
        holds the arm. A release that fails is logged: the lease lapses after ``ttl_s``.
        """
        if self.leased_verbs is None:
            raise RouteAbort(
                "the node grants no motion lease (robot.acquire_control), so this motion "
                "could interleave with another caller's; upgrade so-arm101-dora-node. "
                "Nothing was done"
            )
        r = self.bridge.call(ACQUIRE, arm=self.arm, holder=holder, ttl_s=ttl_s)
        lease_id = (r.get("data") or {}).get("lease_id") if r.get("ok") else None
        if not isinstance(lease_id, str) or not lease_id:
            raise RouteAbort(
                f"arm {self.arm} is not free: {r.get('code')} {r.get('msg')}; nothing was done"
            )
        self.lease_id, self.lease_ttl_s = lease_id, ttl_s
        self.lease_renewed_at = time.monotonic()  # no later than the node's own clock start
        self.log.append({"event": "lease_acquired", "holder": holder, "ttl_s": ttl_s})
        try:
            yield
        finally:
            self.lease_id = self.lease_ttl_s = self.lease_renewed_at = None
            try:
                done = self.bridge.call(RELEASE, lease_id=lease_id)
            except Exception as e:  # noqa: BLE001 - the lease lapses on its own
                done = {"ok": False, "code": "UNREACHABLE", "msg": str(e)}
            self.log.append({"event": "lease_released", "ok": bool(done.get("ok")),
                             "detail": done.get("msg") or ""})  # fmt: skip

    # -- state -------------------------------------------------------------

    def renew_lease(self) -> None:
        """Renew the lease to its full ttl (the node renews it on motion commands, not on
        state reads or plans). RouteAbort if the node no longer grants it. Under a read
        deadline it is bounded by it like a read."""
        if self.lease_id is None:
            raise RouteAbort("no lease to renew")
        sent = time.monotonic()
        r = self._bounded_call("lease renewal", ACQUIRE, lease_id=self.lease_id,
                               ttl_s=self.lease_ttl_s)  # fmt: skip
        if not r.get("ok"):
            raise RouteAbort(f"the lease could not be renewed: {r.get('code')} {r.get('msg')}")
        self.lease_renewed_at = sent
        self.log.append({"event": "lease_renewed"})

    def _keep_lease(self) -> None:
        """Renew the lease before a read if it was renewed renew_every_s ago or more."""
        if self.renew_every_s is None or self.lease_id is None:
            return
        if self.lease_renewed_at is None or (
            time.monotonic() - self.lease_renewed_at >= self.renew_every_s
        ):
            self.renew_lease()

    def _time_left(self) -> float | None:
        if self.read_deadline is None:
            return None
        left = self.read_deadline - time.monotonic()
        if left <= 0:
            raise ReadDeadline(f"{self.read_deadline_what}: no time left for another request")
        return left

    def _bounded_call(self, what: str, verb: str, **args: Any) -> dict[str, Any]:
        """A bridge call that waits at most read_cap_s and, under read_deadline, starts only
        before it and may only use the time left. Only a timeout that ends AT the deadline is
        a ReadDeadline; a connection that fails or drops earlier, or a timeout of the cap
        before it, is a plain RouteAbort (stop and hold)."""
        left = self._time_left()
        caps = [t for t in (self.read_cap_s, left) if t is not None]
        try:
            return self._timed_call(min(caps) if caps else None, verb, **args)
        except BridgeTimeout as e:
            if self.read_deadline is not None and time.monotonic() >= self.read_deadline - 1e-9:
                raise ReadDeadline(
                    f"{self.read_deadline_what}: the {what} did not answer before the deadline "
                    f"({e})"
                ) from e
            raise

    def state(self) -> dict[str, Any]:
        """The arm's state. Under a deadline no read (or renewal) starts after it or runs
        past it; with renew_every_s the lease is renewed first if due."""
        self._keep_lease()
        r = self._bounded_call("state read", f"{NS}.get_joint_state", arm=self.arm)
        if not r.get("ok"):
            raise RouteAbort(f"get_joint_state failed: {r.get('code')} {r.get('msg')}")
        return r["data"]["arms"][self.arm]

    def require_at_rest_with_torque_off(self) -> dict[str, Any]:
        """The starting condition of Parts B and C: a person put the arm at rest, limp."""
        st = self.state()
        off = {
            j: round(st["joints"][j] - self.rest[j], 1)
            for j in kin.BODY_JOINTS
            if abs(st["joints"][j] - self.rest[j]) > REST_TOLERANCE_DEG
        }
        if st["torque"] or off or st.get("moving"):
            raise RouteAbort(
                "start condition not met: the arm must be at rest with torque off "
                f"(torque {st['torque']}, moving {st.get('moving')}, off-rest joints {off})"
            )
        return st

    # -- checking a route before moving -------------------------------------

    def check(self, start: dict[str, float], legs: list[Leg]) -> list[str]:
        """Problems with the whole route, using the node's rules on every leg (no motion)."""
        problems = []
        here = dict(start)
        for leg in legs:
            goal = here | leg.goal
            why = kin.bounds_problem(
                goal, self.bounds, self.margin_deg, self.rest
            ) or kin.floor_problem(here, goal, self.floor_m, self.rest)
            if why:
                problems.append(f"{leg.label}: {why}")
            here = goal
        return problems

    # -- moving --------------------------------------------------------------

    def stop(self, reason: str) -> tuple[bool, str]:
        """Ask the node to stop and hold; return (hold confirmed, detail).

        A hold is confirmed only positively: our own torque request succeeded, the stop reply
        is ok, and the node then reports the arm powered (``torque`` true), not moving, with
        ``hold_confirmed`` true. Anything else (a failed or partial enable, a failed reply, an
        unreachable bridge, a limp or moving arm, a missing field) is reported as unconfirmed.
        """
        try:
            reply = self.bridge.call(f"{NS}.stop", arm=self.arm)
        except Exception as e:  # noqa: BLE001 - any failure here means the stop is unconfirmed
            reply = {"ok": False, "code": "UNREACHABLE", "msg": str(e)}
        problems = []
        if not self.torque_confirmed:
            problems.append(f"torque state unknown: {self.torque_unknown_because}")
        if not reply.get("ok"):
            problems.append(f"stop reply {reply.get('code')}: {reply.get('msg')}")
        else:
            try:
                st = self.state()
            except Exception as e:  # noqa: BLE001
                problems.append(f"the state could not be read after stop: {e}")
            else:
                if st.get("torque") is not True:
                    problems.append(f"the node reports torque {st.get('torque')}")
                if st.get("moving") is not False:
                    problems.append(f"the node reports moving {st.get('moving')}")
                if st.get("hold_confirmed") is not True:
                    problems.append(f"the node reports hold_confirmed {st.get('hold_confirmed')}")
        confirmed = not problems
        detail = "hold confirmed by the node" if confirmed else "; ".join(problems)
        self.log.append(
            {"event": "stop", "reason": reason, "confirmed": confirmed, "detail": detail}
        )
        return confirmed, detail

    @contextmanager
    def guarded(self, on_abort: Callable[[dict[str, Any]], None] | None = None) -> Iterator[None]:
        """Everything from the torque request to the end of a route runs in here.

        Any failure (a refused plan, a failed move, a camera error, a failed control
        setting, Ctrl-C, ...) sends stop and is re-raised as RouteAbort whose message says
        whether the hold was confirmed.
        """
        try:
            yield
        except (Exception, KeyboardInterrupt, SystemExit) as e:
            reason = str(e) or type(e).__name__
            confirmed, detail = self.stop(reason)
            record = {
                "event": "abort",
                "reason": reason,
                "stop_confirmed": confirmed,
                "stop_detail": detail,
            }
            if confirmed:
                msg = f"stopped, arm holding where it is: {reason}"
            else:
                msg = (
                    f"STOP NOT CONFIRMED ({detail}): the arm may still be moving or not holding; "
                    f"use the hardware e-stop. Cause: {reason}"
                )
            if on_abort is not None:
                try:  # the stop result is reported even if its record cannot be written
                    on_abort(record)
                except Exception as write_error:  # noqa: BLE001
                    msg += f" (the abort record could not be written: {write_error})"
            raise RouteAbort(msg) from e

    def run_leg(self, leg: Leg) -> dict[str, float]:
        """Plan with the node, then move. Returns the reached joints."""
        joints = {j: float(v) for j, v in leg.goal.items()}
        plan = self.call(
            f"{NS}.plan_joint_state", arm=self.arm, joints=joints, speed_deg_s=leg.speed_deg_s
        )
        if not plan.get("ok") or plan["data"].get("blockers"):
            detail = plan.get("msg") or f"blockers {plan.get('data', {}).get('blockers')}"
            raise RouteAbort(f"{leg.label}: the node refused the plan: {plan.get('code')} {detail}")
        self.log.append({"event": "leg_planned", "leg": leg.label, "plan": plan["data"]})
        move = self.call(
            f"{NS}.move_to_joint_state", arm=self.arm, joints=joints, speed_deg_s=leg.speed_deg_s
        )
        if not move.get("ok"):
            raise RouteAbort(f"{leg.label}: move failed: {move.get('code')} {move.get('msg')}")
        self.last_move = dict(move.get("data") or {})  # gripper_blocked and all
        self.log.append({"event": "leg_done", "leg": leg.label, "joints": move["data"]["joints"]})
        return move["data"]["joints"]

    def enable_torque(self) -> dict[str, Any]:
        """Call inside ``guarded()``: if the reply is lost the arm may already be powered.

        Returns the pose the node holds the arm at, as its reply reports it (``holding``),
        or {} if the reply has none."""
        self.torque_confirmed = False
        self.torque_unknown_because = "the enable request did not succeed"
        r = self.call(f"{NS}.enable_torque", arm=self.arm)
        if not r.get("ok"):
            raise RouteAbort(f"enable_torque failed: {r.get('code')} {r.get('msg')}")
        self.torque_confirmed = True
        holding = (r.get("data") or {}).get("holding") or {}
        pose = holding.get(self.arm) if isinstance(holding, dict) else None
        return dict(pose) if isinstance(pose, dict) else {}

    def torque_off_at_rest(self) -> None:
        """Torque off after a route whose own last leg already went back to rest (no
        further move): the arm must be within REST_TOLERANCE_DEG of rest, as the node
        checks too, or this aborts with the arm still held."""
        st = self.state()
        off = {
            j: round(st["joints"][j] - self.rest[j], 1)
            for j in kin.BODY_JOINTS
            if abs(st["joints"][j] - self.rest[j]) > REST_TOLERANCE_DEG
        }
        if off or st.get("moving"):
            raise RouteAbort(
                f"not at rest after the return (off-rest joints {off}, moving "
                f"{st.get('moving')}); the torque stays on"
            )
        # As in finish_at_rest: a failed request may leave some servos limp already.
        self.torque_confirmed = False
        self.torque_unknown_because = "the torque-off request did not succeed"
        r = self.call(f"{NS}.disable_torque", arm=self.arm)
        if not r.get("ok"):
            raise RouteAbort(f"torque off at rest failed: {r.get('code')} {r.get('msg')}")

    def finish_at_rest(self) -> None:
        """Back to rest (planned first) and torque off (Google's R3/R4), after a clean route."""
        plan = self.call(f"{NS}.plan_named", arm=self.arm, name="rest")
        if not plan.get("ok") or plan["data"].get("blockers"):
            detail = plan.get("msg") or f"blockers {plan.get('data', {}).get('blockers')}"
            raise RouteAbort(
                f"return to rest: the node refused the plan: {plan.get('code')} {detail}"
            )
        self.log.append({"event": "leg_planned", "leg": "return_to_rest", "plan": plan["data"]})
        r = self.call(f"{NS}.move_to_named", arm=self.arm, name="rest")
        if not r.get("ok"):
            raise RouteAbort(f"return to rest failed: {r.get('code')} {r.get('msg')}")
        # Clear the earlier confirmation first: if this request fails, some or all servos may
        # already be limp while the node still reports torque on, so no hold may be claimed.
        self.torque_confirmed = False
        self.torque_unknown_because = "the torque-off request did not succeed"
        r = self.call(f"{NS}.disable_torque", arm=self.arm)
        if not r.get("ok"):
            raise RouteAbort(f"torque off at rest failed: {r.get('code')} {r.get('msg')}")


def settle(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)
