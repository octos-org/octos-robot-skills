"""point_at: hover the gripper tip above an object on the table, briefly, then go to rest.

The motion tool behind so-arm101's `point_at` for an agent. It reuses mark_table_points'
supervised route (at rest with torque off to start, every leg planned by the node, a
verified hold, stop-and-hold on any failure) but holds for a short fixed time instead of
waiting for a person, and refuses targets close to a joint limit.
"""

from __future__ import annotations

import itertools

import pytest

from test_so101_calibration_motion import REST, FakeBridge, _no_settle

np = pytest.importorskip("numpy")

import point_at as pa  # noqa: E402  (scripts dir is on sys.path via the motion tests)
from so101_route import NS, BridgeTimeout, ReadDeadline, RouteAbort, Session  # noqa: E402

TABLE = {"status": "clear", "clear_down_to_m": 0.0091}


class RealLimits(FakeBridge):
    """The real follower's advertised wrist range (not the fake's generous +-110 deg)."""

    def do_robot_get_capabilities(self):
        reply = super().do_robot_get_capabilities()
        reply["data"]["arms"]["arm"]["bounds"]["wrist_flex"] = [-101.9, 101.9]
        return reply


def _session(fake):
    return Session.connect(fake)


class Clock:
    """time.monotonic for point_at's hold: advanced by its sleeps (and by tests)."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sleeps(monkeypatch, clock=None):
    slept = []
    clock = clock or Clock()

    def sleep(s):
        slept.append(s)
        clock.t += s

    monkeypatch.setattr(pa, "settle", lambda s: None)
    monkeypatch.setattr(pa.time, "sleep", sleep)
    monkeypatch.setattr(pa.time, "monotonic", clock)
    return slept


def _go(fake, monkeypatch=None, x=0.2, y=-0.03, table=TABLE, **kw):
    """Plan and run the motion under the lease, as run_tool does (without the dry-run
    binding, which the skill and command-line tests cover). Returns the tip held."""
    if monkeypatch is not None:
        _no_settle(monkeypatch)
        _sleeps(monkeypatch)
    s = _session(fake)
    with s.leased("test", 30.0):
        plan = pa.plan_point_at(s, x=x, y=y, z_table_m=0.0, table=table, **kw)
        return pa._execute(s, plan, 0.0)


def _dry(fake, monkeypatch, x=0.2, y=-0.03, table=TABLE, **kw):
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    return pa.point_at(_session(fake), x=x, y=y, z_table_m=0.0, table=table, **kw)


def test_a_dry_run_moves_nothing_and_shows_the_route(monkeypatch):
    fake = FakeBridge()
    r = _dry(fake, monkeypatch)
    assert r["dry_run"] is True and any(line.startswith("hold_1") for line in r["route"])
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_it_holds_above_the_object_then_returns_to_rest(monkeypatch):
    fake = FakeBridge()
    tip = _go(fake, monkeypatch, object_height=0.03)
    assert tip[:2] == pytest.approx([0.2, -0.03], abs=0.002)
    assert tip[2] == pytest.approx(0.05, abs=0.002)  # 2 cm above a 3 cm object
    assert not fake.torque and fake.joints == pytest.approx(REST, abs=0.01)  # back at rest


def test_the_hold_lasts_the_dwell_and_is_watched(monkeypatch):
    fake = FakeBridge()
    _no_settle(monkeypatch)
    slept = _sleeps(monkeypatch)
    _go(fake, dwell_s=3.0)
    assert sum(slept) == pytest.approx(3.0, abs=pa.POLL_S)
    reads = [v for v, _ in fake.calls].count(f"{NS}.get_joint_state")
    assert reads >= 3.0 / pa.POLL_S  # the hold was checked all through the dwell


def test_a_hold_that_drifts_stops_the_arm_where_it_is(monkeypatch):
    fake = FakeBridge()
    _no_settle(monkeypatch)
    ticks = []

    def sleep(s):
        ticks.append(s)
        if len(ticks) == 2:
            fake.joints["elbow_flex"] += 3.0  # pushed during the hold

    monkeypatch.setattr(pa, "settle", lambda s: None)
    monkeypatch.setattr(pa.time, "sleep", sleep)
    monkeypatch.setattr(pa.time, "monotonic", Clock())  # never reaches the deadline
    with pytest.raises(RouteAbort, match="moved"):
        _go(fake)
    assert "stop" in [v.removeprefix(f"{NS}.") for v, _ in fake.calls]
    assert fake.torque  # holding where it stopped, not limp


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"x": 0.255, "y": -0.07}, "too far"),  # wrist 94.4 deg: inside the node's 5 deg
        # margin of its 101.9 deg limit, but not the extra 3: refused by the reach check
        ({"object_height": 0.06}, "hover"),  # the hold would be above the travel height
        ({"dwell_s": 30.0}, "dwell"),
        ({"dwell_s": float("nan")}, "dwell"),
        ({"x": 0.5, "y": 0.0}, "outside"),
        ({"x": float("nan")}, "finite"),
    ],
)
def test_unsafe_requests_are_refused_before_any_motion(monkeypatch, kw, why):
    fake = RealLimits()
    args = {"x": 0.2, "y": -0.03} | kw
    with pytest.raises(RouteAbort, match=why):
        _dry(fake, monkeypatch, **args)
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_a_table_not_known_clear_is_refused(monkeypatch):
    fake = FakeBridge()
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    with pytest.raises(RouteAbort, match="Part B"):
        _dry(fake, monkeypatch, table={"status": "contact"})
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_it_starts_only_at_rest_with_torque_off(monkeypatch):
    fake = FakeBridge()
    fake.joints["elbow_flex"] += 20.0  # moved by hand
    with pytest.raises(RouteAbort, match="at rest"):
        _dry(fake, monkeypatch)
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_an_unconfirmed_hold_is_not_used(monkeypatch):
    class NeverSettles(FakeBridge):
        def do_get_joint_state(self, arm="arm"):
            reply = super().do_get_joint_state(arm)
            if self.torque and "stop" not in self.verbs():
                reply["data"]["arms"]["arm"]["moving"] = True
            return reply

    fake = NeverSettles()
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    with pytest.raises(RouteAbort, match="no confirmed hold"):  # not a dwell on a moving arm
        _go(fake)
    assert "stop" in fake.verbs()


# ---------------------------------------------------------------- the command line


def _cli(fake, monkeypatch, tmp_path, *extra):
    from test_so101_calibration_motion import _table_file

    monkeypatch.setenv("TMPDIR", str(tmp_path))  # where the dry run is remembered
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    table = _table_file(tmp_path / "table.json")
    argv = ["--x", "0.2", "--y", "-0.03", "--z-table", "0", "--table", str(table), *extra]
    return pa.main(argv, bridge=fake)


def _moved(fake):
    return [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_the_command_line_go_needs_a_dry_run_first(monkeypatch, tmp_path, capsys):
    fake = FakeBridge()
    assert _cli(fake, monkeypatch, tmp_path, "--go") == 1
    assert "no dry run to go with" in capsys.readouterr().out
    assert not _moved(fake)


def test_the_command_line_go_needs_the_nodes_lease(monkeypatch, tmp_path, capsys):
    """A node without leases: the command line went ahead before (6 moves, no lease)."""
    assert _cli(FakeBridge(lease=False), monkeypatch, tmp_path) == 0  # the dry run
    fake = FakeBridge(lease=False)
    assert _cli(fake, monkeypatch, tmp_path, "--go") == 1
    assert "grants no motion lease" in capsys.readouterr().out
    assert not _moved(fake) and fake.verbs() == ["robot.get_capabilities"]


def test_the_command_line_go_is_the_skills_bound_and_leased_go(monkeypatch, tmp_path, capsys):
    assert _cli(FakeBridge(), monkeypatch, tmp_path) == 0
    assert "DRY RUN (nothing moved)" in capsys.readouterr().out
    fake = FakeBridge()
    assert _cli(fake, monkeypatch, tmp_path, "--go") == 0
    assert "back at rest, torque off" in capsys.readouterr().out
    verbs = [v for v, _ in fake.calls]
    assert verbs.index("robot.acquire_control") < verbs.index(f"{NS}.enable_torque")
    assert verbs[-1] == "robot.release_control"
    assert all(t == "lease-1" for v, t in fake.tokens if "move" in v or "torque" in v)
    assert _cli(FakeBridge(), monkeypatch, tmp_path, "--go") == 1  # one dry run, one go


def test_the_library_entry_has_no_go(monkeypatch):
    """point_at() is the dry run: there is no go to pass (a go is run_tool's, bound to a dry
    run), and the motion refuses to power the arm outside a lease."""
    import inspect

    assert "go" not in inspect.signature(pa.point_at).parameters
    with pytest.raises(TypeError):
        pa.point_at(_session(FakeBridge()), x=0.2, y=-0.03, z_table_m=0.0, table=TABLE, go=True)
    fake = FakeBridge()
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    s = _session(fake)
    plan = pa.plan_point_at(s, x=0.2, y=-0.03, z_table_m=0.0, table=TABLE)
    with pytest.raises(RouteAbort, match="motion lease"):
        pa._execute(s, plan, 0.0)
    assert not _moved(fake)


# ---------------------------------------------------------------- the hold keeps time and the lease


class SlowReads(FakeBridge):
    """State reads that take ``read_s`` on the clock, the first ``unconfirmed`` of them
    reporting the hold not yet settled. A read with a timeout shorter than ``read_s`` gives
    up when it runs out, as the bridge client does."""

    def __init__(self, clock, read_s, unconfirmed=0, renew_s=0.0, slow_after_return=None,
                 fail_reads=None, **kw):  # fmt: skip
        super().__init__(clock=clock, **kw)
        # {n: exception}: the n-th state read after power fails at once (a dropped link)
        self.fail_reads = dict(fail_reads or {})
        self.powered_reads = 0
        self.read_s = read_s
        self.renew_s = renew_s  # how long a renewal takes to answer
        self.slow_after_return = slow_after_return  # read time once the arm is back at rest
        self.unconfirmed = unconfirmed
        self.read_timeouts: list[float] = []
        self.at: list[tuple[str, float]] = []  # (verb, clock) of every call

    def call(self, verb, **args):
        self.at.append((verb, self.clock()))
        return super().call(verb, **args)

    def _takes(self, verb, args):
        if verb == f"{NS}.get_joint_state":
            return self._read_time()
        if verb == "robot.acquire_control" and "lease_id" in args:
            return self.renew_s
        return 0.0

    def _read_time(self):
        back = self.slow_after_return is not None and self.moves and self.joints == REST
        return self.slow_after_return if back and self.torque else self.read_s

    def call_with_timeout(self, timeout_s, verb, **args):
        if verb == f"{NS}.get_joint_state":
            self.read_timeouts.append(timeout_s)
        if verb == f"{NS}.get_joint_state" and self.torque:
            self.powered_reads += 1
            failure = self.fail_reads.get(self.powered_reads)
            if failure is not None:
                self.at.append((verb, self.clock()))
                raise failure
        if self._takes(verb, args) > timeout_s:
            self.at.append((verb, self.clock()))
            self.clock.t += timeout_s
            raise BridgeTimeout(f"bridge at http://fake did not answer {verb} in time")
        return self.call(verb, **args)

    def do_robot_acquire_control(self, arm=None, holder=None, ttl_s=None, lease_id=None):
        if lease_id is not None:
            self.clock.t += self.renew_s
        return super().do_robot_acquire_control(arm, holder, ttl_s, lease_id)

    def do_get_joint_state(self, arm="arm"):
        self.clock.t += self._read_time()
        reply = super().do_get_joint_state(arm)
        if self.torque and self.unconfirmed > 0 and "stop" not in self.verbs():
            self.unconfirmed -= 1
            reply["data"]["arms"]["arm"]["hold_confirmed"] = False
        return reply


def _time_the_hold(monkeypatch, clock):
    """Record (entry, exit) clock times of each hold."""
    spans = []
    real = pa._dwell

    def timed(*args, **kw):
        start = clock()
        try:
            return real(*args, **kw)
        finally:
            spans.append((start, clock()))

    monkeypatch.setattr(pa, "_dwell", timed)
    return spans


def test_the_hold_ends_on_time_however_slow_the_reads(monkeypatch):
    """0.5 s per state read made a 10 s hold take 35.5 s: it now ends at its deadline."""
    clock = Clock()
    fake = SlowReads(clock, 0.5)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    spans = _time_the_hold(monkeypatch, clock)
    _go(fake, dwell_s=10.0)
    (start, end), = spans
    assert 10.0 - 0.5 <= end - start <= 10.0  # never longer; the last read cut at the end
    assert fake.lapses == 0 and not fake.torque  # back at rest, torque off


def test_the_lease_is_renewed_through_the_hold(monkeypatch):
    """State reads do not renew the node's lease: they renew it when it is due, so a hold
    longer than the ttl still ends with the return (a 6 s ttl, renewed every 2 s)."""
    monkeypatch.setattr(pa, "LEASE_TTL_S", 6.0)
    monkeypatch.setattr(pa, "LEASE_RENEW_S", 2.0)
    clock = Clock()
    fake = SlowReads(clock, 1.0)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    with s.leased("test", pa.LEASE_TTL_S):
        plan = pa.plan_point_at(s, x=0.2, y=-0.03, z_table_m=0.0, table=TABLE, dwell_s=10.0)
        pa._execute(s, plan, 0.0)
    assert fake.lapses == 0 and not fake.torque
    times = [t for (v, t), (_, a) in zip(fake.at, fake.calls)
             if v == "robot.acquire_control" and "lease_id" in a]  # fmt: skip
    assert len(times) >= 4 and max(b - a for a, b in itertools.pairwise(times)) < 6.0


def test_confirming_the_hold_renews_the_lease_too(monkeypatch):
    """8 s reads, the hold confirmed by the 4th (about 33 s): the lease used to lapse while
    confirming. With more time to confirm, it is renewed during it and the go completes."""
    monkeypatch.setattr(pa, "HOLD_CONFIRM_S", 60.0)
    clock = Clock()
    fake = SlowReads(clock, 8.0, unconfirmed=3)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    _go(fake, dwell_s=10.0)
    assert fake.lapses == 0 and not fake.torque


def test_confirming_the_hold_has_a_deadline(monkeypatch):
    """The same slow node with the default HOLD_CONFIRM_S: no read starts after, or runs
    past, the deadline; the go stops and holds, and the lease never lapses."""
    clock = Clock()
    fake = SlowReads(clock, 8.0, unconfirmed=3)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    with pytest.raises(RouteAbort, match="confirming the hold"):
        _go(fake)
    assert fake.lapses == 0 and fake.torque  # held where it is, lease still valid
    verbs = [v.removeprefix(f"{NS}.") for v, _ in fake.calls]
    assert "stop" in verbs and "plan_named" not in verbs[verbs.index("stop"):]


def test_a_read_cannot_carry_the_hold_past_its_deadline(monkeypatch):
    """9 s reads and a 10 s hold took 18.2 s: the read after the first may only use the
    time left, and when the deadline cuts it short the hold ends there."""
    monkeypatch.setattr(pa, "HOLD_CONFIRM_S", 60.0)
    clock = Clock()
    fake = SlowReads(clock, 9.0)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    spans = _time_the_hold(monkeypatch, clock)
    _go(fake, dwell_s=10.0)
    (start, end), = spans
    assert end - start == pytest.approx(10.0)  # not 18.2: the second read ends at the deadline
    assert fake.lapses == 0 and not fake.torque  # then back at rest


def test_a_hold_never_checked_is_not_taken_as_held(monkeypatch):
    """Reads slower than the whole hold: not one check passes, so the go stops and holds."""
    monkeypatch.setattr(pa, "HOLD_CONFIRM_S", 60.0)
    clock = Clock()
    fake = SlowReads(clock, 3.0)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    with pytest.raises(RouteAbort, match="the hold"):
        _go(fake, dwell_s=2.0)
    assert fake.torque and "stop" in fake.verbs()


def test_reads_during_a_go_never_wait_longer_than_the_renewal_interval(monkeypatch):
    clock = Clock()
    fake = SlowReads(clock, 0.1)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    _go(fake, dwell_s=2.0)
    assert fake.read_timeouts and max(fake.read_timeouts) <= pa.LEASE_RENEW_S
    assert min(fake.read_timeouts) > 0


def test_the_last_sleep_stops_at_the_deadline(monkeypatch):
    fake = FakeBridge()
    _no_settle(monkeypatch)
    slept = _sleeps(monkeypatch)
    _go(fake, dwell_s=3.05)
    assert sum(slept) == pytest.approx(3.05, abs=1e-9)  # not 3.2: sleeps never pass it


def test_a_refused_renewal_stops_before_anything_else_moves(monkeypatch):
    class Lapsed(FakeBridge):
        def do_robot_acquire_control(self, arm=None, holder=None, ttl_s=None, lease_id=None):
            if lease_id is not None:
                return {"ok": False, "code": "LEASE_EXPIRED", "msg": "lapsed", "data": {}}
            return super().do_robot_acquire_control(arm, holder, ttl_s)

    fake = Lapsed()
    _no_settle(monkeypatch)
    _sleeps(monkeypatch)
    with pytest.raises(RouteAbort, match="lease could not be renewed"):
        _go(fake)
    verbs = [v.removeprefix(f"{NS}.") for v, _ in fake.calls]
    renewal = next(i for i, (v, a) in enumerate(fake.calls)
                   if v == "robot.acquire_control" and "lease_id" in a)  # fmt: skip
    after = verbs[renewal + 1 :]
    assert not [v for v in after if "plan" in v or "move" in v]
    assert "stop" in after and fake.torque  # held where it was


def test_a_read_after_the_deadline_never_reaches_the_bridge(monkeypatch):
    clock = Clock()
    fake = SlowReads(clock, 0.1)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    s.read_deadline, s.read_deadline_what = clock() - 0.001, "the test"
    with pytest.raises(ReadDeadline, match="the test: no time left"):
        s.state()
    assert f"{NS}.get_joint_state" not in fake.verbs()


def test_the_lease_counts_from_when_each_renewal_was_sent(monkeypatch):
    """A slow renewal or an accepted move renews the lease on the node when it arrives, so
    the session counts from when it sent the request (never later than the node)."""
    clock = Clock()
    fake = SlowReads(clock, 0.0, renew_s=4.0)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    with s.leased("test", 30.0):
        sent = clock()
        s.renew_lease()
        assert clock() == sent + 4.0 and s.lease_renewed_at == sent
        clock.t += 1.0
        sent = clock()
        s.enable_torque()
        assert s.lease_renewed_at == sent
        clock.t += 1.0
        s.call(f"{NS}.plan_named", arm=s.arm, name="rest")  # a plan renews nothing
        assert s.lease_renewed_at == sent


def test_a_renewal_waits_no_longer_than_the_read_cap(monkeypatch):
    clock = Clock()
    fake = SlowReads(clock, 0.0, renew_s=15.0)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    with s.leased("test", 30.0):
        s.read_cap_s = 10.0
        start = clock()
        with pytest.raises(BridgeTimeout, match="did not answer"):
            s.renew_lease()
        assert clock() - start == pytest.approx(10.0)


def test_reads_outside_the_hold_are_capped_too(monkeypatch):
    """Back at rest, before the torque goes off, a read that hangs is cut at the cap: the
    lease, last renewed by the return, cannot run out behind it."""
    clock = Clock()
    fake = SlowReads(clock, 0.0, slow_after_return=15.0)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    with pytest.raises(RouteAbort, match="did not answer"):  # wrapped by the guard
        _go(fake)
    assert fake.torque and fake.lapses == 0  # held at rest, torque still on
    assert max(fake.read_timeouts) <= pa.LEASE_RENEW_S


def test_a_hold_with_no_time_is_never_taken_as_checked(monkeypatch):
    """The first check of a hold always runs: a hold whose deadline has already passed is
    refused, never returned from silently."""
    clock = Clock()
    fake = SlowReads(clock, 0.0)
    _sleeps(monkeypatch, clock)
    with pytest.raises(RouteAbort, match="the hold"):
        pa._dwell(_session(fake), [0.2, -0.03, 0.05], 0.0, 0.0)



def test_a_link_that_drops_during_the_hold_stops_it(monkeypatch):
    """The hold's second read hits a connection reset 0.2 s in: that is a failure, not the
    deadline. The go stops and holds; no return is sent and it does not report success."""
    clock = Clock()
    reset = RouteAbort("bridge at http://fake not reachable: [Errno 104] Connection reset")
    fake = SlowReads(clock, 0.0, fail_reads={3: reset})  # 1: confirm, 2: first hold check
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    spans = _time_the_hold(monkeypatch, clock)
    with pytest.raises(RouteAbort, match="Connection reset") as raised:
        _go(fake, dwell_s=10.0)
    assert not isinstance(raised.value.__cause__, ReadDeadline)
    (start, end), = spans
    assert end - start == pytest.approx(pa.POLL_S)  # failed 0.2 s in, not at 10 s
    verbs = [v.removeprefix(f"{NS}.") for v, _ in fake.calls]
    after = verbs[verbs.index("stop"):]
    assert "plan_named" not in after and "move_to_joint_state" not in after
    assert fake.torque  # held where it is


def test_a_slow_renewal_cannot_carry_the_hold_past_its_deadline(monkeypatch):
    """A renewal falls due near the end of the hold and takes 6 s: it may only use the time
    left (a 10 s hold took 15.1 s). The hold ends at its deadline; the renewal before the
    return, under no deadline, still gets its 10 s."""
    clock = Clock()
    fake = SlowReads(clock, 0.5, renew_s=6.0)
    _no_settle(monkeypatch)
    _sleeps(monkeypatch, clock)
    spans = _time_the_hold(monkeypatch, clock)
    _go(fake, dwell_s=10.0)
    (start, end), = spans
    assert end - start <= 10.0 + 1e-9
    assert fake.lapses == 0 and not fake.torque  # back at rest after a 6 s renewal


def test_a_timeout_of_the_cap_before_the_deadline_is_a_failure(monkeypatch):
    """Only a timeout that ends at the deadline ends a hold; the cap running out earlier is
    a failure (stop and hold)."""
    clock = Clock()
    fake = SlowReads(clock, 2.0)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    s.read_cap_s = 1.0
    s.read_deadline, s.read_deadline_what = clock() + 5.0, "the test"
    with pytest.raises(BridgeTimeout) as raised:
        s.state()
    assert not isinstance(raised.value, ReadDeadline)


def test_a_link_that_drops_at_the_deadline_is_still_a_failure(monkeypatch):
    clock = Clock()

    class DropsAtTheDeadline(SlowReads):
        def call_with_timeout(self, timeout_s, verb, **args):
            if verb == f"{NS}.get_joint_state":
                self.clock.t += timeout_s  # the link drops just as the time runs out
                raise RouteAbort("bridge at http://fake not reachable: Connection reset")
            return super().call_with_timeout(timeout_s, verb, **args)

    fake = DropsAtTheDeadline(clock, 0.0)
    _sleeps(monkeypatch, clock)
    s = _session(fake)
    s.read_deadline, s.read_deadline_what = clock() + 1.0, "the test"
    with pytest.raises(RouteAbort, match="Connection reset") as raised:
        s.state()
    assert not isinstance(raised.value, ReadDeadline)
