# tests/test_worker.py
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Queue
from multiprocessing.shared_memory import SharedMemory
from typing import Any, ClassVar

import pytest

import disco.worker as worker_mod
from disco.cluster import WorkerState
from disco.experiments import ExperimentStatus
from disco.transports.ipc_messages import IPCEventMsg

# -----------------------------
# Fakes / test helpers
# -----------------------------


class FakeCluster:
    def __init__(self) -> None:
        self.meta = object()
        self.register_calls: list[tuple[str, WorkerState]] = []
        self.unregister_calls: list[str] = []
        self.worker_state_calls: list[tuple[str, WorkerState]] = []
        self.worker_info_calls: list[tuple[str, int | None, str | None, str | None]] = []
        self._desired_cb: dict[str, Callable[[Any], str | None]] = {}
        self.address_book: dict[tuple[str, str], str] = {}
        self.published_nodes: list[list[str] | None] = []

    def register_worker(self, worker: str, state: WorkerState) -> None:
        self.register_calls.append((worker, state))

    def unregister_worker(self, worker: str) -> None:
        self.unregister_calls.append(worker)

    def set_worker_state(self, worker: str, state: WorkerState) -> None:
        self.worker_state_calls.append((worker, state))

    def update_worker_info(
        self,
        *,
        worker: str,
        partition: int | None = None,
        expid: str | None = None,
        repid: str | None = None,
        nodes: list[str] | None = None,
    ) -> None:
        self.published_nodes.append(nodes)
        self.worker_info_calls.append((worker, partition, expid, repid))

    def keep_addresses(self, repid: str) -> None:
        pass

    def on_desired_state_change(self, worker: str, cb: Callable[[Any], str | None]) -> None:
        self._desired_cb[worker] = cb

    # helper for tests
    def push_desired(self, worker: str, desired: Any) -> str | None:
        return self._desired_cb[worker](desired)


class FakeExperiment:
    def __init__(self, duration: float = 1.0) -> None:
        self.duration = duration


class FakeExperimentStore:
    """
    Minimal stub of ExperimentStore used by Worker:
    - load()
    - set_partition_status()
    - set_partition_exc()
    """

    def __init__(self, meta: Any) -> None:
        self.meta = meta
        self.load_calls: list[str] = []
        self.status_calls: list[tuple[str, str, int, ExperimentStatus]] = []
        self.exc_calls: list[tuple[str, str, int, dict[str, Any], bool]] = []
        self._exp = FakeExperiment(duration=1.0)

    def load(self, expid: str) -> FakeExperiment:
        self.load_calls.append(expid)
        return self._exp

    def set_partition_status(
        self, *, expid: str, repid: str, partition: int, status: ExperimentStatus
    ) -> FakeExperiment:
        self.status_calls.append((expid, repid, partition, status))
        return self._exp

    def set_partition_exc(
        self,
        *,
        expid: str,
        repid: str,
        partition: int,
        exc: dict[str, Any],
        fail_partition: bool,
    ) -> FakeExperiment:
        self.exc_calls.append((expid, repid, partition, exc, fail_partition))
        return self._exp


@dataclass
class FakeDesired:
    request_id: str
    state: WorkerState
    expid: str | None = None
    repid: str | None = None
    partition: int | None = None

    def validate_assignment(self) -> bool:
        # Assignment is required on RESERVED (where it is bound).
        if self.state == WorkerState.RESERVED:
            return self.expid is not None and self.repid is not None and self.partition is not None
        return True

    def validate_state(self) -> bool:
        return True


class DummyTransport:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class DummyRouter:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class FakeNodeRuntime:
    """
    Minimal NodeRuntime stub:
    - runner(duration=...) returns a generator (provided at construction time)
    - receive_event / receive_promise record calls
    """

    def __init__(self, gen_factory: Callable[[], Any]) -> None:
        self._gen_factory = gen_factory
        self.events: list[Any] = []
        self.promises: list[Any] = []

    def runner(self, *, duration: float) -> Any:
        return self._gen_factory()

    def receive_event(self, envelope: Any) -> None:
        self.events.append(envelope)

    def receive_promise(self, envelope: Any) -> None:
        self.promises.append(envelope)


def gen_yield_n_then_stop(n: int):
    def _g():
        for _ in range(n):
            yield object()
        return
        yield  # pragma: no cover

    return _g


def gen_raise(exc: BaseException):
    def _g():
        raise exc
        yield  # pragma: no cover

    return _g


# -----------------------------
# Fixtures
# -----------------------------


@pytest.fixture()
def worker_env(monkeypatch: pytest.MonkeyPatch):
    """
    Provides a Worker instance with all external dependencies patched out.
    """
    # Patch transports/router/grpc server to avoid side effects.
    monkeypatch.setattr(worker_mod, "InProcessTransport", DummyTransport)
    monkeypatch.setattr(worker_mod, "IPCTransport", DummyTransport)
    monkeypatch.setattr(worker_mod, "GrpcTransport", DummyTransport)
    monkeypatch.setattr(worker_mod, "Router", DummyRouter)
    monkeypatch.setattr(worker_mod, "start_grpc_server", lambda *args, **kwargs: object())

    # Patch SessionManager.from_settings (not used in these tests because we patch _setup_run_locked).
    class DummySessionManager:
        @classmethod
        def from_settings(cls, settings: Any) -> DummySessionManager:
            return cls()

    monkeypatch.setattr(worker_mod, "SessionManager", DummySessionManager)

    # Provide a per-test ExperimentStore instance via class patch.
    store = FakeExperimentStore(meta=object())

    def _store_factory(meta: Any) -> FakeExperimentStore:
        # We ignore meta here but keep the signature compatible.
        return store

    monkeypatch.setattr(worker_mod, "ExperimentStore", _store_factory)

    cluster = FakeCluster()

    addr = "w1"
    ev_q = Queue()
    pr_q = Queue()
    event_queues = {addr: ev_q}
    promise_queues = {addr: pr_q}

    # Minimal AppSettings shape; worker doesn't dereference settings deeply in these patched tests.
    class DummySettings:
        database = object()
        grpc = object()
        model = object()
        data_logger = object()

    w = worker_mod.Worker(
        address=addr,
        cluster=cluster,
        event_queues=event_queues,
        promise_queues=promise_queues,
        settings=DummySettings(),
        name="worker-1",
    )

    # The latest worker code checks `if self._dlogger:` in teardown;
    # if _setup_run_locked is bypassed, ensure it exists.
    w._dlogger = None  # type: ignore[attr-defined]

    # Worker.__init__ leaves state as CREATED; run_forever() transitions to
    # AVAILABLE as its first action.  Since these tests call _apply_desired_locked
    # directly (bypassing run_forever), we simulate that initial transition here.
    w._state = WorkerState.AVAILABLE

    return w, cluster, store, ev_q, pr_q


# -----------------------------
# Tests
# -----------------------------


def test_on_desired_state_change_sets_pending_and_kicks(worker_env):
    w, _cluster, _store, _ev_q, _pr_q = worker_env

    desired = FakeDesired(
        request_id="r1",
        state=WorkerState.RESERVED,
        expid="e1",
        repid="rep1",
        partition=0,
    )

    assert not w._kick.is_set()
    err = w._on_desired_state_change(desired)
    assert err is None

    assert w._pending_desired is desired
    assert w._kick.is_set()


def test_apply_desired_reserved_then_ready_transitions_and_calls_setup(
    monkeypatch: pytest.MonkeyPatch, worker_env
):
    w, cluster, store, _ev_q, _pr_q = worker_env

    called = {"setup": 0}

    def fake_setup_locked() -> bool:
        called["setup"] += 1
        # mimic successful setup: status LOADED then INITIALIZED is typically done in real setup
        w._set_partition_status_locked(ExperimentStatus.LOADED)
        w._set_partition_status_locked(ExperimentStatus.INITIALIZED)
        # create two nodes for later ACTIVE tests
        w._nodes["n1"] = FakeNodeRuntime(gen_yield_n_then_stop(1))
        w._nodes["n2"] = FakeNodeRuntime(gen_yield_n_then_stop(2))
        # experiment needed for _start_runners_locked
        w._experiment = FakeExperiment(duration=1.0)
        return True

    monkeypatch.setattr(w, "_setup_run_locked", fake_setup_locked)

    # Step 1: RESERVED — binds assignment, no heavy work.
    desired_reserved = FakeDesired(
        request_id="r-reserved",
        state=WorkerState.RESERVED,
        expid="e1",
        repid="rep1",
        partition=0,
    )

    with w._lock:
        w._apply_desired_locked(desired_reserved)

    assert w.state == WorkerState.RESERVED
    assert w._assignment is not None
    assert w._assignment.expid == "e1"
    assert w._assignment.repid == "rep1"
    assert w._assignment.partition == 0
    assert (w.address, WorkerState.RESERVED) in cluster.worker_state_calls
    # Should have published worker info with assignment.
    assert any((w.address, 0, "e1", "rep1") == call for call in cluster.worker_info_calls)
    # No setup should have happened yet.
    assert called["setup"] == 0

    # Step 2: READY — triggers heavy initialization (INITIALIZING → setup → READY).
    desired_ready = FakeDesired(
        request_id="r-ready",
        state=WorkerState.READY,
    )

    with w._lock:
        w._apply_desired_locked(desired_ready)

    assert called["setup"] == 1
    assert w.state == WorkerState.READY

    # Should have published worker state INITIALIZING then READY.
    assert (w.address, WorkerState.INITIALIZING) in cluster.worker_state_calls
    assert (w.address, WorkerState.READY) in cluster.worker_state_calls

    # Should have reported partition statuses.
    assert ("e1", "rep1", 0, ExperimentStatus.LOADED) in store.status_calls
    assert ("e1", "rep1", 0, ExperimentStatus.INITIALIZED) in store.status_calls


def test_active_creates_runners_only_on_ready_to_active(monkeypatch: pytest.MonkeyPatch, worker_env):
    w, _cluster, _store, _ev_q, _pr_q = worker_env

    # Prepare READY state with nodes (patch setup).
    def fake_setup_locked() -> bool:
        w._experiment = FakeExperiment(duration=1.0)
        w._nodes["n1"] = FakeNodeRuntime(gen_yield_n_then_stop(1))
        w._nodes["n2"] = FakeNodeRuntime(gen_yield_n_then_stop(1))
        w._set_partition_status_locked(ExperimentStatus.INITIALIZED)
        return True

    monkeypatch.setattr(w, "_setup_run_locked", fake_setup_locked)

    # RESERVED first (binds assignment).
    desired_reserved = FakeDesired("r-reserved", WorkerState.RESERVED, "e1", "rep1", 0)
    with w._lock:
        w._apply_desired_locked(desired_reserved)

    assert w.state == WorkerState.RESERVED

    # READY (triggers setup).
    desired_ready = FakeDesired("r-ready", WorkerState.READY)
    with w._lock:
        w._apply_desired_locked(desired_ready)

    assert w.state == WorkerState.READY
    assert w._runners == ()
    assert w._active_runners == []

    # ACTIVE carries NO assignment (already bound during RESERVED).
    desired_active = FakeDesired("r-active", WorkerState.ACTIVE)
    with w._lock:
        w._apply_desired_locked(desired_active)

    assert w.state == WorkerState.ACTIVE
    assert len(w._runners) == 2
    assert w._active_runners == [0, 1]

    # Transitioning ACTIVE again from PAUSED should not recreate runners
    with w._lock:
        w._set_state_locked(WorkerState.PAUSED)
    old_runners = w._runners
    old_active = list(w._active_runners)

    desired_active2 = FakeDesired("r-active2", WorkerState.ACTIVE)
    with w._lock:
        w._apply_desired_locked(desired_active2)

    assert w._runners is old_runners
    assert w._active_runners == old_active


def test_reserved_sets_assignment_and_publishes_info(worker_env):
    """RESERVED should bind the assignment and publish worker info, with no heavy I/O."""
    w, cluster, store, _ev_q, _pr_q = worker_env

    desired = FakeDesired("r-reserved", WorkerState.RESERVED, "e1", "rep1", 0)

    with w._lock:
        w._apply_desired_locked(desired)

    assert w.state == WorkerState.RESERVED
    assert w._assignment is not None
    assert (w._assignment.expid, w._assignment.repid, w._assignment.partition) == ("e1", "rep1", 0)
    assert (w.address, WorkerState.RESERVED) in cluster.worker_state_calls
    assert any((w.address, 0, "e1", "rep1") == call for call in cluster.worker_info_calls)
    # No experiment-status updates: setup hasn't happened.
    assert store.status_calls == []


def test_ready_from_available_raises(worker_env):
    """READY without a preceding RESERVED should be rejected."""
    w, _cluster, _store, _ev_q, _pr_q = worker_env

    desired_ready = FakeDesired("r-ready", WorkerState.READY)
    with w._lock, pytest.raises(worker_mod.WorkerError, match="Cannot transition to READY from AVAILABLE"):
        w._apply_desired_locked(desired_ready)


def test_terminated_from_reserved_returns_to_available(worker_env):
    """TERMINATED from RESERVED should clear assignment and return to AVAILABLE without setting CANCELED."""
    w, _cluster, store, _ev_q, _pr_q = worker_env

    # Enter RESERVED.
    desired_reserved = FakeDesired("r-reserved", WorkerState.RESERVED, "e1", "rep1", 0)
    with w._lock:
        w._apply_desired_locked(desired_reserved)

    assert w.state == WorkerState.RESERVED

    # Terminate.
    desired_term = FakeDesired("r-term", WorkerState.TERMINATED)
    with w._lock:
        w._apply_desired_locked(desired_term)

    assert w.state == WorkerState.AVAILABLE
    assert w._assignment is None
    # CANCELED should NOT be set (we never started the run).
    assert all(s != ExperimentStatus.CANCELED for (_, _, _, s) in store.status_calls)


def test_step_runners_once_removes_finished(worker_env):
    w, _cluster, _store, _ev_q, _pr_q = worker_env

    # Two runners: first finishes immediately, second yields once then finishes.
    w._runners = (gen_yield_n_then_stop(0)(), gen_yield_n_then_stop(1)())
    w._active_runners = [0, 1]

    # First step: runner 0 finishes, runner 1 yields => only index 1 remains
    w._step_runners_once()
    assert w._active_runners == [1]

    # Second step: runner 1 finishes
    w._step_runners_once()
    assert w._active_runners == []


def test_step_runners_once_exception_fails_partition(monkeypatch: pytest.MonkeyPatch, worker_env):
    w, _cluster, _store, _ev_q, _pr_q = worker_env

    # Need an assignment for _fail_partition_locked to work.
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep1", partition=0)
    w._experiment = FakeExperiment(duration=1.0)

    # One runner raises.
    w._runners = (gen_raise(ValueError("boom"))(),)
    w._active_runners = [0]

    # Patch fail_partition to observe call without depending on teardown details.
    called: dict[str, Any] = {}

    def fake_fail_partition_locked(exc: BaseException, *, where: str) -> None:
        called["exc"] = exc
        called["where"] = where
        # simulate that worker becomes AVAILABLE after partition failure
        w._active_runners = []
        w._runners = ()

    monkeypatch.setattr(w, "_fail_partition_locked", fake_fail_partition_locked)

    w._step_runners_once()

    assert isinstance(called["exc"], ValueError)
    assert "runner_index=0" in called["where"]


def test_runner_loop_finishes_partition_and_returns_available(monkeypatch: pytest.MonkeyPatch, worker_env):
    """
    Integration-style test of the runner loop:
    - ACTIVE state
    - runners finish
    - Worker calls _end_run_locked(FINISHED) -> AVAILABLE
    Then we stop the loop with request_stop.
    """
    w, _cluster, store, _ev_q, _pr_q = worker_env

    # Set up assignment and minimal experiment
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep1", partition=0)
    w._experiment = FakeExperiment(duration=1.0)

    # Prepare a fast-finishing runner set
    w._runners = (gen_yield_n_then_stop(1)(), gen_yield_n_then_stop(1)())
    w._active_runners = [0, 1]
    with w._lock:
        w._state = WorkerState.ACTIVE
        w._running = True

    # Run loop in background so we can stop it after it finishes.
    stop = threading.Event()
    t = threading.Thread(target=w._runner_loop, args=(stop,), daemon=True)
    t.start()

    # Wait until it transitions to AVAILABLE (should be quick).
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if w.state == WorkerState.AVAILABLE:
            break
        time.sleep(0.01)

    assert w.state == WorkerState.AVAILABLE
    assert ("e1", "rep1", 0, ExperimentStatus.FINISHED) in store.status_calls

    # Stop the loop cleanly.
    w.request_stop()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_no_kick_needed_for_ingress_in_ready_or_paused(worker_env):
    """
    Per your latest design note: we do NOT set _kick for every ingress message.
    This test asserts that delivering a message does not implicitly set _kick.
    (Only desired-state changes and request_stop should set it.)
    """
    w, _cluster, _store, ev_q, _pr_q = worker_env

    # Put a dummy message in queue; _kick should remain unchanged until we process control plane.
    w._kick.clear()
    ev_q.put_nowait(
        worker_mod.IPCEventMsg(  # type: ignore[attr-defined]
            repid="rep1",
            sender_node="a",
            sender_simproc="s",
            target_node="missing",  # will break if delivered, but we won't drain here
            target_simproc="t",
            epoch=0.0,
            data={"x": 1},
            headers={},
            shm_name=None,
            size=0,
        )
    )
    assert not w._kick.is_set()


# -----------------------------
# Rule: TestRun and the Worker give a node the same params
# -----------------------------


class _Replication:
    def get_seed_sequence(self, partition: int) -> object:
        return object()


class _Spec:
    partition = 0


class _InitRecorder:
    """Stands in for NodeRuntime: records what initialize() receives."""

    instances: ClassVar[list[_InitRecorder]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.initialized_with: list[Any] = []
        _InitRecorder.instances.append(self)

    def initialize(self, params: Any) -> None:
        self.initialized_with.append(params)


@pytest.mark.parametrize("node_params", [{"rate": 2.5, "name": "x"}, {}])
def test_worker_initializes_every_node_with_the_experiments_node_params(
    monkeypatch: pytest.MonkeyPatch, worker_env, tmp_path, node_params
):
    w, _cluster, store, _ev_q, _pr_q = worker_env

    class Exp:
        duration = 1.0
        scenario_id = "s1"
        selected_partitioning = "p1"
        replications: ClassVar[dict[str, _Replication]] = {"rep1": _Replication()}

    Exp.node_params = node_params  # type: ignore[attr-defined]
    store._exp = Exp()  # type: ignore[assignment]

    class Partitioning:
        node_specs: ClassVar[list[Any]] = [
            type("NS", (), {"node_name": n, "partition": 0})() for n in ("n1", "n2")
        ]

        @classmethod
        def load(cls, **kwargs: Any) -> Any:
            return cls()

        def assignment_vector(self, name: str) -> object:
            return object()

    class FakeGraph:
        def get_view(self, mask: Any) -> object:
            return object()

    class DL:
        path = str(tmp_path)
        ring_bytes = rotate_bytes = zstd_level = 1

    class Settings:
        data_logger = DL
        model = object()

    class Sessions:
        def session(self) -> Any:
            from contextlib import nullcontext

            return nullcontext()

    _InitRecorder.instances = []
    monkeypatch.setattr(worker_mod, "load_graph_for_scenario", lambda session, sid: FakeGraph())
    monkeypatch.setattr(worker_mod, "Partitioning", Partitioning)
    monkeypatch.setattr(worker_mod, "DataLogger", lambda **kw: object())
    monkeypatch.setattr(worker_mod.GraphData, "for_node", staticmethod(lambda **kw: object()))
    monkeypatch.setattr(worker_mod, "NodeRuntime", _InitRecorder)
    w._settings = Settings()  # type: ignore[assignment]
    w._session_manager = Sessions()  # type: ignore[assignment]
    w._model = object()  # type: ignore[assignment]

    with w._lock:
        w._apply_desired_locked(
            FakeDesired(request_id="r", state=WorkerState.RESERVED, expid="e1", repid="rep1", partition=0)
        )
        assert w._setup_run_locked() is True

    assert len(_InitRecorder.instances) == 2
    for rt in _InitRecorder.instances:
        assert rt.initialized_with == [node_params]


# -----------------------------
# Rules for nodes on different workers
# -----------------------------


def _event_msg(repid: str, node: str, shm_name: str | None = None) -> IPCEventMsg:
    data = None if shm_name else b"x"
    return IPCEventMsg(repid, "s", "supply", node, "supply", 1.0, {}, data, shm_name, 1)


def test_a_worker_starts_only_when_it_has_an_address_for_every_node(worker_env):
    w, cluster, _store, _ev_q, _pr_q = worker_env
    w._state = WorkerState.READY
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep1", partition=0)
    w._experiment = FakeExperiment()
    w._nodes["here"] = FakeNodeRuntime(gen_yield_n_then_stop(1))
    w._node_specs = {"here": object(), "there": object()}  # type: ignore[dict-item]
    w._on_desired_state_change(FakeDesired(request_id="a", state=WorkerState.ACTIVE))

    with w._lock:
        w._apply_pending_desired_locked()
    assert w.state == WorkerState.READY

    cluster.address_book[("rep1", "there")] = "w2"
    with w._lock:
        w._apply_pending_desired_locked()  # the next control tick
    assert w.state == WorkerState.ACTIVE


def test_a_node_only_receives_messages_of_its_own_replication(worker_env):
    w, _cluster, _store, _ev_q, _pr_q = worker_env
    old = FakeNodeRuntime(gen_yield_n_then_stop(1))
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep1", partition=0)
    w._nodes["n"] = old
    with w._lock:
        w._record_ended_locked(failed=False)
    new = FakeNodeRuntime(gen_yield_n_then_stop(1))
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep2", partition=0)
    w._nodes["n"] = new

    w._deliver_ingress_event(_event_msg("rep1", "n"))
    assert new.events == []
    assert w.state != WorkerState.BROKEN
    w._deliver_ingress_event(_event_msg("rep2", "n"))
    assert len(new.events) == 1

    w._deliver_ingress_event(_event_msg("rep3", "n"))  # a replication it never had
    assert w.state == WorkerState.BROKEN
    assert len(new.events) == 1


def test_a_failed_partition_withdraws_its_nodes_and_refuses_messages(worker_env):
    w, cluster, _store, _ev_q, _pr_q = worker_env
    w._state = WorkerState.ACTIVE
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep1", partition=0)
    w._nodes["n"] = FakeNodeRuntime(gen_yield_n_then_stop(1))

    with w._lock:
        w._fail_partition_locked(ValueError("boom"), where="test")

    assert [] in cluster.published_nodes
    assert not w.drops_messages_for("rep1", "n")


@pytest.mark.parametrize("state", [WorkerState.TERMINATED, WorkerState.PAUSED, WorkerState.ACTIVE])
def test_an_instruction_for_a_replication_the_worker_is_not_running_changes_nothing(worker_env, state):
    w, _cluster, store, _ev_q, _pr_q = worker_env

    def instruct(target: WorkerState, repid: str | None) -> None:
        w._on_desired_state_change(FakeDesired("i", target, "e1", repid, 0))

    def tick() -> None:
        with w._lock:
            w._apply_pending_desired_locked()

    instruct(state, "rep1")  # it has nothing to run
    tick()
    assert w.state == WorkerState.AVAILABLE

    w._state = WorkerState.ACTIVE
    w._assignment = worker_mod.Assignment(expid="e1", repid="rep2", partition=0)
    instruct(state, "rep1")  # an ended replication
    tick()
    assert w.state == WorkerState.ACTIVE
    assert w._assignment.repid == "rep2"
    assert store.status_calls == []

    # Nor does it replace an instruction that has not been applied yet.
    w._on_desired_state_change(FakeDesired("o", WorkerState.PAUSED))
    instruct(state, "rep1")
    tick()
    assert w.state == WorkerState.PAUSED


def test_clearing_the_queues_frees_the_shared_memory(worker_env):
    w, _cluster, _store, ev_q, _pr_q = worker_env
    shm = SharedMemory(create=True, size=1)
    shm.close()
    ev_q.put(_event_msg("rep1", "n", shm_name=shm.name))
    time.sleep(0.1)  # the queue's feeder thread

    with w._lock:
        w._clear_ingress_queues_locked()

    with pytest.raises(FileNotFoundError):
        SharedMemory(name=shm.name)
