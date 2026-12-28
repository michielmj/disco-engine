"""
Nodes on different workers exchange events: real Workers, Routers, transports,
queues, model, graph database and partitioning. Only ZooKeeper is faked.

The workers run as threads of this process, each with its own Cluster, as
separate processes would have.
"""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from multiprocessing import Queue
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from queue import Empty
from typing import Any

import graphblas as gb
import grpc
import numpy as np
import pytest
from kazoo.exceptions import NoNodeError
from sqlalchemy import insert

from disco import graph_from_model
from disco.cluster import Cluster, WorkerState
from disco.config import AppSettings, DatabaseSettings, DataLoggerSettings, GrpcSettings, ModelSettings
from disco.database import SessionManager
from disco.envelopes import EventEnvelope
from disco.experiments import Experiment, ExperimentStatus, ExperimentStore
from disco.graph import create_graph_schema, load_graph_for_scenario, store_graph
from disco.metastore import Metastore
from disco.model.orm import db_install
from disco.model_loader import load_model
from disco.partitioner import SimplePartitioner
from disco.partitioning import NodeInstanceSpec, Partitioning
from disco.transport_protocol import Transport
from disco.transports.grpc_transport import GrpcTransport
from disco.transports.ipc_egress import IPCTransport
from disco.transports.ipc_messages import IPCEventMsg
from disco.transports.ipc_receiver import IPCReceiver
from disco.transports.proto import transport_pb2, transport_pb2_grpc
from disco.worker import Worker


def _metastore_fakes() -> Any:
    """The Metastore's fakes: with --import-mode=importlib, test files are not importable by name."""
    path = Path(__file__).parent / "metastore" / "test_metastore.py"
    spec = importlib.util.spec_from_file_location("metastore_fakes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FakeKazooClient = _metastore_fakes().FakeKazooClient

# -----------------------------
# A ZooKeeper whose watches fire
# -----------------------------


class FakeZooKeeper(FakeKazooClient):
    """
    FakeKazooClient with watches. As in ZooKeeper's client, one thread calls
    them, in the order of the updates.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.RLock()
        self.data_watches: list[tuple[str, Callable[..., bool]]] = []
        self.child_watches: list[list[Any]] = []  # [path, callback, children last seen]
        self.changes: Queue[str | None] = Queue()
        self.pending: list[str | None] = []
        self.wake = threading.Condition()
        self.thread = threading.Thread(target=self._dispatch, daemon=True)
        self.thread.start()

    def _changed(self, path: str | None) -> None:
        with self.wake:
            self.pending.append(path)
            self.wake.notify()

    def close(self) -> None:
        self._changed(None)
        self.thread.join(timeout=5)

    def _dispatch(self) -> None:
        while True:
            with self.wake:
                while not self.pending:
                    self.wake.wait()
                path = self.pending.pop(0)
            if path is None:
                return
            for watch in list(self.data_watches):
                if watch[0] == path and not watch[1](self.data.get(path), path):
                    self.data_watches.remove(watch)
            for child_watch in list(self.child_watches):
                parent, callback, seen = child_watch
                if path.startswith(parent + "/"):
                    children = self.get_children(parent)
                    if children != seen:
                        child_watch[2] = children
                        callback(children, parent)

    def ensure_path(self, path: str) -> None:
        with self.lock:
            if path not in self.data:
                super().create(path, b"")

    def exists(self, path: str) -> Any:
        with self.lock:
            return super().exists(path)

    def get(self, path: str) -> Any:
        with self.lock:
            return super().get(path)

    def get_children(self, path: str) -> list[str]:
        with self.lock:
            return super().get_children(path)

    def set(self, path: str, value: bytes, version: int = -1) -> None:
        with self.lock:
            super().set(path, value, version)
        self._changed(path)

    def create(self, path: str, value: bytes, *args: Any, **kwargs: Any) -> None:
        with self.lock:
            super().create(path, value)
        self._changed(path)

    def delete(self, path: str, recursive: bool = False) -> None:
        with self.lock:
            if path not in self.data and not recursive:
                raise NoNodeError()
            super().delete(path, recursive)
        self._changed(path)


class FakeConnection:
    stopped = False

    def __init__(self, zookeeper: FakeZooKeeper) -> None:
        self.client = zookeeper

    def watch_data(self, path: str, callback: Callable[..., bool]) -> None:
        if callback(self.client.data.get(path), path):
            self.client.data_watches.append((path, callback))

    def watch_children(self, path: str, callback: Callable[..., bool]) -> None:
        children = self.client.get_children(path)
        if callback(children, path):
            self.client.child_watches.append([path, callback, children])


# -----------------------------
# A model without random numbers
# -----------------------------

# Site A orders at site B, B ships back one period later. What arrives is kept
# in RECEIVED.
MODEL_NODES = """
import graphblas as gb
import numpy as np
from sqlalchemy import Column, MetaData, String, Table

from disco import Node

metadata = MetaData()
for name, columns in (
    ("site_data", ["key", "site"]),
    ("order_data", ["source_key", "target_key"]),
    ("ship_data", ["source_key", "target_key"]),
):
    Table(
        name,
        metadata,
        Column("scenario_id", String, primary_key=True),
        *[Column(c, String, primary_key=c != "site") for c in columns],
    )

RECEIVED = []


def get_metadata():
    return metadata


def payloads(epoch):
    return {
        "bytes": b"some bytes",
        "large bytes": bytes(range(256)) * 400,
        "none": None,
        "number": 4.5 + epoch,
        "dict": {"a": [1, 2], "b": "c"},
        "array": np.arange(5) * epoch,
        "large array": np.arange(20_000.0),
        "vector": gb.Vector.from_coo([0, 2], [1.5, epoch], size=3),
    }


class Point(Node):
    def __init__(self, params):
        self.site = self.name[-1]

    def send_all(self, target, simproc, epoch):
        for kind, data in payloads(self.epoch).items():
            self.send_event(target, simproc, epoch, data=data, headers={"kind": kind})

    def on_events(self, simproc, events):
        for e in events:
            RECEIVED.append((self.name, simproc, self.epoch, e))
        if simproc == "demand":
            if self.site == "A":
                self.send_all("p0-Point-B", "demand", self.epoch)
            else:
                self.send_event(self.name, "supply", self.epoch, data=None)
            self.wakeup(self.epoch + 1.0)
        elif self.site == "B" and events:
            self.send_all("p0-Point-A", "supply", self.epoch + 1.0)
"""

MODEL_YML = """
name: exchange
version: '1.0'
orm: "exchange_model_nodes:get_metadata"
simprocs:
  demand:
    edge-data-table: order_data
  supply:
    edge-data-table: ship_data
node-types:
  Point:
    class: exchange_model_nodes:Point
    node-data-table: site_data
    distinct-nodes:
    - site
    self-relations: [[demand, supply]]
"""

SCENARIO = "exchange"
DURATION = 4.0


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The model's folder, with the graph database of its scenario."""
    folder = tmp_path_factory.mktemp("exchange")
    (folder / "exchange_model_nodes.py").write_text(MODEL_NODES)
    (folder / "model.yml").write_text(MODEL_YML)

    sessions = SessionManager.from_settings(_database(folder))
    model = load_model(path=folder)
    db_install(model.orm, sessions.engine)
    create_graph_schema(sessions.engine)
    tables = model.orm.metadata.tables
    with sessions.session() as session:
        for name, rows in {
            "site_data": [{"key": "a", "site": "A"}, {"key": "b", "site": "B"}],
            "order_data": [{"source_key": "a", "target_key": "b"}],
            "ship_data": [{"source_key": "b", "target_key": "a"}],
        }.items():
            session.execute(insert(tables[name]), [{"scenario_id": SCENARIO, **r} for r in rows])
    graph = graph_from_model(sessions, SCENARIO, model)
    with sessions.session() as session:
        store_graph(session, graph)
    yield folder
    sys.modules.pop("exchange_model_nodes", None)


def _database(folder: Path) -> DatabaseSettings:
    return DatabaseSettings(dialect="sqlite", driver="pysqlite", sqlite_path=folder / "exchange.db")


def _free_address() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{s.getsockname()[1]}"


# -----------------------------
# Workers and what drives them
# -----------------------------


def wait_for(condition: Callable[[], bool], what: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


INT32_FAULT = "Value out of range: 4294967295"


class Int32Fault(AssertionError):
    """A promise did not fit transport.proto's int32 num_events."""


class Simulation:
    """
    Workers on one fake ZooKeeper. With ``transport="ipc"`` they are the
    workers of one server; with ``"grpc"`` each has a server of its own.
    """

    def __init__(self, project: Path, n_workers: int, transport: str = "ipc") -> None:
        self.zookeeper = FakeZooKeeper()
        self.settings = AppSettings(
            database=_database(project),
            grpc=GrpcSettings(timeout_s=20.0),
            data_logger=DataLoggerSettings(path=project, ring_bytes=1 << 20, rotate_bytes=1 << 22),
            model=ModelSettings(plugin=None, path=project),
        )
        self.sessions = SessionManager.from_settings(self.settings.database)
        self.cluster = self._cluster()
        self.store = ExperimentStore(self.cluster.meta)

        addresses = [_free_address() for _ in range(n_workers)]
        events: dict[str, Queue] = {a: Queue() for a in addresses}
        promises: dict[str, Queue] = {a: Queue() for a in addresses}
        self.event_queues, self.promise_queues = events, promises
        self.stop = threading.Event()
        self.workers: list[Worker] = []
        self.threads: list[threading.Thread] = []
        for address in addresses:
            own = transport == "grpc"
            worker = Worker(
                address=address,
                cluster=self._cluster(),
                event_queues={address: events[address]} if own else events,
                promise_queues={address: promises[address]} if own else promises,
                settings=self.settings,
            )
            self.workers.append(worker)
            thread = threading.Thread(target=worker.run_forever, args=(self.stop,), daemon=True)
            thread.start()
            self.threads.append(thread)
        self.wait_states(WorkerState.AVAILABLE, self.workers)

    def _cluster(self) -> Cluster:
        return Cluster(Metastore(connection=FakeConnection(self.zookeeper)))  # type: ignore[arg-type]

    def close(self) -> None:
        self.stop.set()
        for worker in self.workers:
            worker.request_stop()
        for thread in self.threads:
            thread.join(timeout=10)
        for worker in self.workers:
            worker._grpc_server.stop(grace=None).wait()
        self.zookeeper.close()

    def sender(self, transport: str) -> Transport:
        """A transport that sends with the addresses of ``self.cluster``."""
        if transport == "ipc":
            return IPCTransport(self.cluster, self.event_queues, self.promise_queues)
        return GrpcTransport(self.cluster, self.settings.grpc)

    def wait_states(self, state: WorkerState, workers: list[Worker]) -> None:
        wait_for(
            lambda: all(self.cluster.worker_states.get(w.address) == state for w in workers),
            f"{state.name}, have {[w.state.name for w in self.workers]}",
        )

    def partitioning(self, n_partitions: int) -> str:
        """Site A and site B on the same partition, or each on its own."""
        model = load_model(path=self.settings.model.path)
        with self.sessions.session() as session:
            graph = load_graph_for_scenario(session, SCENARIO)
        single = SimplePartitioner(graph, model).partition(1)
        specs = [
            NodeInstanceSpec(partition=i % n_partitions, node_name=s.node_name, node_type=s.node_type)
            for i, s in enumerate(single.node_specs)
        ]
        partitioning = Partitioning.from_node_instance_spec(specs, single.incidence, graph, model)
        partitioning.store(self.cluster.meta)
        return partitioning.partitioning_id

    def experiment(self, n_partitions: int) -> Experiment:
        experiment = Experiment(duration=DURATION, scenario_id=SCENARIO, allowed_partitionings=[])
        experiment.selected_partitioning = self.partitioning(n_partitions)
        self.store.store(experiment)
        return experiment

    def launch(self, expid: str, workers: list[Worker], *, start: bool = True) -> str:
        """A new replication, as the Orchestrator starts it: RESERVED, READY, ACTIVE."""
        before = set(self.store.load(expid).replications)
        (repid,) = set(self.store.generate_replications(expid, 1).replications) - before
        self.store.assign_partitions(expid, repid, [w.address for w in workers])
        for partition, worker in enumerate(workers):
            self.cluster.set_desired_state(worker.address, WorkerState.RESERVED, expid, repid, partition)
        self.wait_states(WorkerState.RESERVED, workers)
        for worker in workers:
            self.cluster.set_desired_state(worker.address, WorkerState.READY)
        self.wait_states(WorkerState.READY, workers)
        if not start:
            return repid
        for worker in workers:
            self.cluster.set_desired_state(worker.address, WorkerState.ACTIVE)
        return repid

    def run(self, experiment: Experiment, n_workers: int) -> str:
        workers = self.workers[:n_workers]
        repid = self.launch(experiment.expid, workers)

        def ended() -> bool:
            assert WorkerState.BROKEN not in [w.state for w in workers]
            replication = self.store.load(experiment.expid).replications[repid]
            return replication.status in (ExperimentStatus.FINISHED, ExperimentStatus.FAILED)

        wait_for(ended, "the replication to end")
        replication = self.store.load(experiment.expid).replications[repid]
        if INT32_FAULT in str([a.exc for a in replication.assignments.values()]):
            raise Int32Fault(replication.assignments)
        assert replication.status == ExperimentStatus.FINISHED, replication.assignments
        self.wait_states(WorkerState.AVAILABLE, workers)
        return repid


def _comparable(value: Any) -> Any:
    """A form of the data that can be compared with ==, type included."""
    if isinstance(value, gb.Vector):
        indices, values = value.to_coo()
        return ("Vector", str(value.dtype), value.size, indices.tolist(), values.tolist())
    if isinstance(value, np.ndarray):
        return ("ndarray", str(value.dtype), value.tolist())
    return (type(value).__name__, value)


def _take_received() -> list[Any]:
    received = sys.modules["exchange_model_nodes"].RECEIVED
    out = [
        (node, simproc, epoch, e.sender_node, e.sender_simproc, e.headers, _comparable(e.data))
        for node, simproc, epoch, e in received
    ]
    received.clear()
    return sorted(out, key=lambda r: (r[0], r[2], r[1], r[3], r[5].get("kind", "")))


# -----------------------------
# Rule: a replication in two partitions gives the results of one partition
# -----------------------------


@pytest.mark.parametrize(
    "transport",
    [
        "ipc",
        pytest.param(
            "grpc",
            marks=pytest.mark.xfail(
                strict=True,
                raises=Int32Fault,
                reason="transport.proto holds num_events in an int32, and promises carry MAX_UINT32; "
                "changing the wire format waits for the owner",
            ),
        ),
    ],
)
def test_nodes_on_different_workers_receive_what_nodes_in_one_partition_receive(
    project, transport, monkeypatch
):
    crossed: set[str] = set()  # the nodes that got an event from another worker
    unpack = IPCReceiver.event_envelope

    def spying(self: IPCReceiver, msg: IPCEventMsg) -> EventEnvelope:
        crossed.add(msg.target_node)
        return unpack(self, msg)

    monkeypatch.setattr(IPCReceiver, "event_envelope", spying)
    simulation = Simulation(project, n_workers=2, transport=transport)
    try:
        one = simulation.experiment(n_partitions=1)
        simulation.run(one, n_workers=1)
        expected = _take_received()
        assert any(r[0] == "p0-Point-A" and r[3] == "p0-Point-B" for r in expected)

        assert not crossed

        two = simulation.experiment(n_partitions=2)
        simulation.run(two, n_workers=2)
        assert _take_received() == expected
        assert crossed == {"p0-Point-A", "p0-Point-B"}

        # A second run of the same experiment, on the same workers.
        simulation.run(two, n_workers=2)
        assert _take_received() == expected
    finally:
        simulation.close()


# -----------------------------
# Rule: what is sent arrives equal (decision 0004)
# -----------------------------


@pytest.mark.parametrize("transport", ["ipc", "grpc"])
def test_every_kind_of_event_data_arrives_equal_at_a_node_on_another_worker(project, transport):
    simulation = Simulation(project, n_workers=2)
    try:
        experiment = simulation.experiment(n_partitions=2)
        repid = simulation.launch(experiment.expid, simulation.workers, start=False)
        first, _ = simulation.workers
        received: list[EventEnvelope] = []
        first._nodes["p0-Point-A"].receive_event = received.append  # type: ignore[method-assign]
        simulation.cluster.keep_addresses(repid)

        sent = sys.modules["exchange_model_nodes"].payloads(2.0)
        for kind, data in sent.items():
            envelope = _event(repid, "p0-Point-A", data)
            envelope.headers = {"kind": kind}
            simulation.sender(transport).send_event(envelope)

        wait_for(lambda: len(received) == len(sent), f"{len(sent)} events, have {len(received)}")
        assert {e.headers["kind"]: _comparable(e.data) for e in received} == {
            kind: _comparable(data) for kind, data in sent.items()
        }
        assert all(set(e.headers) == {"kind"} for e in received)
    finally:
        simulation.close()


# -----------------------------
# Rule: a partition that ends first does no harm
# -----------------------------


def _event(repid: str, node: str, data: Any) -> EventEnvelope:
    return EventEnvelope(repid, "p0-Point-B", "supply", node, "supply", 100.0, data)


@pytest.mark.parametrize("transport", ["ipc", "grpc"])
def test_late_events_of_a_finished_partition_are_dropped_and_others_break_the_worker(
    project, transport, monkeypatch
):
    created: list[str] = []
    real = SharedMemory.__init__

    def recording(self: SharedMemory, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        if kwargs.get("create"):
            created.append(self.name)

    monkeypatch.setattr(SharedMemory, "__init__", recording)
    simulation = Simulation(project, n_workers=2)
    try:
        experiment = simulation.experiment(n_partitions=2)
        r1 = simulation.run(experiment, n_workers=2)
        expected = _take_received()
        first, second = simulation.workers
        # A slower partition of r1, which still has r1's addresses.
        simulation.cluster.keep_addresses(r1)
        send = simulation.sender(transport).send_event
        queue = simulation.event_queues[first.address]
        created.clear()

        # The first worker is AVAILABLE and hosts site A of r1.
        send(_event(r1, "p0-Point-A", b"x" * 100_000))
        send(_event(r1, "p0-Point-A", None))
        time.sleep(1.5)  # longer than a control tick: the queue is drained
        assert first.state == WorkerState.AVAILABLE
        with pytest.raises(Empty):
            queue.get(timeout=0.1)
        if transport == "ipc":
            assert created, "the large event went through shared memory"
        for name in created:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)

        # It takes another replication, with a node of the same name. What the
        # slower partition of r1 sends does not reach that node.
        r2 = simulation.launch(experiment.expid, [first, second])
        send(_event(r1, "p0-Point-A", "of r1"))
        wait_for(
            lambda: (
                simulation.store.load(experiment.expid).replications[r2].status == ExperimentStatus.FINISHED
            ),
            "r2",
        )
        simulation.wait_states(WorkerState.AVAILABLE, [first, second])
        assert _take_received() == expected

        # A node this worker never had is a routing error, not a late message.
        if transport == "ipc":
            simulation.event_queues[first.address].put(
                IPCEventMsg(r2, "x", "supply", "p0-Point-B", "supply", 100.0, {}, b"", None, 0)
            )
            wait_for(lambda: first.state == WorkerState.BROKEN, "BROKEN")
        else:
            stub = transport_pb2_grpc.DiscoTransportStub(grpc.insecure_channel(first.address))
            message = transport_pb2.EventEnvelopeMsg(repid=r2, target_node="p0-Point-B")
            with pytest.raises(grpc.RpcError, match="not accepting ingress"):
                stub.SendEvents(iter([message]), timeout=10)
    finally:
        simulation.close()


# -----------------------------
# Rule: a cancelled replication ends CANCELED and leaves its workers usable
# -----------------------------


@pytest.mark.parametrize("transport", ["ipc", "grpc"])
def test_a_peer_may_still_send_to_a_cancelled_partition(project, transport, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DURATION", 1e9)
    simulation = Simulation(project, n_workers=2, transport=transport)
    try:
        experiment = simulation.experiment(n_partitions=2)
        # Over gRPC a replication cannot run yet (Int32Fault): cancel it in READY.
        running = transport == "ipc"
        repid = simulation.launch(experiment.expid, simulation.workers, start=running)
        if running:
            simulation.wait_states(WorkerState.ACTIVE, simulation.workers)
        first, second = simulation.workers

        def cancel(partition: int, worker: Worker) -> None:  # what Client.cancel does, per partition
            simulation.cluster.set_desired_state(
                worker.address, WorkerState.TERMINATED, experiment.expid, repid, partition
            )
            simulation.wait_states(WorkerState.AVAILABLE, [worker])

        cancel(0, first)
        # The peer has not had its instruction yet, and sends.
        second._router.send_event(_event(repid, "p0-Point-A", None))
        time.sleep(1.5)  # longer than a control tick: the queue is drained
        assert first.state == WorkerState.AVAILABLE
        cancel(1, second)

        replication = simulation.store.load(experiment.expid).replications[repid]
        assert [a.status for a in replication.assignments.values()] == [ExperimentStatus.CANCELED] * 2

        monkeypatch.setattr(sys.modules[__name__], "DURATION", 4.0)
        simulation.run(simulation.experiment(n_partitions=1), n_workers=1)
        simulation.run(simulation.experiment(n_partitions=1), n_workers=1)
        _take_received()
    finally:
        _take_received()
        simulation.close()


# -----------------------------
# Rule: a worker ignores instructions from before it registered
# -----------------------------


def test_a_restarted_worker_ignores_the_last_runs_instruction(project):
    simulation = Simulation(project, n_workers=1)
    try:
        worker = simulation.workers[0]
        experiment = simulation.experiment(n_partitions=1)
        simulation.run(experiment, n_workers=1)  # leaves ACTIVE as the desired state
        _take_received()
        worker.request_stop()
        simulation.threads[0].join(timeout=10)
        worker._grpc_server.stop(grace=None).wait()

        restarted = Worker(
            address=worker.address,
            cluster=simulation._cluster(),
            event_queues=simulation.event_queues,
            promise_queues=simulation.promise_queues,
            settings=simulation.settings,
        )
        simulation.workers[0] = restarted
        simulation.threads[0] = threading.Thread(
            target=restarted.run_forever, args=(simulation.stop,), daemon=True
        )
        simulation.threads[0].start()
        time.sleep(1.5)
        assert restarted.state == WorkerState.AVAILABLE

        simulation.run(experiment, n_workers=1)  # it takes the next run
        _take_received()
    finally:
        simulation.close()
