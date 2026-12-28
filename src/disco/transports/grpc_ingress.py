"""
gRPC ingress service for receiving envelopes from remote workers.

Implements the DiscoTransport service defined in
src/disco/transports/proto/transport.proto and delivers incoming
EventEnvelopeMsg / PromiseEnvelopeMsg into the local IPC queues
(event_queue, promise_queue).

The data stays packed here: IPCReceiver unpacks it when the Worker drains the
queues, so it is pickled once by the sender and unpickled once.

The Worker is responsible for:
- Exposing its current WorkerState, and which messages nobody needs any more.
- Draining the local event/promise queues and delivering to its nodes.
- Prioritising promise delivery over events in the runner loop.
"""

from __future__ import annotations

from concurrent import futures
from multiprocessing import Queue
from typing import Protocol

import grpc
from tools.mp_logging import getLogger

from ..cluster import WorkerState
from ..config import GrpcSettings
from .ipc_messages import IPCEventMsg, IPCPromiseMsg
from .proto import transport_pb2, transport_pb2_grpc

logger = getLogger(__name__)


class _Refused(Exception):
    """A message this worker does not take in its current state."""


class IngressWorker(Protocol):
    """What the ingress uses of the worker it receives for."""

    @property
    def state(self) -> WorkerState: ...

    @property
    def address(self) -> str: ...

    def drops_messages_for(self, repid: str, node: str) -> bool: ...


class DiscoTransportServicer(transport_pb2_grpc.DiscoTransportServicer):
    """
    gRPC servicer that forwards incoming messages to local IPC queues.

    The Worker is assumed to expose:
        - address: str  (e.g. "host:port")
        - state: WorkerState

    The servicer itself only:
        - Gates ingress on WorkerState (READY / ACTIVE / PAUSED); in another
          state it acknowledges and drops what is for a node whose partition
          here finished or was cancelled.
        - Converts protobuf messages to IPCEventMsg / IPCPromiseMsg.
        - Puts them on the provided multiprocessing queues.
    """

    def __init__(
        self,
        worker: IngressWorker,
        event_queue: Queue[IPCEventMsg],
        promise_queue: Queue[IPCPromiseMsg],
    ) -> None:
        self._worker = worker
        self._event_queue = event_queue
        self._promise_queue = promise_queue

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _takes(self, repid: str, node: str) -> bool:
        """
        Whether to queue a message for this node.

        In READY, ACTIVE and PAUSED every message is queued, and the worker
        sorts it out when it drains the queue. In another state a message for
        a node whose partition here finished or was cancelled is acknowledged
        and dropped, so that a peer can go on; anything else raises _Refused.
        """
        state = self._worker.state  # read first: finishing is recorded before the state changes
        if state in (WorkerState.READY, WorkerState.ACTIVE, WorkerState.PAUSED):
            return True
        if self._worker.drops_messages_for(repid, node):
            return False
        msg = f"Worker not accepting ingress in state={state.name}"
        logger.warning("Ingress rejected: %s", msg)
        raise _Refused(msg)

    # ------------------------------------------------------------------ #
    # RPC methods
    # ------------------------------------------------------------------ #

    def SendEvents(self, request_iterator, context):
        """
        Client-streaming RPC for events.

        We:
        - Check for each message that ingress is allowed.
        - For each EventEnvelopeMsg:
            - Convert to IPCEventMsg (inline payload only; no SharedMemory).
            - Put onto the local event_queue.

        Any exception while enqueueing aborts the RPC with an INTERNAL
        error, making the failure visible to the sender.
        """
        count = 0
        try:
            for msg in request_iterator:
                if not self._takes(msg.repid, msg.target_node):
                    continue
                headers = dict(msg.headers)
                data = bytes(msg.data)  # ensure bytes type
                ipc_msg = IPCEventMsg(
                    repid=msg.repid,
                    sender_node=msg.sender_node,
                    sender_simproc=msg.sender_simproc,
                    target_node=msg.target_node,
                    target_simproc=msg.target_simproc,
                    epoch=msg.epoch,
                    headers=headers,
                    data=data,
                    shm_name=None,
                    size=len(data),
                )

                logger.debug(
                    "Ingress gRPC event: sender_node=%s sender_simproc=%s "
                    "target_node=%s target_simproc=%s epoch=%s size=%d",
                    ipc_msg.sender_node,
                    ipc_msg.sender_simproc,
                    ipc_msg.target_node,
                    ipc_msg.target_simproc,
                    ipc_msg.epoch,
                    ipc_msg.size,
                )

                self._event_queue.put(ipc_msg)
                count += 1

        except _Refused as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except Exception as exc:
            logger.exception("Error while ingesting events via gRPC: %s", exc)
            context.abort(
                grpc.StatusCode.INTERNAL,
                f"Error ingesting events: {exc!r}",
            )

        return transport_pb2.TransportAck(message=f"Received {count} events")

    def SendPromise(self, request_iterator, context):
        """
        Client-streaming RPC for promises.

        We:
        - Check for each message that ingress is allowed.
        - For each PromiseEnvelopeMsg:
            - Convert to IPCPromiseMsg.
            - Put onto the local promise_queue.
        - Return a TransportAck with the count on success.

        If enqueueing fails (e.g. queue full), we abort the RPC with
        RESOURCE_EXHAUSTED so that the sender-side GrpcTransport can
        apply its retry policy.
        """
        count = 0
        try:
            for request in request_iterator:
                if not self._takes(request.repid, request.target_node):
                    continue
                ipc_msg = IPCPromiseMsg(
                    repid=request.repid,
                    sender_node=request.sender_node,
                    sender_simproc=request.sender_simproc,
                    target_node=request.target_node,
                    target_simproc=request.target_simproc,
                    seqnr=request.seqnr,
                    epoch=request.epoch,
                    num_events=request.num_events,
                )

                logger.debug(
                    "Ingress gRPC promise: sender_node=%s sender_simproc=%s "
                    "target_node=%s target_simproc=%s seqnr=%s epoch=%s num_events=%s",
                    ipc_msg.sender_node,
                    ipc_msg.sender_simproc,
                    ipc_msg.target_node,
                    ipc_msg.target_simproc,
                    ipc_msg.seqnr,
                    ipc_msg.epoch,
                    ipc_msg.num_events,
                )

                self._promise_queue.put(ipc_msg)
                count += 1

        except _Refused as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except Exception as exc:
            logger.exception("Error while ingesting promise via gRPC: %s", exc)
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"Error ingesting promise: {exc!r}",
            )

        return transport_pb2.TransportAck(message=f"Received {count} promises")


# ---------------------------------------------------------------------- #
# Server bootstrap helper
# ---------------------------------------------------------------------- #


def start_grpc_server(
    worker: IngressWorker,
    event_queue: Queue[IPCEventMsg],
    promise_queue: Queue[IPCPromiseMsg],
    settings: GrpcSettings,
) -> grpc.Server:
    """
    Create and start a gRPC server for the given Worker and settings.

    - Binds to the worker's address (worker.address, e.g. "host:port").
    - Uses settings.max_workers for the gRPC thread pool.
    - Applies send/receive size limits and compression from GrpcSettings.

    Returns the started grpc.Server instance; the caller is responsible
    for managing its lifecycle (e.g. graceful shutdown).
    """
    options: list[tuple[str, object]] = []

    if settings.max_send_message_bytes is not None:
        options.append(("grpc.max_send_message_length", settings.max_send_message_bytes))
    if settings.max_receive_message_bytes is not None:
        options.append(("grpc.max_receive_message_length", settings.max_receive_message_bytes))

    # NOTE: keepalive_* settings would typically be configured via channel
    # options on the client side. Server-side keepalive configuration is
    # left as future work if needed.

    compression = grpc.Compression.NoCompression
    if settings.compression == "gzip":
        compression = grpc.Compression.Gzip

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=settings.max_workers),
        options=options,
        compression=compression,
    )

    transport_pb2_grpc.add_DiscoTransportServicer_to_server(
        DiscoTransportServicer(worker, event_queue, promise_queue),
        server,
    )

    # Bind to the worker's logical address, e.g. "0.0.0.0:50051" or "host:port".
    bind_addr = worker.address
    server.add_insecure_port(bind_addr)

    logger.info("Starting gRPC DiscoTransport server for worker %s on %s", worker.address, bind_addr)
    server.start()
    return server
