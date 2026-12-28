"""The receiving side of the IPC and gRPC transports: queue messages to envelopes."""

from __future__ import annotations

import contextlib
import pickle
from collections.abc import Mapping
from multiprocessing import Queue
from multiprocessing.shared_memory import SharedMemory
from typing import Any

from tools.mp_logging import getLogger

from ..envelopes import EventEnvelope, PromiseEnvelope
from ..runtime import NodeRuntime
from .ipc_messages import IPCEventMsg, IPCPromiseMsg

logger = getLogger(__name__)


class IPCReceiver:
    def __init__(
        self,
        nodes: Mapping[str, NodeRuntime],
        event_queue: Queue[IPCEventMsg],
        promise_queue: Queue[IPCPromiseMsg],
    ) -> None:
        self._nodes = nodes
        self._event_queue = event_queue
        self._promise_queue = promise_queue

    def run_event_loop(self) -> None:
        while True:
            msg = self._event_queue.get()
            if msg is None:  # sentinel
                break
            self._process_event(msg)

    def run_promise_loop(self) -> None:
        while True:
            msg = self._promise_queue.get()
            if msg is None:  # sentinel
                break
            self._process_promise(msg)

    def _process_event(self, msg: IPCEventMsg) -> None:
        logger.debug(
            "IPCReceiver event: node=%s simproc=%s epoch=%s",
            msg.target_node,
            msg.target_simproc,
            msg.epoch,
        )
        envelope = self.event_envelope(msg)
        node = self._nodes.get(msg.target_node)
        if node is None:
            raise KeyError(msg.target_node)
        node.receive_event(envelope)

    def _process_promise(self, msg: IPCPromiseMsg) -> None:
        logger.debug(
            "IPCReceiver promise: node=%s simproc=%s seqnr=%s epoch=%s num_events=%s",
            msg.target_node,
            msg.target_simproc,
            msg.seqnr,
            msg.epoch,
            msg.num_events,
        )
        envelope = self.promise_envelope(msg)
        node = self._nodes.get(msg.target_node)
        if node is None:
            raise KeyError(msg.target_node)
        node.receive_promise(envelope)

    def event_envelope(self, msg: IPCEventMsg) -> EventEnvelope:
        """
        The envelope a node receives, with its data unpacked.

        Frees the message's shared memory, so call it once per message.
        Unpacking is pickle: it runs code hidden in the data.
        """
        data = self._extract_event_data(msg)
        return EventEnvelope(
            repid=msg.repid,
            sender_node=msg.sender_node,
            sender_simproc=msg.sender_simproc,
            target_node=msg.target_node,
            target_simproc=msg.target_simproc,
            epoch=msg.epoch,
            headers=msg.headers,
            data=data,
        )

    def promise_envelope(self, msg: IPCPromiseMsg) -> PromiseEnvelope:
        return PromiseEnvelope(
            repid=msg.repid,
            sender_node=msg.sender_node,
            sender_simproc=msg.sender_simproc,
            target_node=msg.target_node,
            target_simproc=msg.target_simproc,
            seqnr=msg.seqnr,
            epoch=msg.epoch,
            num_events=msg.num_events,
        )

    def discard(self, msg: IPCEventMsg) -> None:
        """Drop an event without unpacking it, and free its shared memory."""
        if msg.shm_name is None:
            return
        with contextlib.suppress(FileNotFoundError):
            shm = SharedMemory(name=msg.shm_name)
            shm.close()
            shm.unlink()

    def _extract_event_data(self, msg: IPCEventMsg) -> Any:
        """
        Side-effect: serialization_protocol header removed from msg after deserialization.
        """
        if msg.shm_name is None:
            if msg.data is None:
                raise ValueError(f"IPCEventMsg missing payload for node={msg.target_node!r}")
            data = msg.data
        else:
            shm = SharedMemory(name=msg.shm_name)
            try:
                buf = shm.buf
                if buf is None:
                    raise RuntimeError("Shared memory buffer is unavailable")
                data = bytes(buf[: msg.size])
            finally:
                shm.close()
                shm.unlink()

        if "serialization_protocol" in msg.headers:
            protocol = msg.headers.pop("serialization_protocol")
            if protocol[:6] == "PICKLE":
                data = pickle.loads(data)
            else:
                raise NotImplementedError(f"Serializaiton protocol {protocol} is not supported.")

        return data
