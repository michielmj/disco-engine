---
paths:
  - "src/disco/router.py"
  - "src/disco/envelopes.py"
  - "src/disco/transports/**"
  - "src/disco/transport_protocol.py"
  - "tests/test_routing.py"
  - "tests/test_*transport*.py"
---

# Routing and Transport layer (Chapter 6)

## Architecture overview

The Router owns an ordered list of Transports and dispatches each outgoing
envelope to the first transport whose `handles_node(repid, node)` returns True.
Priority order: InProcessTransport → IPCTransport → GrpcTransport.

Transports are long-lived: constructed once per Worker, reused across runs.
Do NOT add per-message connection/channel setup — channels are cached in
`_get_or_create_endpoint(addr)`.

## Transport interface (disco.transport_protocol)
```python
class Transport(Protocol):
    def handles_node(self, repid: str, node: str) -> bool: ...
    def send_event(self, envelope: EventEnvelope) -> None: ...
    def send_promise(self, envelope: PromiseEnvelope) -> None: ...
```

- `handles_node` must be pure and fast (no I/O).
- `send_event` / `send_promise` may raise; the caller (NodeRuntime) decides
  whether to retry or treat failure as fatal.
- The transports pack and unpack event data, once each (decision 0004): the
  sending transport pickles what is not `bytes`, `IPCReceiver` unpickles.
  NodeRuntime and the Worker do neither.

## Envelope types (Chapter 2)

- EventEnvelope: repid, target_node, target_simproc, epoch, data (the node's object), headers
- PromiseEnvelope: repid, target_node, target_simproc, seqnr, epoch, num_events

## Proto service — transport.proto
```proto
service DiscoTransport {
  rpc SendEvents(stream EventEnvelopeMsg) returns (TransportAck);
  rpc SendPromise(PromiseEnvelopeMsg) returns (TransportAck);   // currently unary
}
```

Both EventEnvelopeMsg and PromiseEnvelopeMsg carry `repid` explicitly so the
ingress can reconstruct full envelopes without external context.

## GrpcTransport (egress)

- `_get_or_create_endpoint(addr)` returns a cached `_RemoteEndpoint` (channel + stub).
- `send_event`: opens a short-lived client-streaming call carrying a single message
  (known limitation — no persistent stream yet).
- `send_promise`: unary call with a configurable retry policy:
    - `promise_retry_delays_s: list[float]` — backoff sequence
    - `promise_retry_max_window_s: float` — total retry window
  Retries on RESOURCE_EXHAUSTED or UNAVAILABLE only. Non-retryable errors surface
  immediately.

## GrpcSettings (config.py)

Relevant fields for transport:
- `bind_host`, `bind_port`, `timeout_s`, `max_workers`, `grace_s`
- `compression`
- `promise_retry_delays_s`, `promise_retry_max_window_s`

When adding new transport parameters, add them here as Pydantic fields.

## gRPC Ingress — DiscoTransportServicer

- Receives envelopes from remote workers.
- Does NOT talk to NodeRuntime directly.
- Converts protobuf messages → IPCEventMsg / IPCPromiseMsg and puts them on
  local queues (event_queue, promise_queue).
- Gates on WorkerState (ENGINEERING.md 6.8.1); it does not unpack.

## Ingress path (end to end)

Remote GrpcTransport
  → DiscoTransportServicer (gRPC thread)
    → event_queue / promise_queue (multiprocessing.Queue)
      → Worker runner loop (drains on each ACTIVE hot-path cycle)
        → NodeRuntime.receive_event / receive_promise

## WorkerState ingress rules (Chapter 2.6)

gRPC ingress is queued when the Worker is READY, ACTIVE or PAUSED. In other
states the servicer acknowledges and drops what is for a finished or cancelled
partition, and refuses the rest. The runner loop checks `repid` and node on every message.
