# 0004: The transports pack and unpack event data

- **Date:** 2026-12-28
- **Decided by:** product owner
- **Status:** accepted

## Context

Event data that leaves a worker has to become bytes, and an object again on
the other side. `ENGINEERING.md` 6.4 said that `NodeRuntime` packs it, once.
In the code the IPC and gRPC transports pack it, and nothing unpacks it: the
Worker passed the packed bytes on to the node.

## Decision

Packing and unpacking event data is the transport's responsibility, on both
sides. The Worker receives finished envelopes and hands them to the nodes; it
knows nothing of how data travelled. A transport that stays inside the
process does neither.

## The owner's words

> Let's be clear about responsibilities. The worker is not responsible for packing or unpacking. That is the transport's responsibility.

## Consequences

- Data is packed once, by the transport that takes it out of the process, and
  unpacked once, by the transport's receiving side.
- Local runs and nodes on the same worker pass objects on as they are.
- The format is `pickle`. Unpacking it can run code hidden in it, and the gRPC
  port has no login, so worker ports belong on a trusted network, as
  ZooKeeper does. The owner was told of this risk on 2026-12-28; protecting
  the port is carry-over 44.
- Detection: a test sends each kind of data through the real transports to a
  real Worker, and `worker.py` contains no packing code.

## What happened that made this necessary

A test of the sending and receiving code (2026-12-28) showed that a node on
another worker got raw bytes for a dict or a NumPy array, and that `None`, a
number or a GraphBLAS vector could not be sent at all. It had been so since
the first commit. The architect first proposed that the Worker should unpack;
the owner corrected that.
