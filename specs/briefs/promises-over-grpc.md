# promises-over-grpc: a replication over several servers finishes

This repairs carry-over 46. There is no requirement document. The owner's
consent to change the wire format, 2026-12-28, when asked whether the promise count
in `transport.proto` may go from `int32` to `uint32`:

> Change it to uint32

That covers this one field and nothing else in the format.

Read decisions 0003 and 0004 and `ENGINEERING.md` Ch 6.7 and 6.8 first.

## What this branch builds

1. `PromiseEnvelopeMsg.num_events` in `transport.proto` becomes `uint32`, and
   the stubs are regenerated with the command in CLAUDE.md. Nothing else in
   the file changes. The value disco sends, `MAX_UINT32`, stays as it is: it
   belongs to the mechanics.
2. The exchange test over gRPC loses its `xfail`, and with it the check for
   the int32 message.
3. Cancelling a *running* replication over gRPC is tested, as over IPC.
4. The README no longer says that a run over several servers does not finish.
   It says that all servers of a cluster run the same disco version. Carry-over
   46 is deleted.
5. Two stale docstrings: `worker.py` ("past RESERVED") and `cluster.py`
   ("state/nodes/repid").

## Responsibility and cost

- **Whose job it is:** disco's: its own message format.
- **Upstream guidance read:**
  [protobuf, updating a message type](https://protobuf.dev/programming-guides/proto3/#updating):
  `int32` and `uint32` are compatible; a value that does not fit is read as if
  it were cast. An older server would therefore read `MAX_UINT32` as -1: all
  servers of a cluster run the same version.
- **Data path:** yes, but the encoding of the field keeps its speed; no
  measurement is asked for.

## Where this is most likely to go wrong

1. **The largest event.** gRPC refuses messages over 4 MB unless configured
   (carry-over 48). Report what a larger event does; do not change it.
2. **Generated files.** Regenerate with the locked grpcio-tools, and show that
   regenerating again changes nothing.

## Done when

- No file in `.claude/rules/mechanics.md` changes (decision 0003).
- Item 1 is pinned by the exchange test, shown failing with `int32`; item 3 by
  its own test, shown failing when a cancelled partition refuses messages.
- The checks in CLAUDE.md § Commands pass, with tests on Linux.
- Somebody has used it: the example over two servers with connected nodes on
  both, to `FINISHED`; a second run; after a restart; ten cancels; without
  random demand the results equal a local run.
  ZooKeeper runs in a container on your ports.
- What cannot be run here (two machines, Windows) is recorded as "not checked,
  for the owner".
- The branch is pushed, with a Surfaced decisions commit whose Evidence lines
  give the test counts, each mutation and its result, and what using it showed.
