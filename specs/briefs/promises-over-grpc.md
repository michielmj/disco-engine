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

## Round 1 (2026-12-28): the newest gRPC and protobuf, and the documents

The review of `c8662c6` found 0 FAIL. This round brings the versions along
(decision 0005, read it first) and corrects documents. No re-review follows:
everything is prescribed, and the architect checks the diff and the evidence.

1. **Versions** (prescribed).

   <finding>
   Regenerating the stubs raises what they require at import to grpcio 1.85.3
   and protobuf 7.35.1, while `pyproject.toml` declares `grpcio>=1.60` and
   `protobuf>=4.25`.
   </finding>

   - Lock the latest `grpcio`, `grpcio-tools` and `protobuf`, and only these:
     `uv lock --upgrade-package <name>` for each. On 2026-12-28 those are
     1.86.1, 1.86.1 and 7.37.1; all have wheels for CPython 3.14 and 3.15 on
     our three platforms. If the lock changes anything that they do not need,
     say what and why.
   - Regenerate the stubs with them.
   - Declare as minimum what the generated code demands: `grpcio` and
     `grpcio-tools` at the generator's version, `protobuf` at the version in
     `transport_pb2.py`. No upper limit: protobuf supports older generated
     code on newer runtimes, until at least 8.x
     ([guarantee](https://protobuf.dev/support/cross-version-runtime-guarantee/)).
   - A test compares both declared minimums with what the generated files
     demand, read from the files. Reason: they were wrong from the first
     commit. Show it failing with an old minimum.
   - gRPC is on a data path. Measure events and promises per second between
     two processes over gRPC, with the versions locked on staging and with the
     new ones, about a minute in all, the two alternated and repeated. Give
     the numbers and their spread. A slowdown is escalated.

2. **The README on several servers** (prescribed). After "exchange events
   through disco's transports", for somebody who runs more than one server:
   - every server of a cluster *must* run the same disco version;
   - one message between servers may be 4 MB at most, or the replication
     fails; which setting raises it, by the name an operator types. Try that
     name: an event of 5 MB then arrives;
   - if one partition fails, the others keep waiting and their workers stay
     occupied until the replication is cancelled (carry-over 47).

3. **Documents that do not match the code** (prescribed).
   - `README.md`: the folder with the records. Check what a server and what a
     `TestRun` each write, and say that.
   - `ENGINEERING.md` 6.7.1: the messages as they are in `transport.proto`,
     sender fields and numbers included.
   - `SendPromise` is client-streaming, not unary: the class docstring in
     `grpc_transport.py`, and two places in `.claude/rules/transport.md`.
   - Carry-over 48: it has now been seen, with your 5 MB event.
   - A new carry-over: the regeneration command in `CLAUDE.md` does not write
     `transport_pb2.pyi`, so a new field would be missed there. Bring the
     `.pyi` up to date yourself if the new generator changes it. `CLAUDE.md`
     itself stays as it is; that change is the owner's.

**Done when** the checks pass on Linux on the new head, the example has run to
`FINISHED` once more over two servers with your hand-made division, and the
Evidence lines give the test counts, the mutation and the measurement.
