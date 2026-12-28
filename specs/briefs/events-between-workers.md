# events-between-workers: nodes on different workers exchange events

There is no requirement document: this branch repairs carry-overs 41, 42 and
43 and one more fault (item 2). The owner, 2026-12-28: "Fix them now", and on
the design:

> Let's be clear about responsibilities. The worker is not responsible for packing or unpacking. That is the transport's responsibility.

That is decision 0004, on this branch. Read it first, then decision 0003,
`ENGINEERING.md` Ch 4, 5, 6 and 14, and Ch 10 and 11 for the mechanics you
must not change.

The brief's statements about the code are only as reliable as the code: check
each one, and record any that proves wrong as a DISCREPANCY.

## The goal

A replication whose partitioning puts connected nodes on different workers
runs to `FINISHED` and gives the same results as in one partition, for a
model without random numbers. That holds between workers of one server (IPC)
and between servers (gRPC), and for a second run on the same workers and the
same ZooKeeper.

## What this branch builds

1. **Workers know where every node is** (41). A worker publishes the nodes it
   hosts, and when the simulation starts each worker's address book has all
   nodes of the replication. Today `_update_worker_info_locked` passes no
   `nodes`, so the address book is always empty.
2. **The transports pack and unpack** (decision 0004). What a node passes to
   `send_event` arrives equal at a node on another worker: bytes, `None`, a
   number, a dict, a NumPy array, a GraphBLAS vector.
   - The transports' receiving side turns a message into a finished envelope;
     the Worker hands that to the node. `worker.py` then knows nothing of
     pickle, `serialization_protocol`, `shm_name` or shared memory.
   - Today `IPCTransport` takes the length of the unpacked data (`None`, a
     number and a GraphBLAS vector have none), and the Worker passes packed
     bytes on to the node. `IPCReceiver` already unpacks, but only its tests
     use it.
   - The gRPC ingress puts its messages on the same queues as IPC. Those
     queues pickle what is put on them, so unpacking before the queue would
     pack the data twice: pack once at the sender, unpack once, last.
   - Data that stays inside a worker is neither packed nor copied, as today.
3. **Large events arrive** (43). An event over the 64 KiB threshold goes
   through shared memory and arrives; the segment is gone afterwards, also
   when the message is dropped or cleared at teardown.
4. **A worker ignores instructions from before it registered** (42). It stays
   `AVAILABLE` and takes the next run. An instruction given after it
   registered is never lost.
5. **A partition that ends first does no harm.** Its worker tears its nodes
   down and may start another replication while a slower partition still sends
   to it. Today that is an unknown node, which makes the worker `BROKEN`; over
   gRPC the call is refused, which fails the sender. Neither may happen, and a
   message of one replication never reaches a node of another: today nothing
   compares `repid` on arrival.
   - Dropping a late message is right only because a runner ends when all its
     simprocs' next epochs are at or past the duration, so what still arrives
     is about later epochs. Check that against Ch 10 and 11 and write it in
     Ch 5. A message for a node that has *not* finished must still fail
     loudly, never be dropped in silence.

## Responsibility and cost

- **Whose job it is:** the lookup, the state machine and the end of a run are
  disco's (Cluster, Worker, Orchestrator). Packing and unpacking are the
  transports' (decision 0004), and the format is `pickle`'s: disco calls it.
  The order of updates is ZooKeeper's guarantee, and shared-memory clean-up on
  POSIX is `multiprocessing`'s.
- **Upstream guidance read:**
  - [ZooKeeper, watches](https://zookeeper.apache.org/doc/r3.9.3/zookeeperProgrammers.html):
    watch events reach one client in the order of the updates. So a worker
    that sees its `ACTIVE` instruction may already be sure of every node
    published before `READY`, if kazoo's `DataWatch` and the metastore's
    callbacks keep that order, reconnects included. Establish that before you
    build a barrier of your own; if it holds, state it in Ch 4 and build none.
  - [shared_memory](https://docs.python.org/3/library/multiprocessing.shared_memory.html):
    processes with a common `multiprocessing` ancestor share one resource
    tracker; others need `track=False`. A server's workers have a common
    ancestor: check it for the way `server.py` starts them.
  - [pickle](https://docs.python.org/3/library/pickle.html): not secure for
    untrusted data. See the constraint below.
- **Data path:** yes: sending, draining ingress and the end-of-run check.
  Measure before (`origin/staging`) and after, with configuration: (a) a local
  run of the example, (b) one million empty drains of the ingress queues,
  (c) events with a bytes payload of 1 KiB between two workers over IPC. The
  owner has approved no slowdown: a measurable one is escalated.

## Where this is most likely to go wrong

1. **A test that passes with the fault in place.** The worker tests replace
   both transports, which is why nobody saw this. The main test uses real
   Workers, Routers, transports and queues, a fake only for ZooKeeper, and a
   partitioning that really puts connected nodes on different workers: assert
   that events crossed. Compare the results with one partition. Random
   streams depend on the partitioning, so the model has none.
2. **Reuse of a worker.** `update_worker_info` skips `None`, so an ended run's
   experiment and nodes stay published, and `get_available` prefers workers by
   that old experiment id, perhaps on purpose. Say in Ch 4 what stays
   published after a run and why; an address book entry never points to a
   worker that no longer accepts messages for that replication, unless item 5
   covers it.
3. **The first messages.** Workers do not become `ACTIVE` at the same moment.
   One that starts first sends to one that is still `READY`, and nothing it
   sent may be cleared or refused.
4. **Order.** Promises and events travel over two queues, and promises are
   drained first. Do not change which is delivered first, nor merge them:
   that touches the mechanics.
5. **Failure of one partition.** Report what happens today to the others: do
   they stop, or wait for ever? Do not build anything for it; it becomes a
   carry-over.

## Constraints

- **No change to the event and promise mechanics** (decision 0003). None of
  the files in `.claude/rules/mechanics.md` changes, not even a comment. If
  the goal cannot be reached without it, stop and escalate.
- No change to `transport.proto`, the envelopes' fields or the format of
  packed data. No new dependency, no loosened contract or lint rule.
- **Unpacking pickle from the gRPC port** lets anyone who can reach that port
  run code on the worker. The README and Ch 6 say so, and that worker ports
  and ZooKeeper belong on a trusted network only. Unpack nothing for a
  message that is dropped. Protecting the port is carry-over 44, not this
  branch.
- Decision 0004 replaces the sentence "serialized exactly once in
  `NodeRuntime`" in `ENGINEERING.md` 6.4 and `.claude/rules/transport.md`:
  correct both, with every other text that says so. `CLAUDE.md` has it too;
  leave that file alone, the architect asks the owner.
- In documents, write what happens in plain words ("nodes on different
  workers", "a replication in two partitions"), not a new term for it.
- Carry-over 45 (Windows keeps large segments open) is not part of this.

## Done when

- Items 1 to 5 are each pinned by a test that is shown failing with the rule
  broken.
- The checks in CLAUDE.md § Commands pass, with tests on Linux.
- Somebody has used it, from a non-editable install of this branch, with
  ZooKeeper in a container on your ports:
  1. The README's server run of the example, with a partitioning that puts
     connected nodes on different workers of one server: `FINISHED`. State
     how many events crossed.
  2. The same with two servers, so that the events go over gRPC.
  3. Each of them a second time without clearing ZooKeeper, once with the
     workers still running and once after restarting them.
  4. The example's results: what differs from a local run, and why that is
     only the random numbers.
- `ENGINEERING.md` Ch 4, 5 and 6 (and 14 if it changes) and the README
  describe the new behaviour. Carry-overs 41, 42 and 43 are deleted.
- The branch is pushed, with a Surfaced decisions commit whose Evidence lines
  give the test counts, each mutation and its result, the measurements, and
  what using it showed.
