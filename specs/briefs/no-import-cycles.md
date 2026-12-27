# no-import-cycles: no module or package of disco imports in a circle (01c)

Read `specs/requirements/01-restructuring.md` first, in full. The product
owner approved it on 2026-12-27 by merging it (#72). This branch is 01c: rule
6, with rules 5, 11 and 12, in today's layout. 01a (#73) and 01b (#74) have
landed. 01d (the move to `disco._internal`) and 01e (the layers) come after it,
one at a time; no other branch runs beside this one.

Before designing anything, read `ENGINEERING.md` Ch 1.1, Ch 6 (transports),
Ch 8 (model) and Ch 11 (NodeRuntime and Node), decisions 0002 and 0003, and
`.claude/rules/mechanics.md` and `transport.md`.

Where this brief and the requirement disagree, the requirement wins. The
brief's statements about the code are only as reliable as the code: check
each one, and record any that proves wrong as a DISCREPANCY.

## What this branch builds

1. **The contract** (rule 6). `.importlinter` gets an `acyclic_siblings`
   contract over `disco` and every package in it, without `ignore_imports`,
   `skip_descendants` or a reduced depth. Run it first on the tree as it is,
   and record what it reports. The architect's run (import-linter 2.17, on
   `7b0e98f`) found cycles only directly under `disco`, and named three
   edges: `node -> graph_data`, `transports -> runtime` and
   `transports -> worker`. Those are its suggestions for where to cut, not
   the cuts this branch makes.
2. **The model cycle is cut at the loader** (rules 6 and 12). The full `Model`
   class, `ModelLoadError` and the load functions leave the package
   `disco.model` for a new top-level module. `disco.model` keeps the
   specification and the tables, and gets a read-only protocol, also named
   `Model`, with `spec` and `orm`. `partitioning.py`, `graph_data.py`,
   `graph_factory.py` and the partitioners need no more than that protocol.
   Whoever needs `node_factory` or `load_model` (`runtime.py`, `worker.py`,
   `testrun.py`) imports from the new module. The local import in
   `loader.py:149`, which only hides the cycle, goes.
3. **The transport cycle is cut below the router** (rules 6 and 12). The
   `Transport` protocol moves from `transports/base.py` to a module of its own
   below `disco.router`.
4. **`grpc_ingress` no longer names the worker** (rule 6). It gets a small
   protocol with what it uses: `state` and `address`.
5. **New modules are covered** (rule 11). Each new top-level module is added
   to every contract in `.importlinter` that lists modules by hand, on the
   side where its contents were covered before. The header comment there no
   longer says that these cycles exist.
6. **The documents and paths follow.** `ENGINEERING.md` where it places
   `Transport` and the loader; carry-over 7 deleted;
   `.claude/rules/transport.md` gets the new path of the `Transport` module
   (rule 13 is 01d's, but a file that moves here must not lose its rules
   here).

Module names are yours to choose. `ENGINEERING.md`'s terms come first; avoid a
pair that differs in one letter, such as `transport` beside `transports`.

## Responsibility and cost

- **Whose job it is:** finding cycles is import-linter's; no script of our own.
  Structural typing is Python's (`typing.Protocol`).
- **Upstream guidance read:** import-linter 2.17's `acyclic_siblings` source:
  it squashes each package into one node before it looks for cycles. That is
  why the loader has to leave `disco.model`, and why moving it to another
  module of the same package is not enough.
- **Data path:** the files on it (`runtime.py`, `router.py`, the transports)
  change import lines only, so no benchmark. If a cut would need more, stop
  and report it.

The architect simulated items 2–4 on the import graph: with the loader outside
`disco.model`, `Transport` below the router and the worker edge gone, no cycle
is left. The code itself has not been tried.

## Where this is most likely to go wrong

1. **More than an import line in a mechanics file.** Rule 12 is the owner's
   consent, and its limit is hard. `router.py` and `runtime.py` each change
   one import line. `node.py` keeps its `TYPE_CHECKING` import of `GraphData`;
   `partitioning.py` and `model/spec.py` should not change at all. Put
   `git diff -M` of all of them against the branch's base in the Evidence. If
   a cycle can't be cut within this limit, stop and escalate.
2. **A cycle that is hidden, not gone.** An import moved into a function, or
   replaced by a string annotation or `importlib`, passes a reader's eye and
   not rule 6. The contract counts imports under `TYPE_CHECKING` and inside
   functions. Show it failing with each of the three cycles put back, the
   first as a local import in a function.
3. **The public `Model` becomes the protocol.** `disco.Model` stays the class
   that `load_model` returns, with `node_factory` and `node_classes`. The
   mapping in `disco/__init__.py`, the stub and the test's list follow the
   loader's move. `isinstance(load_model(...), disco.Model)` holds.
4. **Two things named `Model` that drift apart.** mypy has to see the full
   class satisfy the protocol where one is passed for the other. The protocol's
   members are read-only, because the class is a frozen dataclass and a
   settable attribute would not match. Show mypy failing when the class loses
   `orm`.
5. **A new module outside the contracts.** Six contracts list their modules by
   hand, and nothing notices a missing one until 01e. In the Evidence, give
   for each new module the contracts it was added to, and show one of them
   failing for it: a `grpc` or `kazoo` import in it.
6. **Behaviour that changes with the import order.** Model packages import
   `disco` while the loader is loading them, and spawned workers import
   `disco.worker` afresh. Import each module of disco on its own in a fresh
   interpreter: none fails.

## Constraints

- No new dependency, no loosened contract, lint rule or mypy setting, no
  `ignore_imports`.
- Rule 5: tests change only their import paths. A changed assertion is a
  finding. No function changes what it does; `loader.py:153`'s message
  "disco.node.Node" stays until 01d moves that path.
- Leave no re-export behind at the old places: `from disco.model import
  load_model` and `disco.transports.base` stop working here. 01a–01d land in
  one release, and rule 3's table on 01d lists the old paths.
- The generated stubs of `transport.proto` don't change.
- Leave `CLAUDE.md` alone.
- Your ports and worktree are in your launch prompt.

## Done when

- Each rule above is pinned by a contract or test that fails when the rule is
  broken, shown failing.
- The checks in CLAUDE.md § Commands pass, with tests on Linux, and so do the
  example's own tests. Build those without the uv cache (carry-over 39).
- Somebody has used it: the example's scenario and run, and the README's two
  snippets, the server run in 2 partitions included, on your own ports. The
  example's printed table is the same as on `staging`. The server run is what
  exercises the worker, IPC and gRPC modules that changed.
- The branch is pushed, with a Surfaced decisions commit whose Evidence
  lines give the test counts, each mutation and its result, the comparison of
  the mechanics files, and what using it showed.
