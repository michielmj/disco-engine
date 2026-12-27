# 01: Restructuring: one public interface, a layered package, no technical debt in the layout

**Status: draft for the product owner's approval, 2026-12-27, revision 5.**
- **Next:** the owner's approval. Nothing is briefed until then.
- **Once approved,** this document wins wherever it and a brief disagree.
- **Revision 2** (2026-12-23): the owner's round 2 and 3 answers are worked
  into the rules. The public interface is listed by role (rule 1), the
  mechanics files get their own rule (rule 12, decision 0003), and the rule
  files' paths follow the moves (rule 13).
- **Revision 3** (2026-12-23), after review round 2 ("ready after fixes", 7
  blocking points) and the owner's round 4 answers: the layout is decided
  (rule 2), upgrades start clean (rule 4), location lines in the mechanics
  files may change (rule 12), and the work is split into five branches so
  that each file moves once.
- **Revision 4** (2026-12-25), after the scoped review round 3 ("ready to
  brief once two points in the branch split are corrected"): the public
  interface comes before the cycle cuts, and each test sits on the branch
  where it can pass. The interface is checked against the example as it
  landed (#71), which adds two names and one question to rule 1.
- **Revision 5** (2026-12-27): the owner's round 5 answer settles that
  question, `df_to_table`. No open questions are left.

## The requirement, in the product owner's words

2026-11-25, answering what the restructuring (carry-over 1) is for:

> The goal is removal of technical debt as a first step towards a first stable release.

Carry-over 1, as recorded on 2026-11-21: "Restructure the package layout.
Breaking changes are allowed (owner, 2026-11-21)."

2026-11-27, starting this requirement: "restructuring: removal of technical
debt as a first step towards a first stable release (carry-overs 1, 3, 6, 7;
mypy strict, item 2, follows)"

## How this was settled

**The owner's answers, verbatim.** Round 1, 2026-11-27, answered "A, A, A, A":

| Round | Question | Answer |
|---|---|---|
| 1 | Where do model authors import disco from after the restructuring? A: one documented public interface, for example `from disco import Node, Event, TestRun, Experiment, ...`, plus a few named subpackages such as `disco.graph`; everything else is internal and may move freely. B: every import path that works today keeps working. | "A" |
| 1 | What happens to old import paths? A: they stop working in the release that restructures; the README gets an old-to-new table. B: they keep working for one release with a deprecation warning, then go. | "A" |
| 1 | Do operators see any change? A: no: the commands (`disco`, `disco-server`), the `config.toml` keys and the environment variable names stay exactly as they are. B: they may change too, documented in the README. | "A" |
| 1 | Do the two slow data paths (carry-overs 23 and 24) join this requirement? A: no, they get their own small requirement after this one, so the restructuring changes no behaviour. B: yes. | "A" |

Round 2, 2026-11-27, after the review of revision 1. The owner answered the
first question ("What else belongs in the public interface? `GraphData` and
`SimProcGraphData`, `Client`, `ExperimentStatus`, and the public exceptions:
A: add them. B: keep the list as proposed.") in their own words:

> Let's first think about the three types of users: the Model Developer creates a simulation model and defines data structure. The Experimentor installs the model, prepares the scenario data, and runs the simulation. The Operator installs the server and administers it.
>
> The Model Developer uses the disco module mostly via the Node interface. GraphData and SimProcGraphData are only accessed in a Node implementation via self.data. So none of the users has a need to import them.
>
> The Experimentor uses more of the disco interface. See the test_my_model.py file in the examples/my_model/tests folder. The Experimentor would use the Client. ExperimentStatus would only be used via that interface. So I think including it n the disco interface directly is not necessary.

Asked about the names that answer left open (the public exceptions,
`AppSettings`, `SpectralClusteringPartitioner`), the owner answered:

> Public Exceptions, AppSettings and SpectralClusteringPartitioner are all used by the experimentor.

Round 3, 2026-12-23 (the option chosen):

| Round | Question | Answer |
|---|---|---|
| 3 | The restructuring would touch the files that hold the event and promise mechanics (simproc, event queue, runtime, node, router, envelopes, partitioning, model spec). What do you allow in requirement 01? | "Move, imports only (Recommended)": the files may move to a new place and their import lines may change. No other line in them changes, and the branch has to prove that with a line-by-line comparison. |
| 3 | What should users be able to import from disco's graph part once there is one public interface? | "Scenario functions only (Recommended)": create the graph tables, and store and load a graph. The functions that read vertex and edge data become internal, and nodes keep using `self.data`. |

Round 4, 2026-12-23, after review round 2 (the option chosen):

| Round | Question | Answer |
|---|---|---|
| 4 | Some mechanics files also contain lines that state their own location: the install folder in the event queue's build file, and a path comment at the top of `partitioning.py` and `model/spec.py`. May those lines change too when the files move? | "Yes, location lines only (Recommended)": import lines and lines that only state the file's own location may change. Nothing else may, and the line-by-line comparison still has to prove it. |
| 4 | After the restructuring, old and new versions can't read each other's stored state in ZooKeeper. What may the upgrade ask of operators? | "Stop and start clean (Recommended)": operators stop the whole cluster, clear disco's state in ZooKeeper and start the new version. The release notes give the steps. |
| 4 | Each log line shows the name of the disco module that wrote it, and those names change when modules move. Is this one acceptable? | "Acceptable, note it (Recommended)": log lines show the new module names, and the release notes say so. |
| 4 | An Experimentor who wants a run on the server has to store the partitioning first, and disco has no public function for that. When should this be solved? | "Right after 01 (Recommended)": a small requirement of its own directly after the restructuring. Until then the README documents the workaround. |

Round 5, 2026-12-27, after the check against the example as it landed:

| Round | Question | Answer |
|---|---|---|
| 5 | The example uses the helper `df_to_table` to write its scenario tables from pandas data frames. Does it stay internal (recommended), so that the example writes its rows itself with pandas and SQLAlchemy, or does it become public? | "Keep it internal" |

**What exists today** (surveyed 2026-11-27, at `staging` `c6364f7`; `src/`,
`pyproject.toml` and `.importlinter` are unchanged at `1849e9d`, 2026-12-23):
- **Layout.** `src/disco/` has 19 top-level modules (the largest
  `worker.py`, 1,255 lines) and nine subpackages: `cli`, `event_queue`,
  `experiments`, `graph`, `helpers`, `metastore`, `model`, `partitioner`,
  `transports`.
- **No public interface.** `disco/__init__.py` exports only `__version__`.
  Model authors import from wherever a name lives: the example model
  (`examples/my-model`) imports `Event` and `Node` from `disco.node`, and its
  test imports from `disco.config`, `disco.database`, `disco.experiments`,
  `disco.graph`, `disco.graph_factory`, `disco.model`, `disco.partitioner`
  and `disco.testrun`. Model plugins register in the `disco.models`
  entry-point group (`disco/model/loader.py:270`).
- **Operators** use the console scripts `disco` (`disco.__main__:main`) and
  `disco-server` (`disco.cli.server:main`) (`pyproject.toml:179-181`), plus
  `config.toml` and environment variables read by `disco.config`.
- **Import cycles** (carry-over 7):
  - `node` → `graph_data` (`node.py:13`, under `TYPE_CHECKING`) →
    `model` (`graph_data.py:29`) → `node` (`model/loader.py:17`;
    `loader.py:149` repeats the import locally: "local import avoids circular
    import at import-time").
  - `transports` → `runtime` (`transports/inprocess.py:11`,
    `transports/ipc_receiver.py:13`) → `router` (`runtime.py:39`) →
    `transports.base` (`router.py:10`): a cycle between packages, not
    between modules.
  - `transports.grpc_ingress` → `worker` (`grpc_ingress.py:30-31`, under
    `TYPE_CHECKING`) → `transports.grpc_ingress` (`worker.py:30`).
  - `partitioning` → `model` (`partitioning.py:15`) is a second path into the
    first cycle. `graph_data` and `partitioning` name `Model` itself in their
    annotations, and `Model` names `Node` and `NodeRuntimeLike`
    (`model/loader.py:37,46`).
  - Only the control plane has a total order today: the `layers` contract
    `cli > server > orchestrator | worker > cluster > metastore`.
- **Layering contracts** (carry-over 6): `.importlinter` has 8 contracts,
  all kept. Six of them list their source or forbidden modules by hand
  (`only-config-reads-env`, `metastore-is-a-base`,
  `graph-is-self-contained`, `data-plane-below-the-entry-points`,
  `grpc-only-in-transports`, `kazoo-only-in-the-metastore`), so a new
  module is not covered until someone adds it.
- **The graph core reaches the database** (carry-over 3, decision 0001):
  `graph/core.py` imports nothing from SQLAlchemy itself, but it imports
  `GraphMask` (`core.py:14`), and `graph_mask.py` imports SQLAlchemy and
  `schema.vertex_masks` (`graph_mask.py:8-11`) for its persistence methods.
  The contract `graph-core-is-database-agnostic` therefore sets
  `allow_indirect_imports = True`; decision 0001 says removing that flag is
  the proof the restructuring has fixed it.
- **Fixed paths a move must keep working:** `transport.proto` and its
  generated stubs (`src/disco/transports/proto/`, regenerated with
  `-I src`); `src/disco/_version.py` (written by setuptools_scm, imported by
  `disco/__init__.py:2`); the C++ extension (`add_subdirectory(src/disco/event_queue)`,
  target `event_queue_core`, installed to `disco/event_queue` as `_core`);
  `wheel.packages = ["src/disco"]`, the console scripts, and the mypy and
  ruff settings in `pyproject.toml`. The workflows name no module paths.
- **Type checking:** `mypy --strict` reports 37 errors in 10 files today
  (`type-arg` 26, `no-untyped-call` 11); the strict switch is carry-over 2,
  a follow-up to this requirement.
- **Exceptions** are defined in the module that raises them. They have no
  common base: `DiscoRuntimeError` derives from `RuntimeError`, not from
  `DiscoError`, and `ConfigError` and `ModelOrmError` derive from neither.
- **A gap for server runs.** The orchestrator reads a partitioning from the
  metastore, and only `Partitioning.store(metastore)` puts it there. `Client`
  has no method for it, so an Experimentor has to reach for the internal
  `client.cluster.meta`.
- **Stored state names modules.** The metastore pickles by default
  (`metastore/store.py:97-98`), and a pickle names its class's module.
  `WorkerState`, `DesiredWorkerState` and `LeaderRecord` are stored that way;
  experiments are stored as dicts.
- **The commands start light.** Importing `disco.__main__` or
  `disco.cli.server` loads none of graphblas, scipy, scikit-learn, pandas,
  SQLAlchemy, grpc or kazoo (measured 2026-12-23).
- **The mechanics rule finds its files by path:** `.claude/rules/mechanics.md`
  lists eight paths under `src/disco/`, and other rule files list theirs. A
  file that moves without them silently loses its rules.

## Rules

1. **disco has one documented public interface** (owner). Model Developers
   and Experimentors import what they use from `disco` itself, and from the
   public subpackage `disco.graph`. The interface is written down in the
   README and in the `__all__` of both; it is what "stable" will mean in the
   first stable release. Operators import nothing.
   - **For the Model Developer,** from `disco`: `Node` and `Event`, and
     `TestRun` with what it needs from the list below for local runs. Nodes
     read their data through `self.data`; `GraphData` and `SimProcGraphData`
     are not importable from the interface (owner).
   - **For the Experimentor,** from `disco`: `Client`, `AppSettings`,
     `SpectralClusteringPartitioner` and the public exceptions (owner);
     `get_settings`, `SessionManager`, `load_model`, `db_install`,
     `graph_from_model`, `SimplePartitioner`, `Experiment`, `TestRun`,
     `Model`, `DatabaseSettings` and `__version__` *(architect)*.
     `db_install` creates a model's tables, which preparing scenario data
     needs. `DatabaseSettings` is what a script needs to state its database in
     Python, and `Model` is the type of what `load_model` returns; the example
     uses both.
   - **`df_to_table` stays internal** (owner): "Loading data in a database is
     outside the scope of disco-engine" (`docs/users.md`). The example, which
     writes its scenario tables with this helper today, writes its rows itself
     with pandas and SQLAlchemy, and the tables hold the same rows as before.
     Its test that reads the internal edges table
     (`disco.graph.schema.edges`) checks the stored graph through
     `load_graph_for_scenario` instead *(architect)*.
   - **`disco.graph`** holds the scenario functions only:
     `create_graph_schema`, `store_graph` and `load_graph_for_scenario`
     (owner). The other names exported today become internal.
   - **`ExperimentStatus` is not importable from the interface** (owner): a
     user meets it as a value the `Client` returns.
   - **The public exceptions** *(architect)* are every disco exception a
     public name can raise: `DiscoError`, `DiscoRuntimeError`, `ConfigError`,
     `ModelLoadError`, `ModelOrmError`, `TestRunError`, `DiscoTimingError`,
     `NoMoreEventsError` and `MetastoreError`. More specific ones
     (`ModelOrmLoadError`, `MetastoreConflictError` and the like) are caught
     through these. `WorkerError` and `RouterError` stay internal. The README
     also says which exceptions that are not disco's a user can meet, such as
     pydantic's on an invalid `model.yml` and `KeyError` from `Client.submit`.
   - **What public names hand out is part of the interface too**
     *(architect)*: the README names the attributes and methods users rely on
     of `self.data`, statuses, graphs, partitionings and `SessionManager`
     (its `engine`), although most of their classes are not imported. It
     marks the `Node` methods and `self.data` as still to change before the
     first stable release (carry-overs 28–30).
   - The branch may add a name that one of the roles demonstrably needs, as
     `docs/users.md` or the example shows; each addition is recorded, and
     none is removed without the owner *(architect)*.
   - **Importing `disco` stays light** *(architect)*. The names are loaded
     when they are first used, so the commands start as fast as today. A test
     fails when importing `disco.__main__` or `disco-server`'s entry point
     loads graphblas, scipy, scikit-learn, pandas, SQLAlchemy, grpc or kazoo.
   - Tests pin the exact contents of both `__all__`, import every name from
     where the interface says, and fail if the example, its tests included,
     imports anything of disco from outside the interface.
2. **Everything outside the public interface is internal** (owner). Its
   modules may be moved, renamed and split freely, now and later (the
   mechanics files only as rule 12 allows), and the layout says so: they live
   in one package, `disco._internal` *(architect)*. Beside it are only
   `disco/__init__.py`, `disco/graph/__init__.py` (both only export names),
   `disco/__main__.py` and the generated `disco/_version.py`. A test fails
   when `disco` contains any other module, or when a module in
   `disco._internal` imports `disco` itself or `disco.graph`.
3. **Old import paths stop working in the restructuring release** (owner).
   No compatibility shims or deprecation warnings. The README gets a table
   from every import path the example model, the README and `ENGINEERING.md`
   used to its replacement, as those paths were before 01a; a name without
   one, such as `df_to_table`, is listed as internal. A test shows that
   each old import in that table fails, by name (`from disco.model import
   load_model`) and not only by module, the names dropped from `disco.graph`
   included.
4. **Operators see no change, with two exceptions they are told about**
   (owner). The console scripts `disco` and `disco-server` keep their names,
   options and behaviour; every `config.toml` key and environment variable
   name `disco.config` reads today is read the same way after. Tests pin the
   settings' keys, the environment names and both commands' options against
   today's. The exceptions, both in the release notes:
   - Log lines show the new module names.
   - An upgrade starts clean: stop the whole cluster, clear disco's state in
     ZooKeeper, start the new version. The notes give the exact steps, and
     say what is lost with that state (experiments and stored partitionings
     included). The steps have been carried out once on a local ZooKeeper.
5. **No behaviour changes** *(architect)*. The restructuring moves code; it
   does not change what any function does. The whole suite passes with test
   changes limited to import paths, plus tests for the new rules. Where rule 9
   moves the persistence of graph masks out of `GraphMask`, the tests that
   call it call its new place, and the example changes as rule 1 says. An
   error message that names a moved path names the public one instead
   (`model/loader.py:153` says "disco.node.Node"). A test whose assertions
   change for any other reason is a finding.
   Decision 0002 applies: nothing is re-implemented on the way.
6. **No import cycles** *(architect)*, closing carry-over 7. There is no
   cycle between modules, nor between sibling packages at any level, counting
   imports under `TYPE_CHECKING`. The package root, which only exports the
   interface, is not counted. The cycles listed above are gone, without local
   imports that only hide one (as `loader.py:149` does today), and an
   import-linter contract (`acyclic_siblings`) keeps it so.
7. **The whole package is layered, and the layering is checked** *(architect)*.
   Every module and subpackage directly under `disco._internal` sits in one
   order, from the entry points down to the bases, checked by an
   import-linter `layers` contract in CI; the order is recorded in
   `ENGINEERING.md`. Modules that share a layer are independent of each other
   (`|`, never `:`).
8. **A new module is covered without editing the contracts** *(architect)*,
   closing carry-over 6. The `layers` contract is `exhaustive`, so a module
   that has no place in the order fails it. Who may import grpc, kazoo and
   pydantic-settings is stated by naming the modules that may, not those that
   may not. Contracts about one package, such as rule 9's, keep naming it.
   Every import that a contract forbids today is still forbidden after; the
   Evidence shows that, contract by contract.
9. **The graph core is database-agnostic, enforced directly** *(architect)*,
   closing carry-over 3. Nothing the graph core (`disco.graph.core` today)
   imports, directly or indirectly, imports SQLAlchemy: graph masks keep
   their vector logic in the core and their persistence beside the other
   database code. The
   contract `graph-core-is-database-agnostic` loses
   `allow_indirect_imports = True` and still passes; decision 0001 is
   marked superseded.
10. **Generated and native files keep working** *(architect)*. The stubs of
    `transport.proto` are regenerated with the documented command (never
    edited), and the line `package disco.transports.proto;` stays as it is
    although the file moves: it names the service on the wire. `_version.py`
    stays in place. The CMake install folder, the `add_subdirectory` line in
    the top-level `CMakeLists.txt` and the generated files' paths in
    `pyproject.toml` follow the moves. The wheels build and pass on all three
    platforms (the release PR's `build.yml` run).
11. **No contract or check is loosened** *(architect)*. No lint rule,
    import contract or mypy setting is relaxed to make the move pass
    (CLAUDE.md: always escalate).
12. **The mechanics files move, and only the lines that say where things are
    change** (owner; decision 0003). This is the owner's consent for
    `simproc.py`, `event_queue/`, `runtime.py`, `node.py`, `envelopes.py`,
    `router.py`, `partitioning.py` and `model/spec.py`. It covers moving a
    whole file, its import lines, and the lines that only state the file's own
    location: the `DESTINATION` and the path comment in
    `event_queue/CMakeLists.txt`, and the path comments on line 1 of
    `partitioning.py` and `model/spec.py`. Splitting a file, reformatting it
    or changing any other comment is not covered. The blank lines the import
    sorter adds or drops count as import lines.
    - Each branch that touches one puts the line-by-line comparison in its
      Evidence: `git diff -M` of the file against the branch's base.
    - If a cycle or a layer cannot be fixed within this limit, the branch
      stops and escalates.
13. **The project's rules follow the files** *(architect)*. Every path in
    `.claude/rules/*.md` that matches a file before a move, under `src/` or
    `tests/`, matches that file after it; the Evidence compares the matches
    before and after. A test fails when a listed path that names a module or
    package under `src/disco/` matches no file; patterns by extension, such as
    `src/**/*.pyx`, may match nothing.

## Out of scope

- The two slow data paths, carry-overs 23 and 24: their own requirement
  after this one (owner: "A").
- Strict type checking, carry-over 2: a follow-up after this requirement
  (owner's topic: "mypy strict, item 2, follows").
- Any change to the wire format (`transport.proto` messages, envelopes),
  file formats, or what data leaves the process. The one exception is the
  state stored in ZooKeeper, which rule 4 covers.
- Deprecation shims for old import paths (owner: "A").
- New features or API additions beyond gathering today's names into the
  public interface. A common base for the exceptions is carry-over 32.
- A public way to store a partitioning for a server run: a small requirement
  directly after this one (owner; carry-over 31). Until then the README
  documents the workaround, `partitioning.store(client.cluster.meta)`.
- The Node interface (carry-overs 28–30): worked out with the owner first.
- What the example simulates (requirement 02, landed in #71). Only its
  imports, how it writes its scenario rows and how one test reads the stored
  graph (rule 1) change here, on 01b. Its `disco-engine` floor is raised in
  the release that has the public interface, once that number is known.

## How the work is split *(architect)*

Five branches, so that each file moves once and no contract names a path that
does not exist:

- **01a, graph core without the database:** rule 9, with 5 and 11.
- **01b, the public interface:** rule 1 and the pins of rule 4. It only adds:
  the old paths still work. The example moves to the interface here, and the
  exact contents of `disco`'s `__all__` are pinned. It can run beside 01a: it
  touches `disco/__init__.py`, the example, the README and new tests.
- **01c, no cycles:** rule 6, with 5, 11 and 12, in today's layout. After 01a
  and 01b: `disco.model` stops importing the loader, which the example no
  longer depends on by then. New top-level modules are added to the contracts
  that list modules by hand. Its first step runs `acyclic_siblings` on the
  tree as it is, to see every cycle.
- **01d, the move to `disco._internal`:** rules 2, 3, 4, 10, 12 and 13, with 5
  and 11. After 01c. It moves files and changes paths, nothing else, and
  updates the paths in `.importlinter` in the same branch. `disco.graph` drops
  its other names here, and its `__all__` is pinned. The docs follow here.
- **01e, the layers:** rules 7 and 8, with 11. After 01d. It rewrites
  `.importlinter`.

01a–01d land in one release, and that release needs the clean start of rule 4.

Where it is most likely to go wrong:
- **Breaking the cycles without editing the mechanics files** (01c).
  `partitioning.py` and `graph_data.py` need `Model`, whose class names
  `Node`, so splitting `model/` alone leaves the cycle. What fits the limit:
  a lower module that defines a read-only protocol, also named `Model`, with
  the specification and the tables. `partitioning.py` then changes only its
  import line, and the full class stays above `node`. `disco.model` must
  stop importing the loader when it is itself imported. `Transport` moves
  below the router, and `grpc_ingress` gets a small protocol for what it uses
  of the worker.
- **A lazy interface that hides mistakes** (01b). The type checker needs the
  names where it can read them, and the module's `__getattr__` out of its
  sight: otherwise mypy accepts any misspelled name imported from `disco`. The
  names are in the stub `disco/__init__.pyi`, not in a `TYPE_CHECKING` block
  (corrected 2026-12-27): import-linter takes the event queue's compiled
  module for an import of `disco`, and would follow it through that block to
  the entry points. On 01d, rule 2's test counts the stub as part of
  `disco/__init__.py`.
- **A moved file that loses its history or its rules** (01d). Keep each move
  a pure rename in its own commit, before the commit that changes the import
  lines. In a used checkout a leftover folder with only `__pycache__` still
  imports as an empty package, so run rule 3's test on a clean one too.
- **Layers that are looser than today's contracts** (01e). A module above the
  metastore may import it under a `layers` contract, while a contract today
  may forbid that. Rule 8's comparison is the proof.

## What this changes in `CLAUDE.md`, `ENGINEERING.md` and the user guide

- `README.md`: the public interface (rule 1), a note that everything else
  is internal (rule 2), the old-to-new import table (rule 3), the workaround
  for server runs, and the pandas section, which names `GraphData` and
  `get_vertex_data` as if model authors import them.
- The release notes: rule 4's two exceptions, with the upgrade steps.
- `ENGINEERING.md`: each chapter's module names follow the moves; Ch 7
  states where graph-mask persistence lives (rule 9); a section records the
  package's layer order (rule 7) and the public interface.
- `CLAUDE.md`: "What this is" and the invariants name the new module paths
  (the graph-core invariant included).
- `.claude/rules/*.md`: their paths follow the moves (rule 13).
- `docs/users.md`: the import paths it names.
- `docs/decisions/0001-*`: marked superseded once rule 9's contract holds.
- `.importlinter`: changed by 01a, 01c and 01d, rewritten on 01e (rules 7, 8),
  its header comment included.
- `docs/carry-overs.md`: items 1, 3, 6 and 7 deleted by the branches that
  close them.
