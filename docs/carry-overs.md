# Carry-overs

This file lists every known problem that is still open, with the branch that
found it. The owner sets the priorities. Add an item when it is found, keep
its number, and delete the row in the branch that fixes it. `STATUS.md`
points here for the backlog.

Each item was checked when it was recorded. Its evidence is in the Surfaced
decisions commits of the branch named in "Found in".

Priorities set by the owner, 2026-11-25. The architect proposed wave 1 (the
defects and small fixes), then the restructuring, then mypy strict; the
owner's words: "your recommendations". The restructuring's goal, in the
owner's words: "The goal is removal of technical debt as a first step towards
a first stable release."

## Defects

| # | Found in | Problem | Where | Priority |
|---|---|---|---|---|
| 34 | graph-core-without-database | `get_vertex_numeric_vector` calls `gb.Vector.sparse`, which does not exist: with no vertex rows, or no non-NULL value and `default_value=0.0`, it raises `AttributeError` instead of returning an empty vector. | `src/disco/graph/extract.py`, `get_vertex_numeric_vector` | unset |
| 35 | graph-core-without-database review | A mask counts as stored before its transaction commits. After a rollback the next use only runs the UPDATE, finds no rows, and a masked extraction can return nothing without an error (the missing rows were reproduced; the path through a node that catches a failed extraction was not run). Older than 01a, which moved the code unchanged. | `src/disco/graph/db.py`, `ensure_mask_persisted` | unset |
| 36 | graph-core-without-database review | Rows in `graph_vertex_masks` pile up: every node instance writes a mask under a new id, and nothing in `src/` calls `cleanup_old_masks` or `delete_mask`. `mask_exists_in_db` and `load_mask_indices` have no caller either. | `src/disco/graph/db.py`, `src/disco/graph_data.py` | unset |
| 37 | public-interface | `model.package` and `model.path` cannot be chosen in `config.toml` or the environment: `model.plugin` has the default `my-model`, so setting either fails with "Exactly one of `plugin`, `package`, or `path` must be provided". | `src/disco/config.py`, `ModelSettings` | unset |
| 40 | public-interface | The example's script commits a scenario's new rows before it builds and stores the graph, so a failure in between leaves new rows with the old graph. | `examples/my-model/src/my_model_pkg/scenario.py`, `write_scenario` | unset |
| 44 | brief for events-between-workers, 2026-12-28 | A worker's gRPC port has no login and no encryption (`add_insecure_port`), and event data is pickle: whoever can reach the port can run code on the worker (decision 0004). ZooKeeper has the same exposure, as the metastore pickles too. | `src/disco/transports/grpc_ingress.py`, `grpc_transport.py`; `src/disco/metastore/store.py` | unset |
| 45 | brief for events-between-workers, 2026-12-28 | On Windows the sender keeps the shared memory of every event over 64 KiB open until its transport is deleted, which is when the worker stops, so memory grows during a run. From reading the code. | `src/disco/transports/ipc_egress.py`, `_open_shm` | unset |
| 47 | events-between-workers | When one partition fails, the others are not stopped: their workers stay `ACTIVE`, waiting for promises, and take no other run until terminated (seen with two servers, when a promise did not fit the wire format). | `src/disco/worker.py`, `orchestrator.py` | unset |
| 48 | events-between-workers | gRPC refuses a message over 4 MB unless `grpc.max_receive_message_bytes` is raised (the default is unset), so a large event between servers fails the sender's partition. Seen with two Workers over gRPC and one event of 5 MB: the sender's partition and the replication ended `FAILED` with "Received message larger than max (5242978 vs. 4194304)", and the other partition stayed `ACTIVE` until cancelled. | `src/disco/config.py`, `GrpcSettings` | unset |
| 49 | events-between-workers | After a ZooKeeper reconnect the watch on the desired state can deliver the last instruction again, which a worker that has moved on cannot follow. From reading the code, not run. | `src/disco/cluster.py`, `on_desired_state_change` | unset |
| 50 | events-between-workers | A worker that waits for an address at `ACTIVE`, when the Orchestrator's launch times out, stays `READY`: nothing terminates it. From reading the code. | `src/disco/orchestrator.py`, `_launch_replication` | unset |
| 52 | events-between-workers review | A worker that goes `BROKEN`, or is stopped while `ACTIVE`, leaves large events in its queue, whose shared memory stays until the server stops. From reading the code. | `src/disco/worker.py`, `_runner_loop` | unset |
| 53 | events-between-workers | `Client.pause` or `resume` for a worker that runs the replication but is in another state makes it `BROKEN`: a resume of a partition that is `ACTIVE`, a pause of one that is still `READY`. From reading the code, not run. **A cancel while the Orchestrator launches** leaves the workers `BROKEN` at its next instruction, which names no replication (the re-review ran it: cancel in `READY`, then `ACTIVE`). From reading: that launch then times out and overwrites `CANCELED` with `FAILED`, and it watches worker states only, so it can also send `ACTIVE` to workers that already prepare another replication. | `src/disco/worker.py`, `_apply_desired_locked` | unset |
| 54 | promises-over-grpc | The command in `CLAUDE.md` that regenerates the gRPC stubs has no `--pyi_out`, so `transport_pb2.pyi` is not written: a new field would be missed there. Proposed: add `--pyi_out=src`; `CLAUDE.md` is the owner's to change. | `CLAUDE.md`, `src/disco/transports/proto/transport_pb2.pyi` | unset |
| 55 | promises-over-grpc | `TestRun.run` leaves the experiment `ACTIVE`, also when the run has reached its duration, so the local example in the README prints `ACTIVE` at the end. A local run that is complete has no status that says so. | `src/disco/testrun.py`, `run`; `README.md` | unset |

## Code that will break, or that can hide a failure

| # | Found in | Problem | Where | Priority |
|---|---|---|---|---|
| 16 | graph-defects | `graph_scenarios.created_at` is written with the deprecated `datetime.utcnow()` (item 12 fixed `graph_mask` only). | `src/disco/graph/db.py`, `store_graph` | unset |
| 19 | tooling-fixes review | Two guard patterns still backtrack exponentially on repeated options: the initials rule on many `-C`/`-c` git options (22 take 2.2 s), and `INTERPRETER` on many `uv run` options (18 take 24 s). Neither has a realistic trigger. The upstream template has the same patterns. | `.claude/hooks/guard_shell.py` | unset |
| 27 | graphdata-default-fill review | `SimProcGraphData.inbound_edge_data` annotates `columns` as `Sequence[ColumnElement]`, while `outbound_edge_data` also accepts `Sequence[str]`, and both work with `str` at runtime. `tests/test_graph_data.py` calls it with `str` under a `# type: ignore[operator]` that hides the mismatch, without the comment `.claude/rules/python.md` asks for. | `src/disco/graph_data.py:74`, `tests/test_graph_data.py` | unset |
| 38 | public-interface | `GraphData.vertex_data` annotates `mask` as a graphblas `Vector`, while it passes it on as a `GraphMask`, as the other methods annotate it. A caller who follows the annotation fails (from reading the code, not run). | `src/disco/graph_data.py`, `vertex_data` | unset |
| 39 | public-interface | The command in the example's README that tests it in a checkout may reuse an older build of `my-model`: one mutation passed with `--refresh-package my-model` and failed with `--no-cache`. Seen once, cause not investigated. CI builds its own wheel and is not affected. | `examples/my-model/README.md` | unset |
| 56 | latest-versions | pyarrow is held at 26 in `uv.lock`: pyarrow 27 writes V2 data pages by default, so `DataLogger.to_parquet` (disco-data-logger 0.2.0 passes no `data_page_version`) writes a different file. pyarrow 26 and 27 read each other's export; a reader that handles only V1 pages could not read the new one. The hold covers disco's own lock only: an installation from PyPI takes pyarrow 27, as it did before this branch. To lift it: accept V2, or have disco-data-logger pass `data_page_version="1.0"`. | `pyproject.toml`, `[tool.uv]`; disco-data-logger `to_parquet` | owner |

## Documented facts that do not hold

| # | Found in | Problem | Decision needed | Priority |
|---|---|---|---|---|
| 20 | testrun-params review | `ENGINEERING.md` Ch 8 (around line 2662) says a node has a no-argument `__init__` and that a "NodeController" calls `node.initialize(experiment=..., replication=..., resources=..., params=...)`. Ch 11 and `runtime.py:304` say the node's `__init__` receives `params`. | Correct Ch 8 to the code. | unset |
| 22 | wave 1 | `.python-version` is 3.15, but in the cloud container (Python 3.15 beta) graphblas has no build, so `uv run pytest` fails at collection; every wave 1 branch ran with `uv run --python 3.14`. CI's 3.15 job passed on 2026-11-21. | Check whether this holds on a released 3.15; if so, pin `.python-version` to 3.14 or say so in the run-tests skill. | unset |
| 51 | events-between-workers | `ENGINEERING.md` 14.5 and `orchestrator` docs name `store.ensure_replication_seeds`, which does not exist; the Orchestrator does not call it. | correct the text | unset |

## Structure, for the restructuring

| # | Found in | Problem | Priority |
|---|---|---|---|
| 1 | scaffold-adoption | Restructure the package layout. Breaking changes are allowed (owner, 2026-11-21). | 2 (restructuring) |
| 2 | scaffold-adoption | Move mypy to `strict = true`; `.claude/rules/python.md` already asks for it. | 3 (after the restructuring) |
| 6 | scaffold-lint-layering review | The forbidden contracts in `.importlinter` list their source modules by hand, so a new module is not covered until someone adds it. | 2 (restructuring) |
| 33 | brief for 01a, 2026-12-27 | `src/disco/graph/labels.py` is used by nothing: no module, test or document names its four functions. Delete it, or say what it is for. | unset |

## The Node interface (owner's decisions of 2026-11-27)

The architect's suggestions 1–3 for the Model Developer's interface, and the
owner's answers to them: "1 needs to be worked on together, making sure that
we know how various use cases would be handled. 2 and 3 I would like to
adopt."

| # | Found in | Problem | Where | Priority |
|---|---|---|---|---|
| 28 | interface review, 2026-11-27 | A node sends to another node instance by name, so model code depends on the partitioner's allocation (`self.data.node_specs`, `incidence_matrix`, `by_node`, as `examples/my-model` does). Suggested: send vectors or edge matrices over target vertices on a named flow, and let disco route. Owner: work it out together, use case by use case; it touches routing and promises, so decision 0003 applies. | `src/disco/node.py`, `graph_data.py`, `examples/my-model` | owner (design together) |
| 29 | interface review, 2026-11-27 | One `on_events(simproc, events)` handler dispatched by `if self.active_simproc_name == ...`. Adopted (owner): one handler per simproc, checked against `model.yml` when the model loads. | `src/disco/node.py`, `runtime.py` | adopted, unscheduled |
| 30 | interface review, 2026-11-27 | `self.data` mixes the node's own data (`vertex_data`, edge data, maps) with routing internals (`node_specs`, `incidence_matrix`, `by_node`, `node_index`). Adopted (owner): separate the two. Depends on 28 for what replaces the internals in model code. | `src/disco/graph_data.py` | adopted, after 28 |
| 31 | requirement 01, 2026-12-23 | An Experimentor cannot start a server run through the public interface alone: the orchestrator reads the partitioning from the metastore, and only `Partitioning.store(client.cluster.meta)` puts it there. | `src/disco/client.py`, `partitioning.py` | owner: "Right after 01", a small requirement of its own |
| 32 | requirement 01 survey, 2026-11-27 | disco's exceptions have no common base: `DiscoRuntimeError`, `ConfigError` and `ModelOrmError` do not derive from `DiscoError`, so a user cannot catch every disco error at once. Changing it changes what `except` clauses catch. | `src/disco/exceptions.py`, `config.py`, `model/orm.py` | unset |

## Data paths that do a dependency's work (decision 0002)

| # | Found in | Problem | Where | Priority |
|---|---|---|---|---|
| 23 | release re-review, 2026-11-26 | The partitioner's topology loops in Python over every pair of `R.to_coo()` (14,253,408 pairs for 1M vertices, 5 layers of 5M edges, 2,000 nodes), and dominates topology time. Older than release #56. | `src/disco/partitioning.py:461-466` | unset |
| 24 | release re-review, 2026-11-26 | `_longest_path_length` is `lru_cache`d on `pickle.dumps(matrix)`: 4.3 ms per call on 500k edges, and up to 6 serialized matrices kept in memory. Older than release #56; after `dependency-fixes` the cycle check no longer calls it. | `src/disco/helpers/gb.py` | unset |
| 25 | dependency-fixes review | The topology's `any_pair` counts a stored `False` in the incidence matrix as a link, where `plus_times` + `select` did not. No producer stores `False` today (`_iter_node_instances` selects `!= False`; the load path writes only `True`), and `Partitioning` checks the incidence dtype but not its values. | `src/disco/partitioning.py:460` | unset |
