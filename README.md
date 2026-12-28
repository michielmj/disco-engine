# 🧾 Disco Engine

**Disco Engine** is a Python-based *distributed discrete-event simulation core* (“distributed simulation runtime”).
It’s designed to run large, structured simulations (e.g., supply-chain / networked process models) by executing many
independent **NodeRuntimes** that exchange **events** and **promises** over pluggable transports.

- Deterministic single-threaded stepping per worker process
- Scales out via multiple workers and transport backends
- Built for “engine + plugins” (models as Python packages)

[![PyPI](https://img.shields.io/pypi/v/disco-engine.svg)](https://pypi.org/project/disco-engine/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Build](https://github.com/michielmj/disco-engine/actions/workflows/build.yml/badge.svg)](https://github.com/michielmj/disco-engine/actions/workflows/build.yml)
[![Tests](https://github.com/michielmj/disco-engine/actions/workflows/test.yml/badge.svg)](https://github.com/michielmj/disco-engine/actions/workflows/test.yml)

---

## Overview

To see a model at work, run the [example model](examples/my-model/README.md): a supply chain.

At a high level, a Disco simulation is:

- a **Layered Graph** (scenario) that defines structure and data access,
- a **Model plugin** that defines simulation logic,
- an **Experiment** that defines parameters and run configuration,
- one or more **Workers** that host NodeRuntimes and step the simulation.

For local debugging and unit tests, Disco also includes a lightweight **TestRun** that executes a single, unpartitioned
run **without** threading, metastore/cluster coordination, or external transports.

---

## ✨ Features

- **Worker lifecycle & state machine** for long-lived simulation processes
- **Routing + transports** (in-process, IPC, gRPC) for node-to-node delivery
- **Partitioning** to distribute nodes across workers (production), while keeping deterministic node order per worker
- **TestRun** for fast local runs without infrastructure (single-process, in-process transport only)
- **Data logging** via an optional `DataLogger`

If you call `TestRun.initialize()` yourself, call it with no argument: the nodes receive the experiment's `params`
(set them on the `Experiment`). `initialize({...})` now raises `TypeError` (a breaking change, allowed in this phase).

---

## 🚀 Installation

```bash
pip install disco-engine
```

Disco requires **Python 3.14 or later** (tested on 3.14 and 3.15). Its `disco-data-logger` dependency declares
`<3.16`, so in practice Disco runs on 3.14 and 3.15 until that package supports a newer Python.
On macOS, Disco supports Apple Silicon only: its dependency python-graphblas requires numba, which
publishes no Intel macOS wheels for Python 3.14 and 3.15 today.

### For model authors: pandas 3

Disco uses **pandas 3** (`pandas~=3.1`). The data frames that a node gets from `self.data` follow pandas 3
semantics, which can change your own model code:

- **Copy-on-write.** A column or slice you take from a data frame is never a view of it: writing to it no longer
  changes the frame (in pandas 2 it could, for a column or a positional slice). Write through the frame, as `df.loc[mask, "x"] = 1`.
- **Text columns.** They have the `str` dtype, not `object`, so `df[c].dtype == object` is false for them: use
  `pd.api.types.is_string_dtype(df[c])`. A missing text value from the database is now `NaN`, where pandas 2 kept
  `None`: replace `value is None` with `pd.isna(value)`. A column whose values are all missing stays `object`
  and keeps `None`; `pd.isna` handles both.
- **Filling missing rows.** `default_fill` of `self.data.vertex_data` and of the edge data
  (`self.data.simproc(name).outbound_edge_data` and `inbound_edge_data`) is handed to `DataFrame.fillna` as it
  is. For a table of mixed types pass a mapping, `default_fill={"count": 0, "name": ""}`, so that each column
  gets a value of its own type: pandas warns today when a value does not fit a column's dtype, and pandas 4
  raises.

The pandas 3 release notes list the other changes.

### Development

Development uses [uv](https://docs.astral.sh/uv/). `uv sync` installs the
locked runtime and dev dependencies into `.venv` and builds the C++ event
queue; it rebuilds it when a native source changes.

```bash
uv sync
uv run pytest
uv run mypy src/disco
```

---

## Public interface

What you use from disco, you import from `disco` and, for the scenario functions, from `disco.graph`. Every
other module path is internal. Operators import nothing: they use the `disco` and `disco-server` commands.

| Who | From `disco` |
|---|---|
| Model Developer | `Node`, `Event`, and `TestRun` with what a local run needs from the next row |
| Experimentor: prepare | `AppSettings`, `DatabaseSettings`, `get_settings`, `SessionManager`, `load_model`, `Model`, `db_install`, `graph_from_model`, `SimplePartitioner`, `SpectralClusteringPartitioner` |
| Experimentor: run | `Experiment`, `TestRun`, `Client` |
| Errors | `DiscoError`, `DiscoRuntimeError`, `ConfigError`, `ModelLoadError`, `ModelOrmError`, `TestRunError`, `DiscoTimingError`, `NoMoreEventsError`, `MetastoreError` |
| Version | `__version__` |

`disco.graph` offers `create_graph_schema`, `store_graph` and `load_graph_for_scenario`.

### A local run

This runs the scenario `demo` of the [example model](examples/my-model/README.md) once you have created it,
from `examples/my-model`:

```python
from disco import Experiment, SessionManager, TestRun, get_settings, load_model
from disco.graph import load_graph_for_scenario

settings = get_settings(config_file="config.toml")
model = load_model(plugin="my-model")
with SessionManager.from_settings(settings.database).session() as session:
    graph = load_graph_for_scenario(session, "demo")

experiment = Experiment(duration=100, scenario_id="demo")
testrun = TestRun(experiment=experiment, graph=graph, settings=settings, model=model)
testrun.run(experiment.duration)  # initialises the nodes first
testrun.close()
print(experiment.status.name)
```

What the nodes record is written by
[disco-data-logger](https://github.com/michielmj/disco-data-logger). A `TestRun` writes to the folder
`<expid>/<repid>` under the setting `data_logger.path`, unless you give it a `DataLogger` of your own, as the
example does. A server writes to `<expid>/<repid>/<partition>`: one folder for each partition. To prepare a scenario: create the tables (`db_install(model.orm, engine)` and
`create_graph_schema(engine)`), load your data into the model's tables by your own means, then build the graph
with `graph_from_model(engine, scenario_id, model)` and store it with `store_graph(session, graph)`
(`replace=True` to overwrite a scenario). The example does this in `my_model_pkg/scenario.py`.

### What you may rely on

Public names hand out objects whose classes are mostly not imported. These attributes and methods are part of
the interface.

| Object | Rely on |
|---|---|
| A `Node` | `__init__(params)` and `on_events(simproc, events)`, which you write; `send_event(target_node, target_simproc, epoch, data, headers=None)`, `wakeup(epoch, hard=False)`, `advance_promise(target_node, target_simproc, epoch)`, `name`, `epoch`, `active_simproc_name`, `rng`, `data`, `dlogger` |
| An `Event` | `sender_node`, `sender_simproc`, `epoch`, `data`, `headers` |
| `self.data` | `vertex_data(columns)` (indexed by vertex number), `simproc(name)`, `num_vertices`, `node_name`, `by_node(vertices)`, `incidence_matrix`, `partitioning.node_indices` |
| `self.data.simproc(name)` | `outbound_map()`, `inbound_map()`, `outbound_edge_data(columns)`, `inbound_edge_data(columns)` (indexed by `source_index`, `target_index`) |
| A graph | `vertices` (vertex number to key), `num_vertices`, `scenario_id`, `layers` (one matrix per simproc), `get_matrix(layer)` |
| A partitioner: `SimplePartitioner(graph, model)`, `SpectralClusteringPartitioner(graph, model)` | `partition(n)`, which returns a partitioning |
| A partitioning | `partitioning_id`, `num_partitions` |
| A `SessionManager` | `from_settings(settings.database)`, `session()` (commits, or rolls back on an error), `engine` |
| A `Model` | `orm`, to pass to `db_install` |
| A status, from `experiment.status`, `client.list_experiments()`, `client.list_replications(expid)` | its `name`: `CREATED`, `SUBMITTED`, `ASSIGNED`, `LOADED`, `INITIALIZED`, `ACTIVE`, `PAUSED`, `FINISHED`, `CANCELED`, `FAILED` |

**Still to change before the first stable release:** the `Node` methods and `self.data`. Model code now depends
on how the partitioner divided the work, because a node addresses other node instances by name (`by_node`,
`incidence_matrix`, `partitioning.node_indices`); one `on_events` handler is to become one per simproc; and
`self.data` is to separate the node's own data from these routing internals.

### A run on the server

`Client` cannot yet store a partitioning, and the orchestrator reads it from the metastore. Until disco has a
public way, store it yourself before you submit. `SimplePartitioner` always makes one partition;
`SpectralClusteringPartitioner` spreads the nodes over several. This follows the local run above, and needs
ZooKeeper and a running `disco-server`:

```python
from disco import Client, SpectralClusteringPartitioner

partitioning = SpectralClusteringPartitioner(graph, model).partition(2)

with Client.make(settings=settings) as client:
    partitioning.store(client.cluster.meta)  # a workaround: `cluster` is not part of the interface
    experiment = Experiment(
        duration=100, scenario_id="demo", allowed_partitionings=[partitioning.partitioning_id]
    )
    experiment.generate_replications(1)
    client.submit(experiment)
```

Nodes on different workers, of one `disco-server` or of several, exchange events through disco's
transports, so what a node passes to `send_event` must be something Python can `pickle`.

**If you run more than one server:**

- Every server of a cluster **must** run the same disco version.
- One message between servers may be 4 MB (4,194,304 bytes) at most, or the replication fails. To raise the
  limit, give every server `max_receive_message_bytes` under `[grpc]` in its config file, or the environment
  variable `DISCO_GRPC__MAX_RECEIVE_MESSAGE_BYTES`, as a number of bytes.
- If one partition of a replication fails, the others keep waiting for it and their workers stay occupied until
  you cancel the replication (`Client.cancel`).

**Network:** a worker's port has no login and no encryption, and event data is `pickle`: whoever can reach the
port can run code on the worker. ZooKeeper is open to the same. Keep worker ports and ZooKeeper on a trusted
network only.

`Client` also offers `get_experiment`, `list_experiments`, `list_replications`, `pause`, `resume`, `cancel`
and `workers`, which returns one entry per worker with its `address`, `state` and `info`.

### Errors

`DiscoError` covers `TestRunError` and `MetastoreError`; `DiscoRuntimeError` covers `ModelLoadError`,
`DiscoTimingError` and `NoMoreEventsError`. `ConfigError` and `ModelOrmError` stand alone: there is no one base
class for all of them. disco's more specific exceptions are caught through the ones listed.

You can also meet errors that are not disco's, among them:

- `pydantic.ValidationError`: an invalid `model.yml` or invalid settings;
- `KeyError`: an unknown experiment or replication, for example from `Client.submit`, or a node's
  `send_event` to a node that is not its successor;
- `AssertionError`: a node's `wakeup` at an epoch that is not in the future;
- `RuntimeError`: `Client.submit` of a replication that was already submitted;
- `ValueError`: an invalid argument or scenario, such as a duration of 0 or `store_graph` of a scenario that
  exists;
- `sqlalchemy.exc.SQLAlchemyError`: the database;
- `kazoo.handlers.threading.KazooTimeoutError`: ZooKeeper cannot be reached;
- whatever your own node code raises: `TestRun` does not catch it.

---

## License

This project is licensed under the Apache License, Version 2.0.
See the `LICENSE` file for details.
