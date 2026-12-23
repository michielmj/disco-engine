# 02: The example model simulates a working supply chain

**Status: draft for the product owner's approval, 2026-12-23, revision 1.**
- **Next:** a review of this draft, then the owner's answers to any
  questions it raises, then the owner's approval. Nothing is briefed until
  then.
- **Once approved,** this document wins wherever it and a brief disagree.

## The requirement, in the product owner's words

2026-12-23:

> Analyse the example model and tell me how it can be improved.

The architect reported that the example delivers no goods, and recommended
fixing the bugs, packaging and tests, "then completing the logic as a simple
order-up-to policy: customers consume stock, each node orders back up to
`ip_target`, and G nodes have unlimited supply". Asked "Shall I write a
requirement for that, with the order-up-to policy as the proposed
behaviour?", the owner answered:

> Write the requirement

And, after reading the summary of the first draft:

> Let's do requirement 02 now. For the demo it is important to express state and do transformations using numpy and graphblas. Python loops over state elements are not allowed.

## How this was settled

**The owner's answers, verbatim** (the option chosen).

| Round | Question | Answer |
|---|---|---|
| 1 | Which stocking points in the example should sell to customers? In the demo data all 900 have a demand distribution: the local (L), regional (R) and G points alike. Today that demand never takes anything from stock. | "All with demand data (Recommended)": every point whose data has a demand distribution serves its own customers as well as the points it supplies; leaving the distribution empty switches customers off for a point. |
| 1 | What should happen in the example when a customer asks for more than is in stock? | "Customer waits (Recommended)": the shortage stays open and is delivered from the next receipt, first come, first served. |
| 1 | How should a model author get the example's demo scenario? | "Small script (Recommended)": a readable script in the example creates a similar scenario in a new database; the database file leaves git; the exact figures of today's scenario are not kept. |
| 2 | Are loops where each step handles a whole vector still allowed (over received events, orders served, target nodes, distinct lead times and distinct distributions)? | "Confirmed, loops over whole vectors are fine" |

**What exists today** (surveyed 2026-12-23, at `staging` `1849e9d`). The
measurements were taken on `512f9dd`, Python 3.15.2. The example's
`src/`, `simproc.py`, `runtime.py`, `node.py` and the event queue are
identical in both commits; the runs were not repeated on `1849e9d`.

*The model* (`examples/my-model/src/my_model_pkg/nodes/stockingpoint.py`):
- **No goods are delivered.** In a run of 100 periods, 1.24 million units
  left the stock of the R nodes and no supply event was sent. Three faults
  cause this, each hiding the next:
  - line 95 multiplies the target node's incidence row with the supply map
    with the vector on the left, which matches it against the source
    vertices, so every delivery is empty;
  - line 100 sends from the demand simproc to another node's supply simproc.
    That is no successor (a node sends across simprocs only to itself,
    `partitioning.py:471-473`), so it raises `KeyError`;
  - line 83 asserts `event.data is gb.Vector`, which is false for every
    vector, so the first receipt fails.
- With the three corrected in a scratch copy, and shipping moved to the
  node's own supply simproc, the run completed and the deliveries sent
  equalled the stock that left the R nodes.
- **The logic is incomplete.** Sampled customer demand is ordered from the
  supplier and never taken from stock. `ip_target` sets the starting stock
  and nothing else. Orders received do not change what a node orders. The
  100 points without a supplier have no `ip_target`, start empty, and so
  never deliver.
- Line 76 orders when `next_order >= epoch`, the reverse of what is meant;
  it does no harm while all demand falls on whole periods.
- The index of the ordering node travels as a pickled header, although
  `event.sender_node` names it.
- State is numpy arrays over the node's points, plus disco-toolbox's
  `Orderbook`, whose `allocate_greedy` serves the open orders oldest first in
  native code and returns one array per order served. The handlers loop over
  events, orders served, lead times, distributions and target nodes, never
  over points.

*The demo scenario* (`tests/my-model.db`, scenario `demo`): 900 stocking
points in three levels, all with a demand distribution. Every point has at
most one supplier, and supplies at most one point at each other
echelon and location.

*Packaging and tests:*
- The built wheel does not contain `model.yml`, so a non-editable install
  fails with `ModelLoadError`.
- `pyproject.toml` declares neither `disco-engine` (carry-over 21) nor
  SQLAlchemy, which `orm.py` imports. The example's test calls
  `TestRun.initialize()` without an argument, which v0.0.7, the latest
  release on PyPI, does not accept.
- The one test asserts nothing, writes to the tracked `my-model.db`, and
  relies on `conftest.py` changing the working directory. CI does not run
  it (`testpaths = ["tests"]`).
- The example has no README.

## Rules

*What the example simulates*

1. **Goods ordered are delivered** (owner). A quantity shipped to a stocking
   point leaves the supplier's stock in the period it is shipped, and enters
   the receiver's stock one lead time later. Over a run, for every stocking
   point that has a supplier: starting stock + receipts = final stock +
   quantity shipped to its customers and to the points it supplies.
2. **Customers buy from stock, at every stocking point with a demand
   distribution** (owner). Each period, the demand sampled for a point is
   taken from that point's own stock. A point without a distribution has no
   customers. Sampled demand is never negative.
3. **A shortage waits** (owner). What cannot be served from stock stays open
   and is served from later receipts, first come, first served, for
   customers and for ordering stocking points alike. Stock is never
   negative. Within one period a point's own customers come before the
   points that order from it *(architect: one fixed order, so that a run is
   reproducible)*.
4. **Every point orders back up to its target, every period** (owner). A
   point orders `ip_target` minus its inventory position, after the period's
   demand and orders are counted, and nothing if that is not positive.
   Inventory position = stock on hand + ordered and not yet received − open
   demand from customers and other points. The orders arrive at the supplier
   in the same period. A run starts with stock equal to `ip_target`.
5. **A stocking point without a supplier never runs short** (owner). It
   ships every order, and serves its own customers, in full in the period
   they arrive. "Without a supplier" follows from the scenario's edges, not
   from a level's name or an empty `ip_target` *(architect)*.
6. **The run records stock and shortage** *(architect)*. For every point
   that has a supplier, the results hold the stock on hand and the open
   demand (customers and ordering points together) for each period, through
   disco-data-logger. Without the second, a shortage cannot be seen in the
   results.
7. **The same run gives the same result** *(architect, from the owner's
   words of 2026-11-27 in `docs/users.md`)*. Two runs with the same
   scenario, params, partitioning and seed record identical results.

*How the model is written*

8. **State and its transformations are numpy and graphblas; no Python loop
   runs over state elements** (owner). Stock on hand, quantity on order, open
   demand, orders and deliveries are numpy arrays or graphblas vectors over
   stocking points. What flows along the graph is computed with graphblas
   products on the demand and supply maps.
   - A state element is one entry of such an array, vector or map: a point
     or an edge. `for`, comprehensions, `np.vectorize`, `DataFrame.apply` and
     `iterrows` over them all count as loops, in the handlers, in `__init__`
     and in the sampling *(architect)*.
   - A loop whose every step handles a whole vector is allowed: over received
     events, orders served from the order book, target nodes, distinct lead
     times and distinct distributions (owner: "Confirmed, loops over whole
     vectors are fine").
   - The test counts, and does not time: with ten times the points at the
     same locations, and the same events, the model's own code executes
     exactly the same number of Python instructions (`sys.monitoring`)
     *(architect)*.

*What a model author gets*

9. **A script creates the demo scenario** (owner). One documented command
   creates the tables and the scenario `demo` in the database the example's
   `config.toml` names. Running it again replaces that scenario with
   identical data and touches no other scenario. The scenario has three
   levels, customers at every level, and lead times that differ between
   lanes, and within 100 periods it shows at least one shortage that is
   served later. The script is part of the example; disco itself gains no
   way of loading data (`docs/users.md`: "Loading data in a database is
   outside the scope of disco-engine").
10. **No database file is in git, and a test run leaves the checkout
    unchanged** (owner). `my-model.db` is removed, and the file the script
    creates is ignored by git. Tests build their scenarios in a temporary
    directory, with the script's own functions.
11. **The example installs as a normal package** *(architect)*, closing
    carry-over 21. Its wheel contains `model.yml`, and it declares every
    package it imports, `disco-engine` included, with a floor that has the
    `TestRun.initialize()` the example calls.
12. **CI runs the example's tests against its built wheel** *(architect)*,
    on each push and pull request, beside the disco of that checkout. A
    wheel without `model.yml` fails that job.
13. **A README takes a new user from nothing to a result** *(architect)*:
    install, create the scenario, run it, and see stock and open demand per
    location. It says in plain words what the model simulates, what the
    tables hold, and what the model expects of a scenario: at most one
    supplier per point, and at most one point supplied at each other
    echelon and location.
14. **The code reads as an example** *(architect)*. The class docstring
    states what each simproc does, why demand reaches other nodes' supply
    only through the node's own supply simproc, and why state is vectors
    (rule 8). An unknown
    distribution name is an error, not a point without customers. Leftovers
    go: the pickled header, `except: raise`, the error-snapshot wrapper,
    commented-out code and unused branches in `sampling.py`.

## Out of scope

- Any change to `src/disco`. The event and promise mechanics are the owner's
  (decision 0003), and nothing here needs them changed. If the work seems
  to, it stops and escalates.
- The new Node interface (carry-overs 28, 29 and 30: sending by vertex, one
  handler per simproc, routing internals out of `self.data`). The owner
  wants the first worked out together. The example uses the interface as it
  is and moves with it later.
- Lost sales (owner: "Customer waits"), choosing between suppliers, order
  quantities or minimums, capacity, transport resources and costs.
- Today's demo figures (owner: "Small script").
- A run in several partitions or on a server.
- The restructuring's new import paths (requirement 01, a draft). Whichever
  lands second adapts the example's imports.

## How the work is split *(architect)*

One branch, `example-model`: a small requirement on existing patterns. The
corrected logic can only be tested on a scenario the script builds, and
the CI job only proves something once the tests assert something.

Tests, one per rule's main path: rules 1–5 on a small hand-checkable
scenario of a few points, with quantities worked out by hand, including one
shortage; rules 6, 7 and 9 on the script's scenario; rule 8 by the
instruction count it names, shown failing with a loop over points put in.
Rule 11 is proven by rule 12's job: leave `model.yml` out and it fails.

Where it is most likely to go wrong:
- **Timing across the two simprocs.** Orders and demand of a period must be
  counted before that period's shipping. The demand simproc reaches the
  node's supply simproc with an event to itself at the same epoch
  (`self-relations` in `model.yml` allows it).
- **The version floor.** v0.0.8 is not tagged yet, and a checkout's own
  version is a development version, which sorts before its release.
- **Tests that import the source folder instead of the wheel.** Today's
  `conftest.py` puts `src` on the path, which would hide a broken wheel.

## What this changes in `CLAUDE.md`, `ENGINEERING.md` and the user guide

- `examples/my-model/README.md`: new (rule 13). The root `README.md` links
  to it.
- `docs/users.md`: the Experimentor's steps point to the example's README,
  and step 3 to the script.
- `docs/carry-overs.md`: item 21 is deleted.
- `STATUS.md`: this requirement under "In flight"; "Run the example model's
  tests on 3.14" leaves "Waiting on the owner" once CI runs them on 3.14
  and 3.15.
- `ENGINEERING.md` and `CLAUDE.md`: nothing; no contract changes.
