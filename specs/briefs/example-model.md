# example-model: the example model simulates a working supply chain

Read `specs/requirements/02-example-model.md` first, in full. The product
owner approved it on 2026-12-23 by merging it (#70). This branch builds all
of it, rules 1–14; there is no other branch for this requirement.

Before designing anything, read `ENGINEERING.md` Ch 8 (model), Ch 10
(SimProc), Ch 11 (NodeRuntime and Node) and Ch 16 (test run),
`docs/users.md`, and decisions 0002 and 0003.

Where this brief and the requirement disagree, the requirement wins. The
brief's statements about the code are only as reliable as the code: check
each one, and record any that proves wrong as a DISCREPANCY.

The example teaches model authors how to write a disco model. Between two
correct solutions, take the one a newcomer reads more easily.

## What this branch builds

Commit in this order, so each step can be reviewed on what came before:

1. **Packaging and CI** (rules 11 and 12). The example installs from its own
   wheel, whatever that wheel was built from, and a CI job runs its tests
   against that wheel on Python 3.14 and 3.15.
2. **The scenario script** (rules 9 and 10). `python -m my_model_pkg.scenario`
   creates the tables and the scenario `demo`; `config.toml` moves to the
   example's root; `my-model.db` leaves git. The tables' distribution
   parameters become two numeric columns (rule 8).
3. **The model** (rules 1–8 and 14).
4. **The README** (rule 13), with the documented run that prints a table per
   location, and the other documents the requirement's last section names.

## Responsibility and cost

- **Whose job it is:**
  - Serving open orders oldest first is disco-toolbox's `Orderbook`: call
    `allocate_greedy`, do not re-implement it.
  - Moving quantities along the graph is graphblas's, sampling is scipy's
    (`rvs` with array `loc` and `scale`), and writing results is
    disco-data-logger's.
  - Creating tables is SQLAlchemy's and disco's (`db_install`,
    `create_graph_schema`); filling the model's own tables is the example's.
  - Epochs, promises and event order are disco's. The model relies on them
    and adds no synchronisation of its own.
- **Upstream guidance read:**
  - setuptools, [Data Files Support](https://setuptools.pypa.io/en/latest/userguide/datafiles.html):
    `include-package-data` picks up files a revision-control plugin tracks;
    `[tool.setuptools.package-data]` needs neither git nor a plugin. Use the
    second. This is why a wheel from a git checkout has `model.yml` today and
    one from an export does not.
  - Python, [`sys.monitoring`](https://docs.python.org/3.14/library/sys.monitoring.html):
    `INSTRUCTION` is a local event, so it can be limited to the model's own
    code.
  - python-graphblas's operations guide does not describe multiplying a
    matrix with a vector element-wise. Observed on 2026.11: `matrix * vector`
    matches the vector to the columns, `vector * matrix` to the rows.
    `GraphData._by_node_vector` uses the first form.
  - disco-data-logger 0.2.0, docstrings: `register_stream` with `record`
    writes each record; `PeriodicStream` reduces to one record per period and
    writes it when a later one comes.
- **Data path:** none of disco's own. `src/disco` does not change.

## Where this is most likely to go wrong

1. **Goods vanish without a trace.** Today every delivery is empty and all
   stock levels still look plausible. Prove rule 1 per supply edge (shipped =
   received + in transit), and show that test failing with the operands of
   today's line 95 put back.
2. **The order of things within a period.** Demand and the orders received
   are counted first, then the point orders, then the supply simproc books
   the period's receipts and ships. The demand simproc reaches the node's own
   supply simproc with an event to itself at the same epoch; sending from
   demand to another node's supply raises `KeyError`. Prove it with a
   scenario worked out by hand: two levels or three, a few points, constant
   demand, and one shortage that a later receipt serves. Check stock, open
   demand and orders period by period against numbers in the test.
3. **Own customers first** (rule 3). `allocate_greedy` serves in the order
   entries were appended, so the node's own demand is appended before the
   period's incoming orders. Prove it with one period in which the stock
   covers only one of the two.
4. **Points with and without a supplier in one node instance.** A node's
   logic must hold for whatever vertices it is given (`docs/users.md`).
   Rule 5 is decided per point, from the supply edges into it.
5. **Python loops over points** (rule 8, the owner's firmest rule). Prove it
   with the instruction count the requirement describes, on two scenarios
   where the second holds exact copies of every point. Show the test failing
   with a loop over points in a handler, and with one in the sampling.
   Before you report, also read your own code for loops hidden in library
   calls (`apply`, `iterrows`, `np.vectorize`, `tolist`): the count does not
   see those.
6. **The script writing where it should not** (rule 9). Without a
   `config.toml`, `get_settings()` falls back to PostgreSQL on `localhost`.
   Prove that a missing file stops the script with a message before it opens
   a database, and that a second run leaves another scenario in the same
   database untouched.
7. **A test that passes on the source folder.** `conftest.py` puts `src` on
   the path today. In the CI job the tests must import the installed wheel.
   Prove it by removing the package-data declaration: with a wheel built from
   an export without `.git`, the tests fail.
8. **The version floor.** A checkout builds as `0.0.8.devN`, which
   `>=0.0.8` rejects and `>=0.0.8.dev0` accepts. Without the full git history
   disco builds as 0.0.0.
9. **The last period.** Rule 6 needs every period, 0 to 99 for a run of 100.
   A node is not told that the run ends, so use a plain stream.

The requirement asks for a small hand-made scenario, and
`.claude/rules/testing.md` says not to build parallel minimal fixtures. The
two agree when the scenario is built with the script's own functions and
other arguments. Do that.

## Constraints

- No change to `src/disco`. If the work seems to need one, stop and escalate:
  the event and promise mechanics are the owner's (decision 0003).
- No new dependency beyond what the example already imports. Declaring
  `disco-engine`, SQLAlchemy and the test tools (`pytest`, `pytest-timeout`,
  in a dependency group) is approved with rule 11. Drop a declared dependency
  the example no longer imports.
- Use the Node interface as it is. Carry-overs 28–30 will change it later.
- Keep `examples/my-model/tests/test_my_model.py` under that name:
  `docs/users.md` points to it as the Experimentor's steps.
- `CLAUDE.md` gets the one line in § Commands that the requirement names, and
  nothing else.
- The main checkout holds the owner's uncommitted edit in
  `examples/my-model/tests/test_my_model.py`. Never touch that checkout.
- Your ports and worktree are in your launch prompt. A read-only review of
  requirement 01 runs in parallel; it edits no code.

## Done when

- Rules 1–10 are each pinned by a test on the rule's main path, shown failing
  with the rule broken. Rules 11 and 12 are proven by the mutation in item 7.
  Rules 13 and 14 are checked by using and reading the result.
- The checks in CLAUDE.md § Commands pass, with the engine's tests on Linux.
  The example's tests pass natively on 3.14 and 3.15 against the installed
  wheel, and the new CI job is green on the pushed branch: read its result
  with `gh`, and give the run's number.
- Somebody has used it, from a fresh clone in a new directory, following only
  the example's README:
  1. install disco and the example as the README says;
  2. create the scenario;
  3. run it, and read the printed table: stock and open demand per location,
     with a shortage that is served later;
  4. create the scenario again, and get the same table from the same run;
  5. run the example's tests, and see `git status` report nothing changed.

  Report what you saw, with the table. Windows is "not checked, for the
  owner".
- The branch is pushed, with a Surfaced decisions commit whose Evidence
  lines give the test counts, each mutation and its result, and what using
  it showed.
