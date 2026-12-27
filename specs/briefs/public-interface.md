# public-interface: one documented public interface, used by the example (01b)

Read `specs/requirements/01-restructuring.md` first, in full. The product
owner approved it on 2026-12-27 by merging it (#72). This branch is 01b: rule
1, and the pins of rule 4. `graph-core-without-database` (01a) runs beside it.
01c, 01d and 01e come later. This branch only adds: every old import path
still works when it is done, and `disco.graph` keeps its present `__all__`
until 01d.

Before designing anything, read `docs/users.md`, `ENGINEERING.md` Ch 15
(client), Ch 16 (test run) and Ch 17 (CLI), and decision 0002.

Where this brief and the requirement disagree, the requirement wins. The
brief's statements about the code are only as reliable as the code: check
each one, and record any that proves wrong as a DISCREPANCY.

## What this branch builds

Commit in this order:

1. **The pins of rule 4,** written against the code as it is now, before
   anything else changes: every `config.toml` key, the environment names, and
   the options of `disco`, `disco server` and `disco-server`. The two other
   parts of rule 4, the clean-start upgrade and the release notes, are 01d's.
2. **The interface** (rule 1). `disco/__init__.py` offers the names rule 1
   lists for both roles, and the public exceptions, in `__all__`, each loaded
   when it is first used.
3. **The example uses only the interface** (rule 1). Its source and its tests
   import from `disco` and, for the three scenario functions, `disco.graph`.
   It writes its scenario rows itself, without `df_to_table`, and its test
   that reads `disco.graph.schema.edges` checks the stored graph through
   `load_graph_for_scenario`.
4. **The documents.** `README.md`: the interface by role; the exceptions a
   user can meet, disco's and others'; what users may rely on of the objects
   that public names hand out; what is still to change before the first stable
   release (carry-overs 28–30); the workaround for server runs; and the pandas
   section, which now names `GraphData` and `get_vertex_data` as if users
   import them. `ENGINEERING.md`: a section on the public interface in Ch 1.

## Responsibility and cost

- **Whose job it is:** resolving a name on first use is Python's (a module
  `__getattr__`), so no lazy-import package and no import hook. Writing a data
  frame to a table is pandas's, deleting rows is SQLAlchemy's. What is public
  is disco's.
- **Upstream guidance read:**
  - [PEP 562](https://peps.python.org/pep-0562/): a module's `__getattr__`
    runs only when the normal lookup fails, `from module import name`
    triggers it, and `__dir__` replaces what `dir()` lists.
  - pandas 3.1, [`DataFrame.to_sql`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_sql.html):
    `if_exists="append"` inserts into the existing table, and on a SQLAlchemy
    connection that is already in a transaction the transaction is not
    committed. The page gives no general rule for missing values, so check
    what is stored on the locked version.
- **Data path:** none.

## Where this is most likely to go wrong

1. **The commands become slow.** In a fresh interpreter, importing
   `disco.__main__` and `disco.cli.server` loads none of graphblas, scipy,
   scikit-learn, pandas, SQLAlchemy, grpc and kazoo (rule 1's test). Show it
   failing with one name imported eagerly in `disco/__init__.py`.
2. **An interface that hides typing mistakes.** With a visible module
   `__getattr__`, mypy accepts any name imported from `disco`. The names go in
   a `TYPE_CHECKING` block and `__getattr__` stays out of mypy's sight. Run
   mypy on a scratch file: a misspelled name is an error, and `reveal_type`
   of a class and of a function shows the real type, not `Any`. Put the
   result in the Evidence.
3. **Two lists that drift.** The names appear in `__all__`, in the
   `TYPE_CHECKING` block and in whatever maps a name to its module. A name
   missing from one of them fails a test or mypy. An unknown name still raises
   `AttributeError`, and an error while loading a real one is not turned into
   "no such name".
4. **The example's rows change silently.** The three tables hold the same
   rows as before: missing values are NULL, not NaN or text; each
   column keeps its storage type in SQLite; other scenarios stay untouched; and a failure halfway leaves the old scenario in place. Dump the
   tables of `demo` as `staging` writes them and as your branch does, and
   compare values and SQLite's `typeof`.
5. **A weaker test for the edges.** The test that the script replaces only its
   own scenario must still fail when the script damages another scenario's
   graph edges. Show that mutation.
6. **The check on the example misses a form.** It covers `import disco.x`,
   `from disco.x import y`, `from disco import x` with an unlisted `x`, imports
   inside functions, and any name from `disco.graph` other than the three.
   `disco.graph.__all__` is still the long list, so it can't be the source of
   those three.
7. **The pins break on a new Python instead of on a change.** The layout of
   argparse's help differs between versions, so compare the option names, not
   the text. The settings pin reads no `.env`, `config.toml` or environment of
   the machine it runs on. A key added on purpose is meant to fail the pin:
   rule 4 asks for that, which is why `testing.md`'s advice against
   hard-coded lists does not apply here.
8. **The list of exceptions is a claim about the code.** Rule 1 says these are
   all that a public name can raise, directly or through a parent class. Trace
   it. If one is missing, add its parent-level name and record it; remove
   none.

## Constraints

- No new dependency. No production change outside `src/disco/__init__.py`; if
  you need one, stop and report it.
- No module in `src/disco` imports `disco` itself.
- What the example simulates doesn't change (requirement 02), nor its
  `disco-engine` version floor.
- `df_to_table` stays where it is, with its test: internal, not deleted.
- Leave `CLAUDE.md`, `.importlinter` and `ENGINEERING.md` Ch 7 alone.
  `graph-core-without-database` works in `src/disco/graph/`, `tests/graph/`,
  `.importlinter`, Ch 7 and `docs/`. Stay out of them.
- Your ports and worktree are in your launch prompt.

## Done when

- Each rule above is pinned by a test that fails when the rule is broken,
  shown failing.
- The checks in CLAUDE.md § Commands pass, with tests on Linux, and so do the
  example's own tests (the command is in `examples/my-model/README.md`).
- Somebody has used it:
  1. As a Model Developer and Experimentor: from the example's README alone,
     create the scenario and run it. The printed table is the same as on
     `staging`.
  2. As a newcomer: from `README.md` alone, write a short script that loads
     the model and the scenario and does a `TestRun`, importing only what the
     README names.
  3. As an Operator: `disco --help`, `disco server --help` and
     `disco-server --help`.

  Report what you saw. A run on a real cluster is "not checked, for the
  owner", unless you ran one on your own ports.
- The branch is pushed, with a Surfaced decisions commit whose Evidence
  lines give the test counts, each mutation and its result, the comparison of
  the example's rows, and what using it showed.
