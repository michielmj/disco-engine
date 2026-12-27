# graph-core-without-database: the graph core reaches no database code (01a)

Read `specs/requirements/01-restructuring.md` first, in full. The product
owner approved it on 2026-12-27 by merging it (#72). This branch is 01a: rule
9, with rules 5 and 11. `public-interface` (01b) runs beside it. 01c, 01d and
01e come later: cutting the cycles, moving to `disco._internal` and rewriting
the contracts are theirs, not yours.

Before designing anything, read `ENGINEERING.md` Ch 7, decision 0001 and
`.claude/rules/graph.md`.

Where this brief and the requirement disagree, the requirement wins. The
brief's statements about the code are only as reliable as the code: check
each one, and record any that proves wrong as a DISCREPANCY.

## What this branch builds

1. **`GraphMask` without a database** (rule 9). `graph/graph_mask.py` keeps
   the mask itself: the checked BOOL vector, the scenario id and the mask id.
   Everything that takes a `Session` leaves it (`ensure_persisted`, `delete`,
   `cleanup_old`, `exists_in_db`, `load_indices` and their helpers), and so
   does its SQLAlchemy import, also under `TYPE_CHECKING`.
2. **Mask persistence in `disco.graph.db`** (rule 9). It goes there, and not
   into a new module, because `CLAUDE.md` names `graph.db` and `graph.extract`
   as the places for SQLAlchemy. `graph.extract` calls it there.
3. **The contract is direct** (rules 9 and 11). In `.importlinter`,
   `graph-core-is-database-agnostic` loses `allow_indirect_imports = True`,
   and the comment above it that explains the exception. It passes. No other
   contract changes.
4. **The documents.** `ENGINEERING.md` Ch 7 (the introduction, 7.2.5, 7.3.3
   and wherever else it says that `GraphMask` persists itself), decision 0001
   marked superseded, and carry-over 3 deleted.

## Responsibility and cost

- **Whose job it is:** executing the statements is SQLAlchemy's, the mask
  vector is graphblas's. Deciding when a mask is written and when it is only
  touched is disco's, and stays as it is.
- **Upstream guidance read:** import-linter,
  [forbidden contracts](https://import-linter.readthedocs.io/en/stable/contract_types/forbidden/):
  indirect imports are checked unless `allow_indirect_imports` is set. The
  page doesn't say whether imports under `TYPE_CHECKING` count, so check that
  rather than assume it.
- **Data path:** yes, by location: six extraction functions in
  `graph/extract.py` persist the mask before they query. This branch moves
  code and changes no statement, so instead of a benchmark, show that the SQL
  statements of one masked extraction, called twice, are the same in number
  and text before and after. Any difference is a finding: stop and report it.

## Where this is most likely to go wrong

1. **A mask that forgets it was stored.** The first use writes the rows, each
   later use only updates `updated_at`, and deleting a mask that was never
   stored does nothing. That memory is per mask object (`_stored`) and must
   survive the split. If it is lost, every extraction deletes and rewrites all
   rows and all results still look right. Prove it with a test on the
   statements or the rows, not on the flag.
2. **Naive UTC.** Every write stamps `updated_at` through one function,
   because a timezone-aware value makes the cleanup delete live masks (7.2.5).
   `tests/graph/test_graph_mask.py` records those stamps by patching
   `graph_mask._utcnow`. After the move it must patch the function the new
   code really calls. Its `len(stamped) >= 3` is what notices a patch that
   misses, so keep it.
3. **A contract that passes for the wrong reason.** Show it failing twice:
   with a SQLAlchemy import put back in `graph_mask.py`, and with one in
   `disco/helpers/gb.py`, which the core also imports.
4. **Proving it at run time cannot work.** `import disco.graph.core` runs
   `disco/graph/__init__.py`, which loads `db` and `extract`, so SQLAlchemy is
   in `sys.modules` whatever you do. The contract on the import graph is the
   proof. Don't make `disco.graph` lazy for it.
5. **More than a move.** `load_indices` annotates `scenario_id` as `int`,
   `graph/labels.py` is used by nothing, and `graph/db.py` calls the
   deprecated `datetime.utcnow()` (carry-over 16). Leave all three alone:
   rule 5. The architect has put the unused module in the backlog.

## Constraints

- No new dependency, no loosened contract, lint rule or mypy setting.
- Tests change only where they call mask persistence at its new place, or
  import it. A changed assertion is a finding (rule 5).
- `GraphMask` stays exported from `disco.graph`; its exports change on 01d.
- Leave `CLAUDE.md` and `.claude/rules/graph.md` as they are. Both say that
  SQLAlchemy is in `graph.db` and `graph.extract` only, while `graph/schema.py`
  and `graph/labels.py` use it too. The architect brings that to the owner.
- `public-interface` works in `src/disco/__init__.py`, `examples/`,
  `README.md`, new test files and `ENGINEERING.md` Ch 1. Stay out of them.
- Your ports and worktree are in your launch prompt.

## Done when

- Each rule above is pinned by a test or contract that fails when the rule is
  broken, shown failing.
- The checks in CLAUDE.md § Commands pass, with tests on Linux.
- Somebody has used it: create the example's scenario and run the example as
  `examples/my-model/README.md` describes, before and after the change, and
  compare the printed tables. They are the same.
- The branch is pushed, with a Surfaced decisions commit whose Evidence
  lines give the test counts, each mutation and its result, the statement
  comparison, and what using it showed.
