# 0001: The graph-core contract allows indirect imports, until the restructuring

**Status:** superseded, 2026-12-27, by rule 9 of
`specs/requirements/01-restructuring.md`: mask persistence moved to
`disco.graph.db`, and the contract forbids indirect imports again.
Accepted 2026-11-21.

## Context

`.claude/rules/graph.md` says `disco.graph.core` is database-agnostic:
SQLAlchemy belongs in `graph.db` and `graph.extract` only, so the graph can be
built and tested without a database. The import-linter contract written for
it on `scaffold-lint-layering` breaks unless it sets
`allow_indirect_imports = True`, because `graph.core` imports `graph_mask`,
which imports `sqlalchemy` (found by the implementer, confirmed by the
review). `graph_mask` and `schema` already broke the rule before the
contract existed.

With indirect imports allowed, the contract still fails on a direct
`sqlalchemy` import in `graph.core`, but not on one that arrives through
another module.

## Decision

Keep the looser contract now, and fix `graph_mask` later, in the planned
restructuring.

The owner's words: "Keep the looser graph contract; fix graph_mask later"

## Consequences

- `graph.md`'s rule is enforced for direct imports only. A reviewer checks
  new indirect paths from `graph.core` to SQLAlchemy by hand until then.
- The restructuring moves the SQLAlchemy use out of `graph_mask` (and
  `schema`), then removes `allow_indirect_imports` from the contract. That
  removal is the proof it is done.
