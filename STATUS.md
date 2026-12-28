# Status

This is where the work stands. Specs say *what* (`specs/`); this file says
*where we are*. Keep it short, and move finished detail into git history.

## In flight

| Milestone | Branch | State | Requirement | Notes |
|---|---|---|---|---|
| Adopt the scaffolder template | `scaffold-adoption`, `scaffold-lint-layering` | landed in `staging` (#47, #48), 2026-11-21 | none (owner's direction, 2026-11-21) | `scaffold-lint-layering` fix round 1: no re-review: prescribed and mutation-verified |
| Python 3.14–3.15, dependency upgrades | `py314-deps` | landed in `staging` (#49), 2026-11-21 | none (owner's direction, 2026-11-21) | round 1: scoped re-review, 0 FAIL; round 2 (example only): no re-review: prescribed, diff checked by the architect |
| Wave 1: defects and small fixes (carry-overs 4, 5, 8–14) | `graph-defects` (8, 9, 11, 12, 14), `tooling-fixes` (4, 13), `testrun-params` (10, 5) | landed in `staging`, 2026-11-25: `tooling-fixes` (#52), `testrun-params` (#53), `graph-defects` (#54) | none (owner's priorities, 2026-11-25; D4 answered "A") | `tooling-fixes`: 0 FAIL, round 1 prescribed, no re-review: diff checked by the architect. `testrun-params`: 1 FAIL, round 1, scoped re-review 0 FAIL. `graph-defects`: 3 FAIL, round 1, scoped re-review 2 FAIL, round 2, scoped re-review 0 FAIL. Merged tree of all three: 555 passed, 1 skipped (native Linux, Python 3.14). The reviews found carry-overs 15–22. |
| Dependencies do their own work (decision 0002) | `dependency-fixes` | landed in `staging`, 2026-11-26: process change (#57), `dependency-fixes` (#59) | none (owner's direction, 2026-11-26) | `dependency-fixes`: 0 FAIL; the architect read the production diff and corrected two doc observations before landing. Closed carry-overs 15, 17, 18. Fill 418 → 45 ms (2,000 small frames); cycle check 113 s → 18 ms (100k chain); topology 0.83–1.24 → 0.63–0.72 s. |
| The example model simulates a working supply chain | `example-model` | landed in `staging` (#71), 2026-12-23 | 02 | owner, 2026-12-23: "Let's do requirement 02 now." 2 FAIL, round 1; no re-review: results proven equal and the new test mutation-verified, diff checked by the architect. Closed carry-over 21. |
| Restructuring: remove technical debt (carry-overs 1, 3, 6, 7) | `graph-core-without-database` (01a), `public-interface` (01b), `no-import-cycles` (01c) | requirement approved 2026-12-27 (#72); 01a landed (#73); 01b landed (#74); 01c landed (#75); 01d and 01e to do, after `events-between-workers` | 01 | Five branches, 01a–01e. A small requirement for storing a partitioning follows it (carry-over 31). Owner, 2026-11-25: "The goal is removal of technical debt as a first step towards a first stable release." mypy strict (2) follows it. 01a: 0 FAIL. 01b: 1 FAIL (README), round 2; no re-review: prescribed, diff checked by the architect. 01c: 0 FAIL. |
| Nodes on different workers exchange events (carry-overs 41–43) | `events-between-workers` | landed (#76), for workers of one server; over several servers: `promises-over-grpc`, landed (#77) | none: repair; owner, 2026-12-28: "Fix them now" | Decision 0004: the transports pack and unpack, not the Worker. Review: 1 FAIL (cancel), round 1, scoped re-review 0 FAIL. `promises-over-grpc`: owner, 2026-12-28: "Change it to uint32"; review 0 FAIL; round 1 (versions, documents), no re-review: prescribed, diff checked by the architect. |
| Dependencies at their latest compatible versions (decision 0005) | `latest-versions` | in progress | none; owner, 2026-12-28: "You may decide on versions without my consent." | gRPC and protobuf went first, in #77. |

## Releases

| Version | Date | Contents | Owner verified |
|---|---|---|---|
| (untagged) | 2026-11-21 | #50 merged `staging` into `main`: scaffolder adoption, Python 3.14–3.15. The last tag is v0.0.7 (2026-05-27). | no: macOS wheel job cancelled (run 44929215332) |
| v0.0.8 (not tagged yet) | 2026-11-27 | #56 merged `staging` into `main` (ea2f766): wave 1, decision 0002 and `dependency-fixes`, `GraphData` `default_fill`, macOS-15 and Apple Silicon only. | Build green on Linux, Windows and macOS (run 45963449420); the owner merged. Tag: the owner's. |

v0.0.8 is merged (#56, 2026-11-27) and waits only on the owner's release:
PyPI still has 0.0.7. Its full re-review under decision 0002 (2026-11-26) found 2 FAIL (e):
`_fill_missing` re-implemented pandas' fill, and the cycle check
re-implemented what scipy does (113 s against 18 ms on a 100k-vertex chain).
`dependency-fixes` (#59) fixed both; the owner answered the `default_fill`
question "A": pass it straight to pandas, a per-column mapping allowed. Its
`build.yml` run is the cross-platform check, macOS included (owner,
2026-11-25, D1: "yes").

Since then (2026-11-27): `GraphData` offers `default_fill` (#62; owner:
"default_fill may be included as optional argument in the respective
GraphData methods"). The macOS job never ran since #50: GitHub refused
`macos-14` ("The configuration 'macos-14-arm64-us-default' is not
supported"); #61 moved both workflows to `macos-15`. The job then failed on
the Intel wheel: numba and llvmlite publish no Intel macOS wheels for
Python 3.14, so the owner chose "A": Apple Silicon only (#63). Build run
45963449420 on 8a694ff passed on all three platforms: Linux, Windows and
macOS-15 (cp314 and cp315 arm64 wheels built, the suite ran to 100% with one
skip on each; the project's `-q -q` prints no totals).

## Standing permissions

- Owner, 2026-11-25, for cloud sessions: "Branch permission granted. You are
  free to create and remove your own branches and merge them into staging.
  You may create PRs against main. You may never merge against main
  directly."

## Waiting on the owner

- Your initials reach cloud sessions through the Default environment's
  `GIT_CONFIG_*` variables: they took effect after the container restart on
  2026-11-25 (git reports them with origin "command line"). Keep them; a
  setup script is not needed. Before the restart the session runtime's own
  `GIT_CONFIG_*` values were in place instead, so if a new session refuses
  commits for want of initials, that is the cause.
- Delete the merged remote branches `45-unmasked-label-matrix`,
  `py314-deps`, `scaffold-adoption` and `scaffold-lint-layering` (owner,
  2026-11-25: "delete the branches"). All four are in `main`; the cloud
  session's GitHub proxy refuses ref deletion, so do it on GitHub.
- Release v0.0.8: the architect advises not to tag `ea2f766`, but a later
  commit of `staging`: a run whose nodes exchange events between workers fails
  in 0.0.6, 0.0.7 and `ea2f766`. It advises fixing 47 and 53 first.
- `CLAUDE.md`, Invariants: "a payload is serialized exactly once, in
  `NodeRuntime`; transports never serialize again (Ch 6)" contradicts decision
  0004. Proposed: "event data is packed and unpacked by the transports, once
  each, and never by the Worker (Ch 6, decision 0004)". Your OK is needed.
- `.claude/rules/transport.md` calls `SendPromise` unary in two places; it is
  client-streaming. The implementer left the rule file alone; your OK is
  needed. The text is in the Surfaced decisions of `9dcd399`.
- Carry-over 54: add `--pyi_out=src` to the stub command in `CLAUDE.md`. Your
  OK is needed.
- One sentence in `CLAUDE.md` and in `.claude/rules/graph.md` is wrong: it says
  SQLAlchemy is in `graph.db` and `graph.extract` only, while `graph/schema.py`
  and `graph/labels.py` use it too. Proposed: "nothing `graph.core` imports,
  directly or indirectly, imports SQLAlchemy" (rule 9). Your OK is needed.
- Release v0.0.8: publish a GitHub release with tag `v0.0.8` on `ea2f766`
  (the merge of #56 in `main`). That starts `release-publish.yml`, which
  publishes to PyPI.
- Mask cleanup on PostgreSQL: `graph_vertex_masks.updated_at` must keep
  naive UTC there too (tested on SQLite only).
- Prioritise carry-overs 16, 19, 20, 22–25, 27, 32–40, 44, 45 and 47–55,
  and the open GitHub issues #20, #22 and #23, which are not in the backlog.
- Your OK for one line in `CLAUDE.md` § Commands and a note in the run-tests
  skill: the command that runs the example's tests (requirement 02), which
  `uv run pytest` does not cover. It is in `examples/my-model/README.md`.
- The example model on Windows: not checked (#71). A server run across
  several machines: not checked (one machine with two workers was, on 01b).
- Start Claude Code in the project, accept the workspace-trust dialog, and
  ask it to run `env` and `git push --force`; both must be blocked by
  `guard_shell.py`.
- Upstream bug in the scaffolder template: the `WORD` fix of carry-over 4
  (landed in #52) belongs in `michielmj/scaffolder` too, and so does the
  guard test's helper that clears git config passed through the environment.

## Backlog

Every open problem is in [`docs/carry-overs.md`](docs/carry-overs.md),
numbered, with its priority. Add new items there.
