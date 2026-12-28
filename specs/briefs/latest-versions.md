# latest-versions: every dependency at its latest compatible version

There is no requirement document: this carries out decision 0005 (read it
first). `grpcio`, `grpcio-tools` and `protobuf` have already moved (#77).

## What this branch builds

1. `uv.lock` holds the latest version of every package, direct and indirect,
   that works on disco's target deployments. On 2026-12-28
   `uv lock --upgrade --dry-run` listed 32 updates.
2. The minimums in `pyproject.toml` are versions disco really works with.
   Raise one where a test, an import or the code shows that it is too low, and
   say which and why. Don't raise the others: a minimum shuts out users.
3. What the new linters and type checker report is fixed in the code. No rule
   is loosened, and no `ignore` is added without its reason.

## Responsibility and cost

- **Whose job it is:** the dependencies'. A changed behaviour is met by its
  documented migration, never by a shim (decision 0002).
- **Wheels:** checked on PyPI for pandas, pyarrow, scikit-learn, SQLAlchemy,
  suitesparse-graphblas, pyyaml, pydantic-settings, psycopg-binary, numpy,
  scipy, the linters and coverage: each has one for CPython 3.14 and 3.15 on
  Linux x86_64, macOS arm64 and Windows AMD64, and none is withdrawn.
- **Upstream guidance read** (titles only, or partly, where it says so):
  - [scikit-learn 1.10](https://scikit-learn.org/stable/whats_new/v1.10.html),
    partly: k-means++ may choose other clusters for `float32` data with a
    fixed seed; `float64` is unchanged up to rounding.
  - [pyarrow 27](https://arrow.apache.org/release/27.0.0.html), titles: Parquet
    files are written with V2 data pages by default; APIs deprecated before
    15.0.0 are gone.
  - [pandas 3.1.2](https://pandas.pydata.org/docs/whatsnew/v3.1.2.html):
    `Series.sort_values` keeps `object` strings as `object`.
  - [SQLAlchemy 2.1.10](https://docs.sqlalchemy.org/en/21/changelog/changelog_21.html):
    `PropComparator.and_()` in a loader option no longer reaches deeper
    levels; ORM `update()` and `delete()` keep objects in the session right.
  - [SuiteSparse:GraphBLAS 10.5.3](https://github.com/DrTimothyAldenDavis/GraphBLAS/releases):
    one crash fixed.
- **Data path:** yes: graph extraction (pandas, SQLAlchemy, GraphBLAS),
  partitioning (scikit-learn) and a local run. Measure each with the versions
  on staging and with the new ones, alternated and repeated, about a minute
  each. Give the numbers and their spread. A slowdown beyond the spread is
  escalated, with the package that causes it.

## Where this is most likely to go wrong

1. **The partitioner divides a model differently.** Compare what
   `SpectralClusteringPartitioner` and the other partitioners return for the
   same graphs and seeds, before and after: the example's graph and a few
   others. The random streams depend on the division, so a difference changes
   what a model author sees: escalate it, and hold scikit-learn back.
2. **The record files.** Does disco-data-logger write Parquet through pyarrow,
   and do its files now have V2 data pages? A changed file format is
   escalated: hold pyarrow back and say what it means for a reader. Files
   written before must still be read.
3. **The results of a run.** The example, with a fixed seed and in one
   partition, gives exactly the same records before and after.
4. **The Linux wheels on x86_64.** `test_linux.sh` runs on arm64 on this
   machine; CI covers x86_64. Say so in the evidence.

A package that has to be held back is held by a limit in `pyproject.toml` with
its reason beside it, and gets a carry-over. The others go on.

## Constraints

- No new direct dependency. No file in `.claude/rules/mechanics.md` changes
  (decision 0003), and no message or file format changes.
- Generated files stay generated.
- The workflows and their actions are not part of this.

## Done when

- The checks in CLAUDE.md § Commands pass with the new lock, with tests on
  Linux and on macOS.
- Somebody has used it, from a fresh environment: the example is installed,
  its scenario created and run locally, and run on two workers of one
  `disco-server` with a real ZooKeeper on your ports, to `FINISHED`.
- What cannot be run here is recorded as "not checked, for the owner".
- The branch is pushed, with a Surfaced decisions commit whose Evidence lines
  give the test counts, the comparisons of 1 to 3 and the measurements.
