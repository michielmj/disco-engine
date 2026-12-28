# 0005: The architect decides on dependency versions, and keeps them the latest

- **Date:** 2026-12-28
- **Decided by:** product owner
- **Status:** accepted

## Context

`pyproject.toml` declared `grpcio>=1.60` and `protobuf>=4.25`, while the
generated gRPC code needed at least 1.78.1 and 6.31.1. Regenerating it for
carry-over 46 raised that further. The architect asked whether the declared
minimums could follow.

## Decision

The architect chooses the versions of disco's dependencies without asking.
They are the latest ones that work fully on every deployment disco ships to.
The minimum in `pyproject.toml` is one that disco really works with.

The deployments are those that `pyproject.toml` and the workflows build for:
CPython 3.14 and 3.15 on Linux x86_64 (glibc), macOS arm64 and Windows AMD64.
A version counts as compatible when it has a wheel for each of them, is not
withdrawn, and the tests pass with it.

## The owner's words

> You may decide on versions without my consent. Try to keep them on the latest versions that have full compatibility with our target deployments.

## Consequences

- A *new* dependency is still the owner's decision, and so is a version that
  changes what a model author or operator sees (decision 0002) or a file or
  wire format.
- An environment that holds a dependency back, such as one with `protobuf` 6,
  cannot install a new disco next to it.
- An update is an ordinary change with its own evidence: a measured data path
  where the dependency is on one.
- Detection: a test compares the minimums declared for `grpcio` and `protobuf`
  with those the generated code demands.

## What happened that made this necessary

Since the first commit disco could be installed with a `grpcio` that its own
generated code refuses at import (it needed 1.76.0, and 1.78.1 since 0.0.6),
and 0.0.5 to 0.0.7 also with such a `protobuf`. No report of it is known: a
fresh installation takes the newest versions.
