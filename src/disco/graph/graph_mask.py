from __future__ import annotations

import uuid

import graphblas as gb
from graphblas import Vector


class GraphMask:
    """
    A boolean vertex mask tied to a scenario.

    - Wraps a python-graphblas Vector[BOOL].
    - Holds no database code: `disco.graph.db` persists it, and keeps in
      `_stored` whether this object's rows have been written.
    - Intended to be short-lived (no longer than the associated Graph).
    """

    __slots__ = ("_stored", "mask_id", "scenario_id", "vector")

    def __init__(
        self,
        vector: Vector,
        scenario_id: str,
        mask_id: str | None = None,
    ) -> None:
        if vector.dtype is not gb.dtypes.BOOL:
            raise TypeError(f"GraphMask vector must have BOOL dtype, got {vector.dtype!r}")
        self.vector = vector
        self.scenario_id = scenario_id
        self.mask_id = mask_id or str(uuid.uuid4())
        self._stored: bool = False
