"""What the modules below the loader need of a loaded model."""

from __future__ import annotations

from typing import Protocol

from .orm import OrmBundle
from .spec import ModelSpec


class Model(Protocol):
    """
    A loaded model: its specification and its tables.

    ``disco.model_loader.Model`` is the class that satisfies it, and adds the Node classes.
    """

    @property
    def spec(self) -> ModelSpec: ...

    @property
    def orm(self) -> OrmBundle: ...
