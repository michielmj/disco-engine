"""
disco.model

Model loading and specification utilities.

This subpackage provides:
- Pydantic-based parsing/validation of `model.yml` (ModelSpec)
- The SQLAlchemy tables of a model (the ORM bundle)
- `Model`, the read-only view of a loaded model: its spec and tables

Loading a model is `disco.model_loader`, above this package, because it imports the Node classes.
"""

from __future__ import annotations

from .orm import (
    ModelOrmError,
    ModelOrmLoadError,
    ModelOrmValidationError,
    OrmBundle,
    build_orm_bundle,
    db_install,
    db_validate,
)
from .protocol import Model
from .spec import ModelSpec, NodeTypeSpec

__all__ = [
    "Model",
    "ModelOrmError",
    "ModelOrmLoadError",
    "ModelOrmValidationError",
    "ModelSpec",
    "NodeTypeSpec",
    "OrmBundle",
    "build_orm_bundle",
    "db_install",
    "db_validate",
]
