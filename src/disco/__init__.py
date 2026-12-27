"""
disco, a distributed simulation core engine.

What Model Developers and Experimentors use is imported from here (``__all__``),
and the scenario functions from ``disco.graph``. Each name is loaded when it is
first used, so that importing disco, and starting its commands, stays light.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

try:
    from ._version import version as __version__  # populated by setuptools-scm
except ModuleNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "AppSettings",
    "Client",
    "ConfigError",
    "DatabaseSettings",
    "DiscoError",
    "DiscoRuntimeError",
    "DiscoTimingError",
    "Event",
    "Experiment",
    "MetastoreError",
    "Model",
    "ModelLoadError",
    "ModelOrmError",
    "NoMoreEventsError",
    "Node",
    "SessionManager",
    "SimplePartitioner",
    "SpectralClusteringPartitioner",
    "TestRun",
    "TestRunError",
    "__version__",
    "db_install",
    "get_settings",
    "graph_from_model",
    "load_model",
]

# The names are written out three times: __all__ above, the imports that the type
# checker reads, and the module that __getattr__ loads each from.
if TYPE_CHECKING:
    from .client import Client
    from .config import AppSettings, ConfigError, DatabaseSettings, get_settings
    from .database import SessionManager
    from .exceptions import DiscoError, DiscoRuntimeError
    from .experiments import Experiment
    from .graph_factory import graph_from_model
    from .metastore.store import MetastoreError
    from .model import Model, ModelLoadError, ModelOrmError, db_install, load_model
    from .node import Event, Node
    from .partitioner import SimplePartitioner, SpectralClusteringPartitioner
    from .simproc import DiscoTimingError, NoMoreEventsError
    from .testrun import TestRun, TestRunError
else:
    # Out of the type checker's sight: with a module __getattr__ it would accept
    # any name imported from disco.
    _MODULE_OF = {
        "AppSettings": ".config",
        "Client": ".client",
        "ConfigError": ".config",
        "DatabaseSettings": ".config",
        "DiscoError": ".exceptions",
        "DiscoRuntimeError": ".exceptions",
        "DiscoTimingError": ".simproc",
        "Event": ".node",
        "Experiment": ".experiments",
        "MetastoreError": ".metastore.store",
        "Model": ".model",
        "ModelLoadError": ".model",
        "ModelOrmError": ".model",
        "NoMoreEventsError": ".simproc",
        "Node": ".node",
        "SessionManager": ".database",
        "SimplePartitioner": ".partitioner",
        "SpectralClusteringPartitioner": ".partitioner",
        "TestRun": ".testrun",
        "TestRunError": ".testrun",
        "db_install": ".model",
        "get_settings": ".config",
        "graph_from_model": ".graph_factory",
        "load_model": ".model",
    }

    def __getattr__(name: str) -> Any:
        if name not in _MODULE_OF:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        try:
            value = getattr(import_module(_MODULE_OF[name], __name__), name)
        except AttributeError as e:
            # As an AttributeError, "from disco import" would report that there is no such name.
            raise ImportError(f"loading {__name__}.{name} failed: {e}") from e
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__})
