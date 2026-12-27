"""
disco, a distributed simulation core engine.

What Model Developers and Experimentors use is imported from here (``__all__``),
and the scenario functions from ``disco.graph``. Each name is loaded when it is
first used, so that importing disco, and starting its commands, stays light.
"""

from importlib import import_module
from typing import Any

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

# The names are written out three times: __all__ above, the module that __getattr__
# loads each from, and the imports in __init__.pyi, which is what type checkers
# read instead of this file.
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
    "Model": ".model_loader",
    "ModelLoadError": ".model_loader",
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
    "load_model": ".model_loader",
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
