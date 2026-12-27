"""
The public interface (requirement 01, rule 1): what ``disco`` offers, that it
is loaded on first use, and that the example model uses nothing else.
"""

import ast
import subprocess
import sys
import types
from importlib import import_module
from pathlib import Path

import pytest

import disco
import disco.graph

# Every public name and the module that defines it. A name added here widens the
# interface; none is removed without the owner.
INTERFACE = {
    "AppSettings": "disco.config",
    "Client": "disco.client",
    "ConfigError": "disco.config",
    "DatabaseSettings": "disco.config",
    "DiscoError": "disco.exceptions",
    "DiscoRuntimeError": "disco.exceptions",
    "DiscoTimingError": "disco.simproc",
    "Event": "disco.node",
    "Experiment": "disco.experiments",
    "MetastoreError": "disco.metastore.store",
    "Model": "disco.model",
    "ModelLoadError": "disco.model",
    "ModelOrmError": "disco.model",
    "NoMoreEventsError": "disco.simproc",
    "Node": "disco.node",
    "SessionManager": "disco.database",
    "SimplePartitioner": "disco.partitioner",
    "SpectralClusteringPartitioner": "disco.partitioner",
    "TestRun": "disco.testrun",
    "TestRunError": "disco.testrun",
    "__version__": "disco._version",
    "db_install": "disco.model",
    "get_settings": "disco.config",
    "graph_from_model": "disco.graph_factory",
    "load_model": "disco.model",
}
SCENARIO_FUNCTIONS = {"create_graph_schema", "load_graph_for_scenario", "store_graph"}


def test_disco_offers_exactly_these_names():
    assert sorted(disco.__all__) == sorted(INTERFACE)
    assert set(disco.__all__) <= set(dir(disco))
    for name, module in INTERFACE.items():
        namespace: dict[str, object] = {}
        exec(f"from disco import {name}", namespace)
        if name != "__version__":  # its module is generated, and absent from a bare checkout
            assert namespace[name] is getattr(import_module(module), name), name
    for name in SCENARIO_FUNCTIONS:
        assert callable(getattr(disco.graph, name))


def test_the_type_checker_reads_the_names_that_are_loaded():
    tree = ast.parse(Path(disco.__file__).read_text(encoding="utf-8"))
    [block] = [
        node for node in tree.body if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    ]

    checked = {alias.name: "." + node.module for node in block.body for alias in node.names}

    assert checked == disco._MODULE_OF
    assert set(checked) == set(disco.__all__) - {"__version__"}
    # A __getattr__ the type checker sees would make it accept any name.
    functions = [node for node in [*tree.body, *block.body] if isinstance(node, ast.FunctionDef)]
    assert functions == []


def test_an_unknown_name_is_an_error_and_a_failed_load_is_not_one(monkeypatch):
    with pytest.raises(AttributeError, match="no attribute 'Nod'"):
        _ = disco.Nod

    monkeypatch.delitem(vars(disco), "SessionManager", raising=False)
    monkeypatch.setitem(sys.modules, "disco.database", types.ModuleType("disco.database"))
    with pytest.raises(ImportError, match=r"loading disco\.SessionManager failed"):
        exec("from disco import SessionManager", {})


def test_the_commands_start_without_the_heavy_libraries():
    script = (
        "import sys, disco.__main__, disco.cli.server\n"
        "heavy = {'graphblas', 'scipy', 'sklearn', 'pandas', 'sqlalchemy', 'grpc', 'kazoo'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )

    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "[]"


def outside_the_interface(source: str) -> list[str]:
    """The imports of disco in ``source`` that the public interface does not offer."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if a.name.split(".")[0] == "disco"]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module.split(".")[0] == "disco":
            offered = {"disco": set(INTERFACE), "disco.graph": SCENARIO_FUNCTIONS}.get(node.module, set())
            found += [f"from {node.module} import {a.name}" for a in node.names if a.name not in offered]
    return found


def test_the_example_imports_only_the_public_interface():
    example = Path(__file__).parents[1] / "examples" / "my-model"
    files = [*(example / "src").rglob("*.py"), *(example / "tests").rglob("*.py")]
    assert files

    found = {
        str(file.relative_to(example)): imports
        for file in files
        if (imports := outside_the_interface(file.read_text(encoding="utf-8")))
    }

    assert found == {}
