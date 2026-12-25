"""
Run the demo scenario and print stock and open demand per location:
``python -m my_model_pkg.run``, from the folder that holds ``config.toml``.

These are an Experimentor's steps: settings, model, the scenario's graph, a
partitioning, an experiment, a local test run, and the recorded results.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from data_logger import Collector, DataLogger
from sqlalchemy import select

from disco.config import AppSettings
from disco.database import SessionManager
from disco.experiments import Experiment
from disco.graph import load_graph_for_scenario
from disco.model import load_model
from disco.partitioner import SimplePartitioner
from disco.testrun import TestRun
from my_model_pkg import orm
from my_model_pkg.scenario import SCENARIO_ID, load_settings

DURATION = 100  # the periods 0 to 99
RESULTS_DIR = Path("results")


def simulate(
    settings: AppSettings,
    results_dir: Path,
    scenario_id: str = SCENARIO_ID,
    duration: int = DURATION,
    master_seed: int = 0,
) -> pd.DataFrame:
    """
    Run one scenario and return its results: a row per period and stocking point
    with a supplier, with the columns ``epoch``, ``key``, ``location``,
    ``stock`` and ``open_demand``.
    """
    session_manager = SessionManager.from_settings(settings.database)
    model = load_model(plugin="my-model")
    with session_manager.session() as session:
        graph = load_graph_for_scenario(session, scenario_id)

    partitioning = SimplePartitioner(graph, model).partition(1)
    experiment = Experiment(
        duration=duration,
        scenario_id=scenario_id,
        allowed_partitionings=[partitioning.partitioning_id],
    )
    testrun = TestRun(
        experiment=experiment,
        graph=graph,
        settings=settings,
        model=model,
        dlogger=DataLogger(results_dir),
        partitioning=partitioning,
        master_seed=master_seed,
        loglevel="WARNING",
    )
    testrun.initialize()
    testrun.run(duration)  # closes the data logger
    testrun.close()

    points = stocking_points(session_manager, scenario_id)
    results = read_records(results_dir)
    results["key"] = graph.vertices[results.pop("vertex").to_numpy()]
    return results.merge(points, on="key")


def stocking_points(session_manager: SessionManager, scenario_id: str) -> pd.DataFrame:
    table = orm.stockingpoint_data
    query = select(table.c.key, table.c.location).where(table.c.scenario_id == scenario_id)
    with session_manager.session() as session:
        return pd.DataFrame(session.execute(query).all(), columns=["key", "location"])


def read_records(results_dir: Path) -> pd.DataFrame:
    """Turn disco-data-logger's files into one row per epoch and vertex."""
    # The collector decodes the records and adds each stream's "measure" label. It
    # hands them in batches to a writer: anything with write_batch and a schema.
    batches = []
    writer = SimpleNamespace(schema=None, write_batch=batches.append)
    Collector([results_dir]).collect(writer, columns=["measure"])

    # A record holds a vector: give each of its entries a row of its own.
    table = pd.concat([batch.to_pandas() for batch in batches], ignore_index=True)
    table = table.explode(["indices", "values"]).dropna(subset="indices")  # drops empty records
    table = table.astype({"indices": "int64", "values": "float64"}).rename(columns={"indices": "vertex"})
    table["epoch"] = table["epoch"].round(3)
    table = table.pivot(index=["epoch", "vertex"], columns="measure", values="values")
    return table.reset_index().rename_axis(columns=None)


def report(results: pd.DataFrame) -> str:
    """A summary per location, and the periods around the largest shortage."""
    per_period = results.groupby(["location", "epoch"])[["stock", "open_demand"]].sum()
    per_period["short"] = per_period["open_demand"] > 0
    summary = per_period.groupby("location").agg(
        mean_stock=("stock", "mean"),
        final_stock=("stock", "last"),
        max_open_demand=("open_demand", "max"),
        final_open_demand=("open_demand", "last"),
        periods_short=("short", "sum"),
    )

    location, peak = per_period["open_demand"].idxmax()
    around = per_period.loc[location].loc[peak - 3 : peak + 5, ["stock", "open_demand"]]
    return (
        f"Stock and open demand per location, over {results['epoch'].nunique()} periods:\n\n"
        f"{summary.round(0).to_string()}\n\n"
        f"The largest shortage, at {location} in period {peak:.0f}, period by period:\n\n"
        f"{around.round(0).to_string()}"
    )


def main() -> None:
    settings = load_settings()
    RESULTS_DIR.mkdir(exist_ok=True)
    results_dir = Path(tempfile.mkdtemp(prefix="run-", dir=RESULTS_DIR))
    print(report(simulate(settings, results_dir)))
    print(f"\nThe recorded results are in {results_dir}.")


if __name__ == "__main__":
    main()
