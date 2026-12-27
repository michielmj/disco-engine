"""
Create the demo scenario: ``python -m my_model_pkg.scenario``, from the folder
that holds ``config.toml``.

The demo is a supply chain in three levels: one global warehouse (G), three
regional ones (R) and three local shops per region (L), each stocking the same
products. Every point sells to customers of its own.

Loading data is not disco's job: this script is part of the example. It writes
the model's tables with pandas and lets disco build the graph from them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete
from sqlalchemy.engine import Engine

from disco import (
    AppSettings,
    Model,
    SessionManager,
    db_install,
    get_settings,
    graph_from_model,
    load_model,
)
from disco.graph import create_graph_schema, store_graph
from my_model_pkg import orm

CONFIG_FILE = Path("config.toml")
SCENARIO_ID = "demo"
NUM_PRODUCTS = 50

# One row per location. The lead time is that of everything it receives from
# its supplying location; G has no supplier.
LOCATIONS = pd.DataFrame(
    [
        ("G", 3, None, np.nan),
        ("R1", 2, "G", 3),
        ("R2", 2, "G", 4),
        ("R3", 2, "G", 5),
        ("L11", 1, "R1", 1),
        ("L12", 1, "R1", 2),
        ("L13", 1, "R1", 3),
        ("L21", 1, "R2", 1),
        ("L22", 1, "R2", 2),
        ("L23", 1, "R2", 3),
        ("L31", 1, "R3", 1),
        ("L32", 1, "R3", 2),
        ("L33", 1, "R3", 3),
    ],
    columns=["location", "echelon", "supplier", "lead_time"],
)


def demo_data(num_products: int = NUM_PRODUCTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the demo's stocking points and supply links, without a scenario id.

    The points hold the columns of ``stockingpoint_data``; a supply link holds
    ``source_key`` (the supplier), ``target_key`` and ``lead_time``.
    """
    rng = np.random.default_rng(2026)  # a fixed seed: every run of the script writes the same data

    products = pd.DataFrame({"product": "P" + pd.Series(np.arange(num_products)).astype(str).str.zfill(3)})
    points = LOCATIONS.merge(products, how="cross")
    points["key"] = points["product"] + "@" + points["location"]
    points["supplier_key"] = points["product"] + "@" + points["supplier"]

    points["dem_dist"] = "norm"
    points["dem_loc"] = rng.uniform(5.0, 20.0, len(points)).round(1)
    points["dem_scale"] = (0.3 * points["dem_loc"]).round(1)

    # A point's target covers, over its lead time and one period, its own demand
    # and that of the points it supplies, plus a little safety stock. It is low
    # enough for shortages to happen now and then.
    covered = points.set_index("key")["dem_loc"]
    for echelon in (1, 2):  # the lowest level first: the level above must cover its total
        level = points[points["echelon"] == echelon]
        from_below = covered.loc[level["key"]].groupby(level["supplier_key"].to_numpy()).sum()
        covered = covered.add(from_below, fill_value=0.0)
    periods = points["lead_time"] + 1  # empty for G, so G gets no target
    demand = covered.loc[points["key"]].to_numpy() * periods
    safety = 0.5 * points["dem_scale"] * np.sqrt(periods)
    points["ip_target"] = (demand + safety).round()

    links = points.dropna(subset=["supplier"])
    links = links[["supplier_key", "key", "lead_time"]]
    links = links.rename(columns={"supplier_key": "source_key", "key": "target_key"})
    columns = ["key", "echelon", "location", "ip_target", "dem_dist", "dem_loc", "dem_scale"]
    return points[columns], links


def create_tables(engine: Engine, model: Model) -> None:
    """Create the model's tables and disco's graph tables, where they are missing."""
    db_install(model.orm, engine)
    create_graph_schema(engine)


def write_scenario(
    session_manager: SessionManager,
    model: Model,
    scenario_id: str,
    points: pd.DataFrame,
    supply: pd.DataFrame,
) -> None:
    """
    Replace one scenario with these points and supply links, and build its graph.

    Orders travel against the goods, so the demand edges are the supply links
    reversed. Other scenarios in the database are not touched.
    """
    demand = supply[["source_key", "target_key"]]
    demand = demand.rename(columns={"source_key": "target_key", "target_key": "source_key"})
    tables = ((orm.stockingpoint_data, points), (orm.demand_data, demand), (orm.supply_data, supply))
    # One transaction: a failure leaves the old rows of all three tables in place.
    with session_manager.session() as session:
        for table, rows in tables:
            session.execute(delete(table).where(table.c.scenario_id == scenario_id))
            rows = rows.assign(scenario_id=scenario_id)
            # pandas writes a missing value as NULL. It takes the column types from the table: from
            # the data alone it types an all-empty numeric column as text, which PostgreSQL refuses.
            types = {column.name: column.type for column in table.columns}
            rows.to_sql(table.name, session.connection(), if_exists="append", index=False, dtype=types)

    graph = graph_from_model(session_manager, scenario_id, model)
    with session_manager.session() as session:
        store_graph(session, graph, replace=True)


def load_settings() -> AppSettings:
    """The settings in ``config.toml``, or stop: never fall back to a default database."""
    # Without a config file disco would use its default database, so check first.
    if not CONFIG_FILE.is_file():
        sys.exit(
            f"No {CONFIG_FILE} in {Path.cwd()}. Run this from the example's folder "
            "(examples/my-model). Nothing was written."
        )
    return get_settings(config_file=CONFIG_FILE)


def main() -> None:
    settings = load_settings()
    session_manager = SessionManager.from_settings(settings.database)
    model = load_model(plugin="my-model")

    create_tables(session_manager.engine, model)
    points, supply = demo_data()
    write_scenario(session_manager, model, SCENARIO_ID, points, supply)
    print(f"Scenario {SCENARIO_ID!r}: {len(points)} stocking points, {len(supply)} supply links.")


if __name__ == "__main__":
    main()
