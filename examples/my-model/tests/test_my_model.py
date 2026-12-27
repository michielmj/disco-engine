"""
The example's tests: an Experimentor's run of the model, and the rules it keeps.

Scenarios are built with the script's own functions, in a temporary directory
that also takes the results.
"""

import shutil
import sys
from pathlib import Path
from types import CodeType

import numpy as np
import pandas as pd
import pytest
from my_model_pkg import orm, sampling, scenario
from my_model_pkg.nodes import stockingpoint
from my_model_pkg.run import simulate
from sqlalchemy import select

from disco import AppSettings, DatabaseSettings, SessionManager, load_model
from disco.graph import load_graph_for_scenario

CONFIG_FILE = Path(__file__).parents[1] / "config.toml"


def settings_for(directory: Path) -> AppSettings:
    database = DatabaseSettings(dialect="sqlite", driver="pysqlite", sqlite_path=directory / "test.db")
    return AppSettings(database=database)


def build(directory: Path, points: pd.DataFrame, supply: pd.DataFrame) -> AppSettings:
    """Write a scenario ``demo`` into a new database in ``directory``."""
    settings = settings_for(directory)
    session_manager = SessionManager.from_settings(settings.database)
    model = load_model(plugin="my-model")
    scenario.create_tables(session_manager.engine, model)
    scenario.write_scenario(session_manager, model, "demo", points, supply)
    return settings


# ---------------------------------------------------------------------------
# A scenario small enough to work out by hand
# ---------------------------------------------------------------------------
#
# Product A: a global point supplies regional R, which supplies shops L1 and L2.
# Product B: R has no supplier and supplies L1. So the node at R holds a point
# with a supplier and one without. Demand is constant.


def hand_scenario() -> tuple[pd.DataFrame, pd.DataFrame]:
    points = pd.DataFrame(
        [
            # key, echelon, location, ip_target, demand per period
            ("A@G", 3, "G", np.nan, np.nan),
            ("A@R", 2, "R", 12, 2),
            ("A@L1", 1, "L1", 6, 4),
            ("A@L2", 1, "L2", 2, 1),
            ("B@R", 2, "R", 1, 3),
            ("B@L1", 1, "L1", 2, 1),
        ],
        columns=["key", "echelon", "location", "ip_target", "dem_loc"],
    )
    # A uniform distribution of width zero is a constant.
    points["dem_dist"] = np.where(points["dem_loc"].notna(), "uniform", None)
    points["dem_scale"] = np.where(points["dem_loc"].notna(), 0.0, np.nan)

    supply = pd.DataFrame(
        [("A@G", "A@R", 2.0), ("A@R", "A@L1", 1.0), ("A@R", "A@L2", 2.0), ("B@R", "B@L1", 1.0)],
        columns=["source_key", "target_key", "lead_time"],
    )
    return points, supply


def location_of(node_name: str) -> str:
    return node_name.rsplit("-", 1)[-1]


@pytest.fixture(scope="module")
def hand_run(tmp_path_factory):
    """Run the hand scenario for the periods 0..4, noting every order and shipment."""
    directory = tmp_path_factory.mktemp("hand")
    points, supply = hand_scenario()
    settings = build(directory, points, supply)
    with SessionManager.from_settings(settings.database).session() as session:
        keys = load_graph_for_scenario(session, "demo").vertices  # vertex number -> key
    orders, shipments, receipts = [], [], []
    send_event = stockingpoint.StockingPoint.send_event
    handle_supply = stockingpoint.StockingPoint.handle_supply

    def noting_send_event(node, target_node, target_simproc, epoch, data, headers=None):
        if data is not None:
            vertices, quantities = data.to_coo()
            for key, quantity in zip(keys[vertices], quantities, strict=True):
                if target_simproc == "demand":
                    orders.append((int(epoch), location_of(node.name), key, quantity))
                else:
                    shipments.append((epoch, key, quantity))
        send_event(node, target_node, target_simproc, epoch, data, headers)

    def noting_handle_supply(node, events):
        for event in events:
            if event.data is not None:
                vertices, quantities = event.data.to_coo()
                receipts.extend(
                    (node.epoch, key, q) for key, q in zip(keys[vertices], quantities, strict=True)
                )
        handle_supply(node, events)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stockingpoint.StockingPoint, "send_event", noting_send_event)
        patch.setattr(stockingpoint.StockingPoint, "handle_supply", noting_handle_supply)
        results = simulate(settings, directory / "results", duration=5)

    return (
        results,
        pd.DataFrame(orders, columns=["epoch", "from", "supplier_point", "quantity"]),
        pd.DataFrame(shipments, columns=["arrival", "key", "quantity"]),
        pd.DataFrame(receipts, columns=["epoch", "key", "quantity"]),
    )


def per_period(results: pd.DataFrame, column: str) -> dict[str, list[float]]:
    table = results.pivot(index="epoch", columns="key", values=column)
    return table.round(6).to_dict(orient="list")


def test_stock_and_shortage_period_by_period(hand_run):
    """
    Rules 2, 3, 5 and 6. In period 1 R holds 5 of A: its own customers take 2,
    then L1 (first by name) gets 3 of 4, and L2 nothing. B@R has no supplier, so
    B@L1 always gets what it ordered.

    This pins the order within one period. Demand is constant, so it cannot tell
    which period's orders a receipt serves first: see the test of oldest first.
    """
    results = hand_run[0]

    assert per_period(results, "stock") == {
        "A@R": [5, 0, 0, 0, 0],
        "A@L1": [2, 2, 1, 1, 1],
        "A@L2": [1, 0, 0, 0, 0],
        "B@L1": [1, 1, 1, 1, 1],
    }
    assert per_period(results, "open_demand") == {
        "A@R": [0, 2, 2, 2, 2],
        "A@L1": [0, 0, 0, 0, 0],
        "A@L2": [0, 0, 0, 1, 1],
        "B@L1": [0, 0, 0, 0, 0],
    }


def test_oldest_orders_are_served_first(tmp_path, monkeypatch):
    """
    Rule 3: first come, first served, over periods. R's customers and the shop L
    ask for different amounts in each of three periods, and R runs short. R's
    supplier is two periods away; L has no target, so it orders what is asked.
    """
    points = pd.DataFrame(
        [
            # key, echelon, location, ip_target, and which demand series
            ("A@G", 3, "G", np.nan, np.nan),
            ("A@R", 2, "R", 3, 0),
            ("A@L", 1, "L", np.nan, 1),
        ],
        columns=["key", "echelon", "location", "ip_target", "dem_loc"],
    )
    points["dem_dist"] = np.where(points["dem_loc"].notna(), "uniform", None)
    points["dem_scale"] = 0.0
    supply = pd.DataFrame(
        [("A@G", "A@R", 2.0), ("A@R", "A@L", 1.0)], columns=["source_key", "target_key", "lead_time"]
    )
    # In place of sampling, a fixed series per period; a point's location picks its series.
    series = {0: iter([2, 5, 1, 0, 0, 0]), 1: iter([6, 3, 4, 0, 0, 0])}

    def fixed_demand(rng, distributions, num_points):
        demand = np.zeros(num_points)
        for _, positions, loc, _ in distributions:
            demand[positions] = next(series[loc[0]])  # one such point per node here
        return demand

    monkeypatch.setattr(stockingpoint, "sample_demand", fixed_demand)

    results = simulate(build(tmp_path, points, supply), tmp_path / "results", duration=6)

    # Period 2 brings R 8: the 5 L still misses from period 0, then 3 of the 5
    # its own customers asked in period 1. What was asked in period 2 waits.
    assert per_period(results, "open_demand") == {
        "A@R": [5, 13, 10, 2, 0, 0],
        "A@L": [6, 8, 12, 7, 2, 0],
    }
    assert per_period(results, "stock") == {"A@R": [0, 0, 0, 0, 3, 3], "A@L": [0, 0, 0, 0, 0, 0]}


def test_points_order_up_to_their_target(hand_run):
    """Rule 4: ip_target minus stock plus on order minus open demand, every period."""
    orders = hand_run[1]

    table = orders.pivot(index="epoch", columns=["from", "supplier_point"], values="quantity")
    assert table.fillna(0).round(6).to_dict(orient="list") == {
        ("R", "A@G"): [7, 7, 7, 7, 7],
        ("L1", "A@R"): [4, 4, 4, 4, 4],
        ("L2", "A@R"): [1, 1, 1, 1, 1],
        ("L1", "B@R"): [1, 1, 1, 1, 1],
    }


def test_goods_shipped_are_received_or_in_transit(hand_run):
    """Rule 1, per supply edge and per point with a supplier."""
    results, _, shipments, receipts = hand_run

    # What left the supplier's stock in the periods 0..4, worked out by hand.
    shipped = {"A@R": 35, "A@L1": 19, "A@L2": 4, "B@L1": 5}
    received = receipts.groupby("key")["quantity"].sum()
    in_transit = shipments[shipments["arrival"] >= 5].groupby("key")["quantity"].sum()
    assert received.to_dict() == {"A@R": 21, "A@L1": 15, "A@L2": 2, "B@L1": 4}
    assert received.add(in_transit, fill_value=0).to_dict() == shipped

    # A shipment arrives one lead time after it leaves; these are the arrivals at L2.
    assert receipts[receipts["key"] == "A@L2"]["epoch"].tolist() == [2, 4]

    # starting stock + receipts = final stock + shipped to customers and points
    start = pd.Series({"A@R": 12, "A@L1": 6, "A@L2": 2, "B@L1": 2})
    final = results[results["epoch"] == 4].set_index("key")["stock"]
    customers = pd.Series({"A@R": 2 * 5, "A@L1": 4 * 5, "A@L2": 1 * 5 - 1, "B@L1": 1 * 5})
    to_points = pd.Series({"A@R": shipped["A@L1"] + shipped["A@L2"]}).reindex(start.index, fill_value=0)
    assert (start + received - final - customers - to_points).abs().max() < 1e-6


def test_sampled_demand_is_never_negative():
    """Rule 2."""
    data = pd.DataFrame(
        {"dem_dist": ["uniform", None], "dem_loc": [-5.0, np.nan], "dem_scale": [0.0, np.nan]}
    )

    demand = sampling.sample_demand(np.random.default_rng(0), sampling.get_distributions(data), 1)

    assert demand.tolist() == [0.0]


# ---------------------------------------------------------------------------
# Rule 8: no Python loop over points
# ---------------------------------------------------------------------------


def code_objects(module) -> set[CodeType]:
    """Every code object of a module: functions, methods and what is nested in them."""
    namespaces = [vars(module)] + [vars(c) for c in vars(module).values() if isinstance(c, type)]
    todo = [
        value.__code__
        for namespace in namespaces
        for value in namespace.values()
        if getattr(value, "__module__", None) == module.__name__ and hasattr(value, "__code__")
    ]
    found = set()
    while todo:
        code = todo.pop()
        found.add(code)
        todo += [constant for constant in code.co_consts if isinstance(constant, CodeType)]
    return found


def count_model_instructions(run) -> int:
    monitoring = sys.monitoring
    tool = monitoring.PROFILER_ID
    codes = code_objects(stockingpoint) | code_objects(sampling)
    count = 0

    def on_instruction(code, offset):
        nonlocal count
        count += 1

    monitoring.use_tool_id(tool, "count")
    try:
        monitoring.register_callback(tool, monitoring.events.INSTRUCTION, on_instruction)
        for code in codes:
            monitoring.set_local_events(tool, code, monitoring.events.INSTRUCTION)
        run()
    finally:
        for code in codes:
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.INSTRUCTION, None)
        monitoring.free_tool_id(tool)
    return count


def count_a_run(directory: Path, points: pd.DataFrame, supply: pd.DataFrame) -> tuple[int, int]:
    """Build and run a scenario; return the model's instruction count and the result rows."""
    directory.mkdir()
    settings = build(directory, points, supply)
    results = []
    count = count_model_instructions(
        lambda: results.append(simulate(settings, directory / "results", duration=5))
    )
    assert results[0]["open_demand"].max() > 0  # the run includes a shortage
    return count, len(results[0])


def test_work_in_python_does_not_grow_with_the_number_of_points(tmp_path):
    points, supply = hand_scenario()
    # Ten exact copies of every point and link, at the same locations.
    copies = pd.DataFrame({"copy": "#" + pd.Series(np.arange(10)).astype(str)})
    many_points = points.merge(copies, how="cross")
    many_points["key"] += many_points.pop("copy")
    many_supply = supply.merge(copies, how="cross")
    many_supply["source_key"] += many_supply["copy"]
    many_supply["target_key"] += many_supply.pop("copy")

    one, one_rows = count_a_run(tmp_path / "one", points, supply)
    ten, ten_rows = count_a_run(tmp_path / "ten", many_points, many_supply)

    assert ten_rows == 10 * one_rows
    assert one > 0
    assert ten == one


# ---------------------------------------------------------------------------
# The demo scenario
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    directory = tmp_path_factory.mktemp("demo")
    settings = build(directory, *scenario.demo_data())
    return directory, settings, simulate(settings, directory / "first")


def test_every_supplied_point_is_recorded_in_every_period(demo):
    """Rule 6."""
    results = demo[2]
    supply = scenario.demo_data()[1]

    assert sorted(results["key"].unique()) == sorted(supply["target_key"])
    assert len(results) == len(supply) * 100
    assert sorted(results["epoch"].unique()) == list(range(100))
    assert results[["stock", "open_demand"]].notna().all().all()
    # The demo has a shortage that is served later.
    short = results.groupby("epoch")["open_demand"].sum()
    assert short.max() > 0 and short.iloc[-1] < short.max()


def test_the_same_run_gives_the_same_result(demo):
    """Rule 7."""
    directory, settings, first = demo

    second = simulate(settings, directory / "second")

    columns = ["epoch", "key"]
    pd.testing.assert_frame_equal(
        first.sort_values(columns, ignore_index=True),
        second.sort_values(columns, ignore_index=True),
        check_exact=True,
    )


# ---------------------------------------------------------------------------
# Rule 9: the script
# ---------------------------------------------------------------------------


def scenario_rows(session_manager: SessionManager, scenario_id: str) -> list[pd.DataFrame]:
    tables = (orm.stockingpoint_data, orm.demand_data, orm.supply_data)
    with session_manager.session() as session:
        frames = [
            pd.DataFrame(session.execute(select(t).where(t.c.scenario_id == scenario_id)).all())
            for t in tables
        ]
        graph = load_graph_for_scenario(session, scenario_id)
    # The stored graph's edges, per layer, by vertex key.
    for layer in range(len(graph.layers)):
        sources, targets, weights = graph.get_matrix(layer).to_coo()
        frames.append(
            pd.DataFrame(
                {"source": graph.vertices[sources], "target": graph.vertices[targets], "weight": weights}
            )
        )
    return [frame.sort_values(list(frame.columns), ignore_index=True) for frame in frames]


def test_the_script_replaces_its_own_scenario_only(tmp_path, monkeypatch):
    shutil.copy(CONFIG_FILE, tmp_path)
    monkeypatch.chdir(tmp_path)
    scenario.main()
    session_manager = SessionManager.from_settings(scenario.load_settings().database)
    scenario.write_scenario(session_manager, load_model(plugin="my-model"), "other", *hand_scenario())
    before = {name: scenario_rows(session_manager, name) for name in ("demo", "other")}

    scenario.main()

    for name, frames in before.items():
        for old, new in zip(frames, scenario_rows(session_manager, name), strict=True):
            pd.testing.assert_frame_equal(old, new)


def test_a_write_that_fails_keeps_the_scenario(tmp_path):
    settings = build(tmp_path, *hand_scenario())
    session_manager = SessionManager.from_settings(settings.database)
    before = scenario_rows(session_manager, "demo")
    points, supply = hand_scenario()
    points["ip_target"] += 1
    supply["lead_time"] = np.nan  # refused by the third table, after the first two are written

    with pytest.raises(pd.errors.DatabaseError, match="NOT NULL"):
        scenario.write_scenario(session_manager, load_model(plugin="my-model"), "demo", points, supply)

    for old, new in zip(before, scenario_rows(session_manager, "demo"), strict=True):
        pd.testing.assert_frame_equal(old, new)


def test_the_script_stops_without_a_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Disco's default database must not be opened, so make opening one fail loudly.
    monkeypatch.setattr(SessionManager, "from_settings", lambda settings: pytest.fail("opened a database"))

    with pytest.raises(SystemExit, match=r"config\.toml"):
        scenario.main()

    assert list(tmp_path.iterdir()) == []
