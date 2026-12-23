from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from graphblas import Vector, semiring
from toolbox.orderbook import Orderbook

from disco.node import Event, Node
from my_model_pkg.sampling import get_distributions, sample_demand

# The order book key of a point's own customers. No node has an empty name.
CUSTOMERS = b""


class StockingPoint(Node):
    """
    Stocking points that sell to customers and order back up to a target.

    One instance is many stocking points at once: every vertex the partitioner
    gave it. State is therefore kept in numpy arrays with one entry per point,
    and whatever flows along the graph is a graphblas product with the demand or
    supply map. A Python loop over points would make a large model slow; the
    loops here each handle a whole vector (per event, order or target node).

    Every period has two steps, one per simproc.

    ``demand`` (orders travel to the supplier, within the same period):

    1. sample the demand of the point's own customers;
    2. take in the orders from the points it supplies;
    3. order back up to ``ip_target``;
    4. send itself an event on ``supply``.

    ``supply`` (goods travel to the customer, one lead time later):

    1. add the goods received to stock;
    2. serve open orders from stock, oldest first: ``Orderbook`` keeps the
       shortage open until stock arrives;
    3. ship what was ordered by other nodes, and record stock and shortage.

    The ``demand`` simproc may not send goods to another node: across simprocs a
    node only sends to itself. It reaches the other nodes' ``supply`` through its
    own ``supply`` simproc, which runs after all of the period's orders are in.

    A point without a supplier never runs short: its stock is infinite.
    """

    def __init__(self, params: dict[str, Any]):
        data = self.data.vertex_data(columns=["ip_target", "dem_dist", "dem_loc", "dem_scale"])
        self.ixs = data.index.to_numpy()  # the vertices of this node's points
        num_points = self.ixs.size

        self.demand_map = self.data.simproc("demand").outbound_map()
        self.supply_map = self.data.simproc("supply").outbound_map()

        # A point has a supplier when a supply edge leads to it.
        inbound = self.data.simproc("supply").inbound_map()
        self.has_supplier = inbound.reduce_columnwise().new()[self.ixs].new().to_dense(0.0) > 0

        # One entry per lead time: the lead time, and the points it applies to.
        edges = self.data.simproc("supply").outbound_edge_data(columns=["lead_time"])
        self.lead_times = [
            (lead_time, self.vertex_mask(group.index.get_level_values("target_index")))
            for lead_time, group in edges.groupby("lead_time")
        ]

        self.distributions = get_distributions(data)

        # State, one entry per point.
        self.target = data["ip_target"].astype(float).fillna(0.0).to_numpy()
        self.stock = np.where(self.has_supplier, self.target, np.inf)
        self.on_order = np.zeros(num_points)
        self.open_demand = np.zeros(num_points)  # the total of the order book
        self.orderbook = Orderbook()

        # Results, for the points that can run short.
        self.stock_stream, self.open_demand_stream = (
            self.dlogger.register_stream(
                {"node": self.name, "measure": measure}, epoch_scale=1e-3, value_scale=1e-6
            )
            for measure in ("stock", "open_demand")
        )

    def vertex_mask(self, vertices: pd.Index) -> Vector:
        return Vector.from_coo(vertices.to_numpy(), True, size=self.data.num_vertices)

    def on_events(self, simproc: str, events: Iterable[Event]) -> None:
        if simproc == "demand":
            self.handle_demand(events)
        else:
            self.handle_supply(events)

    # -- the demand simproc ---------------------------------------------------

    def handle_demand(self, events: Iterable[Event]) -> None:
        # Own customers first, then the ordering nodes by name.
        demand = sample_demand(self.rng, self.distributions, self.ixs.size)
        self.add_order(CUSTOMERS, demand)
        for event in sorted(events, key=lambda event: event.sender_node):
            self.add_order(event.sender_node.encode(), event.data[self.ixs].new().to_dense(0.0))

        self.place_orders()
        self.send_event(self.name, "supply", self.epoch, data=None)
        self.wakeup(self.epoch + 1.0)

    def add_order(self, key: bytes, quantities: np.ndarray) -> None:
        self.orderbook.append(key, quantities)
        self.open_demand += quantities

    def place_orders(self) -> None:
        position = self.stock + self.on_order - self.open_demand
        order = np.where(self.has_supplier, np.maximum(self.target - position, 0.0), 0.0)
        self.on_order += order

        # From "quantity per point" to "quantity per supplying point".
        order = Vector.from_coo(self.ixs, order, size=self.data.num_vertices).select(">", 0).new()
        upstream = semiring.plus_times(order @ self.demand_map).new()
        for node, quantities in self.data.by_node(upstream):
            self.send_event(node, "demand", self.epoch, data=quantities)

    # -- the supply simproc ---------------------------------------------------

    def handle_supply(self, events: Iterable[Event]) -> None:
        for event in events:
            if event.sender_simproc == "supply":  # goods; the other event is our own signal
                received = event.data[self.ixs].new().to_dense(0.0)
                self.stock += received
                self.on_order -= received

        # allocate_greedy takes what it serves off self.stock.
        for key, served in self.orderbook.allocate_greedy(self.stock):
            self.open_demand -= served
            if key != CUSTOMERS:
                self.ship(key.decode(), served)

        self.record_results()

    def ship(self, node: str, quantities: np.ndarray) -> None:
        """Send goods, given per supplying point, to the points of ``node``."""
        node_points = self.data.incidence_matrix[self.data.partitioning.node_indices[node], :].new()
        # Keep the supply edges that lead to that node: matrix * vector selects columns.
        to_node = (self.supply_map * node_points).new()
        shipped = Vector.from_coo(self.ixs, quantities, size=self.data.num_vertices)
        delivery = semiring.plus_times(shipped @ to_node).new().select(">", 0).new()

        for lead_time, points in self.lead_times:
            part = delivery.dup(mask=points.S)
            if part.nvals > 0:
                self.send_event(node, "supply", self.epoch + lead_time, data=part)

    def record_results(self) -> None:
        points = self.ixs[self.has_supplier]
        self.dlogger.record(self.stock_stream, self.epoch, points, self.stock[self.has_supplier])
        self.dlogger.record(self.open_demand_stream, self.epoch, points, self.open_demand[self.has_supplier])
