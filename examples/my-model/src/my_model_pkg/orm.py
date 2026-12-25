"""The model's own tables. One row per stocking point, and one per edge."""

from sqlalchemy import Column, Float, Integer, MetaData, String, Table

metadata = MetaData()

stockingpoint_data = Table(
    "stockingpoint_data",
    metadata,
    Column("scenario_id", String, nullable=False, primary_key=True),
    Column("key", String, nullable=False, primary_key=True),
    Column("echelon", Integer, nullable=False),
    Column("location", String, nullable=False),
    # The inventory position the point orders back up to; empty counts as 0.
    Column("ip_target", Float, nullable=True),
    # Customer demand per period: a continuous scipy distribution with its location
    # and scale. An empty name means the point has no customers.
    Column("dem_dist", String, nullable=True),
    Column("dem_loc", Float, nullable=True),
    Column("dem_scale", Float, nullable=True),
)

# Orders flow along the demand edges: from a point to its supplier.
demand_data = Table(
    "demand_data",
    metadata,
    Column("scenario_id", String, nullable=False, primary_key=True),
    Column("source_key", String, nullable=False, primary_key=True),
    Column("target_key", String, nullable=False, primary_key=True),
)

# Goods flow along the supply edges: from a supplier to the point that ordered.
supply_data = Table(
    "supply_data",
    metadata,
    Column("scenario_id", String, nullable=False, primary_key=True),
    Column("source_key", String, nullable=False, primary_key=True),
    Column("target_key", String, nullable=False, primary_key=True),
    Column("lead_time", Float, nullable=False),
)


def get_metadata() -> MetaData:
    return metadata
