# src/disco/graph/db.py
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import graphblas as gb
import numpy as np
from sqlalchemy import delete, insert, literal, select, update
from sqlalchemy.orm import Session

from .core import Graph
from .graph_mask import GraphMask
from .schema import (
    edges,
    labels,
    scenarios,
    vertex_labels,
    vertex_masks,
    vertices,
)

# ---------------------------------------------------------------------------
# Vertex masks: GraphMask <-> graph_vertex_masks
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    """
    The current UTC time as a naive datetime: the `updated_at` column is a naive
    `DateTime` holding UTC, and rows already stored stay valid.
    """
    return datetime.now(UTC).replace(tzinfo=None)


def ensure_mask_persisted(session: Session, mask: GraphMask) -> None:
    """
    Ensure the mask is present in graph_vertex_masks.

    - If it's not stored yet:
        - Write (scenario_id, mask_id, vertex_index, updated_at) rows.
    - If it is stored:
        - Only bump updated_at via an UPDATE.
    """
    if not mask._stored:
        _write_mask(session, mask)
        mask._stored = True
    else:
        _touch_mask(session, mask)


def delete_mask(session: Session, mask: GraphMask) -> None:
    """
    Remove this mask from the database (if it was stored).
    """
    if not mask._stored:
        return
    session.execute(
        delete(vertex_masks).where(
            vertex_masks.c.scenario_id == mask.scenario_id,
            vertex_masks.c.mask_id == mask.mask_id,
        )
    )
    mask._stored = False


def cleanup_old_masks(session: Session, max_age_minutes: int = 60) -> None:
    """
    Remove all masks whose updated_at is older than the configured age.
    """
    cutoff = _utcnow() - timedelta(minutes=max_age_minutes)
    session.execute(delete(vertex_masks).where(vertex_masks.c.updated_at < cutoff))


def _write_mask(session: Session, mask: GraphMask) -> None:
    """
    Write the full contents of this mask into graph_vertex_masks.

    Strategy:
    - DELETE any existing rows for (scenario_id, mask_id).
    - INSERT one row per *True* vertex index.
    """
    indices, values = mask.vector.to_coo()
    now = _utcnow()

    session.execute(
        delete(vertex_masks).where(
            vertex_masks.c.scenario_id == mask.scenario_id,
            vertex_masks.c.mask_id == mask.mask_id,
        )
    )

    rows = [
        {
            "scenario_id": mask.scenario_id,
            "mask_id": mask.mask_id,
            "vertex_index": int(idx),
            "updated_at": now,
        }
        for idx, val in zip(indices, values, strict=False)
        if bool(val)
    ]

    if rows:
        session.execute(insert(vertex_masks), rows)


def _touch_mask(session: Session, mask: GraphMask) -> None:
    """
    Bump updated_at for all rows of this mask to mark recent use.
    """
    now = _utcnow()
    session.execute(
        update(vertex_masks)
        .where(
            vertex_masks.c.scenario_id == mask.scenario_id,
            vertex_masks.c.mask_id == mask.mask_id,
        )
        .values(updated_at=now)
    )


def mask_exists_in_db(session: Session, mask: GraphMask) -> bool:
    """
    Optional helper: check if this mask currently has any rows in DB.
    """
    result = session.execute(
        select(vertex_masks.c.mask_id)
        .where(
            vertex_masks.c.scenario_id == mask.scenario_id,
            vertex_masks.c.mask_id == mask.mask_id,
        )
        .limit(1)
    ).scalar_one_or_none()
    return result is not None


def load_mask_indices(
    session: Session,
    scenario_id: int,
    mask_id: str,
) -> list[int]:
    """
    Utility to fetch vertex indices for a persisted mask.
    """
    result = session.execute(
        select(vertex_masks.c.vertex_index).where(
            vertex_masks.c.scenario_id == scenario_id,
            vertex_masks.c.mask_id == mask_id,
        )
    )
    return [int(row[0]) for row in result]


def delete_scenario(session: Session, scenario_id: str) -> None:
    """
    Delete a scenario and all associated graph data from the database.

    This removes, in order:

      - graph_vertex_masks
      - graph_vertex_labels
      - graph_edges
      - graph_labels
      - graph_vertices
      - graph_scenarios

    for the given scenario_id.

    Transaction boundaries (commit/rollback) are handled by the caller's
    session management (e.g. SessionManager).
    """
    sid = str(scenario_id)

    # Children that depend on vertices / labels / scenarios
    session.execute(delete(vertex_masks).where(vertex_masks.c.scenario_id == sid))
    session.execute(delete(vertex_labels).where(vertex_labels.c.scenario_id == sid))
    session.execute(delete(edges).where(edges.c.scenario_id == sid))
    session.execute(delete(labels).where(labels.c.scenario_id == sid))
    session.execute(delete(vertices).where(vertices.c.scenario_id == sid))

    # Finally remove the scenario itself
    session.execute(delete(scenarios).where(scenarios.c.scenario_id == sid))


# ---------------------------------------------------------------------------
# Store Graph -> DB (scenario + vertices + edges + labels)
# ---------------------------------------------------------------------------


def _store_vertices_for_scenario(
    session: Session,
    scenario_id: str,
    vertex_keys: np.ndarray,
    vertex_weight: np.ndarray,
    *,
    chunk_size: int = 10_000,
) -> None:
    """
    Insert vertex rows for a scenario into graph_vertices.

    vertex_keys is a 1D array where position i holds the key for vertex i.
    vertex_weight is a float64 array of the same length; all-ones weights are
    stored as NULL to save space.
    """
    keys_arr = np.asarray(vertex_keys)
    if keys_arr.ndim != 1:
        raise ValueError("vertices must be a 1D array of keys")

    num_vertices_count = int(keys_arr.shape[0])
    if num_vertices_count == 0:
        return

    all_ones = np.all(vertex_weight == 1.0)

    for start in range(0, num_vertices_count, chunk_size):
        end = min(start + chunk_size, num_vertices_count)
        rows = [
            {
                "scenario_id": scenario_id,
                "index": int(i),
                "key": str(keys_arr[i]),
                "weight": None if all_ones else float(vertex_weight[i]),
            }
            for i in range(start, end)
        ]
        session.execute(insert(vertices), rows)


def _store_edges_for_scenario(session: Session, graph: Graph) -> None:
    """
    Persist the Graph's structural edges into graph_edges for its scenario.

    - Removes any existing edges for the scenario.
    - Writes rows per layer using Matrix.to_coo().
    """
    scenario_id = graph.scenario_id

    # Remove previous edges for this scenario
    session.execute(delete(edges).where(edges.c.scenario_id == literal(scenario_id)))

    # Insert new edges per layer
    for layer_idx, mat in enumerate(graph.layers):
        rows, cols, vals = mat.to_coo()
        if len(rows) == 0:
            continue

        rows_to_insert = [
            {
                "scenario_id": scenario_id,
                "layer_idx": int(layer_idx),
                "source_idx": int(r),
                "target_idx": int(c),
                "weight": float(v),
            }
            for r, c, v in zip(rows, cols, vals, strict=False)
        ]
        session.execute(insert(edges), rows_to_insert)


def _store_labels_for_scenario(session: Session, graph: Graph) -> None:
    """
    Persist the Graph's label structure into graph_labels and graph_vertex_labels.

    Strategy:
      - If the Graph has no labels (label_matrix is None), do nothing.
      - Otherwise:
          * Delete existing vertex_labels and labels for this scenario.
          * Insert labels based on Graph.label_meta (per label index).
          * Insert vertex_labels based on Graph.label_matrix.to_coo().
    """
    label_matrix = graph.label_matrix_masked
    if label_matrix is None or graph.num_labels == 0:
        # Nothing to store
        return

    scenario_id = graph.scenario_id

    # Clear existing labels and assignments for this scenario
    session.execute(delete(vertex_labels).where(vertex_labels.c.scenario_id == literal(scenario_id)))
    session.execute(delete(labels).where(labels.c.scenario_id == literal(scenario_id)))

    # Insert labels from Graph.label_meta; ensure we have metadata for each index
    label_meta = graph.label_meta  # mapping index -> (type, value)
    label_index_to_db_id: dict[int, int] = {}

    for lbl_idx in range(graph.num_labels):
        if lbl_idx not in label_meta:
            raise ValueError(f"Graph.label_meta missing entry for label index {lbl_idx}")
        label_type, label_value = label_meta[lbl_idx]
        result = session.execute(
            insert(labels)
            .values(
                scenario_id=scenario_id,
                type=label_type,
                value=label_value,
            )
            .returning(labels.c.id)
        )
        label_index_to_db_id[lbl_idx] = int(result.scalar_one())

    # Insert vertex_labels based on the boolean label_matrix
    rows, cols, vals = label_matrix.to_coo()
    if len(rows) == 0:
        return

    assignments = []
    for v_idx, lbl_idx, val in zip(rows, cols, vals, strict=False):
        if not bool(val):
            continue
        db_label_id = label_index_to_db_id[int(lbl_idx)]
        assignments.append(
            {
                "scenario_id": scenario_id,
                "vertex_index": int(v_idx),
                "label_id": db_label_id,
            }
        )

    if assignments:
        session.execute(insert(vertex_labels), assignments)


def store_graph(
    session: Session,
    graph: Graph,
    *,
    description: str | None = None,
    replace: bool = False,
    chunk_size: int = 10_000,
) -> None:
    """
    Validate and persist the Graph to the database.

    This function:
      1. Validates the graph (checks scenario_id, vertex key coverage, structure).
      2. Creates (or replaces) the scenario row in graph_scenarios.
      3. Writes the graph's vertices to graph_vertices.
      4. Writes the graph's edges to graph_edges.
      5. Writes the graph's labels to graph_labels / graph_vertex_labels.

    Parameters
    ----------
    session:
        SQLAlchemy ORM Session.
    graph:
        Graph instance to persist.  Must have scenario_id set and vertices attached.
    description:
        Optional human-readable description stored with the scenario row.
    replace:
        If True, an existing scenario with the same scenario_id is deleted first.
        If False (default), a duplicate scenario_id raises ValueError.
    chunk_size:
        Number of vertices to insert per batch into graph_vertices.

    Notes
    -----
    - This function does NOT commit. The caller is responsible for committing
      or rolling back on the session.
    - Raises ValueError if graph.vertices is None (vertices must be part of Graph
      before storing).
    """
    # Step 1: validate (checks scenario_id, vertices consistency, matrix structure)
    graph.validate(check_cycles=False)

    if graph.vertices is None:
        raise ValueError(
            "Graph must have vertices attached before storing. "
            "Pass vertices= to Graph.from_edges() or Graph.__init__()."
        )

    scenario_id = graph.scenario_id

    # Step 2: create or replace scenario row
    existing = session.execute(
        select(scenarios.c.scenario_id).where(scenarios.c.scenario_id == scenario_id)
    ).scalar_one_or_none()

    if existing is not None:
        if replace:
            delete_scenario(session, scenario_id)
        else:
            raise ValueError(f"Scenario {scenario_id!r} already exists in graph_scenarios")

    now = datetime.utcnow()
    session.execute(
        insert(scenarios).values(
            scenario_id=scenario_id,
            created_at=now,
            description=description,
        )
    )

    # Step 3: write vertices
    _store_vertices_for_scenario(
        session, scenario_id, graph.vertices, graph.vertex_weight, chunk_size=chunk_size
    )

    # Step 4: write edges
    _store_edges_for_scenario(session, graph)

    # Step 5: write labels
    _store_labels_for_scenario(session, graph)


# ---------------------------------------------------------------------------
# Load DB -> Graph (edges + labels + vertices)
# ---------------------------------------------------------------------------


def _load_vertices(session: Session, scenario_id: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load vertex keys and weights for a scenario from graph_vertices, ordered by index.

    Returns a tuple of:
    - keys: 1D object array where position i is the key for vertex i.
    - weights: 1D float64 array; NULL weights in DB are defaulted to 1.0.
    """
    rows = session.execute(
        select(vertices.c.index, vertices.c.key, vertices.c.weight)
        .where(vertices.c.scenario_id == literal(scenario_id))
        .order_by(vertices.c.index)
    ).all()

    if not rows:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.float64)

    keys = np.array([key for _, key, _ in rows], dtype=object)
    weights = np.array([1.0 if w is None else float(w) for _, _, w in rows], dtype=np.float64)
    return keys, weights


def _load_edge_layers(
    session: Session,
    scenario_id: str,
    num_vertices: int,
) -> tuple[gb.Matrix, ...]:
    """
    Load edges from graph_edges for a scenario and build one GraphBLAS Matrix per layer.

    Returns:
        Tuple[Matrix, ...] where each Matrix has shape
        (num_vertices, num_vertices) and contains the edge weights.
    """
    result = session.execute(
        select(
            edges.c.layer_idx,
            edges.c.source_idx,
            edges.c.target_idx,
            edges.c.weight,
        ).where(edges.c.scenario_id == literal(scenario_id))
    )

    layer_sources: dict[int, list[int]] = {}
    layer_targets: dict[int, list[int]] = {}
    layer_weights: dict[int, list[float]] = {}

    for layer_idx, src, tgt, w in result:
        lid = int(layer_idx)
        layer_sources.setdefault(lid, []).append(int(src))
        layer_targets.setdefault(lid, []).append(int(tgt))
        layer_weights.setdefault(lid, []).append(float(w))

    edge_layers: dict[int, gb.Matrix] = {}
    for layer_idx, src_list in layer_sources.items():
        tgt_list = layer_targets[layer_idx]
        w_list = layer_weights[layer_idx]

        if not src_list:
            # No edges for this layer; skip
            continue

        src_arr = np.asarray(src_list, dtype=np.int64)
        tgt_arr = np.asarray(tgt_list, dtype=np.int64)
        w_arr = np.asarray(w_list, dtype=np.float64)

        mat = gb.Matrix.from_coo(
            src_arr,
            tgt_arr,
            w_arr,
            nrows=num_vertices,
            ncols=num_vertices,
        )
        edge_layers[layer_idx] = mat

    num_layers = len(edge_layers)
    for idx in edge_layers:
        if idx < 0 or idx >= num_layers:
            raise ValueError("Layer indices must be contiguous.")

    layers = tuple(edge_layers[i] for i in range(num_layers))

    return layers


def _load_labels_for_scenario(
    session: Session,
    scenario_id: str,
    num_vertices: int,
) -> tuple[gb.Matrix | None, dict[int, tuple[str, str]]]:
    """
    Load labels and vertex_labels for a scenario and build:

      - label_matrix: Matrix[BOOL] of shape (num_vertices, num_labels) or None
      - label_meta: label_index -> (label_type, label_value)

    Global label ids 0..num_labels-1 are assigned based on the order of rows
    in graph_labels (sorted by id for determinism).
    """
    # Fetch all labels for this scenario
    label_rows = session.execute(
        select(labels.c.id, labels.c.type, labels.c.value).where(labels.c.scenario_id == literal(scenario_id))
    ).all()

    if not label_rows:
        # No labels defined
        return None, {}

    # Sort by DB id to get a deterministic label index order
    label_rows_sorted = sorted(label_rows, key=lambda r: int(r[0]))

    label_id_to_index: dict[int, int] = {}
    label_meta: dict[int, tuple[str, str]] = {}

    for idx, (db_id, ltype, lvalue) in enumerate(label_rows_sorted):
        db_id_int = int(db_id)
        label_id_to_index[db_id_int] = idx
        label_meta[idx] = (str(ltype), str(lvalue))

    num_labels = len(label_rows_sorted)

    # Fetch vertex-label assignments
    vl_rows = session.execute(
        select(vertex_labels.c.vertex_index, vertex_labels.c.label_id).where(
            vertex_labels.c.scenario_id == literal(scenario_id)
        )
    ).all()

    if not vl_rows:
        # No assignments; return empty matrix for the known labels
        empty_rows = np.empty(0, dtype=np.int64)
        empty_cols = np.empty(0, dtype=np.int64)
        empty_vals = np.empty(0, dtype=bool)

        label_matrix = gb.Matrix.from_coo(
            empty_rows,
            empty_cols,
            empty_vals,
            nrows=num_vertices,
            ncols=num_labels,
        )
        return label_matrix, label_meta

    v_indices: list[int] = []
    l_indices: list[int] = []

    for v_idx, db_label_id in vl_rows:
        v = int(v_idx)
        db_lid = int(db_label_id)
        if db_lid not in label_id_to_index:
            # Label assignment referencing non-existing label row;
            # skip defensively.
            continue
        lidx = label_id_to_index[db_lid]
        v_indices.append(v)
        l_indices.append(lidx)

    if not v_indices:
        empty_rows = np.empty(0, dtype=np.int64)
        empty_cols = np.empty(0, dtype=np.int64)
        empty_vals = np.empty(0, dtype=bool)

        label_matrix = gb.Matrix.from_coo(
            empty_rows,
            empty_cols,
            empty_vals,
            nrows=num_vertices,
            ncols=num_labels,
        )
        return label_matrix, label_meta

    v_arr = np.asarray(v_indices, dtype=np.int64)
    l_arr = np.asarray(l_indices, dtype=np.int64)
    vals = np.ones(len(v_indices), dtype=bool)

    label_matrix = gb.Matrix.from_coo(
        v_arr,
        l_arr,
        vals,
        nrows=num_vertices,
        ncols=num_labels,
    )

    return label_matrix, label_meta


def load_graph_for_scenario(
    session: Session,
    scenario_id: str,
) -> Graph:
    """
    Load the full Graph (vertices + edges + labels) for a scenario.

    - Vertices: loaded from graph_vertices (ordered by index).
    - Edges: from graph_edges.
    - Labels: from graph_labels and graph_vertex_labels, assembled into
      Graph.label_matrix and Graph.label_meta.
    """
    vertex_keys, vertex_weight = _load_vertices(session, scenario_id)
    num_vertices = len(vertex_keys)
    edge_layers = _load_edge_layers(session, scenario_id, num_vertices)
    label_matrix, label_meta = _load_labels_for_scenario(session, scenario_id, num_vertices)

    return Graph(
        layers=edge_layers,
        num_vertices=num_vertices,
        scenario_id=scenario_id,
        vertices=vertex_keys if num_vertices > 0 else None,
        vertex_weight=vertex_weight if num_vertices > 0 else None,
        label_matrix=label_matrix,
        label_meta=label_meta,
    )
