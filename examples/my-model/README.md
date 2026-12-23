# The example model: a supply chain

A small disco model to read and to copy. Stocking points sell to customers and
order back up to a target; goods travel from supplier to customer with a lead
time; what cannot be served waits.

## Run it

You need Python 3.14 or 3.15, git and a C++ compiler. Until disco-engine 0.0.8
is on PyPI, install disco from a checkout. Clone the full history: disco takes
its version from the git tags.

```bash
git clone https://github.com/michielmj/disco-engine.git
cd disco-engine
python3 -m venv .venv-example
source .venv-example/bin/activate      # Windows: .venv-example\Scripts\activate
pip install . ./examples/my-model
cd examples/my-model
python -m my_model_pkg.scenario        # creates the scenario "demo" in my-model.db
python -m my_model_pkg.run             # runs it and prints the results
```

Run both commands from `examples/my-model`: they read `config.toml` there, and
stop without it. Running the scenario script again replaces `demo` and leaves
other scenarios alone. A warning that `/run/secrets/disco` does not exist is
harmless.

`run` prints, per location and summed over its products, the mean and final
stock, the largest and final open demand, and the number of periods with a
shortage; then the largest shortage period by period. The recorded results are
kept in a new folder under `results/`. A location without a supplier (G) is not
listed, because it never runs short.

## What it simulates

Time runs in periods of 1.0: 0, 1, 2, ... 99. In each period:

1. Customers ask for the demand sampled for each stocking point that has a
   demand distribution.
2. Every point orders `ip_target` minus its inventory position (stock, plus
   ordered and not yet received, minus open demand), if that is positive. The
   order reaches the supplier in the same period.
3. Goods that arrive are added to stock.
4. Open demand is served from stock, oldest first. Within one period a point's
   own customers come first, then the points that order from it, by node name.
   What cannot be served stays open. Goods shipped arrive one lead time later.

A point without a supplier (no supply edge leads to it) never runs short. A run
starts with stock equal to `ip_target`; an empty `ip_target` counts as 0.

For every point with a supplier the run records, per period, the stock on hand
and the open demand (customers and ordering points together).

## What the tables hold

| Table | One row per | Columns |
|---|---|---|
| `stockingpoint_data` | stocking point | `key`, `echelon`, `location`, `ip_target`, `dem_dist`, `dem_loc`, `dem_scale` |
| `demand_data` | edge along which orders travel | `source_key` (the point that orders), `target_key` (its supplier) |
| `supply_data` | edge along which goods travel | `source_key` (the supplier), `target_key`, `lead_time` |

Each table also has `scenario_id`. `dem_dist` is the name of a continuous
[scipy distribution](https://docs.scipy.org/doc/scipy/reference/stats.html)
that needs only a location and a scale, such as `norm` or `uniform`; `dem_loc`
and `dem_scale` are those two. Leave all three empty for a point without
customers. Negative samples count as no demand.

## What the model expects of a scenario

- At most one supplier per point.
- A point supplies at most one point at each other echelon and location.
- One lead time between two locations, positive and in whole periods.
- A supply edge for every demand edge, in the opposite direction.
- No cycle in the supply links: no point is, directly or through others, its own
  supplier. A run of such a scenario does not finish.

The model does not check these.

## The code

| File | What it shows |
|---|---|
| `model.yml` | the two simprocs, the node type and its tables |
| `orm.py` | the tables |
| `scenario.py` | creating tables and a scenario |
| `nodes/stockingpoint.py` | the model: state as numpy arrays, flows as graphblas products |
| `sampling.py` | drawing demand, one call per distribution |
| `run.py` | an Experimentor's steps, from settings to results |

## Test it

In the environment from "Run it":

```bash
pip install pytest pytest-timeout
python -m pytest            # from examples/my-model
```

The tests use the installed package, so install it again after a change. In a
checkout of disco this builds both packages afresh and runs the tests:

```bash
uv run --isolated --no-project --refresh-package my-model --refresh-package disco-engine --with . --with ./examples/my-model --with pytest --with pytest-timeout pytest examples/my-model
```
