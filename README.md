# EV Charging Site Selection — Singapore

Choosing where to place new public EV chargers in Singapore, formulated as a binary
optimisation problem and solved with PuLP/CBC.

Coursework project, SMU MITB **ISSS604 Applied Data Science in Operations** (April 2026 term,
Group 5). This is my working copy; the optimisation and routing workstream is mine.

---

## The problem

Given a set of candidate locations, choose exactly `n` sites that are both

1. **far from existing chargers** — placing a charger next to an existing one adds little coverage, and
2. **well spread from each other** — a cluster of new chargers in one estate serves fewer drivers than a dispersed set.

Those two goals pull against each other, so the model has to trade them off explicitly rather
than optimise one and hope the other follows.

## Formulation

```python
model = pulp.LpProblem('EV_Site_Selection', pulp.LpMaximize)

y = [pulp.LpVariable(f'y_{j}', cat='Binary') for j in range(k)]   # site j selected
z = pulp.LpVariable('z', lowBound=0)                              # min pairwise distance

gap_term    = (alpha / (n * d_max_gap)) * pulp.lpSum(gaps[j] * y[j] for j in range(k))
spread_term = (beta / d_ref) * z

model += gap_term + spread_term        # objective
model += pulp.lpSum(y) == n            # select exactly n sites
```

**Objective.** A weighted sum of two normalised terms: coverage gap (distance from each
candidate to its nearest existing charger) and spatial spread. Both are divided through by a
per-area reference distance so that `alpha` and `beta` mean the same thing across areas of
different size.

**Linearising the spread term.** Maximising the *minimum* pairwise distance among selected
sites is not linear. It becomes linear by introducing `z` as a lower bound and adding, for
every pair `(i, j)`, a big-M constraint that only binds when both sites are actually selected:

```python
model += z <= D[i, j] + big_m * (2 - y[i] - y[j])
```

When either `y[i]` or `y[j]` is 0 the right-hand side is large and the constraint is slack.
When both are 1 it collapses to `z <= D[i, j]`, so `z` is pushed down to the true minimum
pairwise distance among the chosen sites — which the objective then maximises.

**Solver.** CBC via `PULP_CBC_CMD`, 60-second time limit per area.

## Robustness

The weighting between the two objective terms is a modelling choice, not a property of the
data, so the result is only meaningful if it survives a reasonable range of that choice.
Sweeping `alpha` returned **the same five sites for every value in `[0.3, 0.6]`** — the
selection is driven by the geography, not by how the two terms were balanced.

This is parameter sensitivity on the objective weighting. It is *not* dual-value or
shadow-price analysis; the model has no budget or capacity constraint to price.

## Also in this repo

- **Demand forecasting** on Singapore EV registrations — feature engineering with lagged and
  rolling terms, seasonal decomposition, model comparison and residual diagnostics.
- **Geocoding and spatial prep** — existing charger locations and HDB carpark candidates
  cleaned and geocoded to a common coordinate frame.
- **Routing** — road-network distances via OSRM, with exact TSP compared against the
  Clarke & Wright savings heuristic.

## Layout

```
Consolidated/
  Notebooks/   Consolidated_Flow_1.ipynb   end-to-end pipeline
  Scripts/     consolidate_ev_data.py      data consolidation
  Datasets/                                raw inputs
  Processed/                               geocoded candidates, outputs, figures
Datasets/                                  source data
```

## Data

- EV charging point locations and HDB carpark information (Singapore open data)
- New vehicle registrations by make (LTA)

## Running it

```bash
pip install -r Consolidated/requirements.txt
jupyter lab Consolidated/Notebooks/Consolidated_Flow_1.ipynb
```

CBC ships with PuLP, so no separate solver install is needed.
