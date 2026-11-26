# Fleet & Route Optimization Engine (`IA26_P01_G02`)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![AI Paradigms](https://img.shields.io/badge/AI-A*%20%7C%20Hill%20Climbing%20%7C%20CSP-brightgreen.svg)](#architecture--algorithms)
[![Data](https://img.shields.io/badge/Data-Pandas%20%7C%20Folium%20%7C%20Matplotlib-orange.svg)](#exploratory-data-analysis--notebooks)

An AI-powered **Vehicle Routing and Fleet Assignment Optimization** system built in Python. Designed for multi-stop agricultural supply-chain logistics (local producers $\rightarrow$ collection centers $\rightarrow$ delivery locations), the project models real-world operational constraints and benchmarks classical Artificial Intelligence paradigms—**Informed Search**, **Local Search**, and **Constraint Satisfaction Problems (CSP)**—on structured geospatial and demand datasets.

---

## Overview

Coordinating pickups across distributed producers while respecting vehicle capacity limits, road-network distances, and operational rules is a combinatorial optimization challenge closely related to the **Capacitated Vehicle Routing Problem (CVRP)** and **Bin Packing**.

This repository provides:
- A modular **domain & evaluation engine** (`src/model.py`) that ingests relational logistics datasets, computes route distance/duration costs, and validates route feasibility.
- **Exact and heuristic route solvers** (`src/informed.py`) comparing Greedy Best-First Search and A\* Search under two admissible heuristics.
- **Iterative route refinement** (`src/local_search.py`) using 2-opt Hill-Climbing to escape suboptimal greedy tours.
- **Constraint-based fleet allocation** (`src/csp.py`) using Backtracking with AC-3 node consistency, Forward Checking, symmetry breaking, and failed-state memoization.
- **Exploratory Data Analysis & Benchmarking notebooks** (`notebooks/`) featuring interactive Folium maps and cost-evolution visualizations.

---

## Key Highlights

- **Admissible & Informed Heuristics**: Implements both a nearest-neighbor lower bound ($h_1$) and a Prim's Minimum Spanning Tree (MST) lower bound ($h_2$) for A\* search over subset-visitation states.
- **2-opt Local Search**: Refines initial Greedy tours via randomized first-improvement 2-opt swaps, tracking cost convergence per iteration.
- **Optimized CSP Solver**: Solves order-to-vehicle capacity assignment using descending-weight variable ordering (an $O(1)$ MRV equivalent), Best-Fit value ordering, suffix-weight Forward Checking, symmetry breaking across identical free capacities, and memoization of dead-end states.
- **Clean, Zero-Bloat Architecture**: Pure Python standard library + `pandas` for data ingestion, making every solver fast, deterministic, and easy to benchmark.

---

## Project Structure

```text
IA26_P01_G02/
├── data_tiny/                  # Minimal dataset for rapid prototyping and unit checks
├── data_small/                 # Intermediate dataset (orders, producers, vehicles, distance matrix, rules)
├── notebooks/
│   ├── 01_Project01_G02.ipynb  # Main benchmarking, feasibility checks, and cost-curve analysis
│   └── 02_eda_small.ipynb      # Exploratory Data Analysis (EDA) & interactive Folium geospatial maps
├── src/
│   ├── __init__.py
│   ├── model.py                # Core domain models (Request, Vehicle, State, Problem) & evaluators
│   ├── informed.py             # Greedy Best-First Search & A* Search (Nearest & MST heuristics)
│   ├── local_search.py         # Hill-Climbing with 2-opt neighborhood operator
│   └── csp.py                  # Fleet assignment CSP (AC-3, Forward Checking, Backtracking)
└── README.md
```

---

## Architecture & Algorithms

### 1. Domain & Evaluation Engine (`src/model.py`)
- **`Request` & `Vehicle`**: Encapsulate order item weights, pickup/delivery location IDs, time windows, vehicle capacities, and home collection centers.
- **`Problem`**: Loads relational CSV tables (`locations.csv`, `distance_matrix.csv`, `vehicles.csv`, `orders.csv`, `order_items.csv`, `products.csv`, and `rules.csv`), maps entity IDs to unified `location_id` nodes, and exposes:
  - `cost_function(route)`: Computes total route distance (km) and travel duration (min).
  - `route_feasibility_checker(route, vehicle_id, requests)`: Validates arc connectivity in the distance matrix and enforces vehicle payload capacity constraints.

### 2. Informed Search (`src/informed.py`)
- **State Space**: `(current_location, frozenset(remaining_targets))` with optional return-to-depot enforcement.
- **Algorithms**:
  - `greedy_search`: 1-step lookahead minimizing $d(\text{current}, \text{next}) + h(\text{next}, \text{remaining})$.
  - `a_star_search`: Optimal pathfinding with heuristic caching and configurable node-expansion limits.
- **Heuristics**:
  - `heuristic_nearest` ($h_1$): Distance to the closest unvisited target (admissible and consistent).
  - `heuristic_mst_approx` ($h_2$): Prim's Minimum Spanning Tree weight over $\{\text{current}\} \cup \text{remaining}$ using symmetric edge weights $\min(d(a,b), d(b,a))$ (admissible and tighter than $h_1$).

### 3. Local Search (`src/local_search.py`)
- **`hill_climbing`**: Applies the `two_opt_swap` operator under a randomized first-improvement strategy, terminating upon reaching a local optimum and recording the cost trajectory across iterations.
- **`improve_greedy`**: Pipelines a Greedy initial solution directly into 2-opt Hill-Climbing for rapid route improvement.

### 4. Constraint Satisfaction Problem (`src/csp.py`)
- **`VehicleAssignmentCSP`**: Models fleet assignment where variables are order items (`item_id`), domains are available vehicles (`vehicle_id`), and hard constraints enforce $\sum w_i \le \text{capacity}_v$.
- **Techniques**:
  - **AC-3 Preprocessing**: Prunes vehicles incapable of carrying an individual item.
  - **Variable & Value Ordering**: Sorts items by descending weight and evaluates vehicles in Best-Fit order (smallest sufficient remaining capacity first).
  - **Forward Checking & Pruning**: Verifies total remaining weight against total free fleet capacity and checks whether the heaviest unassigned item fits in at least one domain vehicle.
  - **Symmetry Breaking & Memoization**: Skips vehicles with identical free capacity at a given depth and caches failed `(index, sorted_free_capacities)` states.

---

## Getting Started

### Prerequisites
- Python 3.10 or higher
- `pandas` (required for `src/` modules)
- `matplotlib` and `folium` (required for the Jupyter notebooks)

### Installation

```bash
git clone https://github.com/Brito21x/IA26_P01_G02.git
cd IA26_P01_G02
pip install pandas matplotlib folium
```

### Running the Modules

Each module includes a standalone CLI entry point that runs against `data_small/`:

```bash
python -m src.model          # Validate dataset loading, cost function, and feasibility checker
python -m src.informed       # Benchmark Greedy vs. A* (nearest & MST heuristics) per vehicle
python -m src.local_search   # Run Greedy + 2-opt Hill-Climbing and print cost evolution
python -m src.csp            # Solve fleet item-to-vehicle assignment and report load balance
```

---

## Exploratory Data Analysis & Notebooks

Open the notebooks in **Jupyter** or **VS Code** for visual analysis and interactive experiments:
- [`notebooks/01_Project01_G02.ipynb`](notebooks/01_Project01_G02.ipynb): End-to-end experiments, capacity/time-window analysis, and algorithm cost curves.
- [`notebooks/02_eda_small.ipynb`](notebooks/02_eda_small.ipynb): Statistical profiling of `data_small/` and interactive geospatial route/node mapping with Folium.

---

## Team — Group 02

| Name | Student ID |
| :--- | :--- |
| **Edgar Brito** | 29330 |
| **Diogo Ribeiro** | 29321 |
| **Tiago Lima** | 29328 |
| **José Rebelo** | 31516 |
| **José Oliveira** | 16941 |

---

## Repository

- **GitHub**: [https://github.com/Brito21x/IA26_P01_G02.git](https://github.com/Brito21x/IA26_P01_G02.git)
