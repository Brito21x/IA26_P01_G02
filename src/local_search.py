"""
local_search.py — Hill-Climbing (2-opt) sobre soluções Greedy.
IA26_P01_G02
"""

from __future__ import annotations
import random
import time
from datetime import datetime
from typing import List, Tuple, Optional
try:
    from .model import Problem, Request
    from .informed import SearchResult, solve_vehicle_route, solve_pickup_and_delivery
except ImportError:
    from model import Problem, Request
    from informed import SearchResult, solve_vehicle_route, solve_pickup_and_delivery


def two_opt_swap(route: List[int], i: int, j: int) -> List[int]:
    """Inverte o segmento entre i e j (2-opt clássico)."""
    return route[:i] + route[i : j + 1][::-1] + route[j + 1 :]


def hill_climbing(
    problem: Problem,
    initial_route: List[int],
    max_iterations: int = 500,
    seed: Optional[int] = None,
    vehicle_id: Optional[int] = None,
    requests: Optional[List[Request]] = None,
    start_time: Optional[datetime] = None,
) -> Tuple[SearchResult, List[float]]:
    """
    Hill-Climbing com operador 2-opt (first improvement).
    Preserva paragens intermédias no armazém (recolha | entrega) e valida
    janelas temporais se vehicle_id e requests forem fornecidos.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)

    current = list(initial_route)
    current_cost, _ = problem.cost_function(current)
    expanded = 0
    history = [current_cost]
    n = len(current)
    iterations = 0

    if n < 4:
        dist, tempo = problem.cost_function(current)
        return SearchResult(
            path=current, cost_km=dist, cost_min=tempo, expanded=0,
            runtime_s=time.perf_counter() - t0, algorithm="HillClimbing",
            heuristic="2-opt", message="Rota demasiado curta para 2-opt",
        ), history

    # Segmenta a rota pelos regressos ao depósito (recolha vs. entrega) para não misturar fases
    depot = current[0]
    depot_indices = [idx for idx, loc in enumerate(current) if loc == depot]
    all_moves = []
    for seg_idx in range(len(depot_indices) - 1):
        a = depot_indices[seg_idx] + 1
        b = depot_indices[seg_idx + 1] - 1
        for i in range(a, b):
            for j in range(i + 1, b + 1):
                all_moves.append((i, j))

    for iterations in range(1, max_iterations + 1):
        moves = all_moves[:]
        rng.shuffle(moves)

        improved = False
        for i, j in moves:
            expanded += 1
            neighbor = two_opt_swap(current, i, j)
            cost, _ = problem.cost_function(neighbor)
            if cost < current_cost - 1e-9:
                if requests is not None and vehicle_id is not None:
                    ok, _, _ = problem.simulate_route(
                        neighbor, vehicle_id, requests, start_time=start_time
                    )
                    if not ok:
                        continue
                current, current_cost = neighbor, cost
                improved = True
                break  # first improvement

        if not improved:
            break  # ótimo local: repetir a mesma vizinhança seria desperdício
        history.append(current_cost)

    dist, tempo = problem.cost_function(current)
    result = SearchResult(
        path=current,
        cost_km=dist,
        cost_min=tempo,
        expanded=expanded,
        runtime_s=time.perf_counter() - t0,
        algorithm="HillClimbing",
        heuristic="2-opt",
        message=f"iters={iterations}, melhorias={len(history) - 1}",
    )
    return result, history


def improve_greedy(
    problem: Problem,
    vehicle_id: int,
    max_iterations: int = 500,
    seed: Optional[int] = 42,
    requests: Optional[List[Request]] = None,
) -> Tuple[SearchResult, List[float]]:
    """Constrói solução Greedy (recolha + entrega) e aplica Hill-Climbing 2-opt."""
    if requests is not None:
        greedy_res = solve_pickup_and_delivery(
            problem, vehicle_id, requests, algorithm="greedy", heuristic_name="nearest"
        )
    else:
        greedy_res = solve_vehicle_route(
            problem, vehicle_id, algorithm="greedy", heuristic_name="nearest"
        )
    if not greedy_res.success or not greedy_res.path:
        return greedy_res, [greedy_res.cost_km]
    return hill_climbing(
        problem,
        greedy_res.path,
        max_iterations=max_iterations,
        seed=seed,
        vehicle_id=vehicle_id,
        requests=requests,
        start_time=greedy_res.start_time,
    )


if __name__ == "__main__":
    import sys, os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    data = os.path.join(root, "data_small")
    p = Problem(data)
    for vid in p.vehicles:
        res, hist = improve_greedy(p, vid)
        print(f"V{vid}: {res}")
        print(f"  Cost evolution (first/last): {hist[0]:.1f} -> {hist[-1]:.1f}")