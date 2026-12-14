"""
informed.py — Pesquisa informada: Greedy Best-First e A* com duas heurísticas.
IA26_P01_G02
"""

from __future__ import annotations
import heapq
import time
from datetime import datetime, timedelta
from typing import List, Optional, Callable, Dict, Tuple
try:
    from .model import Problem, Request
except ImportError:
    from model import Problem, Request

INF = float("inf")


class SearchResult:
    def __init__(
        self,
        path: List[int],
        cost_km: float,
        cost_min: float,
        expanded: int,
        runtime_s: float,
        algorithm: str,
        heuristic: str = "",
        success: bool = True,
        message: str = "",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ):
        self.path = path
        self.cost_km = cost_km
        self.cost_min = cost_min
        self.expanded = expanded
        self.runtime_s = runtime_s
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.success = success
        self.message = message
        self.start_time = start_time
        self.end_time = end_time

    def __repr__(self):
        return (
            f"{self.algorithm}({self.heuristic}): path={self.path}, "
            f"dist={self.cost_km:.1f}km, expanded={self.expanded}, "
            f"time={self.runtime_s*1000:.1f}ms"
        )


# ----------------------------------------------------------------------
# Heurísticas
# ----------------------------------------------------------------------
def heuristic_nearest(problem: Problem, current: int, remaining: List[int]) -> float:
    """h1: distância ao local restante mais próximo (admissível e consistente)."""
    if not remaining:
        return 0.0
    return min(problem.get_distance(current, loc) for loc in remaining)


def heuristic_mst_approx(problem: Problem, current: int, remaining: List[int]) -> float:
    """
    h2: peso da MST (Prim) sobre {current} ∪ remaining, com arestas simétricas
    min(d(a,b), d(b,a)). Qualquer caminho que visite todos os locais é uma
    árvore geradora, logo a MST é um limite inferior (admissível).
    Mais informativa que h1.
    """
    if not remaining:
        return 0.0
    nodes = [current] + list(remaining)
    k = len(nodes)
    in_tree = [False] * k
    best = [INF] * k
    best[0] = 0.0
    total = 0.0
    for _ in range(k):
        u = -1
        bu = INF
        for i in range(k):
            if not in_tree[i] and best[i] < bu:
                u, bu = i, best[i]
        if u == -1:  # grafo desligado: devolve o que já foi acumulado
            break
        in_tree[u] = True
        total += bu
        a = nodes[u]
        for v in range(k):
            if not in_tree[v]:
                b = nodes[v]
                w = min(problem.get_distance(a, b), problem.get_distance(b, a))
                if w < best[v]:
                    best[v] = w
    return total


def _default_start_time(
    problem: Problem,
    start: int,
    targets: List[int],
    time_windows: Dict[int, Tuple[datetime, datetime]],
) -> datetime:
    if not targets:
        return datetime.now()
    earliest_loc = min(targets, key=lambda loc: time_windows[loc][0])
    t_travel = problem.get_travel_time(start, earliest_loc)
    if t_travel == INF:
        t_travel = 0.0
    return time_windows[earliest_loc][0] - timedelta(minutes=t_travel)


# ----------------------------------------------------------------------
# Greedy
# ----------------------------------------------------------------------
def greedy_search(
    problem: Problem,
    start: int,
    targets: List[int],
    return_to: Optional[int] = None,
    heuristic: Callable = heuristic_nearest,
    time_windows: Optional[Dict[int, Tuple[datetime, datetime]]] = None,
    start_time: Optional[datetime] = None,
    service_time_min: float = 0.0,
) -> SearchResult:
    """
    Greedy com lookahead de 1 passo: escolhe o próximo local que minimiza
    d(atual, loc) + h(loc, restantes sem loc), respeitando janelas temporais
    se fornecidas. Opcionalmente regressa a return_to.
    """
    t0 = time.perf_counter()
    remaining = set(targets)
    path = [start]
    current = start
    expanded = 0

    cur_time = start_time
    if time_windows is not None and cur_time is None:
        cur_time = _default_start_time(problem, start, targets, time_windows)
    init_time = cur_time

    while remaining:
        expanded += 1
        rem_sorted = sorted(remaining)  # determinismo em empates

        if time_windows is not None and cur_time is not None:
            feasible_cands = []
            for loc in rem_sorted:
                tt = problem.get_travel_time(current, loc)
                if tt == INF:
                    continue
                t_arr = cur_time + timedelta(minutes=tt)
                w_start, w_end = time_windows[loc]
                t_start = max(t_arr, w_start)
                if t_start <= w_end:
                    feasible_cands.append((loc, t_start))
            if not feasible_cands:
                return SearchResult(
                    path=[],
                    cost_km=INF,
                    cost_min=INF,
                    expanded=expanded,
                    runtime_s=time.perf_counter() - t0,
                    algorithm="Greedy",
                    heuristic=heuristic.__name__,
                    success=False,
                    message="Janela temporal violada durante a procura Greedy.",
                    start_time=init_time,
                )
            # Prefere candidatos que não tornem nenhuma paragem restante inatingível (1-step forward check)
            fc_cands = []
            for loc, t_start in feasible_cands:
                t_next = t_start + timedelta(minutes=service_time_min)
                if all(
                    max(t_next + timedelta(minutes=problem.get_travel_time(loc, o)), time_windows[o][0])
                    <= time_windows[o][1]
                    for o in rem_sorted
                    if o != loc
                ):
                    fc_cands.append((loc, t_start))
            pool = fc_cands if fc_cands else feasible_cands
            best, best_start = min(
                pool,
                key=lambda item: problem.get_distance(current, item[0])
                + heuristic(problem, item[0], [x for x in rem_sorted if x != item[0]]),
            )
            cur_time = best_start + timedelta(minutes=service_time_min)
        else:
            def score(loc: int) -> float:
                rest = [x for x in rem_sorted if x != loc]
                return problem.get_distance(current, loc) + heuristic(problem, loc, rest)

            best = min(rem_sorted, key=score)

        path.append(best)
        remaining.remove(best)
        current = best

    if return_to is not None and path[-1] != return_to:
        if cur_time is not None:
            tt = problem.get_travel_time(current, return_to)
            if tt != INF:
                cur_time = cur_time + timedelta(minutes=tt)
        path.append(return_to)

    dist, tempo = problem.cost_function(path)
    return SearchResult(
        path=path,
        cost_km=dist,
        cost_min=tempo,
        expanded=expanded,
        runtime_s=time.perf_counter() - t0,
        algorithm="Greedy",
        heuristic=heuristic.__name__,
        start_time=init_time,
        end_time=cur_time,
    )


# ----------------------------------------------------------------------
# A*
# ----------------------------------------------------------------------
def a_star_search(
    problem: Problem,
    start: int,
    targets: List[int],
    return_to: Optional[int] = None,
    heuristic: Callable = heuristic_nearest,
    max_expanded: int = 300_000,
    time_windows: Optional[Dict[int, Tuple[datetime, datetime]]] = None,
    start_time: Optional[datetime] = None,
    service_time_min: float = 0.0,
) -> SearchResult:
    """
    A* sobre o espaço de subconjuntos de targets visitados.
    Estado = (localização atual, frozenset(locais por visitar)) com controlo de
    dominância temporal quando time_windows é fornecido.
    """
    t0 = time.perf_counter()
    targets_set = frozenset(targets)

    cur_time = start_time
    if time_windows is not None and cur_time is None:
        cur_time = _default_start_time(problem, start, targets, time_windows)
    init_time = cur_time

    h_cache = {}

    def h(cur: int, rem: frozenset) -> float:
        key = (cur, rem)
        v = h_cache.get(key)
        if v is None:
            v = heuristic(problem, cur, list(rem))
            h_cache[key] = v
        return v

    # Estado único por nó na árvore de procura (permite múltiplos tempos no mesmo (loc, rem))
    start_state = (start, targets_set, cur_time)
    counter = 0
    open_set = [(h(start, targets_set), 0.0, counter, start_state, None)]
    pareto: Dict[Tuple[int, frozenset], List[Tuple[float, Optional[datetime]]]] = {
        (start, targets_set): [(0.0, cur_time)]
    }
    expanded = 0

    def is_dominated(loc: int, rem: frozenset, g_val: float, t_val: Optional[datetime]) -> bool:
        for eg, et in pareto.get((loc, rem), ()):
            if eg <= g_val + 1e-12:
                if t_val is None or et is None or et <= t_val:
                    return True
        return False

    while open_set:
        f, g, _, state, parent_node = heapq.heappop(open_set)
        current, remaining, state_time = state
        expanded += 1

        if not remaining:
            path = []
            node = (state, parent_node)
            while node is not None:
                st, pnode = node
                path.append(st[0])
                node = pnode
            path.reverse()
            end_t = state_time
            if return_to is not None and path[-1] != return_to:
                if end_t is not None:
                    tt = problem.get_travel_time(current, return_to)
                    if tt != INF:
                        end_t = end_t + timedelta(minutes=tt)
                path.append(return_to)
            dist, tempo = problem.cost_function(path)
            return SearchResult(
                path=path,
                cost_km=dist,
                cost_min=tempo,
                expanded=expanded,
                runtime_s=time.perf_counter() - t0,
                algorithm="A*",
                heuristic=heuristic.__name__,
                start_time=init_time,
                end_time=end_t,
            )

        if expanded >= max_expanded:
            break

        for nxt in remaining:
            edge = problem.get_distance(current, nxt)
            if edge == INF:
                continue

            nxt_time = state_time
            if time_windows is not None and state_time is not None:
                tt = problem.get_travel_time(current, nxt)
                if tt == INF:
                    continue
                t_arr = state_time + timedelta(minutes=tt)
                w_start, w_end = time_windows[nxt]
                t_start = max(t_arr, w_start)
                if t_start > w_end:
                    continue
                nxt_time = t_start + timedelta(minutes=service_time_min)

            new_g = g + edge
            new_rem = remaining - {nxt}
            if is_dominated(nxt, new_rem, new_g, nxt_time):
                continue

            # Regista novo estado não dominado e remove estados estritamente piores
            lst = pareto.setdefault((nxt, new_rem), [])
            pareto[(nxt, new_rem)] = [
                (eg, et) for (eg, et) in lst
                if not (new_g <= eg + 1e-12 and (nxt_time is None or et is None or nxt_time <= et))
            ]
            pareto[(nxt, new_rem)].append((new_g, nxt_time))

            hh = h(nxt, new_rem)
            if return_to is not None and not new_rem:
                hh += problem.get_distance(nxt, return_to)
            counter += 1
            nxt_state = (nxt, new_rem, nxt_time)
            heapq.heappush(open_set, (new_g + hh, new_g, counter, nxt_state, (state, parent_node)))

    msg = "Limite de nós expandidos atingido" if expanded >= max_expanded else "Nenhuma solução encontrada (janelas temporais)"
    return SearchResult(
        path=[],
        cost_km=INF,
        cost_min=INF,
        expanded=expanded,
        runtime_s=time.perf_counter() - t0,
        algorithm="A*",
        heuristic=heuristic.__name__,
        success=False,
        message=msg,
        start_time=init_time,
    )


# ----------------------------------------------------------------------
def _build_stop_windows(requests: List[Request], is_pickup: bool) -> Dict[int, Tuple[datetime, datetime]]:
    windows: Dict[int, Tuple[datetime, datetime]] = {}
    for r in requests:
        loc = r.origin_id if is_pickup else r.dest_id
        w0 = r.availability_start if is_pickup else r.delivery_start
        w1 = r.availability_end if is_pickup else r.delivery_end
        if loc not in windows:
            windows[loc] = (w0, w1)
        else:
            cur0, cur1 = windows[loc]
            windows[loc] = (max(cur0, w0), min(cur1, w1))
    return windows


def solve_pickup_and_delivery(
    problem: Problem,
    vehicle_id: int,
    requests: List[Request],
    algorithm: str = "astar",
    heuristic_name: str = "nearest",
    start_time: Optional[datetime] = None,
) -> SearchResult:
    """
    Resolve a rota completa (produtores -> armazém -> entregas -> armazém) para um
    veículo e conjunto de pedidos, respeitando capacidade, janelas temporais e
    tempos de serviço/manuseamento no armazém.
    """
    v = problem.vehicles[vehicle_id]
    center = v.center_loc_id
    heur = heuristic_nearest if heuristic_name == "nearest" else heuristic_mst_approx
    search_fn = greedy_search if algorithm == "greedy" else a_star_search

    pickup_windows = _build_stop_windows(requests, is_pickup=True)
    pickup_targets = sorted(set(pickup_windows.keys()) - {center})
    pickup_res = search_fn(
        problem,
        center,
        pickup_targets,
        return_to=center,
        heuristic=heur,
        time_windows=pickup_windows,
        start_time=start_time,
        service_time_min=problem.service_time_min,
    )
    if not pickup_res.success:
        return pickup_res

    deliv_start_time = (
        pickup_res.end_time + timedelta(minutes=2 * problem.warehouse_handling_min)
        if pickup_res.end_time is not None
        else None
    )
    delivery_windows = _build_stop_windows(requests, is_pickup=False)
    delivery_targets = sorted(set(delivery_windows.keys()) - {center})
    delivery_res = search_fn(
        problem,
        center,
        delivery_targets,
        return_to=center,
        heuristic=heur,
        time_windows=delivery_windows,
        start_time=deliv_start_time,
        service_time_min=problem.service_time_min,
    )
    if not delivery_res.success:
        return SearchResult(
            path=[],
            cost_km=INF,
            cost_min=INF,
            expanded=pickup_res.expanded + delivery_res.expanded,
            runtime_s=pickup_res.runtime_s + delivery_res.runtime_s,
            algorithm=pickup_res.algorithm,
            heuristic=pickup_res.heuristic,
            success=False,
            message=f"Fase de entrega falhou: {delivery_res.message}",
            start_time=pickup_res.start_time,
        )

    full_path = pickup_res.path + delivery_res.path[1:]
    dist, tempo = problem.cost_function(full_path)
    ok, msg, _ = problem.simulate_route(
        full_path, vehicle_id, requests, start_time=pickup_res.start_time
    )
    return SearchResult(
        path=full_path,
        cost_km=dist,
        cost_min=tempo,
        expanded=pickup_res.expanded + delivery_res.expanded,
        runtime_s=pickup_res.runtime_s + delivery_res.runtime_s,
        algorithm=pickup_res.algorithm,
        heuristic=pickup_res.heuristic,
        success=ok,
        message=msg,
        start_time=pickup_res.start_time,
        end_time=delivery_res.end_time,
    )


def solve_vehicle_route(
    problem: Problem,
    vehicle_id: int,
    request_ids: Optional[List[int]] = None,
    algorithm: str = "astar",
    heuristic_name: str = "nearest",
    include_delivery: bool = True,
) -> SearchResult:
    """
    Resolve a rota (recolha -> armazém -> entrega por omissão) para um veículo.
    Se request_ids for None, seleciona um subconjunto viável de encomendas
    (respeitando capacidade e janelas temporais).
    """
    v = problem.vehicles[vehicle_id]
    center = v.center_loc_id
    if request_ids is None:
        # Agrupa por order_id e ordena por prazo de entrega para construir um lote viável
        orders: Dict[int, List[Request]] = {}
        for r in problem.requests:
            orders.setdefault(r.order_id, []).append(r)
        sorted_orders = sorted(
            orders.values(),
            key=lambda reqs: (min(r.delivery_end for r in reqs), min(r.availability_start for r in reqs)),
        )
        selected: List[Request] = []
        load = 0.0
        for reqs in sorted_orders:
            w = sum(r.weight_kg for r in reqs)
            if load + w > v.capacity_kg + 1e-6:
                continue
            cand = selected + reqs
            if include_delivery:
                probe = solve_pickup_and_delivery(
                    problem, vehicle_id, cand, algorithm="greedy", heuristic_name="nearest"
                )
                if not probe.success:
                    continue
            selected = cand
            load += w
    else:
        wanted = set(request_ids)
        selected = [r for r in problem.requests if r.item_id in wanted]

    if include_delivery:
        return solve_pickup_and_delivery(
            problem, vehicle_id, selected, algorithm=algorithm, heuristic_name=heuristic_name
        )

    pickup_windows = _build_stop_windows(selected, is_pickup=True)
    targets = sorted(set(pickup_windows.keys()) - {center})
    heur = heuristic_nearest if heuristic_name == "nearest" else heuristic_mst_approx

    if algorithm == "greedy":
        return greedy_search(
            problem, center, targets, return_to=center, heuristic=heur,
            time_windows=pickup_windows, service_time_min=problem.service_time_min,
        )
    return a_star_search(
        problem, center, targets, return_to=center, heuristic=heur,
        time_windows=pickup_windows, service_time_min=problem.service_time_min,
    )


if __name__ == "__main__":
    import sys, os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    data = os.path.join(root, "data_small")
    p = Problem(data)
    print(p.summary())
    for vid in p.vehicles:
        for algo in ["greedy", "astar"]:
            for h in ["nearest", "mst"]:
                res = solve_vehicle_route(p, vid, algorithm=algo, heuristic_name=h)
                print(f"V{vid} | {res}")