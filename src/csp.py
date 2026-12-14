"""
csp.py — Formulação CSP para atribuição de pedidos a veículos por dia de planeamento.
Modela capacidade dos veículos E janelas temporais (disponibilidade nos produtores,
prazos de entrega nos clientes e permanência em armazém) com AC-3, forward checking,
backtracking, memoização e quebra de simetria.
IA26_P01_G02
"""

from __future__ import annotations
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
try:
    from .model import Problem, Request
except ImportError:
    from model import Problem, Request

EPS = 1e-6


class CSPResult:
    def __init__(
        self,
        assignment: Dict[int, int],  # item_id -> vehicle_id
        feasible: bool,
        backtracks: int,
        runtime_s: float,
        message: str = "",
        trip_assignments: Optional[Dict[Tuple[int, object], List[int]]] = None,
    ):
        self.assignment = assignment
        self.feasible = feasible
        self.backtracks = backtracks
        self.runtime_s = runtime_s
        self.message = message
        self.trip_assignments = trip_assignments or {}

    def __repr__(self):
        status = "OK" if self.feasible else "FAIL"
        return (
            f"CSP({status}): {len(self.assignment)} assignments, "
            f"backtracks={self.backtracks}, time={self.runtime_s*1000:.1f}ms"
            + (f" [{self.message}]" if self.message else "")
        )


def _can_schedule_stops(
    problem: Problem,
    center: int,
    stop_windows: Dict[int, Tuple[datetime, datetime]],
    start_time: Optional[datetime] = None,
) -> Tuple[bool, Optional[datetime]]:
    """
    Verifica rapidamente se existe uma sequência viável para visitar todos os locais
    em stop_windows a partir de center (heurística EDF — Earliest Deadline First).
    """
    if not stop_windows:
        return True, start_time
    for w0, w1 in stop_windows.values():
        if w0 > w1:
            return False, None

    ordered = sorted(stop_windows.keys(), key=lambda loc: (stop_windows[loc][1], stop_windows[loc][0]))
    if start_time is None:
        first = ordered[0]
        t_01 = problem.get_travel_time(center, first)
        if t_01 == float("inf"):
            return False, None
        cur_t = stop_windows[first][0] - timedelta(minutes=t_01)
    else:
        cur_t = start_time

    cur_loc = center
    for loc in ordered:
        tt = problem.get_travel_time(cur_loc, loc)
        if tt == float("inf"):
            return False, None
        t_arr = cur_t + timedelta(minutes=tt)
        w0, w1 = stop_windows[loc]
        t_start = max(t_arr, w0)
        if t_start > w1:
            return False, None
        cur_t = t_start + timedelta(minutes=problem.service_time_min)
        cur_loc = loc

    t_ret = problem.get_travel_time(cur_loc, center)
    if t_ret == float("inf"):
        return False, None
    return True, cur_t + timedelta(minutes=t_ret)


def _check_vehicle_time_windows(
    problem: Problem,
    vehicle_id: int,
    reqs: List[Request],
) -> bool:
    """
    Valida se o conjunto de pedidos `reqs` atribuído a `vehicle_id` num dia
    respeita as janelas de recolha nos produtores, o manuseamento no armazém e
    as janelas de entrega nos clientes (agrupadas por dia de entrega).
    """
    if not reqs:
        return True
    center = problem.vehicles[vehicle_id].center_loc_id

    pickup_windows: Dict[int, Tuple[datetime, datetime]] = {}
    for r in reqs:
        loc = r.origin_id
        if loc not in pickup_windows:
            pickup_windows[loc] = (r.availability_start, r.availability_end)
        else:
            c0, c1 = pickup_windows[loc]
            pickup_windows[loc] = (max(c0, r.availability_start), min(c1, r.availability_end))

    ok_p, wh_arrival = _can_schedule_stops(problem, center, pickup_windows)
    if not ok_p or wh_arrival is None:
        return False

    # Agrupa entregas por dia de entrega (ex.: entrega no próprio dia vs. dia seguinte)
    by_deliv_day: Dict[object, List[Request]] = defaultdict(list)
    for r in reqs:
        by_deliv_day[r.delivery_start.date()].append(r)

    cur_wh_time = wh_arrival + timedelta(minutes=2 * problem.warehouse_handling_min)
    for d_day in sorted(by_deliv_day.keys()):
        d_reqs = by_deliv_day[d_day]
        deliv_windows: Dict[int, Tuple[datetime, datetime]] = {}
        for r in d_reqs:
            loc = r.dest_id
            if loc not in deliv_windows:
                deliv_windows[loc] = (r.delivery_start, r.delivery_end)
            else:
                c0, c1 = deliv_windows[loc]
                deliv_windows[loc] = (max(c0, r.delivery_start), min(c1, r.delivery_end))

        # Verifica tempo máximo de permanência em armazém
        earliest_load_start = cur_wh_time - timedelta(minutes=problem.warehouse_handling_min)
        dwell_h = (earliest_load_start - wh_arrival).total_seconds() / 3600.0
        if dwell_h > problem.max_warehouse_dwell_h + 1e-6:
            return False

        ok_d, ret_time = _can_schedule_stops(
            problem, center, deliv_windows, start_time=cur_wh_time
        )
        if not ok_d or ret_time is None:
            return False
        cur_wh_time = ret_time + timedelta(minutes=problem.warehouse_handling_min)

    return True


class VehicleAssignmentCSP:
    """
    Variáveis: cada pedido (item_id)
    Domínio: veículos disponíveis no dia de disponibilidade do pedido
    Restrições hard:
      1. Soma dos pesos atribuídos a um veículo num dia <= capacity_kg
      2. Janelas temporais de recolha (produtores) e entrega (clientes) viáveis

    Ordem das variáveis: peso decrescente (equivalente a MRV em O(1)).
    """

    def __init__(
        self,
        problem: Problem,
        time_limit_s: float = 60.0,
        requests: Optional[List[Request]] = None,
        check_time_windows: bool = True,
    ):
        self.problem = problem
        self.time_limit_s = time_limit_s
        self.check_time_windows = check_time_windows

        reqs = requests if requests is not None else problem.requests
        self.req_map: Dict[int, Request] = {r.item_id: r for r in reqs}
        self.weights: Dict[int, float] = {r.item_id: r.weight_kg for r in reqs}
        if check_time_windows:
            dest_weights: Dict[Tuple[int, object], float] = defaultdict(float)
            for r in reqs:
                dest_weights[(r.dest_id, r.delivery_start.date())] += r.weight_kg
            # Agrupa por (destino, dia de entrega) para evitar dividir o mesmo cliente
            self.variables: List[int] = sorted(
                self.weights,
                key=lambda x: (
                    dest_weights[(self.req_map[x].dest_id, self.req_map[x].delivery_start.date())],
                    self.req_map[x].dest_id,
                    self.weights[x],
                ),
                reverse=True,
            )
        else:
            self.variables: List[int] = sorted(
                self.weights, key=lambda x: self.weights[x], reverse=True
            )
        self.vehicle_ids: List[int] = list(problem.vehicles.keys())
        self.capacities: Dict[int, float] = {
            vid: v.capacity_kg for vid, v in problem.vehicles.items()
        }
        self.domains: Dict[int, List[int]] = {
            item: list(self.vehicle_ids) for item in self.variables
        }

        # suffix_weight[i] = soma dos pesos das variáveis i..n-1
        n = len(self.variables)
        self.suffix_weight = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            self.suffix_weight[i] = self.suffix_weight[i + 1] + self.weights[self.variables[i]]

        self.backtracks = 0
        self._failed = set()
        self._deadline = 0.0
        self._timed_out = False

    # ------------------------------------------------------------------
    def ac3(self) -> bool:
        """
        Pré-processamento (AC-3 simplificado / consistência de nó):
        remove dos domínios os veículos onde o pedido, sozinho, não cabe em peso
        ou não cumpre as janelas temporais individuais.
        """
        for var in self.variables:
            r = self.req_map[var]
            valid = []
            for v in self.domains[var]:
                if self.weights[var] > self.capacities[v] + EPS:
                    continue
                if self.check_time_windows and not _check_vehicle_time_windows(self.problem, v, [r]):
                    continue
                valid.append(v)
            self.domains[var] = valid
            if not self.domains[var]:
                return False
        return True

    def forward_check(self, next_idx: int, free: Dict[int, float]) -> bool:
        """
        Forward checking sobre as variáveis ainda por atribuir.
        - o peso restante tem de caber na capacidade livre total;
        - a próxima variável (a mais pesada das restantes) tem de caber em
          algum veículo do seu domínio (se ela cabe, as mais leves também).
        """
        if next_idx >= len(self.variables):
            return True
        if self.suffix_weight[next_idx] > sum(free.values()) + EPS:
            return False
        nxt = self.variables[next_idx]
        w = self.weights[nxt]
        return any(free[v] + EPS >= w for v in self.domains[nxt])

    def backtrack(
        self,
        idx: int,
        free: Dict[int, float],
        assignment: Dict[int, int],
        assigned_reqs: Dict[int, List[Request]],
    ) -> bool:
        if idx == len(self.variables):
            return True
        if time.perf_counter() > self._deadline:
            self._timed_out = True
            return False

        # Memoização: quando não há restrição temporal, o estado depende apenas de (idx, free)
        if not self.check_time_windows:
            key = (idx, tuple(sorted(round(f, 6) for f in free.values())))
            if key in self._failed:
                return False
        else:
            key = None

        var = self.variables[idx]
        w = self.weights[var]
        req = self.req_map[var]

        # Afinidade de destino + Best-fit: prefere veículo que já sirva este destino no mesmo dia de entrega
        if self.check_time_windows:
            target_key = (req.dest_id, req.delivery_start.date())
            candidates = sorted(
                (vid for vid in self.domains[var] if free[vid] + EPS >= w),
                key=lambda vid: (
                    0 if any((r.dest_id, r.delivery_start.date()) == target_key for r in assigned_reqs[vid]) else 1,
                    free[vid],
                ),
            )
        else:
            candidates = sorted(
                (vid for vid in self.domains[var] if free[vid] + EPS >= w),
                key=lambda vid: free[vid],
            )

        tried = set()  # quebra de simetria (apenas sem janelas temporais)
        for val in candidates:
            if not self.check_time_windows:
                sig = round(free[val], 6)
                if sig in tried:
                    continue
                tried.add(sig)

            assigned_reqs[val].append(req)
            if self.check_time_windows and not _check_vehicle_time_windows(
                self.problem, val, assigned_reqs[val]
            ):
                assigned_reqs[val].pop()
                self.backtracks += 1
                continue

            free[val] -= w
            assignment[var] = val
            if self.forward_check(idx + 1, free) and self.backtrack(
                idx + 1, free, assignment, assigned_reqs
            ):
                return True
            free[val] += w
            del assignment[var]
            assigned_reqs[val].pop()
            self.backtracks += 1

            if self._timed_out:
                return False

        if key is not None and not self._timed_out:
            self._failed.add(key)
        return False

    def solve(self) -> CSPResult:
        t0 = time.perf_counter()

        if not self.ac3():
            return CSPResult({}, False, 0, time.perf_counter() - t0, "AC-3 falhou")

        if self.suffix_weight[0] > sum(self.capacities.values()) + EPS:
            return CSPResult(
                {}, False, 0, time.perf_counter() - t0,
                "Peso total dos pedidos excede a capacidade total da frota",
            )

        self.backtracks = 0
        self._failed = set()
        self._timed_out = False
        self._deadline = t0 + self.time_limit_s

        free = dict(self.capacities)
        assignment: Dict[int, int] = {}
        assigned_reqs: Dict[int, List[Request]] = {vid: [] for vid in self.vehicle_ids}
        ok = self.backtrack(0, free, assignment, assigned_reqs)
        runtime = time.perf_counter() - t0

        if ok:
            return CSPResult(assignment, True, self.backtracks, runtime, "Atribuição encontrada")
        if self._timed_out:
            return CSPResult({}, False, self.backtracks, runtime,
                             f"Tempo limite ({self.time_limit_s:.0f}s) atingido")
        return CSPResult({}, False, self.backtracks, runtime, "Sem atribuição viável")


def run_csp(
    problem: Problem,
    time_limit_s: float = 60.0,
    check_time_windows: bool = True,
) -> CSPResult:
    """
    Resolve a atribuição de pedidos a veículos por dia de disponibilidade,
    garantindo capacidade e janelas temporais em cada viagem diária.
    """
    t0 = time.perf_counter()
    by_day: Dict[object, List[Request]] = defaultdict(list)
    for r in problem.requests:
        by_day[r.availability_start.date()].append(r)

    all_assignments: Dict[int, int] = {}
    trip_assignments: Dict[Tuple[int, object], List[int]] = {}
    total_backtracks = 0

    for day in sorted(by_day.keys()):
        elapsed = time.perf_counter() - t0
        rem_time = max(0.1, time_limit_s - elapsed)
        solver = VehicleAssignmentCSP(
            problem,
            time_limit_s=rem_time,
            requests=by_day[day],
            check_time_windows=check_time_windows,
        )
        res = solver.solve()
        total_backtracks += res.backtracks
        if not res.feasible:
            return CSPResult(
                {}, False, total_backtracks, time.perf_counter() - t0,
                f"Dia {day}: {res.message}",
            )
        for item_id, vid in res.assignment.items():
            all_assignments[item_id] = vid
            trip_assignments.setdefault((vid, day), []).append(item_id)

    return CSPResult(
        all_assignments,
        True,
        total_backtracks,
        time.perf_counter() - t0,
        f"Atribuição viável encontrada para {len(by_day)} dia(s)",
        trip_assignments=trip_assignments,
    )


if __name__ == "__main__":
    import sys, os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    data = os.path.join(root, "data_small")
    p = Problem(data)
    res = run_csp(p)
    print(res)

    if res.feasible:
        from collections import defaultdict
        weight_map = {r.item_id: r.weight_kg for r in p.requests}
        for (vid, day), items in sorted(res.trip_assignments.items(), key=lambda x: (str(x[0][1]), x[0][0])):
            load = sum(weight_map[i] for i in items)
            cap = p.vehicles[vid].capacity_kg
            print(f"  {day} | V{vid}: {len(items):2d} items | load={load:6.1f}kg / {cap:.1f}kg ({100*load/cap:.1f}%)")