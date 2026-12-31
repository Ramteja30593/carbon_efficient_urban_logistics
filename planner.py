"""
Planning engine for user-supplied deliveries, using the models saved by train_models.py.

Given customers (position in km, demand in kg, delivery slot, service time) it
  1. builds hour-dependent travel times from the learned traffic profile,
  2. routes with OR-Tools VRPTW (CO2 arc cost + fixed van cost), nominally or robustly,
  3. checks every route against the learned ellipsoid  a'mu + rho ||F a||  (waits absorb earlier delay),
     giving failing routes 15% more time and routing again until every route passes,
  4. tests each plan on real forecast-error days (Monte Carlo) for CO2, fuel and on-time rate.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

HERE = Path(__file__).parent
U = np.load(HERE / "models" / "uncertainty.npz")
MU, F, RATIO, POOL, SXY = U["mu_r"], U["F"], U["ratio"], U["err_pool"], U["sensor_xy"]
HOURS = np.arange(8, 21)

# fuel model (notebook Part 5)
A_F, B_F, C_F, D_F, E_F, W_MEAN, CURB_T, D_LOAD = 131.011, 2.424e-4, 1.524, 6.351, 10.802, 1.59, 1.7, 3.24
B_EFF = B_F + E_F * 2 / (3.6 ** 2 * 1000)
KAPPA = 149.5 / (23.1 * (A_F / 33.6 + B_EFF * 33.6 ** 2 + C_F + D_F * (CURB_T - W_MEAN)))
V_ECO = (A_F / (2 * B_EFF)) ** (1 / 3)
CO2_PER_L = 2.68


def co2_gpkm(v, load_t=0.0):
    v = np.maximum(v, 3.0)
    return KAPPA * 23.1 * (A_F / v + B_EFF * v ** 2 + C_F + D_F * (CURB_T - W_MEAN) + D_LOAD * load_t)


@dataclass
class Settings:
    free_flow_kmh: float = 40.0     # typical free-flow speed on city roads
    road_factor: float = 1.3        # road distance / straight-line distance
    capacity_kg: float = 1000.0
    van_cost_g: float = 3000.0      # fixed cost of using a van, in grams of CO2 (about one depot round trip)
    max_vans: int = 12
    shift_min: float = 480.0        # shift length from 08:00
    rho: float = 1.5                # ellipsoid size (tuned 1.5, conformal 1.69)


def leg_sensors(xy):
    """Map the delivery area onto the traffic-sensor layout and give every leg the sensors along it."""
    lo, hi = xy.min(0), xy.max(0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    unit = (xy - lo) / span
    s_lo, s_hi = SXY.min(0), SXY.max(0)
    s_unit = (SXY - s_lo) / (s_hi - s_lo)
    n = len(xy)
    sens = np.zeros((n, n, 5), dtype=int)
    for i in range(n):
        for j in range(n):
            pts = unit[i][None] + np.linspace(0.1, 0.9, 5)[:, None] * (unit[j] - unit[i])[None]
            sens[i, j] = np.argmin(((pts[:, None, :] - s_unit[None]) ** 2).sum(-1), axis=1)
    return sens


class Instance:
    def __init__(self, cust: pd.DataFrame, s: Settings):
        """cust: row 0 is the depot. Columns: name, x_km, y_km, demand_kg, slot_start, slot_end, service_min
        (slots in minutes after 08:00)."""
        self.c, self.s = cust.reset_index(drop=True), s
        xy = self.c[["x_km", "y_km"]].values.astype(float)
        self.n = len(xy)
        self.dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * s.road_factor
        self.dist = np.maximum(self.dist, 0.05) * (1 - np.eye(self.n))
        self.sens = leg_sensors(xy)
        self.ready = self.c["slot_start"].values.astype(float)
        self.due = self.c["slot_end"].values.astype(float)
        self.service = self.c["service_min"].values.astype(float)
        self.demand = self.c["demand_kg"].values.astype(float)

    def hour_idx(self, t_min):
        return int(np.clip(t_min // 60, 0, len(HOURS) - 1))

    def leg(self, i, j, t_min):
        """predicted minutes, km/h driven and minutes-per-sensor vector for leg i->j started at t_min."""
        h = self.hour_idx(t_min)
        v_traffic = self.s.free_flow_kmh * RATIO[h, self.sens[i, j]].mean()
        v = min(v_traffic, V_ECO)                      # drive at traffic speed, never faster than eco speed
        t = self.dist[i, j] / v * 60
        a = np.bincount(self.sens[i, j], minlength=len(MU)) * (t / 5)
        return t, v, a, h

    # ------------------------------------------------------------------ routing
    def solve(self, robust: bool, inflate=None, seconds=None, map_speeds=False):
        n, s = self.n, self.s
        inflate = np.ones((n, n)) if inflate is None else inflate
        T = np.zeros((n, n), dtype=int)
        C = np.zeros((n, n), dtype=int)
        for i in range(n):
            t0 = self.ready[i] if i else 0.0
            for j in range(n):
                if i == j:
                    continue
                t, v, a, _ = self.leg(i, j, t0)
                if map_speeds:                                   # before the project: map speed limits, no forecast
                    v = min(s.free_flow_kmh, V_ECO)
                    t = self.dist[i, j] / v * 60
                if robust:
                    t = t + a @ MU + s.rho * np.linalg.norm(F @ a)      # every arc starts at its own worst case
                T[i, j] = int(round((t * inflate[i, j] + self.service[i]) * 10))
                C[i, j] = int(round(self.dist[i, j] * co2_gpkm(v)))
        mgr = pywrapcp.RoutingIndexManager(n, s.max_vans, 0)
        rt = pywrapcp.RoutingModel(mgr)
        cost_cb = rt.RegisterTransitCallback(lambda a, b: int(C[mgr.IndexToNode(a), mgr.IndexToNode(b)]))
        rt.SetArcCostEvaluatorOfAllVehicles(cost_cb)
        rt.SetFixedCostOfAllVehicles(int(s.van_cost_g))
        time_cb = rt.RegisterTransitCallback(lambda a, b: int(T[mgr.IndexToNode(a), mgr.IndexToNode(b)]))
        H = int(s.shift_min * 10)
        rt.AddDimension(time_cb, H, H, False, "Time")
        td = rt.GetDimensionOrDie("Time")
        for node in range(1, n):
            td.CumulVar(mgr.NodeToIndex(node)).SetRange(int(self.ready[node] * 10), int(self.due[node] * 10))
        for v in range(s.max_vans):
            td.CumulVar(rt.Start(v)).SetRange(0, H)
            td.CumulVar(rt.End(v)).SetRange(0, H)
            rt.AddVariableMinimizedByFinalizer(td.CumulVar(rt.Start(v)))
        dem_cb = rt.RegisterUnaryTransitCallback(lambda a: int(self.demand[mgr.IndexToNode(a)]))
        rt.AddDimensionWithVehicleCapacity(dem_cb, 0, [int(s.capacity_kg)] * s.max_vans, True, "Load")
        for node in range(1, n):                       # allow dropping a customer only at a very high price
            rt.AddDisjunction([mgr.NodeToIndex(node)], 10 ** 7)
        p = pywrapcp.DefaultRoutingSearchParameters()
        p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
        p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        p.solution_limit = 300
        if seconds:
            p.time_limit.FromSeconds(seconds)
        sol = rt.SolveWithParameters(p)
        if sol is None:
            return None
        routes = []
        for v in range(s.max_vans):
            idx, r = rt.Start(v), []
            start = sol.Value(td.CumulVar(idx)) / 10
            idx = sol.Value(rt.NextVar(idx))
            while not rt.IsEnd(idx):
                r.append(mgr.IndexToNode(idx))
                idx = sol.Value(rt.NextVar(idx))
            if r:
                routes.append({"stops": r, "start": start})
        dropped = [nd for nd in range(1, n) if sol.Value(rt.NextVar(mgr.NodeToIndex(nd))) == mgr.NodeToIndex(nd)]
        return {"routes": routes, "dropped": dropped}

    def route_ok(self, route):
        """exact check: worst arrival over the ellipsoid, measured from every point where the van starts afresh."""
        anchor, nom, a_acc, prev = route["start"], 0.0, np.zeros(len(MU)), 0
        for k in route["stops"]:
            dt, _, a, _ = self.leg(prev, k, anchor + nom)
            nom += dt
            a_acc = a_acc + a
            arr = anchor + nom
            worst = arr + a_acc @ MU + self.s.rho * np.linalg.norm(F @ a_acc)
            if worst > self.due[k] + 1e-6:
                return False
            if worst <= self.ready[k]:                 # even the worst case arrives early: the wait absorbs all delay
                anchor, nom, a_acc = self.ready[k] + self.service[k], 0.0, np.zeros(len(MU))
            else:                                      # keep the delay; count any predicted wait (conservative)
                nom += max(0.0, self.ready[k] - arr) + self.service[k]
            prev = k
        return True

    def plan_before(self):
        """How a company plans without this project: map speeds, no traffic forecast, no safety margin."""
        return self.solve(False, map_speeds=True) | {"rounds": 0}

    def plan(self, robust: bool):
        """Route on the forecast; if robust, check every route against the ellipsoid and give only the
        failing routes 15% more time, then route again, until all routes pass (at most 24 rounds)."""
        if not robust:
            return self.solve(False) | {"rounds": 0}
        inflate = np.ones((self.n, self.n))
        sol = None
        for rnd in range(1, 25):
            sol = self.solve(False, inflate)
            if sol is None:
                return None
            bad = [r for r in sol["routes"] if not self.route_ok(r)]
            if not bad:
                return sol | {"rounds": rnd}
            for r in bad:
                path = [0] + r["stops"] + [0]
                for i, j in zip(path[:-1], path[1:]):
                    inflate[i, j] *= 1.15
        return sol | {"rounds": 24}

    # ------------------------------------------------------------------ testing on real error days
    def simulate(self, sol, err):
        """err: 13 hours x 207 sensors relative errors of one real day. True time = predicted time x (1 + r)."""
        co2 = drive_h = 0.0
        late, late_min, served = 0, [], 0
        for r in sol["routes"]:
            t, prev = r["start"], 0
            load = self.demand[r["stops"]].sum() / 1000
            for k in r["stops"] + [0]:
                dt, v, a, h = self.leg(prev, k, t)
                rr = err[h][self.sens[prev, k]].mean()
                dt_true = dt * (1 + rr)
                v_true = self.dist[prev, k] / dt_true * 60
                co2 += self.dist[prev, k] * co2_gpkm(v_true, load)
                drive_h += dt_true / 60
                t += dt_true
                if k:
                    served += 1
                    if t > self.due[k] + 1e-6:
                        late += 1
                        late_min.append(t - self.due[k])
                    t = max(t, self.ready[k]) + self.service[k]
                    load -= self.demand[k] / 1000
                prev = k
        total = self.n - 1
        return {"co2_kg": co2 / 1000, "diesel_L": co2 / 1000 / CO2_PER_L, "on_time_%": 100 * (served - late) / total,
                "late": late, "late_min_total": float(sum(late_min)), "worst_late_min": max(late_min) if late_min else 0.0, "drive_h": drive_h,
                "vans": len(sol["routes"])}

    def evaluate(self, sol, n_scen=30, seed=0):
        g = np.random.default_rng(seed)
        days = g.integers(len(POOL), size=n_scen)
        res = pd.DataFrame([self.simulate(sol, POOL[d]) for d in days])
        return res


def example_customers():
    """25 customers from Solomon R201 on a 10 km x 10 km area with 30-minute slots (example input)."""
    path = HERE / "data" / "raw" / "solomon" / "In" / "r201.txt"
    if path.exists():
        rows = [l.split() for l in open(path).read().splitlines()[9:] if l.strip()][:26]
        d = pd.DataFrame(rows, columns=["cust", "x", "y", "demand", "ready", "due", "service"]).astype(float)
    else:
        g = np.random.default_rng(1)
        d = pd.DataFrame({"x": g.uniform(0, 70, 26), "y": g.uniform(0, 80, 26), "demand": g.integers(2, 30, 26),
                          "ready": g.uniform(0, 700, 26), "due": 0.0, "service": 10.0})
        d.loc[0, ["x", "y", "demand"]] = [35, 35, 0]
    x, y = d["x"].values, d["y"].values
    scale = 10 / max(x.max() - x.min(), y.max() - y.min())
    mid = (d["ready"] + d["due"].where(d["due"] > 0, d["ready"] + 60)) / 2 * 0.459
    start = np.clip((mid - 15) // 5 * 5, 30, 420)
    out = pd.DataFrame({
        "name": ["Depot"] + [f"Customer {i}" for i in range(1, 26)],
        "x_km": np.round((x - x[0]) * scale, 2), "y_km": np.round((y - y[0]) * scale, 2),
        "demand_kg": d["demand"].astype(int), "slot_start": start, "slot_end": start + 30, "service_min": 5.0,
    })
    out.loc[0, ["demand_kg", "slot_start", "slot_end", "service_min"]] = [0, 0, 480, 0]
    return out
