"""
Mini-Courier Planner  --  Capstone Assignment
Course : Design & Analysis of Algorithms (ETCCDA302)
Name   : Varsha Pal
Roll No: 2501410023
University: K.R. Mangalam University, Gurugram, Haryana

Integrates:
  1. Merge Sort          - parcel prioritisation (deadline, then priority)
  2. 0/1 Knapsack (DP)   - choose the best set of parcels for ONE trip
  3. Dijkstra            - shortest path between customer locations
  4. Nearest-Neighbour   - TSP approximation for the overall delivery route
  5. Runtime benchmarking of every major step
"""
import csv
import heapq
import json
import os
import random
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "outputs")
INF = float("inf")


# ----------------------------------------------------------------------
# DATA DESIGN (Phase 1)
# ----------------------------------------------------------------------
class Parcel:
    """pid: id | dest: graph node | weight: kg (int) | priority: value 1-10
    | deadline: hours from dispatch (smaller = more urgent)"""
    def __init__(self, pid, dest, weight, priority, deadline):
        self.pid, self.dest = pid, int(dest)
        self.weight, self.priority, self.deadline = int(weight), int(priority), int(deadline)

    def __repr__(self):
        return (f"{self.pid}(dest={self.dest}, w={self.weight}kg, "
                f"prio={self.priority}, due={self.deadline}h)")


def load_parcels(path):
    with open(path, newline="") as f:
        return [Parcel(r["parcel_id"], r["destination"], r["weight_kg"],
                       r["priority"], r["deadline_hrs"]) for r in csv.DictReader(f)]


def load_graph(path):
    """Edge-list CSV (u,v,distance_km) -> undirected adjacency list."""
    graph = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            u, v, d = int(r["u"]), int(r["v"]), float(r["distance_km"])
            graph.setdefault(u, []).append((v, d))
            graph.setdefault(v, []).append((u, d))
    return graph


# ----------------------------------------------------------------------
# PHASE 2a : SORTING  -  Merge Sort  O(n log n), stable
# ----------------------------------------------------------------------
def sort_key(p):
    # earliest deadline first; ties -> higher priority first
    return (p.deadline, -p.priority)


def merge_sort(arr, key=sort_key):
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    left, right = merge_sort(arr[:mid], key), merge_sort(arr[mid:], key)
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:]); merged.extend(right[j:])
    return merged


def bubble_sort(arr, key=sort_key):          # O(n^2) baseline for comparison
    a = arr[:]
    n = len(a)
    for i in range(n):
        swapped = False
        for j in range(n - i - 1):
            if key(a[j]) > key(a[j + 1]):
                a[j], a[j + 1] = a[j + 1], a[j]
                swapped = True
        if not swapped:
            break
    return a


# ----------------------------------------------------------------------
# PHASE 2b : 0/1 KNAPSACK (Dynamic Programming)  O(n*W) time and space
# ----------------------------------------------------------------------
def knapsack(parcels, capacity):
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = parcels[i - 1].weight, parcels[i - 1].priority
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]                       # skip parcel i
            if w <= c and dp[i - 1][c - w] + v > dp[i][c]:
                dp[i][c] = dp[i - 1][c - w] + v           # take parcel i
    chosen, c = [], capacity                              # backtrack
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(parcels[i - 1])
            c -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


# ----------------------------------------------------------------------
# PHASE 3a : DIJKSTRA  O((V+E) log V) with a binary heap
# ----------------------------------------------------------------------
def dijkstra(graph, src):
    dist = {v: INF for v in graph}
    prev = {v: None for v in graph}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            if d + w < dist[v]:
                dist[v], prev[v] = d + w, u
                heapq.heappush(pq, (dist[v], v))
    return dist, prev


def build_path(prev, target):
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    return path[::-1]


# ----------------------------------------------------------------------
# PHASE 3b : NEAREST-NEIGHBOUR TSP APPROXIMATION  O(k^2) on k stops
# ----------------------------------------------------------------------
def nearest_neighbour_route(graph, depot, stops):
    """Returns (stop order, total km, full node-by-node path, dijkstra runs).
    Shortest-path distances come from Dijkstra; route returns to depot."""
    sp = {}                                   # cache: node -> (dist, prev)
    for s in [depot] + list(stops):
        sp[s] = dijkstra(graph, s)
    unvisited, order, cur, total, path = set(stops), [depot], depot, 0.0, [depot]
    while unvisited:
        nxt = min(unvisited, key=lambda s: sp[cur][0][s])
        total += sp[cur][0][nxt]
        path += build_path(sp[cur][1], nxt)[1:]
        order.append(nxt); unvisited.remove(nxt); cur = nxt
    total += sp[cur][0][depot]
    path += build_path(sp[cur][1], depot)[1:]
    order.append(depot)
    return order, total, path, len(sp)


# ----------------------------------------------------------------------
# DATA GENERATION (for Phase 4 testing)
# ----------------------------------------------------------------------
def generate_graph(n_nodes, seed=1):
    rnd = random.Random(seed)
    edges = {}
    for i in range(1, n_nodes):                       # random tree -> connected
        j = rnd.randrange(0, i)
        edges[(j, i)] = rnd.randint(2, 20)
    for _ in range(n_nodes * 2):                      # extra edges
        a, b = rnd.sample(range(n_nodes), 2)
        edges.setdefault((min(a, b), max(a, b)), rnd.randint(2, 20))
    graph = {v: [] for v in range(n_nodes)}
    for (a, b), d in edges.items():
        graph[a].append((b, d)); graph[b].append((a, d))
    return graph


def generate_parcels(n, n_nodes, seed=1):
    rnd = random.Random(seed)
    return [Parcel(f"P{i+1:04d}", rnd.randint(1, n_nodes - 1), rnd.randint(1, 15),
                   rnd.randint(1, 10), rnd.randint(1, 48)) for i in range(n)]


def save_sample_data():
    """Small hand-checkable dataset used for the demonstration."""
    os.makedirs(DATA, exist_ok=True)
    parcels = [  # id, dest, kg, priority, deadline(h)
        ("P01", 1, 5, 9, 4), ("P02", 2, 8, 6, 10), ("P03", 3, 3, 7, 6),
        ("P04", 4, 6, 8, 3), ("P05", 5, 4, 4, 12), ("P06", 6, 7, 10, 5),
        ("P07", 7, 2, 3, 24), ("P08", 8, 9, 5, 8), ("P09", 3, 4, 6, 6),
        ("P10", 5, 3, 2, 20)]
    with open(os.path.join(DATA, "parcels_small.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parcel_id", "destination", "weight_kg", "priority", "deadline_hrs"])
        w.writerows(parcels)
    edges = [(0, 1, 4), (0, 2, 3), (1, 2, 1), (1, 3, 5), (2, 4, 6), (3, 4, 2),
             (3, 5, 4), (4, 6, 3), (5, 6, 2), (5, 7, 7), (6, 8, 5), (7, 8, 3),
             (0, 8, 15), (2, 5, 9)]
    with open(os.path.join(DATA, "graph_small.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["u", "v", "distance_km"])
        w.writerows(edges)


# ----------------------------------------------------------------------
# DEMONSTRATION (small dataset, full trace)
# ----------------------------------------------------------------------
def demo(capacity=25, depot=0):
    save_sample_data()
    parcels = load_parcels(os.path.join(DATA, "parcels_small.csv"))
    graph = load_graph(os.path.join(DATA, "graph_small.csv"))
    log = []
    def say(s=""):
        print(s); log.append(s)

    say("=" * 66)
    say(" MINI-COURIER PLANNER  |  Varsha Pal  |  Roll No: 2501410023")
    say("=" * 66)
    say(f"\n[INPUT] {len(parcels)} parcels, {len(graph)} locations, "
        f"van capacity = {capacity} kg, depot = node {depot}")
    for p in parcels:
        say("   " + repr(p))

    say("\n--- PHASE 2a: Merge Sort (deadline asc, then priority desc) ---")
    sorted_p = merge_sort(parcels)
    for k, p in enumerate(sorted_p, 1):
        say(f"   {k:2d}. {p}")

    say(f"\n--- PHASE 2b: 0/1 Knapsack DP (capacity {capacity} kg) ---")
    best, chosen, dp = knapsack(sorted_p, capacity)
    say(f"   DP table size : {len(dp)} x {len(dp[0])}   | Max total priority = {best}")
    say("   DP last row   : " + str(dp[-1]))
    say("   Selected parcels:")
    for p in chosen:
        say("     " + repr(p))
    say(f"   Total weight = {sum(p.weight for p in chosen)} kg   "
        f"Total priority = {sum(p.priority for p in chosen)}")
    left = [p for p in sorted_p if p not in chosen]
    say("   Left for next trip: " + ", ".join(p.pid for p in left))

    say("\n--- PHASE 3a: Dijkstra from depot ---")
    dist, prev = dijkstra(graph, depot)
    for v in sorted(graph):
        say(f"   0 -> {v}: {dist[v]:5.1f} km   path = {build_path(prev, v)}")

    say("\n--- PHASE 3b: Nearest-Neighbour TSP route ---")
    stops = sorted({p.dest for p in chosen})
    order, total, path, runs = nearest_neighbour_route(graph, depot, stops)
    say(f"   Delivery stops    : {stops}")
    say(f"   Stop order        : {order}")
    say(f"   Full road path    : {path}")
    say(f"   TOTAL ROUTE LENGTH: {total:.1f} km  (Dijkstra runs: {runs})")

    with open(os.path.join(OUT, "demo_output.txt"), "w") as f:
        f.write("\n".join(log))
    return sorted_p, dp


# ----------------------------------------------------------------------
# PHASE 4: PERFORMANCE TESTING
# ----------------------------------------------------------------------
def timeit(fn, *a, repeat=3):
    best = INF
    for _ in range(repeat):
        t = time.perf_counter(); fn(*a)
        best = min(best, time.perf_counter() - t)
    return best * 1000  # ms


def benchmark():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [10, 50, 100, 250, 500, 1000, 2000]
    rows = []
    for n in sizes:
        nodes = max(20, n // 2)
        graph = generate_graph(nodes, seed=n)
        parcels = generate_parcels(n, nodes, seed=n)
        cap = 100
        t_merge = timeit(merge_sort, parcels)
        t_bubble = timeit(bubble_sort, parcels) if n <= 1000 else None
        sp = merge_sort(parcels)
        t_knap = timeit(knapsack, sp, cap, repeat=1)
        _, chosen, _ = knapsack(sp, cap)
        stops = sorted({p.dest for p in chosen})
        t_dij = timeit(dijkstra, graph, 0)
        t_nn = timeit(nearest_neighbour_route, graph, 0, stops, repeat=1)
        # correctness: Dijkstra result must satisfy the triangle inequality
        d, _ = dijkstra(graph, 0)
        ok = all(d[v] <= d[u] + w + 1e-9 for u in graph for v, w in graph[u])
        ok = ok and [key for key in map(sort_key, sp)] == sorted(map(sort_key, parcels))
        rows.append(dict(n=n, nodes=nodes, merge_ms=t_merge, bubble_ms=t_bubble,
                         knapsack_ms=t_knap, dijkstra_ms=t_dij, tsp_ms=t_nn,
                         selected=len(chosen), stops=len(stops), correct=ok))
        print(f"n={n:5d}  merge={t_merge:8.2f}  bubble={t_bubble if t_bubble is None else round(t_bubble,2)}  "
              f"knap={t_knap:9.2f}  dijkstra={t_dij:6.2f}  nn-tsp={t_nn:8.2f}  ok={ok}")

    with open(os.path.join(OUT, "benchmark_results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(OUT, "benchmark_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    ns = [r["n"] for r in rows]
    # Chart 1: sorting comparison
    plt.figure(figsize=(7, 4.5))
    plt.plot(ns, [r["merge_ms"] for r in rows], "o-", label="Merge Sort  O(n log n)")
    bn = [(r["n"], r["bubble_ms"]) for r in rows if r["bubble_ms"] is not None]
    plt.plot(*zip(*bn), "s--", label="Bubble Sort  O(n^2)")
    plt.xlabel("Number of parcels (n)"); plt.ylabel("Runtime (ms)")
    plt.title("Sorting: Merge Sort vs Bubble Sort"); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "chart_sorting.png"), dpi=150); plt.close()
    # Chart 2: all steps
    plt.figure(figsize=(7, 4.5))
    for k, lab in [("merge_ms", "Merge Sort"), ("knapsack_ms", "Knapsack DP"),
                   ("dijkstra_ms", "Dijkstra (1 source)"), ("tsp_ms", "NN-TSP route (incl. Dijkstra runs)")]:
        plt.plot(ns, [r[k] for r in rows], "o-", label=lab)
    plt.yscale("log"); plt.xlabel("Number of parcels (n)"); plt.ylabel("Runtime (ms, log scale)")
    plt.title("Runtime of Major Steps"); plt.grid(alpha=.3, which="both"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "chart_all_steps.png"), dpi=150); plt.close()
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    demo()
    print("\n" + "=" * 66 + "\n PHASE 4: BENCHMARK (runtime in ms)\n" + "=" * 66)
    benchmark()
    print("\nDone. Charts and results saved in /outputs")
