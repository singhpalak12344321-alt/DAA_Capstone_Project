"""
Mini-Courier Planner  -  DAA Capstone Project
Course     : Design & Analysis of Algorithms (ETCCDA302)
Student    : Palak Singh  |  Roll No: 2501410035
Institution: K.R. Mangalam University, Gurugram, Haryana

Pipeline:
  1. Merge Sort (O(n log n))             - prioritize parcels by deadline & priority
  2. 0/1 Knapsack DP (O(n * W))          - select optimal parcel load for one trip
  3. Dijkstra's Algorithm (O((V+E)logV)) - compute shortest paths on road network
  4. Nearest-Neighbour TSP (O(k^2))      - construct round-trip delivery sequence
  5. Empirical benchmarking across n = 10..2000 (with Selection Sort baseline)
"""

import csv
import heapq
import json
import os
import random
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")
OUT_DIR = os.path.join(BASE_DIR, "results")
INF = float("inf")


class DeliveryParcel:
    def __init__(self, code, node, weight_kg, priority, deadline_hr):
        self.code = code
        self.node = int(node)
        self.weight_kg = int(weight_kg)
        self.priority = int(priority)
        self.deadline_hr = int(deadline_hr)

    def __repr__(self):
        return (
            f"{self.code}(stop={self.node}, wt={self.weight_kg}kg, "
            f"prio={self.priority}, due={self.deadline_hr}h)"
        )


def create_sample_datasets():
    """Write a hand-verifiable 10-parcel, 8-node road network."""
    os.makedirs(DATA_DIR, exist_ok=True)
    sample_parcels = [
        ("C01", 2, 6, 8, 5),
        ("C02", 4, 4, 9, 3),
        ("C03", 1, 7, 6, 7),
        ("C04", 5, 5, 10, 4),
        ("C05", 3, 8, 7, 9),
        ("C06", 6, 3, 5, 6),
        ("C07", 7, 9, 9, 12),
        ("C08", 4, 4, 4, 15),
        ("C09", 2, 5, 7, 6),
        ("C10", 6, 2, 3, 18),
    ]
    with open(os.path.join(DATA_DIR, "parcels_sample.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "node", "weight_kg", "priority", "deadline_hr"])
        writer.writerows(sample_parcels)

    sample_edges = [
        (0, 1, 3), (0, 2, 5), (0, 3, 9),
        (1, 2, 2), (1, 4, 6),
        (2, 3, 4), (2, 5, 7),
        (3, 6, 5),
        (4, 5, 3), (4, 7, 8),
        (5, 6, 2), (6, 7, 4),
    ]
    with open(os.path.join(DATA_DIR, "graph_sample.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["src", "dst", "km"])
        writer.writerows(sample_edges)


def read_parcels(filepath):
    with open(filepath, newline="") as f:
        return [
            DeliveryParcel(r["code"], r["node"], r["weight_kg"], r["priority"], r["deadline_hr"])
            for r in csv.DictReader(f)
        ]


def read_road_graph(filepath):
    adj = {}
    with open(filepath, newline="") as f:
        for r in csv.DictReader(f):
            u, v, w = int(r["src"]), int(r["dst"]), float(r["km"])
            adj.setdefault(u, []).append((v, w))
            adj.setdefault(v, []).append((u, w))
    return adj


def urgency_key(parcel):
    return (parcel.deadline_hr, -parcel.priority)


def merge_sort_parcels(items, key=urgency_key):
    if len(items) <= 1:
        return items[:]
    mid = len(items) // 2
    left = merge_sort_parcels(items[:mid], key)
    right = merge_sort_parcels(items[mid:], key)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def selection_sort_parcels(items, key=urgency_key):
    """O(n^2) comparison baseline."""
    arr = items[:]
    n = len(arr)
    for i in range(n):
        best_idx = i
        for j in range(i + 1, n):
            if key(arr[j]) < key(arr[best_idx]):
                best_idx = j
        if best_idx != i:
            arr[i], arr[best_idx] = arr[best_idx], arr[i]
    return arr


def solve_knapsack_dp(parcels, max_capacity):
    n = len(parcels)
    dp = [[0] * (max_capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wt = parcels[i - 1].weight_kg
        val = parcels[i - 1].priority
        for cap in range(max_capacity + 1):
            dp[i][cap] = dp[i - 1][cap]
            if wt <= cap and dp[i - 1][cap - wt] + val > dp[i][cap]:
                dp[i][cap] = dp[i - 1][cap - wt] + val

    picked = []
    rem = max_capacity
    for i in range(n, 0, -1):
        if dp[i][rem] != dp[i - 1][rem]:
            picked.append(parcels[i - 1])
            rem -= parcels[i - 1].weight_kg
    picked.reverse()
    return dp[n][max_capacity], picked, dp


def shortest_paths_dijkstra(adj, start):
    dist = {node: INF for node in adj}
    parent = {node: None for node in adj}
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, parent


def trace_path(parent, target):
    seq = []
    cur = target
    while cur is not None:
        seq.append(cur)
        cur = parent[cur]
    return seq[::-1]


def plan_nearest_neighbour_tour(adj, depot, stops):
    cache = {s: shortest_paths_dijkstra(adj, s) for s in [depot] + list(stops)}
    pending = set(stops)
    stop_seq = [depot]
    road_seq = [depot]
    total_km = 0.0
    cur = depot

    while pending:
        nxt = min(pending, key=lambda s: cache[cur][0][s])
        total_km += cache[cur][0][nxt]
        road_seq.extend(trace_path(cache[cur][1], nxt)[1:])
        stop_seq.append(nxt)
        pending.remove(nxt)
        cur = nxt

    total_km += cache[cur][0][depot]
    road_seq.extend(trace_path(cache[cur][1], depot)[1:])
    stop_seq.append(depot)
    return stop_seq, total_km, road_seq, len(cache)


def make_random_graph(num_nodes, seed=42):
    rng = random.Random(seed)
    edges = {}
    for i in range(1, num_nodes):
        j = rng.randrange(0, i)
        edges[(j, i)] = rng.randint(2, 18)
    for _ in range(num_nodes * 2):
        a, b = rng.sample(range(num_nodes), 2)
        edges.setdefault((min(a, b), max(a, b)), rng.randint(2, 18))
    adj = {v: [] for v in range(num_nodes)}
    for (a, b), w in edges.items():
        adj[a].append((b, w))
        adj[b].append((a, w))
    return adj


def make_random_parcels(count, num_nodes, seed=42):
    rng = random.Random(seed)
    return [
        DeliveryParcel(
            f"C{i+1:04d}",
            rng.randint(1, num_nodes - 1),
            rng.randint(1, 15),
            rng.randint(1, 10),
            rng.randint(1, 48),
        )
        for i in range(count)
    ]


def run_demo(capacity_kg=30, depot=0):
    create_sample_datasets()
    parcels = read_parcels(os.path.join(DATA_DIR, "parcels_sample.csv"))
    adj = read_road_graph(os.path.join(DATA_DIR, "graph_sample.csv"))
    lines = []

    def emit(msg=""):
        print(msg)
        lines.append(msg)

    emit("=" * 68)
    emit(" MINI-COURIER PLANNER  |  Palak Singh  |  Roll No: 2501410035")
    emit("=" * 68)
    emit(f"[INPUT] {len(parcels)} parcels | {len(adj)} nodes | capacity = {capacity_kg} kg | depot = {depot}")
    for p in parcels:
        emit("  " + repr(p))

    emit("\n--- PHASE 2A: Merge Sort (deadline asc, priority desc) ---")
    ordered = merge_sort_parcels(parcels)
    for idx, p in enumerate(ordered, 1):
        emit(f"  {idx:2d}. {p}")

    emit(f"\n--- PHASE 2B: 0/1 Knapsack DP (capacity = {capacity_kg} kg) ---")
    best_val, picked, dp = solve_knapsack_dp(ordered, capacity_kg)
    emit(f"  DP table shape : {len(dp)} x {len(dp[0])} | Optimal priority = {best_val}")
    emit("  DP final row   : " + str(dp[-1]))
    emit("  Loaded parcels :")
    for p in picked:
        emit("    " + repr(p))
    emit(f"  Total weight = {sum(p.weight_kg for p in picked)} kg | Total priority = {best_val}")
    deferred = [p.code for p in ordered if p not in picked]
    emit("  Deferred to next trip: " + ", ".join(deferred))

    emit("\n--- PHASE 3A: Dijkstra Shortest Paths from Depot 0 ---")
    dist, parent = shortest_paths_dijkstra(adj, depot)
    for v in sorted(adj):
        emit(f"  0 -> {v}: {dist[v]:5.1f} km  | path = {trace_path(parent, v)}")

    emit("\n--- PHASE 3B: Nearest-Neighbour TSP Delivery Tour ---")
    stops = sorted({p.node for p in picked})
    stop_seq, total_km, road_seq, runs = plan_nearest_neighbour_tour(adj, depot, stops)
    emit(f"  Unique stops      : {stops}")
    emit(f"  Visit order       : {stop_seq}")
    emit(f"  Full road path    : {road_seq}")
    emit(f"  TOTAL ROUTE LENGTH: {total_km:.1f} km (Dijkstra runs: {runs})")

    with open(os.path.join(OUT_DIR, "demo_trace.txt"), "w") as f:
        f.write("\n".join(lines))
    return lines


def measure_ms(fn, *args, repeat=3):
    best = INF
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def run_benchmarks():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [10, 50, 100, 250, 500, 1000, 2000]
    records = []
    for n in sizes:
        nodes = max(15, n // 2)
        adj = make_random_graph(nodes, seed=n + 7)
        parcels = make_random_parcels(n, nodes, seed=n + 7)
        cap = 120
        t_merge = measure_ms(merge_sort_parcels, parcels)
        t_sel = measure_ms(selection_sort_parcels, parcels) if n <= 1000 else None
        ordered = merge_sort_parcels(parcels)
        t_knap = measure_ms(solve_knapsack_dp, ordered, cap, repeat=1)
        _, picked, _ = solve_knapsack_dp(ordered, cap)
        stops = sorted({p.node for p in picked})
        t_dij = measure_ms(shortest_paths_dijkstra, adj, 0)
        t_tsp = measure_ms(plan_nearest_neighbour_tour, adj, 0, stops, repeat=1)

        d, _ = shortest_paths_dijkstra(adj, 0)
        ok = all(d[v] <= d[u] + w + 1e-9 for u in adj for v, w in adj[u])
        ok = ok and [urgency_key(x) for x in ordered] == sorted(urgency_key(x) for x in parcels)

        records.append({
            "n": n,
            "nodes": nodes,
            "merge_ms": round(t_merge, 2),
            "selection_ms": round(t_sel, 2) if t_sel is not None else None,
            "knapsack_ms": round(t_knap, 2),
            "dijkstra_ms": round(t_dij, 2),
            "tsp_ms": round(t_tsp, 2),
            "stops": len(stops),
            "correct": ok,
        })
        print(
            f"n={n:5d}  merge={t_merge:6.2f}  sel={t_sel if t_sel is None else round(t_sel, 2)}  "
            f"knap={t_knap:6.2f}  dijkstra={t_dij:5.2f}  nn-tsp={t_tsp:6.2f}  ok={ok}"
        )

    with open(os.path.join(OUT_DIR, "benchmark_summary.json"), "w") as f:
        json.dump(records, f, indent=2)

    ns = [r["n"] for r in records]

    # Figure 1: Sorting comparison
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    ax.plot(ns, [r["merge_ms"] for r in records], "o-", color="#0F766E", linewidth=2, label="Merge Sort O(n log n)")
    sel_pts = [(r["n"], r["selection_ms"]) for r in records if r["selection_ms"] is not None]
    ax.plot(*zip(*sel_pts), "s--", color="#D97706", linewidth=2, label="Selection Sort O(n^2)")
    ax.set_xlabel("Number of Parcels (n)", fontsize=10)
    ax.set_ylabel("Runtime (ms)", fontsize=10)
    ax.set_title("Sorting Runtime: Merge Sort vs. Selection Sort", fontsize=11, fontweight="bold", pad=28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_sorting_benchmark.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: All pipeline stages
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=200)
    series = [
        ("merge_ms", "Merge Sort", "#0F766E"),
        ("knapsack_ms", "0/1 Knapsack DP", "#2563EB"),
        ("dijkstra_ms", "Dijkstra (1 source)", "#7C3AED"),
        ("tsp_ms", "NN-TSP Tour", "#DC2626"),
    ]
    for key, label, col in series:
        ax.plot(ns, [r[key] for r in records], "o-", color=col, linewidth=2, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Number of Parcels (n)", fontsize=10)
    ax.set_ylabel("Runtime (ms, log scale)", fontsize=10)
    ax.set_title("Pipeline Runtime Across Major Stages", fontsize=11, fontweight="bold", pad=42)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, which="both")
    ax.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_pipeline_runtime.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return records


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    run_demo()
    print("\n" + "=" * 68 + "\n PHASE 4: BENCHMARK (runtime in ms)\n" + "=" * 68)
    run_benchmarks()
    print("\nDone. Charts and results saved in /results")