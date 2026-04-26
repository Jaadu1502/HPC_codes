import threading
from collections import deque
import time

# ─────────────────────────────────────────────
#  Graph / Tree Builder
# ─────────────────────────────────────────────

class Graph:
    def __init__(self, vertices):
        self.V = vertices
        self.adj = {i: [] for i in range(vertices)}

    def add_edge(self, u, v):
        self.adj[u].append(v)
        self.adj[v].append(u)  # undirected

    def display(self):
        print("\n Adjacency List:")
        for node in range(self.V):
            print(f"  {node} → {self.adj[node]}")

# ─────────────────────────────────────────────
#  Sequential BFS
# ─────────────────────────────────────────────

def sequential_bfs(graph, start):
    visited = [False] * graph.V
    order   = []
    queue   = deque([start])
    visited[start] = True

    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph.adj[node]:
            if not visited[neighbor]:
                visited[neighbor] = True
                queue.append(neighbor)
    return order

# ─────────────────────────────────────────────
#  Parallel BFS  (level-synchronised, threads
#                 process each frontier level)
# ─────────────────────────────────────────────

def parallel_bfs(graph, start, num_threads=4):
    visited = [False] * graph.V
    order   = []
    lock    = threading.Lock()

    visited[start] = True
    frontier = [start]

    while frontier:
        next_frontier = []
        nf_lock       = threading.Lock()

        # Split current frontier among threads
        chunks = [frontier[i::num_threads] for i in range(num_threads)]

        def process_chunk(chunk):
            local_next = []
            for node in chunk:
                with lock:
                    order.append(node)
                for neighbor in graph.adj[node]:
                    with lock:
                        if not visited[neighbor]:
                            visited[neighbor] = True
                            local_next.append(neighbor)
            with nf_lock:
                next_frontier.extend(local_next)

        threads = [threading.Thread(target=process_chunk, args=(c,))
                   for c in chunks if c]
        for t in threads: t.start()
        for t in threads: t.join()

        frontier = next_frontier

    return order

# ─────────────────────────────────────────────
#  Sequential DFS
# ─────────────────────────────────────────────

def sequential_dfs(graph, start):
    visited = [False] * graph.V
    order   = []

    def dfs(node):
        visited[node] = True
        order.append(node)
        for neighbor in graph.adj[node]:
            if not visited[neighbor]:
                dfs(neighbor)

    dfs(start)
    return order

# ─────────────────────────────────────────────
#  Parallel DFS 
# ─────────────────────────────────────────────

def parallel_dfs(graph, start, num_threads=4):
    visited = [False] * graph.V
    order   = []
    lock    = threading.Lock()
    sem     = threading.Semaphore(num_threads)

    def dfs(node):
        with lock:
            if visited[node]:
                return
            visited[node] = True
            order.append(node)

        threads = []
        for neighbor in graph.adj[node]:
            with lock:
                already = visited[neighbor]
            if not already:
                sem.acquire()
                def task(n=neighbor):
                    try:
                        dfs(n)
                    finally:
                        sem.release()
                t = threading.Thread(target=task)
                threads.append(t)
                t.start()

        for t in threads:
            t.join()

    dfs(start)
    return order

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def benchmark(fn, *args):
    t0  = time.perf_counter()
    res = fn(*args)
    return res, round((time.perf_counter() - t0) * 1000, 4)

def print_result(label, order, ms):
    print(f"\n  {'─'*40}")
    print(f"  {label}")
    print(f"  Traversal : {order}")
    print(f"  Time      : {ms} ms")

# ─────────────────────────────────────────────
#  Main – User Input
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("     Parallel BFS & DFS using Python Threads")
    print("=" * 55)

    # ── Graph setup ──────────────────────────
    V = int(input("\nEnter number of vertices : "))
    E = int(input("Enter number of edges    : "))

    g = Graph(V)

    print(f"\nEnter {E} edges as  'u v'  (0-indexed, 0 to {V-1}):")
    for i in range(E):
        line = input(f"  Edge {i+1}: ").split()
        u, v = int(line[0]), int(line[1])
        g.add_edge(u, v)

    g.display()

    start = int(input(f"\nEnter start vertex (0 to {V-1}): "))
    threads = int(input("Enter number of parallel threads (e.g. 2 / 4): "))

    # ── BFS ──────────────────────────────────
    print("\n" + "=" * 55)
    print("    BREADTH-FIRST SEARCH (BFS)")
    print("=" * 55)
    seq_bfs,  t1 = benchmark(sequential_bfs, g, start)
    par_bfs,  t2 = benchmark(parallel_bfs,   g, start, threads)
    print_result("Sequential BFS", seq_bfs, t1)
    print_result(f"Parallel BFS ({threads} threads)", par_bfs, t2)

    # ── DFS ──────────────────────────────────
    print("\n" + "=" * 55)
    print("    DEPTH-FIRST SEARCH (DFS)")
    print("=" * 55)
    seq_dfs,  t3 = benchmark(sequential_dfs, g, start)
    par_dfs,  t4 = benchmark(parallel_dfs,   g, start, threads)
    print_result("Sequential DFS", seq_dfs, t3)
    print_result(f"Parallel DFS ({threads} threads)", par_dfs, t4)

    # ── Summary ──────────────────────────────
    print("\n" + "=" * 55)
    print("     PERFORMANCE SUMMARY")
    print("  " + "─" * 51)
    print(f"  {'Algorithm':<28} {'Time (ms)':>10}")
    print("  " + "─" * 51)
    for label, t in [("Sequential BFS", t1),
                     (f"Parallel BFS ({threads}T)", t2),
                     ("Sequential DFS", t3),
                     (f"Parallel DFS ({threads}T)", t4)]:
        print(f"  {label:<28} {t:>10}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()