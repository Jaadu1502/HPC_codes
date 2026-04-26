import threading, time, random, math

# ── Helpers ──────────────────────────────────
def benchmark(fn, *args):
    t0 = time.perf_counter()
    res = fn(*args)
    return res, round((time.perf_counter() - t0) * 1000, 4)

def preview(arr):
    return str(arr[:20])[:-1] + f", ...+{len(arr)-20} more]" if len(arr) > 20 else str(arr)

# ── Sequential ───────────────────────────────
def seq_reduce(arr, op):
    if op == 'min': return min(arr)
    if op == 'max': return max(arr)
    if op == 'sum': return sum(arr)
    if op == 'avg': return sum(arr) / len(arr)

# ── Parallel Reduction ───────────────────────
def par_reduce(arr, op, nt=4):
    n, size = len(arr), math.ceil(len(arr) / nt)
    partial, lock = [None] * nt, threading.Lock()

    def chunk(tid):
        s, e = tid * size, min(tid * size + size, n)
        if s >= n: return
        c = arr[s:e]
        val = min(c) if op=='min' else max(c) if op=='max' else sum(c)
        with lock: partial[tid] = val

    threads = [threading.Thread(target=chunk, args=(i,)) for i in range(nt)]
    for t in threads: t.start()
    for t in threads: t.join()

    vals = [v for v in partial if v is not None]

    # Tree combine
    while len(vals) > 1:
        vals = [
            min(vals[i], vals[i+1]) if op=='min' else
            max(vals[i], vals[i+1]) if op=='max' else
            vals[i] + (vals[i+1] if i+1 < len(vals) else 0)
            for i in range(0, len(vals), 2)
        ]

    return vals[0] / n if op == 'avg' else vals[0]

# ── Main ─────────────────────────────────────
def main():
    print("=" * 50)
    print("  Parallel Reduction: Min · Max · Sum · Avg")
    print("=" * 50)

    mode = input("\n1 → Manual  2 → Random\nChoice: ").strip()
    if mode == "1":
        arr = list(map(float, input("Enter numbers: ").split()))
    else:
        n, lo, hi = int(input("Size: ")), int(input("Min: ")), int(input("Max: "))
        arr = [random.randint(lo, hi) for _ in range(n)]
        print(f"Array: {preview(arr)}")

    nt = int(input("Threads: "))
    print(f"\nArray : {preview(arr)}  |  Size: {len(arr)}  |  Threads: {nt}\n")

    print(f"{'Operation':<10} {'Seq Result':>12} {'Seq ms':>10} {'Par Result':>12} {'Par ms':>10} {'Match':>6} {'Speedup':>8}")
    print("─" * 72)

    for op in ['min', 'max', 'sum', 'avg']:
        sv, st = benchmark(seq_reduce, arr, op)
        pv, pt = benchmark(par_reduce, arr, op, nt)
        match  = "yes" if round(sv, 4) == round(pv, 4) else "no"
        speed  = f"{round(st/pt,2)if pt>0 else'∞'}x"
        print(f"{op.upper():<10} {round(sv,4):>12} {st:>10} {round(pv,4):>12} {pt:>10} {match:>6} {speed:>8}")

    print("─" * 72)

if __name__ == "__main__":
    main()