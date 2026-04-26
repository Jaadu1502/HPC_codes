import threading
import time
import random
import math

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def benchmark(fn, *args):
    t0  = time.perf_counter()
    res = fn(*args)
    return res, round((time.perf_counter() - t0) * 1000, 4)

# ─────────────────────────────────────────────
#  BUBBLE SORT — Sequential
# ─────────────────────────────────────────────

def sequential_bubble_sort(arr):
    a = arr[:]
    n = len(a)
    for i in range(n):
        for j in range(0, n - i - 1):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
    return a

# ─────────────────────────────────────────────
#  BUBBLE SORT — Parallel (Odd-Even Transposition)

# ─────────────────────────────────────────────

def parallel_bubble_sort(arr, num_threads=4):
    a   = arr[:]
    n   = len(a)
    lock = threading.Lock()

    def compare_swap_chunk(start, end, phase):
        """Compare-and-swap pairs in index range [start, end)."""
        i = start
        if i % 2 != phase % 2:   # align to correct parity
            i += 1
        while i + 1 < end:
            if a[i] > a[i + 1]:
                with lock:
                    if a[i] > a[i + 1]:   # double-checked under lock
                        a[i], a[i + 1] = a[i + 1], a[i]
            i += 2

    chunk = max(1, math.ceil(n / num_threads))

    for phase in range(n):          # n phases guarantee sort
        threads = []
        for t in range(num_threads):
            s = t * chunk
            e = min(s + chunk, n)
            if s < n:
                th = threading.Thread(
                    target=compare_swap_chunk, args=(s, e, phase))
                threads.append(th)
                th.start()
        for th in threads:          # implicit barrier between phases
            th.join()

    return a

# ─────────────────────────────────────────────
#  MERGE SORT — Sequential
# ─────────────────────────────────────────────

def sequential_merge_sort(arr):
    if len(arr) <= 1:
        return arr[:]
    mid  = len(arr) // 2
    left = sequential_merge_sort(arr[:mid])
    right= sequential_merge_sort(arr[mid:])
    return merge(left, right)

def merge(left, right):
    result = []
    i = j  = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

# ─────────────────────────────────────────────
#  MERGE SORT — Parallel

# ─────────────────────────────────────────────

def parallel_merge_sort(arr, num_threads=4):
    max_depth = max(1, int(math.log2(num_threads)))

    def pms(a, depth):
        if len(a) <= 1:
            return a[:]
        if depth >= max_depth:          # fall back to sequential
            return sequential_merge_sort(a)

        mid   = len(a) // 2
        left  = [None]
        right = [None]

        tl = threading.Thread(target=lambda: left.__setitem__(0,  pms(a[:mid], depth + 1)))
        tr = threading.Thread(target=lambda: right.__setitem__(0, pms(a[mid:], depth + 1)))
        tl.start(); tr.start()
        tl.join();  tr.join()

        return merge(left[0], right[0])

    return pms(arr, 0)

# ─────────────────────────────────────────────
#  Pretty Printers
# ─────────────────────────────────────────────

PREVIEW = 20   # show at most this many elements

def preview(arr):
    if len(arr) <= PREVIEW:
        return str(arr)
    return str(arr[:PREVIEW])[:-1] + f", ... +{len(arr)-PREVIEW} more]"

def print_result(label, arr, ms):
    print(f"\n  {'─'*52}")
    print(f"  {label}")
    print(f"  Sorted  : {preview(arr)}")
    print(f"  Time    : {ms} ms")

def print_summary(rows, threads):
    print("\n" + "=" * 55)
    print("     PERFORMANCE SUMMARY")
    print("  " + "─" * 51)
    print(f"  {'Algorithm':<30} {'Time (ms)':>10}")
    print("  " + "─" * 51)
    for label, t in rows:
        print(f"  {label:<30} {t:>10}")
    print("=" * 55)

# ─────────────────────────────────────────────
#  Main — User Input
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("     Parallel Bubble Sort & Merge Sort")
    print("        (OpenMP-style via Python Threads)")
    print("=" * 55)

    # ── Input mode ───────────────────────────
    print("\nHow would you like to provide the array?")
    print("  1 → Enter elements manually")
    print("  2 → Generate random array")
    mode = input("Choice (1 / 2): ").strip()

    if mode == "1":
        raw = input("Enter space-separated integers: ").split()
        arr = list(map(int, raw))
    else:
        n    = int(input("Array size      : "))
        lo   = int(input("Min value       : "))
        hi   = int(input("Max value       : "))
        arr  = [random.randint(lo, hi) for _ in range(n)]
        print(f"Generated       : {preview(arr)}")

    threads = int(input("Number of parallel threads (e.g. 2 / 4 / 8): "))

    print(f"\nOriginal Array  : {preview(arr)}")

    # ── Bubble Sort ──────────────────────────
    print("\n" + "=" * 55)
    print("     BUBBLE SORT")
    print("=" * 55)
    seq_b, t1 = benchmark(sequential_bubble_sort, arr)
    par_b, t2 = benchmark(parallel_bubble_sort,   arr, threads)
    print_result("Sequential Bubble Sort",            seq_b, t1)
    print_result(f"Parallel   Bubble Sort ({threads}T)", par_b, t2)
    print(f"\n   Results match : {seq_b == par_b}")

    # ── Merge Sort ───────────────────────────
    print("\n" + "=" * 55)
    print("     MERGE SORT")
    print("=" * 55)
    seq_m, t3 = benchmark(sequential_merge_sort, arr)
    par_m, t4 = benchmark(parallel_merge_sort,   arr, threads)
    print_result("Sequential Merge Sort",            seq_m, t3)
    print_result(f"Parallel   Merge Sort ({threads}T)", par_m, t4)
    print(f"\n   Results match : {seq_m == par_m}")

    # ── Summary ──────────────────────────────
    rows = [
        ("Sequential Bubble Sort",          t1),
        (f"Parallel   Bubble Sort ({threads}T)", t2),
        ("Sequential Merge Sort",            t3),
        (f"Parallel   Merge Sort ({threads}T)", t4),
    ]
    print_summary(rows, threads)

    # Speedup
    bs_speedup = round(t1 / t2, 2) if t2 > 0 else "∞"
    ms_speedup = round(t3 / t4, 2) if t4 > 0 else "∞"
    print(f"\n  Bubble Sort speedup : {bs_speedup}x")
    print(f"  Merge  Sort speedup : {ms_speedup}x\n")


if __name__ == "__main__":
    main()
    