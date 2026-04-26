import threading, time, random, math

# ── Helpers ──────────────────────────────────
def benchmark(fn, *args):
    t0 = time.perf_counter()
    res = fn(*args)
    return res, round((time.perf_counter() - t0) * 1000, 4)

def preview(arr):
    return str(arr[:10])[:-1] + f", ...+{len(arr)-10} more]" if len(arr) > 10 else str(arr)

# ── Sequential Vector Addition ───────────────
def seq_vector_add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

# ── Parallel Vector Addition (CUDA-style) ────
# CUDA analogy:
#   Each thread = one CUDA thread
#   Each chunk  = one CUDA block
#   Grid of blocks covers entire vector
#
# __global__ void vectorAdd(int *a, int *b, int *c, int n) {
#     int i = blockIdx.x * blockDim.x + threadIdx.x;
#     if (i < n) c[i] = a[i] + b[i];
# }

def par_vector_add(a, b, nt=4):
    n      = len(a)
    result = [0] * n
    size   = math.ceil(n / nt)   # block size

    def cuda_thread(tid):         # simulates a CUDA block
        start = tid * size
        end   = min(start + size, n)
        for i in range(start, end):
            result[i] = a[i] + b[i]   # independent — no lock needed

    threads = [threading.Thread(target=cuda_thread, args=(i,)) for i in range(nt)]
    for t in threads: t.start()
    for t in threads: t.join()

    return result

# ── Main ─────────────────────────────────────
def main():
    print("=" * 50)
    print("   CUDA-style Parallel Vector Addition")
    print("=" * 50)

    mode = input("\n1 → Manual  2 → Random\nChoice: ").strip()

    if mode == "1":
        a = list(map(int, input("Enter vector A: ").split()))
        b = list(map(int, input("Enter vector B: ").split()))
        if len(a) != len(b):
            print(" Vectors must be the same length!"); return
    else:
        n  = int(input("Vector size : "))
        lo = int(input("Min value   : "))
        hi = int(input("Max value   : "))
        a  = [random.randint(lo, hi) for _ in range(n)]
        b  = [random.randint(lo, hi) for _ in range(n)]
        print(f"Vector A : {preview(a)}")
        print(f"Vector B : {preview(b)}")

    nt = int(input("Threads (CUDA blocks) : "))

    # ── Run ──────────────────────────────────
    seq_res, st = benchmark(seq_vector_add, a, b)
    par_res, pt = benchmark(par_vector_add, a, b, nt)

    match   = "yes" if seq_res == par_res else "no"
    speedup = f"{round(st/pt, 2) if pt > 0 else '∞'}x"

    # ── Output ───────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  Vector size     : {len(a)}")
    print(f"  Threads/Blocks  : {nt}")
    print(f"{'─'*50}")
    print(f"  A               : {preview(a)}")
    print(f"  B               : {preview(b)}")
    print(f"  A + B (seq)     : {preview(seq_res)}")
    print(f"  A + B (par)     : {preview(par_res)}")
    print(f"{'─'*50}")
    print(f"  {'Mode':<20} {'Time (ms)':>10}")
    print(f"  {'─'*32}")
    print(f"  {'Sequential':<20} {st:>10}")
    print(f"  {'Parallel (CUDA)':<20} {pt:>10}")
    print(f"  {'─'*32}")
    print(f"  Match: {match}   Speedup: {speedup}")
    print(f"{'─'*50}\n")

if __name__ == "__main__":
    main()