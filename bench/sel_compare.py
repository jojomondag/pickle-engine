import struct, sys
from collections import Counter

def records(path):
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    recs = []
    n = len(data)
    while off + 12 <= n:
        cache, T, p = struct.unpack_from("<iii", data, off)
        rs = 12 + 8 * T + 2048 * T
        if off + rs > n:
            break
        recs.append((cache, T, p, data[off:off + rs]))
        off += rs
    return recs

a = records(sys.argv[1])
b = records(sys.argv[2])
print("A", sys.argv[1], len(a), "recs")
print("B", sys.argv[2], len(b), "recs")
n = min(len(a), len(b))
diff = 0
first = -1
passes = Counter()
for i in range(n):
    if a[i][3] != b[i][3]:
        diff += 1
        passes[a[i][2]] += 1
        if first < 0:
            first = i
print("compared", n, "differing", diff, "first_diff_rec", first)
print("diff by pass (0=prefill,1=decode,2=verify):", dict(passes))