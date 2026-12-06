import struct, sys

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
        body = data[off + 12:off + rs]
        pos = list(struct.unpack_from("<%di" % T, body, 0))
        cnt = list(struct.unpack_from("<%di" % T, body, 4 * T))
        sel = list(struct.unpack_from("<%di" % (T * 512), body, 8 * T))
        recs.append({"cache": cache, "T": T, "pass": p, "pos": pos, "cnt": cnt, "sel": sel})
        off += rs
    return recs

A = records(sys.argv[1])
B = records(sys.argv[2])
# Build (pos, token_index) -> selected-set frozenset for each.
def index(recs):
    m = {}
    for r in recs:
        for t in range(r["T"]):
            pos = r["pos"][t]
            s = frozenset(r["sel"][t * 512:(t + 1) * 512])
            m[(r["pass"], pos)] = (r["cnt"][t], s)
    return m

ia, ib = index(A), index(B)
common = set(ia) & set(ib)
same = diff = 0
first = None
for k in sorted(common):
    if ia[k][1] == ib[k][1]:
        same += 1
    else:
        diff += 1
        if first is None:
            first = k
print("A", sys.argv[1], len(A), "recs;  B", sys.argv[2], len(B), "recs")
print("common (pass,pos) keys:", len(common), " same-set:", same, " diff-set:", diff)
print("first diff key:", first)
# How many keys exist in only one side (generation length / divergence):
print("only-in-A:", len(set(ia) - set(ib)), " only-in-B:", len(set(ib) - set(ia)))