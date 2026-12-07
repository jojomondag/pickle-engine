#!/usr/bin/env python3
"""Iteration 33 W2: write a copy of a real_label.py .lab.npz whose candidate set (cid/cval) is the top-K of a
recall_cands.py file, so tools/dadapt/train.py (W5's selector-head training and qrounds estimate) can be run on a
wider candidate set unchanged.  usage: recall_widen.py <lab.npz> <cands.npz> <K> <out.npz>
PRIVATE (per-token data from the user's turns): keep the output in ~/scratch."""
import sys
import numpy as np

lab, cands, K, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
z = np.load(lab); c = np.load(cands)
d = {k: z[k] for k in z.files}
d["cid"] = np.ascontiguousarray(c["top_id"][:, :K]).astype(np.int32)
d["cval"] = np.ascontiguousarray(c["top_l"][:, :K]).astype(np.float32)
np.savez(out, **d)
print(out, d["cid"].shape)
