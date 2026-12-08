"""Exact 0/1 knapsack solver (Python 3.13, stdlib only).

Reads one batch from /input/<id>.in (the only file in /input) and writes one
answer line per case to /output/<id>.out.  Env overrides KNAPSACK_INPUT_DIR /
KNAPSACK_OUTPUT_DIR exist only so the program can be run locally.

Every case meets at least one of four bounds (n = usable items, i.e. weight
<= W and value > 0): n*W <= 2,000,000, n*total_value <= 2,000,000, n <= 30,
or every usable item fits.  The solver picks the cheapest exact method per
case: all-fit sum, SWAR-packed DP over capacities, SWAR-packed DP over
values, or meet-in-the-middle.

The DPs pack one lane per capacity (or value) into a single Python int and
run the transition with a handful of big-int ops, which CPython executes in
C.  A lane holds a value < 2**(B-1) with its top bit kept as a guard, so a
lane-wise max/min needs no cross-lane carry: with H the mask of every
lane's top bit, ((a|H)-b)&H marks the lanes where a>=b, and expanding those
bits to full lanes selects the winner per lane.
"""

import glob
import os
import struct
import sys
from bisect import bisect_right

MASK40 = (1 << 40) - 1


def solve_cap(ws, vs, W, tot_v):
    """SWAR DP over capacities: lane c = best value with weight <= c."""
    lanes = W + 1
    B = tot_v.bit_length() + 1
    rep = ((1 << (B * lanes)) - 1) // ((1 << B) - 1)
    H = rep << (B - 1)
    lanemask = (1 << (B * lanes)) - 1
    dp = 0
    keep = {}
    for w, v in zip(ws, vs):
        m = keep.get(w)
        if m is None:
            m = lanemask ^ ((1 << (w * B)) - 1)
            keep[w] = m
        cand = ((dp << (w * B)) + v * rep) & m
        ge = ((dp | H) - cand) & H
        sel = ge - (ge >> (B - 1))
        dp = (dp & sel) | (cand & ~sel)
    return (dp >> (W * B)) & ((1 << B) - 1)


def solve_val(ws, vs, W, tot_v):
    """SWAR DP over values: lane u = least weight achieving value u."""
    lanes = tot_v + 1
    B = 64
    rep = ((1 << (B * lanes)) - 1) // ((1 << B) - 1)
    H = rep << 63
    lanemask = (1 << (B * lanes)) - 1
    INF = 1 << 62
    infrep = INF * rep
    dp = infrep - INF  # lane 0 = 0, the rest INF
    masks = {}
    for w, v in zip(ws, vs):
        m = masks.get(v)
        if m is None:
            vb = v * B
            low = (1 << vb) - 1
            m = (lanemask ^ low, infrep & low)
            masks[v] = m
        high, lowinf = m
        cand = (((dp << (v * B)) + w * rep) & high) | lowinf
        ge = ((dp | H) - cand) & H
        sel = ge - (ge >> 63)
        dp = (cand & sel) | (dp & ~sel)
    raw = dp.to_bytes(lanes * 8, "little")
    weights = struct.unpack("<%dQ" % lanes, raw)
    for u in range(tot_v, -1, -1):
        if weights[u] <= W:
            return u
    return 0


def _subsets(ws, vs):
    """All subset sums of a half, packed as one int: weight<<40 | value."""
    sums = [0]
    for w, v in zip(ws, vs):
        p = (w << 40) | v
        sums += [s + p for s in sums]
    return sums


def solve_mitm(ws, vs, W):
    """Meet in the middle: split, enumerate, sort + prune, bisect."""
    n = len(ws)
    h = n // 2
    left = _subsets(ws[:h], vs[:h])
    right = _subsets(ws[h:], vs[h:])
    right.sort()
    rw = []
    rv = []
    best = -1
    for p in right:
        v = p & MASK40
        if v > best:
            best = v
            rw.append(p >> 40)
            rv.append(v)
    ans = 0
    for p in left:
        w = p >> 40
        if w > W:
            continue
        v = p & MASK40
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(ws, vs, W, tot_w, tot_v):
    n = len(ws)
    if n == 0:
        return 0
    if tot_w <= W:
        return tot_v
    if n > 4 * W:
        # Per weight only the W//w most valuable items can ever be taken
        # (any optimal set takes at most W//w of weight w, and the best
        # ones); drop the rest before choosing a method.
        groups = {}
        for w, v in zip(ws, vs):
            g = groups.get(w)
            if g is None:
                groups[w] = [v]
            else:
                g.append(v)
        ws = []
        vs = []
        tot_w = 0
        tot_v = 0
        for w, g in groups.items():
            g.sort(reverse=True)
            k = W // w
            if len(g) > k:
                del g[k:]
            ws.extend([w] * len(g))
            vs.extend(g)
            tot_w += w * len(g)
            tot_v += sum(g)
        n = len(ws)
    # Rough word-op cost of each exact method; pick the cheapest one whose
    # bound the case meets.
    best = None
    cap_cells = n * (W + 1)
    if cap_cells <= 2000000:
        cost = cap_cells * (tot_v.bit_length() + 1)
        best = (cost, 0)
    val_cells = n * (tot_v + 1)
    if val_cells <= 2000000:
        cost = val_cells * 64
        if best is None or cost < best[0]:
            best = (cost, 1)
    if n <= 30:
        cost = (1 << (n // 2)) * 64
        if best is None or cost < best[0]:
            best = (cost, 2)
    if best is None:  # unreachable under the stated bounds; stay exact
        return solve_mitm(ws, vs, W) if n <= 30 else solve_cap(ws, vs, W, tot_v)
    if best[1] == 0:
        return solve_cap(ws, vs, W, tot_v)
    if best[1] == 1:
        return solve_val(ws, vs, W, tot_v)
    return solve_mitm(ws, vs, W)


def main():
    in_dir = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
    out_dir = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")
    files = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if not files:
        return 0
    in_path = files[0]
    stem = os.path.splitext(os.path.basename(in_path))[0]
    with open(in_path, "rb") as f:
        data = f.read()
    a = list(map(int, data.split()))
    p = 1
    out = []
    for _ in range(a[0]):
        n_in = a[p]
        W = a[p + 1]
        p += 2
        ws = []
        vs = []
        tot_w = 0
        tot_v = 0
        for _ in range(n_in):
            w = a[p]
            v = a[p + 1]
            p += 2
            if w <= W and v > 0:
                ws.append(w)
                vs.append(v)
                tot_w += w
                tot_v += v
        out.append(str(solve_case(ws, vs, W, tot_w, tot_v)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
