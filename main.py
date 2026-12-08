"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads one batch of cases from /input/<id>.in (or $MAKEFUN_INPUT_DIR) and
writes one answer line per case to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).

Method, chosen per case by estimated cost:
  * every usable item fits -> their total value;
  * packed-field SWAR dynamic programming over capacities (fields hold the
    best value for each weight, packed into one big integer, ten big-int
    operations per item);
  * packed-field SWAR dynamic programming over values (fields hold the
    least weight for each value);
  * meet in the middle for few items with huge capacities and values;
  * a Pareto-frontier dynamic program as a safety net.
All arithmetic is exact integer arithmetic; the program is deterministic
and uses only the Python standard library.
"""
import os
from bisect import bisect_right

_IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
_OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

_setup_cache = {}


def _setup(nfields, k):
    """Return (rep, H, ones, full) for a packing of nfields fields of k bits.

    rep has 1 in every field's least significant bit, H has the top bit
    of every field set, ones is k one-bits, and full has every field set.
    """
    key = (nfields, k)
    got = _setup_cache.get(key)
    if got is None:
        ones = (1 << k) - 1
        full = (1 << (k * nfields)) - 1
        rep = full // ones
        got = (rep, rep << (k - 1), ones, full)
        _setup_cache[key] = got
    return got


def _capacity_dp(items, W, tot_v):
    """Packed-field DP over capacities; dp[w] is the best value with
    total weight at most w. Returns dp[W]."""
    max_v = 0
    for _, v in items:
        if v > max_v:
            max_v = v
    k = (tot_v + max_v).bit_length() + 1
    rep, H, ones, full = _setup(W + 1, k)
    dp = 0
    for w, v in items:
        sh = ((dp + v * rep) << (w * k)) & full
        t = (dp + H) - sh
        m = ((t & H) >> (k - 1)) * ones
        dp = sh ^ ((dp ^ sh) & m)
    return (dp >> (W * k)) & ones


def _value_dp(items, W, tot_w):
    """Packed-field DP over values; dp[v] is the least weight reaching
    value exactly v (unreachable values sit above the total weight).
    Returns the greatest v with dp[v] at most W."""
    max_w = 0
    tot_v = 0
    for w, v in items:
        if w > max_w:
            max_w = w
        tot_v += v
    k = (2 * tot_w + max_w).bit_length() + 1
    rep, H, ones, full = _setup(tot_v + 1, k)
    inf = tot_w
    dp = inf * rep ^ inf
    lowinf = {}
    for w, v in items:
        li = lowinf.get(v)
        if li is None:
            li = inf * (((1 << (v * k)) - 1) // ones)
            lowinf[v] = li
        sh = (((dp << (v * k)) | li) + w * rep) & full
        t = (sh + H) - dp
        m = ((t & H) >> (k - 1)) * ones
        dp = sh ^ ((dp ^ sh) & m)
    t = (dp + H) - (W + 1) * rep
    good = rep & ~((t & H) >> (k - 1))
    return (good.bit_length() - 1) // k


def _mitm(items, W):
    """Few items with huge capacities and values. First try the Pareto
    frontier: it stays tiny when value does not track weight, but it
    explodes when value is nearly proportional to weight, so abort it
    as soon as it grows past _FRONTIER_CAP and fall back to meet in the
    middle, whose cost does not depend on correlation."""
    fr = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in fr if a + w <= W]
        merged = sorted(fr + new)
        out = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                out.append((a, b))
        fr = out
        if len(fr) > 800:
            return _mitm_packed(items, W)
    return fr[-1][1] if fr else 0


def _mitm_packed(items, W):
    """Meet in the middle with both halves packed into single integers
    (weight in the high bits, value in the low bits) so the sorts run on
    plain integers. tot_v fits below 2**SHIFT by construction."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]
    tot_v = 0
    for _, v in items:
        tot_v += v
    shift = max(1, tot_v.bit_length())
    vmask = (1 << shift) - 1

    def frontier(part):
        subs = [0]
        for w, v in part:
            d = (w << shift) | v
            subs += [s + d for s in subs if (s >> shift) + w <= W]
        subs.sort()
        fw = []
        fv = []
        best = -1
        for s in subs:
            v = s & vmask
            if v > best:
                best = v
                fw.append(s >> shift)
                fv.append(v)
        return fw, fv

    fw, fv = frontier(left)
    gw, gv = frontier(right)
    ans = 0
    for w, v in zip(gw, gv):
        j = bisect_right(fw, W - w) - 1
        if j >= 0:
            s = v + fv[j]
            if s > ans:
                ans = s
    return ans


def _frontier(items, W):
    """Pareto-frontier DP: keep, per weight, the best value no other
    kept pair beats. Safety net when no fast method applies."""
    fr = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in fr if a + w <= W]
        merged = sorted(fr + new)
        out = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                out.append((a, b))
        fr = out
    return fr[-1][1] if fr else 0


def _prune_same_weight(items, W):
    """For each weight, keep only the best floor(W / weight) values: an
    optimal solution takes at most that many items of one weight, and
    among them the most valuable ones."""
    by_w = {}
    for w, v in items:
        lst = by_w.get(w)
        if lst is None:
            by_w[w] = [v]
        else:
            lst.append(v)
    out = []
    for w, vs in by_w.items():
        m = W // w
        if len(vs) > m:
            vs.sort(reverse=True)
            del vs[m:]
        for v in vs:
            out.append((w, v))
    return out


def _solve_case(items, W):
    usable = []
    tot_w = 0
    tot_v = 0
    for w, v in items:
        if 0 < w <= W and v > 0:
            usable.append((w, v))
            tot_w += w
            tot_v += v
    n = len(usable)
    if n == 0 or W == 0:
        return 0
    if tot_w <= W:
        return tot_v
    if n == 2:
        return usable[0][1] if usable[0][1] >= usable[1][1] else usable[1][1]
    if n >= 500:
        usable = _prune_same_weight(usable, W)
        n = len(usable)
        tot_w = 0
        tot_v = 0
        for w, v in usable:
            tot_w += w
            tot_v += v
        if n == 0:
            return 0
        if tot_w <= W:
            return tot_v
    max_v = 0
    max_w = 0
    for w, v in usable:
        if v > max_v:
            max_v = v
        if w > max_w:
            max_w = w
    k_cap = (tot_v + max_v).bit_length() + 1
    k_val = (2 * tot_w + max_w).bit_length() + 1
    cap_bits = (W + 1) * k_cap
    val_bits = (tot_v + 1) * k_val
    cap_us = n * (1.0 + cap_bits / 3000.0)
    val_us = n * (1.0 + val_bits / 3000.0)
    mitm_us = (1 << (n // 2 + 1)) * 0.06 + 300.0 if n <= 40 else float("inf")
    best = None
    if cap_bits <= 268435456:
        best = ("cap", cap_us)
    if val_bits <= 268435456 and (best is None or val_us < best[1]):
        best = ("val", val_us)
    if n <= 40 and (best is None or mitm_us < best[1]):
        best = ("mitm", mitm_us)
    if best is None:
        return _frontier(usable, W)
    if best[0] == "cap":
        return _capacity_dp(usable, W, tot_v)
    if best[0] == "val":
        return _value_dp(usable, W, tot_w)
    return _mitm(usable, W)


def main():
    try:
        names = os.listdir(_IN_DIR)
    except OSError:
        names = []
    name = None
    for nm in names:
        if nm.endswith(".in"):
            name = nm
            break
    if name is None:
        name = names[0] if names else ""
    if name:
        with open(os.path.join(_IN_DIR, name), "rb") as f:
            data = f.read()
    else:
        data = b""
    nums = list(map(int, data.split()))
    answers = []
    if nums:
        t = nums[0]
        idx = 1
        for _ in range(t):
            if idx + 1 >= len(nums):
                break
            n = nums[idx]
            W = nums[idx + 1]
            idx += 2
            items = []
            for _ in range(n):
                if idx + 1 >= len(nums):
                    break
                items.append((nums[idx], nums[idx + 1]))
                idx += 2
            answers.append(_solve_case(items, W))
    if name.endswith(".in"):
        out_name = name[:-3] + ".out"
    elif name:
        out_name = name + ".out"
    else:
        out_name = "out.out"
    if not os.path.isdir(_OUT_DIR):
        os.makedirs(_OUT_DIR, exist_ok=True)
    with open(os.path.join(_OUT_DIR, out_name), "w") as f:
        f.write("\n".join(map(str, answers)))
        if answers:
            f.write("\n")


if __name__ == "__main__":
    main()
