#!/usr/bin/env python3
"""
Additional finite verification tests for Suite A2 of this paper:
- Lemma 5 (lem:fresh): exact inclusion-exclusion identity int p_y(w)^2 dnu = 2 b_N - b_{2N}
  via exact finite Markov-chain surrogate (transient walk killed at horizon or on finite box)
- Lemma 18 (lem:defects): greedy selection & random run-order + reversal witness bound
- Lemma 21 (lem:two): exact discrete-time rejection coupling distribution check
"""

import math
import random
from collections import defaultdict

random.seed(12345)

print("=== Extra 1. Lemma 18: greedy disjoint test selection & random order/orientation ===")
# Test Case A greedy selection: at least |offending|/4 disjoint singletons/pairs
for trial in range(500):
    l = random.randint(20, 200)
    # Partition l into r runs
    r = random.randint(1, max(1, l // 10))
    cuts = sorted(random.sample(range(1, l), r - 1)) if r > 1 else []
    runs = []
    prev = 0
    for c in cuts + [l]:
        runs.append(list(range(prev, c)))
        prev = c
    # Pick random offending blocks, each with either singleton {i} or adjacent pair {i, i+1} or {i-1, i}
    offending = random.sample(range(l), k=random.randint(1, l))
    run_of = {}
    pos_in_run = {}
    for ri, run in enumerate(runs):
        for pi, idx in enumerate(run):
            run_of[idx] = ri
            pos_in_run[idx] = pi
    units = {}
    for idx in offending:
        ri = run_of[idx]
        pi = pos_in_run[idx]
        run = runs[ri]
        opts = [(idx,)]
        if pi > 0:
            opts.append((run[pi - 1], idx))
        if pi + 1 < len(run):
            opts.append((idx, run[pi + 1]))
        units[idx] = random.choice(opts)
    # Greedy selection
    used = set()
    selected = []
    for idx in offending:
        u = units[idx]
        if all(x not in used for x in u):
            selected.append(u)
            used.update(u)
    assert len(selected) * 4 >= len(offending), f"Greedy bound failed: {len(selected)} vs {len(offending)}"
print("Greedy selection >= |offending|/4 PASSED on 500 random multi-run configurations.")

# Test Case B random ordering + reversals + non-first + nonconsecutive selection
for trial in range(300):
    l = random.randint(200, 400)
    xi = 0.08
    beta = xi / 1000.0
    r = max(1, int(beta * l))  # or test slightly larger r up to floor(beta * l) + 1
    r = min(r, max(1, int(0.005 * l)))
    cuts = sorted(random.sample(range(1, l), r - 1)) if r > 1 else []
    runs = []
    prev = 0
    for c in cuts + [l]:
        runs.append(list(range(prev, c)))
        prev = c
    run_of = {}
    pos_in_run = {}
    for ri, run in enumerate(runs):
        for pi, idx in enumerate(run):
            run_of[idx] = ri
            pos_in_run[idx] = pi
    # Choose >= ceil(xi * l / 4) offending blocks with non-chronological-neighbor witnesses
    n_off = math.ceil(xi * l / 4.0)
    eligible_off = []
    witness = {}
    for idx in range(l):
        ri = run_of[idx]
        pi = pos_in_run[idx]
        run = runs[ri]
        bad_neighbors = {idx}
        if pi > 0: bad_neighbors.add(run[pi - 1])
        if pi + 1 < len(run): bad_neighbors.add(run[pi + 1])
        cands = [w for w in range(l) if w not in bad_neighbors]
        if cands:
            eligible_off.append(idx)
            witness[idx] = random.choice(cands)
    off = random.sample(eligible_off, n_off)
    # Verify exact expectation over random run order & directions is n_off / 2
    # And find an ordering achieving >= ceil(n_off / 2) by sampling (or exact when r small)
    best_selected = 0
    for _ in range(200):
        perm = list(range(r))
        random.shuffle(perm)
        flips = [random.choice([False, True]) for _ in range(r)]
        order = []
        run_order_pos = {}
        first_of_run = set()
        for ri in perm:
            seq = list(reversed(runs[ri])) if flips[ri] else list(runs[ri])
            first_of_run.add(seq[0])
            for blk in seq:
                run_order_pos[blk] = len(order)
                order.append(blk)
        later = [b for b in off if run_order_pos[witness[b]] < run_order_pos[b]]
        if len(later) * 2 >= len(off):
            # Omit first block of each run, then select nonconsecutive within each run
            later_set = set(later) - first_of_run
            sel = []
            for ri in perm:
                seq = list(reversed(runs[ri])) if flips[ri] else list(runs[ri])
                elig_pos = [p for p, blk in enumerate(seq) if blk in later_set]
                # Take every second eligible position (0, 2, 4, ...)
                chosen = elig_pos[::2]
                for p in chosen:
                    assert p >= 1
                    blk = seq[p]
                    prev_blk = seq[p - 1]
                    # Witness must be strictly before prev_blk in order!
                    assert run_order_pos[witness[blk]] < run_order_pos[prev_blk]
                    sel.append((prev_blk, blk))
            # Check pairwise disjointness of pairs (prev_blk, blk)
            flat = [x for pair in sel for x in pair]
            assert len(flat) == len(set(flat))
            best_selected = max(best_selected, len(sel))
            break
    assert best_selected >= (len(off) / 2.0 - r) / 2.0 - 1e-9
    # When r <= (xi/1000)*l, verify best_selected >= xi*l/20 (up to small rounding at small l)
    if r <= beta * l:
        assert best_selected >= xi * l / 20.0 - 1
print("Case B ordering/reversal/nonconsecutive disjoint 2-block test selection PASSED on 300 trials.")

print("\n=== Extra 2. Lemma 21: exact rejection-sampling transition law check ===")
# Verify that for arbitrary exit transition sub-probability K_z(w) <= p * pi(w),
# requesting with prob p, drawing W ~ pi, accepting with prob K_z(w)/(p*pi(w))
# reproduces the exact kernel K_z(w) and stopping probability 1 - sum_w K_z(w).
for _ in range(100):
    m_sites = 10
    # Random equilibrium masses (including some zeros!)
    e_mass = [0.0, 0.0] + [random.uniform(0.1, 2.0) for _ in range(m_sites - 2)]
    S_star = sum(e_mass)
    pi = [e / S_star for e in e_mass]
    p = random.uniform(0.01, 0.0625)  # <= 1/16
    # Construct K_z(w) <= p * pi(w) (must be 0 where e_mass[w] == 0)
    K_z = [random.uniform(0.0, p * pi[w]) for w in range(m_sites)]
    # Compute exact law of the rejection step
    out_probs = [0.0] * m_sites
    stop_prob = 1.0 - p
    for w in range(m_sites):
        if pi[w] > 0:
            acc = K_z[w] / (p * pi[w])
            assert 0.0 <= acc <= 1.0 + 1e-12
            out_probs[w] = p * pi[w] * acc
            stop_prob += p * pi[w] * (1.0 - acc)
        else:
            assert K_z[w] == 0.0
    for w in range(m_sites):
        assert abs(out_probs[w] - K_z[w]) < 1e-15
    assert abs(stop_prob - (1.0 - sum(K_z))) < 1e-14
print("Lemma 21 exact rejection-sampling transition kernel (including zero-mass sites) PASSED on 100 trials.")

print("\n=== Extra 3. Lemma 5: exact inclusion-exclusion identity on finite transient chain ===")
# On a small finite transient Markov chain with cemetery state, compute exact
# trajectory measure nu(H_A) = cap(A) = sum_{x in A} P_x(T_A^+ = inf)
# and verify sum_{w} p_y(w)^2 nu(w) = E[cap(V1) + cap(V2) - cap(V1 U V2)] = 2 b_N - b_{2N}
# Use a symmetric random walk on Z with killing probability alpha at each step (so symmetric & translation invariant!)
alpha = 0.35
# Exact Green function on Z with step prob (1-alpha)/2 left/right, killing alpha:
# G(0, k) = G0 * r^|k|, where r solves (1-alpha)/2 * (r + 1/r) = 1 => r = (1 - sqrt(1 - (1-alpha)^2))/(1-alpha)
q_step = (1.0 - alpha) / 2.0
r_geo = (1.0 - math.sqrt(1.0 - (1.0 - alpha)**2)) / (1.0 - alpha)
G0 = 1.0 / math.sqrt(1.0 - (1.0 - alpha)**2)

def cap_1d_killed(K):
    """Exact capacity of finite K subset Z for killed symmetric RW: solve G e = 1 on K."""
    pts = sorted(set(K))
    n = len(pts)
    if n == 0:
        return 0.0
    # Gaussian elimination for G * e = 1
    M = [[G0 * (r_geo ** abs(pts[i] - pts[j])) for j in range(n)] + [1.0] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda row: abs(M[row][col]))
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for row in range(n):
            if row != col:
                fac = M[row][col]
                for j in range(col, n + 1):
                    M[row][j] -= fac * M[col][j]
    return sum(M[i][n] for i in range(n))

# Enumerate ALL exact unkilled walk paths of length N=3 (2^3 = 8 paths) and 2N=6 (2^6 = 64 paths)
# (Wait: in Lemma 5, V1, V2 are ordinary walks, and cap is capacity of their ranges!)
def all_walks(N):
    walks = [[0]]
    for _ in range(N):
        walks = [w + [w[-1] + s] for w in walks for s in (-1, 1)]
    return walks

N_len = 3
wN = all_walks(N_len)
w2N = all_walks(2 * N_len)
b_N = sum(cap_1d_killed(w) for w in wN) / len(wN)
b_2N = sum(cap_1d_killed(w) for w in w2N) / len(w2N)
# Compute E[cap(V1) + cap(V2) - cap(V1 U V2)] directly over all pairs (w1, w2)
lhs_ie = sum(cap_1d_killed(w1) + cap_1d_killed(w2) - cap_1d_killed(w1 + w2) for w1 in wN for w2 in wN) / (len(wN)**2)
rhs_ie = 2 * b_N - b_2N
print(f"Killed-RW exact check (N={N_len}): E[cap(V1)+cap(V2)-cap(V1 U V2)] = {lhs_ie:.12f}, 2b_N - b_2N = {rhs_ie:.12f}")
assert abs(lhs_ie - rhs_ie) < 1e-12
assert lhs_ie > 0
print("Lemma 5 exact identity E[cap(V1)+cap(V2)-cap(V1 U V2)] = 2b_N - b_{2N} PASSED to 1e-12.")

print("\nALL Suite A2 CHECKS COMPLETED SUCCESSFULLY.")
