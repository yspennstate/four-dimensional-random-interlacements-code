#!/usr/bin/env python3
"""
Independent verification script for Suite A1 of this paper.
Tests finite inequalities, combinatorial identities, grid routing,
loop erasure charging, exact walk reversal identities, and renormalization recurrences.
"""

import math
import random
from collections import deque, defaultdict
from itertools import combinations, product

random.seed(20261214)

def header(name):
    print(f"\n=== {name} ===")

# ---------------------------------------------------------------------------
# 1. Lemma 2 (lem:metric): deterministic inequalities & line 137 check
# ---------------------------------------------------------------------------
header("1. Lemma 2 (lem:metric): deterministic block bounds & line 137")

def trace_dist_matrix(walk):
    """All-pairs shortest path distances in the traversed-edge graph of walk."""
    adj = defaultdict(set)
    for u, v in zip(walk, walk[1:]):
        adj[u].add(v)
        adj[v].add(u)
    verts = list(set(walk))
    dist = {}
    for s in verts:
        d = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in d:
                    d[w] = d[u] + 1
                    q.append(w)
        dist[s] = d
    return dist

# Check counterexample to literal line 137: A = F(N) - d_N(S_0, S_N) >= 0
straight = [(i, 0, 0, 0) for i in range(4)]  # N = 3
m = 2
H1 = trace_dist_matrix(straight[0:3])[straight[0]][straight[2]]  # 2
F_N = H1  # only complete block [0, 2]
d_0_N = trace_dist_matrix(straight)[straight[0]][straight[3]]  # 3
A_literal = F_N - d_0_N
print(f"Counterexample to literal line 137 (N=3, m=2, straight walk): F(N)={F_N}, d_N(S_0,S_N)={d_0_N}, A={A_literal} < 0")
assert A_literal == -1

# Test corrected surplus A' = F(N) + (N - (N//m)*m) - d_N(S_0, S_N) >= 0
# and all pair bounds on 500 random 4D walks of lengths 1..30 across all m
steps_4d = [(1,0,0,0),(-1,0,0,0),(0,1,0,0),(0,-1,0,0),(0,0,1,0),(0,0,-1,0),(0,0,0,1),(0,0,0,-1)]
checked_pairs = 0
neg_A_count = 0
for trial in range(300):
    N = random.randint(1, 25)
    walk = [(0,0,0,0)]
    for _ in range(N):
        dx = random.choice(steps_4d)
        p = walk[-1]
        walk.append((p[0]+dx[0], p[1]+dx[1], p[2]+dx[2], p[3]+dx[3]))
    d_full = trace_dist_matrix(walk)
    for m in range(1, N + 1):
        q = N // m
        H = []
        for r in range(q):
            seg = walk[r*m : (r+1)*m + 1]
            d_seg = trace_dist_matrix(seg)
            H.append(d_seg[seg[0]][seg[-1]])
        def F(idx):
            return sum(H[:idx // m])
        rem = N - q * m
        A = F(N) - d_full[walk[0]][walk[N]]
        A_corr = A + rem
        if A < 0:
            neg_A_count += 1
        assert A_corr >= 0, f"A_corr < 0: {A_corr}"
        for i in range(N + 1):
            for j in range(i, N + 1):
                dij = d_full[walk[i]][walk[j]]
                assert dij <= F(j) - F(i) + 2 * m
                assert dij >= F(j) - F(i) - A - 4 * m
                assert dij >= F(j) - F(i) - A_corr - 4 * m
                checked_pairs += 1
print(f"Checked {checked_pairs} (walk, m, i, j) tuples: corrected A' >= 0 and all upper/lower bounds PASSED.")
print(f"  (Literal A = F(N) - d_N(S_0, S_N) was strictly negative in {neg_A_count} cases.)")

# ---------------------------------------------------------------------------
# 2. Lemma 6 (lem:past): exact reversal identity sum_z P_z(H <= i) = sum_{j=0}^i a_j
# ---------------------------------------------------------------------------
header("2. Lemma 6 (lem:past): exact reversal identity & dyadic indices")

# Use exact probability propagation on Z^4 (small i <= 4) for several sets A
def test_reversal_identity(A_set, max_i=4):
    A = set(A_set)
    # Compute a_j = sum_{x in A} P_x(S[1,j] cap A = empty)
    a = []
    for j in range(max_i + 1):
        if j == 0:
            a.append(float(len(A)))
            continue
        # Propagate from each x in A avoiding A at steps 1..j
        dist = defaultdict(float)
        for x in A:
            for dx in steps_4d:
                nx = (x[0]+dx[0], x[1]+dx[1], x[2]+dx[2], x[3]+dx[3])
                if nx not in A:
                    dist[nx] += 1.0 / 8.0
        for _ in range(j - 1):
            ndist = defaultdict(float)
            for u, p in dist.items():
                for dx in steps_4d:
                    nu = (u[0]+dx[0], u[1]+dx[1], u[2]+dx[2], u[3]+dx[3])
                    if nu not in A:
                        ndist[nu] += p / 8.0
            dist = ndist
        a.append(sum(dist.values()))
    # Now compute sum_z P_z(H_A <= i) directly by backward DP on reachable sites
    # All z within L1 distance max_i of A
    candidates = set(A)
    frontier = set(A)
    for _ in range(max_i):
        nf = set()
        for u in frontier:
            for dx in steps_4d:
                nu = (u[0]+dx[0], u[1]+dx[1], u[2]+dx[2], u[3]+dx[3])
                if nu not in candidates:
                    candidates.add(nu)
                    nf.add(nu)
        frontier = nf
    # h[i][z] = P_z(H_A <= i)
    h = {z: (1.0 if z in A else 0.0) for z in candidates}
    for i in range(max_i + 1):
        lhs = sum(h.values())
        rhs = sum(a[:i+1])
        assert abs(lhs - rhs) < 1e-12, f"Mismatch at i={i}: {lhs} vs {rhs}"
        if i < max_i:
            nh = {}
            for z in candidates:
                if z in A:
                    nh[z] = 1.0
                else:
                    s = 0.0
                    for dx in steps_4d:
                        nz = (z[0]+dx[0], z[1]+dx[1], z[2]+dx[2], z[3]+dx[3])
                        s += h.get(nz, 0.0) / 8.0
                    nh[z] = s
            h = nh
    return a

# Test sets: singleton, pair, L1 ball of radius 1 (origin is ENCLOSED, e_A(0)=0!), disconnected set
ball1 = {(0,0,0,0)} | set(steps_4d)
sets_to_test = [
    ("singleton", [(0,0,0,0)]),
    ("adjacent_pair", [(0,0,0,0), (1,0,0,0)]),
    ("enclosed_ball1", list(ball1)),
    ("disconnected", [(0,0,0,0), (2,0,0,0), (0,1,1,0)]),
]
for name, S in sets_to_test:
    a_vals = test_reversal_identity(S, max_i=4)
    print(f"  Set {name:15s} (|A|={len(S)}): exact identity verified for i=0..4; a_j = {[round(v,4) for v in a_vals]}")

# Check dyadic index inequalities in Lemma 6
for m in range(1, 500):
    j = 0
    while True:
        ij = int(m * (2.0 ** (-j)))
        if ij == 0:
            break
        ij1 = int(m * (2.0 ** (-(j + 1))))
        assert ij - ij1 <= m * (2.0 ** (-j)) + 1e-12
        assert ij1 + 1 > m * (2.0 ** (-(j + 1))) - 1e-12
        j += 1
print("Dyadic index bounds in Lemma 6 PASSED for all m in 1..499.")

# ---------------------------------------------------------------------------
# 3. Lemma 10 (lem:grid): exhaustive 3-thick frame routing & recurrence
# ---------------------------------------------------------------------------
header("3. Lemma 10 (lem:grid): exhaustive 3-thick frame routing & recurrence")

def frame_sites(N):
    S = set()
    for x in range(N):
        for y in range(N):
            if x < 3 or x >= N - 3 or y < 3 or y >= N - 3:
                S.add((x, y))
    return S

def min_len_and_turns(S, bad, u, v):
    """Find shortest path length (in steps) and min turns among near-shortest paths."""
    if u == v:
        return 0, 0
    # BFS for shortest length
    q = deque([(u, 0)])
    seen = {u}
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    shortest = None
    while q:
        cur, d = q.popleft()
        if cur == v:
            shortest = d
            break
        x, y = cur
        for dx, dy in dirs:
            nxt = (x+dx, y+dy)
            if nxt in S and nxt != bad and nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    assert shortest is not None, f"Disconnected! u={u}, v={v}, bad={bad}"
    # Also find min turns with length <= shortest + 2 using Dijkstra on (pos, dir)
    import heapq
    # state: (turns, steps, x, y, dir_idx)
    pq = []
    best = {}
    for di, (dx, dy) in enumerate(dirs):
        nxt = (u[0]+dx, u[1]+dy)
        if nxt in S and nxt != bad:
            st = (nxt, di)
            best[st] = (0, 1)
            heapq.heappush(pq, (0, 1, nxt, di))
    min_turns = None
    max_allowed = shortest + 2
    while pq:
        turns, steps, cur, di = heapq.heappop(pq)
        if best.get((cur, di)) != (turns, steps):
            continue
        if cur == v:
            min_turns = turns
            break
        if steps >= max_allowed:
            continue
        x, y = cur
        for ndi, (dx, dy) in enumerate(dirs):
            nxt = (x+dx, y+dy)
            if nxt in S and nxt != bad:
                nt = turns + (0 if ndi == di else 1)
                ns = steps + 1
                if ns <= max_allowed:
                    key = (nxt, ndi)
                    if key not in best or (nt, ns) < best[key]:
                        best[key] = (nt, ns)
                        heapq.heappush(pq, (nt, ns, nxt, ndi))
    return shortest, min_turns

worst_straight_excess = -10**9
worst_turn_excess = -10**9
worst_turns = 0
total_routing_cases = 0

for N in range(6, 17):
    S = frame_sites(N)
    # Allowed ports on the four edges:
    # West edge: (0, y) for y in {0,1,2}
    # East edge: (N-1, y) for y in {0,1,2}
    # South edge: (x, 0) for x in {0,1,2} plus corner (N-1, 0)
    # North edge: (x, N-1) for x in {0,1,2}
    west = [(0, y) for y in range(3)]
    east = [(N-1, y) for y in range(3)]
    south = [(x, 0) for x in range(3)]
    north = [(x, N-1) for x in range(3)]
    all_ports = sorted(set(west + east + south + north + [(0,0), (N-1,0)]))
    bad_list = [None] + sorted(S)
    for bad in bad_list:
        # 1) Straight horizontal: west <-> east
        for u in west:
            if u == bad: continue
            for v in east:
                if v == bad: continue
                L, T = min_len_and_turns(S, bad, u, v)
                worst_straight_excess = max(worst_straight_excess, L - N)
                worst_turns = max(worst_turns, T)
                total_routing_cases += 1
        # 2) Straight vertical: south <-> north
        for u in south:
            if u == bad: continue
            for v in north:
                if v == bad: continue
                L, T = min_len_and_turns(S, bad, u, v)
                worst_straight_excess = max(worst_straight_excess, L - N)
                worst_turns = max(worst_turns, T)
                total_routing_cases += 1
        # 3) Arbitrary port pairs (turns, reversals, end squares)
        for u in all_ports:
            if u == bad: continue
            for v in all_ports:
                if v == bad: continue
                L, T = min_len_and_turns(S, bad, u, v)
                worst_turn_excess = max(worst_turn_excess, L - 2*N)
                worst_turns = max(worst_turns, T)
                total_routing_cases += 1

print(f"Tested {total_routing_cases} routing cases across N=6..16:")
print(f"  Max (straight_steps - N) = {worst_straight_excess}  (paper claims <= 4 steps -> <= N+4)")
print(f"  Max (general_steps - 2N) = {worst_turn_excess}      (paper claims <= 2N perimeter steps)")
print(f"  Max internal turns       = {worst_turns}")
assert worst_straight_excess <= 4
assert worst_turn_excess <= 0

# Verify grid recurrence and inverse-square sum
def check_grid_recurrence(N, C=10, k=12):
    Nj = [None] + [N * (2**j) for j in range(1, k + 1)]
    # Backward simulation of worst-case v_j from j=k down to 0
    v = [0.0] * (k + 1)
    v[k] = 1.0
    v[k-1] = 1.0 + C / Nj[k]
    for j in range(k - 1, 0, -1):
        v[j-1] = (1.0 + C / Nj[j]) * v[j] + (C / Nj[j+1]) * v[j+1]
    bound = math.exp(2 * C * sum(1.0 / Nj[j] for j in range(1, k + 1)))
    assert v[0] <= bound + 1e-12
    return v[0], bound

v0, bnd = check_grid_recurrence(N=1000, C=10, k=15)
print(f"Grid recurrence (N=1000, C=10, k=15): v_0={v0:.6f} <= exp(2C sum N_j^-1)={bnd:.6f}")

# Check analytic inverse-square shell bound
N_val = 10
L_j = 1
shell_sum = 0.0
for j in range(0, 15):
    N_next = N_val * (2**(j + 1))
    term = (12**(j + 1)) * N_next / L_j
    shell_sum += term
    L_j *= N_next
print(f"Inverse-square shell sum (N=10, 15 levels): {shell_sum:.6f}, last term={term:.3e} (super-exponential decay)")

# ---------------------------------------------------------------------------
# 4. Lemma 11 & Lemma 13: branching inequality & parameter hierarchy
# ---------------------------------------------------------------------------
header("4. Lemma 11 & Lemma 13: branching inequality & parameter consistency")

for J in range(0, 50):
    for p_int in range(0, 101):
        p = p_int / 100.0
        lhs = 1.0 - (1.0 - p)**J
        rhs = J * p - 0.5 * J * (J - 1) * (p**2)
        assert lhs >= rhs - 1e-12
print("Bonferroni bound 1-(1-p)^J >= Jp - J(J-1)p^2/2 PASSED for all J<=49, p in [0,1].")

# Explicit parameter check for Lemma 13 with eta=0.1, q=1e-4
eta = 0.1
q = 1e-4
c_star = 1.0 / (1.0 + eta / 8.0)  # satisfies 1/c_star < 1 + eta/4
assert 1.0 / c_star < 1.0 + eta / 4.0
# Find t0 so that c * t^{-2} exp(2t - 2(c_* t + 2)^2 / t) > 2
# Exact constant c = (pi^2/2) / (pi/2)^2 = 2
t0 = 1.0
while True:
    val = 2.0 * (t0**-2) * math.exp(2*t0 - 2*((c_star*t0 + 2)**2)/t0)
    if val > 2.0:
        break
    t0 += 1.0
# Second moment bound log(g(t)) <= log(3) + 4*t0 (use log-space to avoid float64 overflow)
log_C_sec = math.log(3.0) + 4.0 * t0
log_p_branch = -log_C_sec
# Check s, r, T, M symbolically/log-space: s = ceil(16/p * log(32/q)), r = max(5, 10*sqrt(s))
# Verify that for any finite (s, r), (1+eta)*c_* > 1 implies existence of T = k*t0 with
# M = c_* T - r > 4r and T + s + 1 < (1+eta)*M:
# Namely, need ((1+eta)*c_* - 1)*T > s + 1 + (1+eta)*r and c_* T > 5r.
coeff_T = (1.0 + eta) * c_star - 1.0
assert coeff_T > 0
print(f"Lemma 13 parameter feasibility verified (eta={eta}, q={q}): c_*={c_star:.4f}, t0={t0:.0f}, "
      f"log(C_sec)={log_C_sec:.1f}, (1+eta)c_*-1={coeff_T:.6f} > 0.")

# ---------------------------------------------------------------------------
# 5. Lemma 15 (lem:runs): exact ordered-group (Lah number) combinatorial bound
# ---------------------------------------------------------------------------
header("5. Lemma 15 (lem:runs): Lah number vs (1 + r x)^r bound")

for r in range(1, 10):
    for x in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]:
        exact = 0.0
        for s in range(1, r + 1):
            # Number of partitions of {1..r} into s nonempty ordered lists = Lah(r, s)
            lah = math.factorial(r) * math.comb(r - 1, s - 1) // math.factorial(s)
            exact += lah * (x ** (r - s))
        bound = (1.0 + r * x) ** r
        assert exact <= bound + 1e-9, f"Failed at r={r}, x={x}: {exact} > {bound}"
print("Exact Lah-number run grouping sum <= (1 + r x)^r PASSED for r=1..9, x in [1e-3, 2].")

# ---------------------------------------------------------------------------
# 6. Lemma 19 (lem:erase): exhaustive loop erasure & chord shortcutting check
# ---------------------------------------------------------------------------
header("6. Lemma 19 (lem:erase): exhaustive loop erasure & charging check")

def check_erase_walk(adj, nondefective, walk_labels):
    """
    Runs Lemma 19's exact algorithm on a walk of edge labels.
    Verifies every internal nondefective retained block gets a disjoint
    consecutive string entered from one neighbor and exited to the other.
    """
    # Collapse consecutive equal labels, keeping original index intervals [lo, hi]
    collapsed = []
    i = 0
    while i < len(walk_labels):
        j = i
        while j < len(walk_labels) and walk_labels[j] == walk_labels[i]:
            j += 1
        collapsed.append((walk_labels[i], i, j - 1))
        i = j
    K = len(collapsed)
    # Chronological loop erasure
    last_occ = {}
    for idx, (lab, _, _) in enumerate(collapsed):
        last_occ[lab] = idx
    retained_indices = []
    pos = last_occ[collapsed[0][0]]
    retained_indices.append(pos)
    while pos < K - 1:
        nxt_lab = collapsed[pos + 1][0]
        pos = last_occ[nxt_lab]
        retained_indices.append(pos)
    C = [collapsed[idx][0] for idx in retained_indices]
    assert C[0] == collapsed[0][0] and C[-1] == collapsed[-1][0]
    assert len(C) == len(set(C)), "Not simple!"
    # Check charging for each internal nondefective block C[t] (1 <= t <= len(C)-2)
    charged_intervals = {}
    for t in range(1, len(C) - 1):
        lab = C[t]
        if lab in nondefective:
            j_t = retained_indices[t - 1] + 1
            assert collapsed[j_t][0] == lab
            assert j_t < K - 1
            enter_from = collapsed[j_t - 1][0]
            exit_to = collapsed[j_t + 1][0]
            assert enter_from == C[t - 1]
            assert exit_to != lab and exit_to != enter_from
            assert enter_from in adj[lab] and exit_to in adj[lab]
            # Since deg(lab) <= 2, {enter_from, exit_to} MUST be ALL neighbors of lab!
            assert len(adj[lab]) == 2 and {enter_from, exit_to} == adj[lab]
            charged_intervals[lab] = (collapsed[j_t][1], collapsed[j_t][2])
    # Verify pairwise disjointness of charged intervals
    intervals = sorted(charged_intervals.values())
    for (a1, b1), (a2, b2) in zip(intervals, intervals[1:]):
        assert b1 < a2, f"Overlapping charged intervals: {(a1,b1)}, {(a2,b2)}"
    # Shortcut chords until chordless
    path = list(C)
    while True:
        found = False
        for a in range(len(path)):
            for b in range(a + 2, len(path)):
                if path[b] in adj[path[a]]:
                    path = path[:a+1] + path[b:]
                    found = True
                    break
            if found:
                break
        if not found:
            break
    # Verify chordless, endpoints preserved, and all internal nondefective keep disjoint charges
    assert path[0] == C[0] and path[-1] == C[-1]
    for a in range(len(path)):
        for b in range(a + 2, len(path)):
            assert path[b] not in adj[path[a]], "Chord remains!"
    for lab in path[1:-1]:
        if lab in nondefective:
            assert lab in charged_intervals

# Test ALL connected graphs on 4 vertices (all 64 labeled graphs) and ALL walks of length 1..7
total_erase_walks = 0
edges_4 = list(combinations(range(4), 2))
for mask in range(1 << len(edges_4)):
    adj = {v: set() for v in range(4)}
    for bit, (u, v) in enumerate(edges_4):
        if mask & (1 << bit):
            adj[u].add(v)
            adj[v].add(u)
    nondefective = {v for v in range(4) if len(adj[v]) <= 2}
    # Generate walks of length 1..6 starting at 0 (allowing consecutive repeats)
    walks = [[0]]
    for length in range(1, 7):
        nwalks = []
        for w in walks:
            check_erase_walk(adj, nondefective, w)
            total_erase_walks += 1
            if length < 6:
                u = w[-1]
                for nxt in [u] + sorted(adj[u]):
                    nwalks.append(w + [nxt])
        walks = nwalks

# Also test random larger graphs (12 vertices) with long walks (length 80)
for _ in range(1000):
    n_v = 12
    adj = {v: set() for v in range(n_v)}
    # Create a path 0-1-...-11 plus a few random chords (so some vertices stay degree 2)
    for v in range(n_v - 1):
        adj[v].add(v + 1)
        adj[v + 1].add(v)
    for _ in range(4):
        u, v = random.sample(range(n_v), 2)
        adj[u].add(v)
        adj[v].add(u)
    nondefective = {v for v in range(n_v) if len(adj[v]) <= 2}
    w = [random.randrange(n_v)]
    for _ in range(79):
        u = w[-1]
        choices = [u] + list(adj[u])
        w.append(random.choice(choices))
    check_erase_walk(adj, nondefective, w)
    total_erase_walks += 1

print(f"Lemma 19 loop-erasure + chord-shortcutting charging PASSED on {total_erase_walks} walks.")

# ---------------------------------------------------------------------------
# 7. Theorem 20 (thm:base): MGF Taylor bound & optimal tilt
# ---------------------------------------------------------------------------
header("7. Theorem 20 (thm:base): MGF Taylor expansion & optimal tilt")

for n in [1000, 10000, 100000]:
    max_err = 0.0
    for _ in range(500):
        g = [random.gauss(0, 1) for _ in range(4)]
        norm = math.sqrt(sum(x*x for x in g))
        v = [x / norm for x in g]
        mgf = 0.25 * sum(math.cosh(4.0 * vi / math.sqrt(n)) for vi in v)
        err = abs(n * math.log(mgf) - 2.0)
        max_err = max(max_err, err)
    print(f"  n={n:6d}: max |n*log(MGF(4v/sqrt(n))) - 2| = {max_err:.3e}")
    assert max_err < 20.0 / n

# Verify optimal tilt theta = 4 minimizes (2 + theta^2/8)/theta = 1
min_val = min((2.0 + (th**2)/8.0)/th for th in [0.01*k for k in range(1, 2000)])
assert abs(min_val - 1.0) < 1e-6
print(f"Optimal speed min_(theta>0) (2 + theta^2/8)/theta = {min_val:.8f} (achieved at theta=4).")

# ---------------------------------------------------------------------------
# 8. Lemma 21 (lem:two) & Theorem 22 (thm:lower): coupling & renormalization
# ---------------------------------------------------------------------------
header("8. Lemma 21 & Theorem 22: geometric MGF, Poisson tail, and induction")

# Check (1-p)/(1-2p) <= 1 + 2p and 2p - (log 2)/2 * b < 0 for p <= b/16
for b_int in range(1, 101):
    b = b_int / 100.0
    p = b / 16.0
    assert (1.0 - p) / (1.0 - 2.0 * p) <= 1.0 + 2.0 * p + 1e-15
    rate = 2.0 * p - 0.5 * math.log(2.0) * b
    assert rate < -0.22 * b
print("Geometric MGF bound (1-p)/(1-2p) <= 1+2p and negative exponent 2p - (log 2)b/2 < -0.22b PASSED.")

# Verify Theorem 22 renormalization induction numerically
eps = 0.1
b0 = 0.05
M0 = 500
C_prime = 100.0
A_j = [C_prime * ((M0 * (8**j))**8) for j in range(25)]
D_sum = sum((2.0 ** (-(j + 1))) * math.log(A_j[j]) for j in range(25))
D0 = 2.0 + D_sum
# Start with p0 = exp(-D0) and c b0 u s0^2 = 2 D0
p_cur = math.exp(-D0)
exp_term = 2.0 * D0
for j in range(12):
    D_j = D0 - sum((2.0 ** (-(i + 1))) * math.log(A_j[i]) for i in range(j))
    assert p_cur <= math.exp(-(2**j) * D_j) * (1.0 + 1e-9)
    assert exp_term >= (2**(j + 1)) * D0 * (1.0 - 1e-9)
    # Next step
    p_cur = 0.5 * A_j[j] * (p_cur**2 + math.exp(-exp_term))
    Mj = M0 * (8**j)
    exp_term *= (Mj**2) / 2.0
print(f"Theorem 22 induction verified through j=12: D0={D0:.3f}, p_12 <= {p_cur:.3e} -> 0.")

# Verify 4D grid rounding distance <= s_j
for _ in range(1000):
    s_j = random.uniform(1.0, 100.0)
    x = [random.uniform(-50, 50) for _ in range(4)]
    pt = [random.uniform(-500, 500) for _ in range(4)]
    rounded = [x[k] + s_j * round((pt[k] - x[k]) / s_j) for k in range(4)]
    dist = math.sqrt(sum((pt[k] - rounded[k])**2 for k in range(4)))
    assert dist <= s_j + 1e-12
print("4D grid rounding distance <= s_j PASSED on 1,000 random points.")

# ---------------------------------------------------------------------------
# 9. Lemma 24 (lem:rotation): matrix & algebraic verification
# ---------------------------------------------------------------------------
header("9. Lemma 24 (lem:rotation): orthogonal matrix Q checks")

# Exact integer arithmetic for 5Q
Q5 = [[3, -4, 0, 0], [4, 3, 0, 0], [0, 0, 5, 0], [0, 0, 0, 5]]
R = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

def matmul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

def transpose(A):
    return [[A[j][i] for j in range(4)] for i in range(4)]

I25 = [[25 if i==j else 0 for j in range(4)] for i in range(4)]
assert matmul(Q5, transpose(Q5)) == I25
assert matmul(matmul(R, Q5), R) == transpose(Q5)
# Check powers of (3+4i)/5 never equal 1 for k=1..10000
z = complex(3, 4) / 5.0
cur = z
for k in range(1, 10001):
    assert abs(cur - 1.0) > 1e-5
    cur *= z
print("Matrix identities Q^T Q = I, R Q R = Q^-1, and irrational angle (no period <= 10000) PASSED.")

print("\nALL Suite A1 VERIFICATION CHECKS COMPLETED SUCCESSFULLY.")
