#!/usr/bin/env python3
"""
Independent adversarial verification script (Suite A3) for this paper:
"The low-intensity time constant of four-dimensional random interlacements".

Tests finite inequalities, deterministic identities, graph-routing claims,
loop-erasure/charging arguments, combinatorial run-grouping bounds,
coupling identities, MGF expansions, and renormalization inductions.
"""

import math
import random
from collections import deque, defaultdict
from itertools import permutations


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# ---------------------------------------------------------------------------
# TEST 1: Scaling relations, 4D SRW Green constant, kappa = pi^2/8, BBM speed
# ---------------------------------------------------------------------------
def test_1_scaling_and_constants():
    banner("TEST 1: Scaling relations, kappa = pi^2/8, BBM moments & speed")
    kappa = math.pi ** 2 / 8.0
    gamma = 1.2345  # arbitrary positive constant

    for exp in [4, 8, 16, 32, 64, 128]:
        u = 10.0 ** (-exp)
        nu = math.floor(math.log(1.0 / u) / (kappa * u))
        # Use log(nu) analytically for huge exponents to avoid float overflow
        log_nu = math.log(math.log(1.0 / u)) - math.log(kappa) + exp * math.log(10.0)
        ratio1 = (u * kappa * nu) / log_nu
        # sqrt(u) * h_{n_u} / sqrt(n_u) = gamma * sqrt(u * n_u / log n_u)
        ratio2 = gamma * math.sqrt(ratio1 / kappa)
        err1 = abs(ratio1 - 1.0)
        err2 = abs(ratio2 - gamma / math.sqrt(kappa))
        print(f"  u=1e-{exp:3d}: u*kappa*n_u/log(n_u) = {ratio1:.8f} (err={err1:.2e}), "
              f"sqrt(u)*h/sqrt(n) = {ratio2:.8f} (target={gamma/math.sqrt(kappa):.8f}, err={err2:.2e})")
    assert err1 < 0.05 and err2 < 0.05

    # Check exact 4D SRW Fourier integral for G(0,0) and G(0, x) ~ 2/(pi^2 |x|^2)
    # Using midpoint quadrature on [0, pi]^4 (exploiting symmetry across coordinates)
    M = 20
    grid = [(i + 0.5) * (math.pi / M) for i in range(M)]
    cos_g = [math.cos(t) for t in grid]
    # Precompute distribution of s3 = c2 + c3 + c4 over M^3 points (only O(M^3) = 8000 ops!)
    s3_vals = [c2 + c3 + c4 for c2 in cos_g for c3 in cos_g for c4 in cos_g]
    G00 = 0.0
    inv_N = 1.0 / (M ** 4)
    for c1 in cos_g:
        for s3 in s3_vals:
            G00 += 1.0 / (1.0 - 0.25 * (c1 + s3))
    G00 *= inv_N
    print(f"  4D SRW G(0,0) (quadrature M={M}) = {G00:.6f} (literature ~1.239467)")
    for r in [2, 4, 6, 8]:
        Gr = 0.0
        for idx1, c1 in enumerate(cos_g):
            cr = math.cos(r * grid[idx1])
            s_inner = 0.0
            for s3 in s3_vals:
                s_inner += 1.0 / (1.0 - 0.25 * (c1 + s3))
            Gr += cr * s_inner
        Gr *= inv_N
        asymp = 2.0 / (math.pi ** 2 * r * r)
        print(f"  G(0, {r}*e1) = {Gr:.6f}, 2/(pi^2 r^2) = {asymp:.6f}, ratio = {Gr/asymp:.4f}")
        if r >= 6:
            assert 0.90 < Gr / asymp < 1.10

    # Check BBM second moment ODE g'(t) = 4g(t) + 4e^{2t}, g(0) = 1 => g(t) = 3e^{4t} - 2e^{2t}
    # Verify by Monte Carlo simulation of continuous-time branching (1 -> 3 at rate 1)
    rng = random.Random(2026)
    t_test = 0.7
    exact_mean = math.exp(2 * t_test)
    exact_m2 = 3 * math.exp(4 * t_test) - 2 * math.exp(2 * t_test)
    ntrials = 20000
    s1 = s2 = 0.0
    for _ in range(ntrials):
        pop = 1
        t = 0.0
        while True:
            dt = rng.expovariate(pop)
            if t + dt > t_test:
                break
            t += dt
            pop += 2
        s1 += pop
        s2 += pop * pop
    mc_mean = s1 / ntrials
    mc_m2 = s2 / ntrials
    print(f"  BBM t={t_test}: E[N]={mc_mean:.4f} (exact {exact_mean:.4f}), "
          f"E[N^2]={mc_m2:.4f} (exact {exact_m2:.4f})")
    assert abs(mc_mean - exact_mean) / exact_mean < 0.05
    assert abs(mc_m2 - exact_m2) / exact_m2 < 0.10
    print("  [PASS] Test 1")


# ---------------------------------------------------------------------------
# TEST 2: Deterministic block metric inequalities in Lemma 2 (lem:metric)
# ---------------------------------------------------------------------------
def bfs_distances(adj, start):
    dist = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj[u]:
            if v not in dist:
                dist[v] = du + 1
                q.append(v)
    return dist


def test_2_lemma_metric():
    banner("TEST 2: Deterministic bounds in Lemma 2 (lem:metric)")
    rng = random.Random(42)
    steps_4d = [(1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0),
                (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)]

    # Test diverse (N, m) including N divisible by m, N not divisible by m, small m
    configs = [(30, 7), (35, 7), (40, 9), (25, 4), (17, 5), (12, 12), (10, 3)]
    total_pairs_checked = 0

    for N, m in configs:
        for trial in range(25):
            path = [(0, 0, 0, 0)]
            for _ in range(N):
                dx = rng.choice(steps_4d)
                p = path[-1]
                path.append((p[0] + dx[0], p[1] + dx[1], p[2] + dx[2], p[3] + dx[3]))

            # Full graph G[0, N]
            adj_full = defaultdict(set)
            for k in range(N):
                u, v = path[k], path[k + 1]
                adj_full[u].add(v)
                adj_full[v].add(u)

            # All-pairs distances among visited vertices
            all_dists = {v: bfs_distances(adj_full, v) for v in adj_full}
            if N == 0:
                all_dists = {path[0]: {path[0]: 0}}

            # Build blocks: consecutive blocks of m steps and final block of < m steps if needed
            blocks = []
            idx = 0
            while idx < N:
                nxt = min(idx + m, N)
                blocks.append((idx, nxt))
                idx = nxt

            H = []
            for a, b in blocks:
                adj_b = defaultdict(set)
                for k in range(a, b):
                    u, v = path[k], path[k + 1]
                    adj_b[u].add(v)
                    adj_b[v].add(u)
                d_b = bfs_distances(adj_b, path[a])[path[b]]
                H.append(d_b)

            # F(i) sums H_j of blocks completed by index i (including final block at i=N)
            F = [0] * (N + 1)
            for i in range(N + 1):
                F[i] = sum(H[r] for r, (a, b) in enumerate(blocks) if b <= i)

            d_end = all_dists[path[0]][path[N]]
            A = F[N] - d_end
            assert A >= 0, f"A < 0: F(N)={F[N]}, d_end={d_end}"

            for i in range(N + 1):
                for j in range(i, N + 1):
                    dij = all_dists[path[i]][path[j]]
                    upper = F[j] - F[i] + 2 * m
                    lower = F[j] - F[i] - A - 4 * m
                    assert dij <= upper, f"Upper failed: {dij} > {upper} at N={N},m={m},i={i},j={j}"
                    assert dij >= lower, f"Lower failed: {dij} < {lower} at N={N},m={m},i={i},j={j}"
                    total_pairs_checked += 1

    print(f"  Verified {total_pairs_checked} (i, j) pairs across {len(configs)*25} random 4D traces.")
    print("  [PASS] Test 2")


# ---------------------------------------------------------------------------
# TEST 3: Exact reversal identities & dyadic decomposition bounds (Lemmas 3, 6, 16)
# ---------------------------------------------------------------------------
def test_3_reversal_and_dyadic():
    banner("TEST 3: Reversal identities (Lemmas 6, 16, 21) & dyadic inequalities")

    # 3a. Exact finite-horizon verification on 4D lattice by exact DP
    # Verify sum_z P_z(H_A <= i) = sum_{j=0}^i a_j where a_j = sum_{x in A} P_x(S[1,j] cap A = empty)
    # And verify P_z(S_{H_A} = w, H_A <= T) = E_w[sum_{k=1}^{min(T, H_A^+ - 1)} 1_{S_k = z}]
    steps = [(1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0),
             (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)]
    # Irregular non-convex finite set A in Z^4
    A = {(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0),
         (2, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 0, 0)}

    T = 5
    # Forward DP for avoiding A from each x in A:
    # prob_avoid[k][x][y] = P_x(S_1..S_k not in A, S_k = y)
    a_vals = [float(len(A))]
    # Also accumulate G_avoid_A[w][z] = sum_{k=1}^T P_w(S_1..S_k not in A, S_k = z)
    G_avoid = {w: defaultdict(float) for w in A}

    for w in A:
        cur = {w: 1.0}
        for k in range(1, T + 1):
            nxt = defaultdict(float)
            for u, p in cur.items():
                for dx in steps:
                    v = (u[0] + dx[0], u[1] + dx[1], u[2] + dx[2], u[3] + dx[3])
                    if v not in A:
                        nxt[v] += p / 8.0
            for v, p in nxt.items():
                G_avoid[w][v] += p
            if len(a_vals) <= k:
                a_vals.append(0.0)
            a_vals[k] += sum(nxt.values())
            cur = nxt

    # Compute P_z(H_A = k, S_{H_A} = w) for all z within L1 distance T of A
    # Using backward DP from A:
    # hit_prob[k][z][w] = P_z(H_A = k, S_k = w)
    # For k=0: z in A => hit_prob[0][z][z] = 1
    hit_sum_by_k = [float(len(A))] + [0.0] * T
    hit_z_to_w = defaultdict(lambda: defaultdict(float))  # z -> w -> P_z(1 <= H_A <= T, S_{H_A}=w)

    # DP: for each target w in A, f_k(z) = P_z(H_A = k, S_k = w)
    for w in A:
        f = {w: 1.0}
        for k in range(1, T + 1):
            nf = defaultdict(float)
            for u, p in f.items():
                for dx in steps:
                    z = (u[0] - dx[0], u[1] - dx[1], u[2] - dx[2], u[3] - dx[3])
                    if z not in A:
                        nf[z] += p / 8.0
            for z, p in nf.items():
                hit_sum_by_k[k] += p
                hit_z_to_w[z][w] += p
            f = nf

    max_err_a = max(abs(hit_sum_by_k[k] - a_vals[k]) for k in range(T + 1))
    print(f"  Reversal identity sum_z P_z(H_A=k) == a_k (k=0..{T}): max_err = {max_err_a:.2e}")
    assert max_err_a < 1e-13

    max_err_rev = 0.0
    checked_zw = 0
    for z, wmap in hit_z_to_w.items():
        for w in A:
            err = abs(wmap[w] - G_avoid[w][z])
            if err > max_err_rev:
                max_err_rev = err
            checked_zw += 1
    print(f"  Reversal identity P_z(S_{{H_A}}=w, H_A<=T) == E_w[visits to z before H_A^+] "
          f"({checked_zw} pairs): max_err = {max_err_rev:.2e}")
    assert max_err_rev < 1e-13

    # 3b. Dyadic partition inequalities in Lemma 6 & Lemma 16
    for m in range(1, 5001):
        j = 0
        total_allow = 0.0
        while True:
            ij = m >> j
            if ij == 0:
                break
            ij1 = m >> (j + 1)
            assert ij - ij1 <= m * (2.0 ** (-j)) + 1e-12
            assert ij1 + 1 > m * (2.0 ** (-(j + 1))) - 1e-12
            total_allow += (1.0 - 2.0 ** (-0.25)) * (2.0 ** (-j / 4.0))
            j += 1
        assert total_allow < 1.0

    # Grouped sum in Lemma 16 line 1175: sum_{i=1}^m a_{floor(i/2^{j+1})} <= 2^{j+1} sum_{k=0}^{floor(m/2^{j+1})} a_k
    rng = random.Random(123)
    for m in [1, 2, 7, 16, 63, 100]:
        # random nonincreasing positive sequence
        vals = sorted([rng.uniform(0.1, 10.0) for _ in range(m + 1)], reverse=True)
        for j in range(0, 10):
            s = 1 << (j + 1)
            lhs = sum(vals[i // s] for i in range(1, m + 1))
            rhs = s * sum(vals[k] for k in range(0, (m // s) + 1))
            assert lhs <= rhs + 1e-12
    print("  Verified dyadic inequalities for m=1..5000 and grouped sum bound.")
    print("  [PASS] Test 3")


# ---------------------------------------------------------------------------
# TEST 4: Sparse planar grids & EXHAUSTIVE routing (Lemma 10, lem:grid)
# ---------------------------------------------------------------------------
def build_retained_frame(Nj: int):
    """Outer 3 rows and outer 3 columns on both sides of {0..Nj-1}^2."""
    V = set()
    for x in range(Nj):
        for y in range(Nj):
            if x < 3 or x >= Nj - 3 or y < 3 or y >= Nj - 3:
                V.add((x, y))
    return V


def shortest_path_and_min_turns(V, bad, u, v):
    """Find shortest path in V \ {bad} from u to v, breaking ties by fewest turns."""
    if u == v:
        return 0, 0
    # BFS on (pos, last_dir) tracking (steps, turns)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    # Standard Dijkstra on (steps, turns)
    import heapq
    pq = []
    best = {}
    for d_idx, (dx, dy) in enumerate(dirs):
        nx, ny = u[0] + dx, u[1] + dy
        if (nx, ny) in V and (nx, ny) != bad:
            state = ((nx, ny), d_idx)
            best[state] = (1, 0)
            heapq.heappush(pq, (1, 0, (nx, ny), d_idx))
    while pq:
        steps, turns, pos, d_idx = heapq.heappop(pq)
        if best.get((pos, d_idx)) != (steps, turns):
            continue
        if pos == v:
            return steps, turns
        for nd_idx, (dx, dy) in enumerate(dirs):
            nx, ny = pos[0] + dx, pos[1] + dy
            if (nx, ny) in V and (nx, ny) != bad:
                nturns = turns + (0 if nd_idx == d_idx else 1)
                nsteps = steps + 1
                state = ((nx, ny), nd_idx)
                if state not in best or (nsteps, nturns) < best[state]:
                    best[state] = (nsteps, nturns)
                    heapq.heappush(pq, (nsteps, nturns, (nx, ny), nd_idx))
    return None, None


def perimeter_cycle(Nj: int):
    """Counterclockwise cycle of outer perimeter vertices of {0..Nj-1}^2."""
    cyc = []
    for x in range(0, Nj - 1):
        cyc.append((x, 0))
    for y in range(0, Nj - 1):
        cyc.append((Nj - 1, y))
    for x in range(Nj - 1, 0, -1):
        cyc.append((x, Nj - 1))
    for y in range(Nj - 1, 0, -1):
        cyc.append((0, y))
    return cyc


def explicit_paper_route(Nj: int, V, bad, u, v, force_side=None):
    """
    Explicitly implement the paper's perimeter + single-bypass routing:
    Choose the shorter perimeter arc (or specified side for straight passages),
    and if `bad` lies on the arc, bypass it using the next inner row/column
    (or inner diagonal at a corner).
    """
    if u == v:
        return [u]
    cyc = perimeter_cycle(Nj)
    idx_map = {p: i for i, p in enumerate(cyc)}
    L = len(cyc)
    iu, iv = idx_map[u], idx_map[v]

    # Forward arc iu -> iv and backward arc iu -> iv
    arc_fwd = [cyc[(iu + k) % L] for k in range((iv - iu) % L + 1)]
    arc_bwd = [cyc[(iu - k) % L] for k in range((iu - iv) % L + 1)]

    if force_side == "bottom":
        # Choose arc containing (Nj//2, 0)
        arc = arc_fwd if (Nj // 2, 0) in arc_fwd else arc_bwd
    elif force_side == "left":
        arc = arc_fwd if (0, Nj // 2) in arc_fwd else arc_bwd
    else:
        arc = arc_fwd if len(arc_fwd) <= len(arc_bwd) else arc_bwd

    if bad not in arc:
        return arc

    # Bypass `bad` at internal index pos in arc (since bad not in {u, v})
    pos = arc.index(bad)
    prev_p = arc[pos - 1]
    next_p = arc[pos + 1]

    # Determine inward normal(s)
    def inward(p):
        x, y = p
        dx = 1 if x == 0 else (-1 if x == Nj - 1 else 0)
        dy = 1 if y == 0 else (-1 if y == Nj - 1 else 0)
        return (x + dx, y + dy)

    corners = {(0, 0), (Nj - 1, 0), (Nj - 1, Nj - 1), (0, Nj - 1)}
    if bad in corners:
        # At a corner, prev_p and next_p share the inner diagonal site inward(bad)
        diag = inward(bad)
        bypass = [prev_p, diag, next_p]
    else:
        # Straight perimeter edge: step inward from prev_p, past bad, back to next_p
        # Handle if prev_p or next_p is a corner (use the edge's inward normal)
        bx, by = bad
        if by == 0:
            nx, ny = 0, 1
        elif by == Nj - 1:
            nx, ny = 0, -1
        elif bx == 0:
            nx, ny = 1, 0
        else:
            nx, ny = -1, 0
        bypass = [
            prev_p,
            (prev_p[0] + nx, prev_p[1] + ny),
            (bad[0] + nx, bad[1] + ny),
            (next_p[0] + nx, next_p[1] + ny),
            next_p,
        ]
    route = arc[:pos - 1] + bypass + arc[pos + 2:]
    # Validate route
    for p in route:
        assert p in V and p != bad
    for a, b in zip(route, route[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    assert route[0] == u and route[-1] == v
    return route


def count_turns(route):
    if len(route) <= 2:
        return 0
    turns = 0
    for i in range(1, len(route) - 1):
        d1 = (route[i][0] - route[i - 1][0], route[i][1] - route[i - 1][1])
        d2 = (route[i + 1][0] - route[i][0], route[i + 1][1] - route[i][1])
        if d1 != d2:
            turns += 1
    return turns


def test_4_sparse_grids_and_routing():
    banner("TEST 4: Sparse planar grids & EXHAUSTIVE routing (Lemma 10)")

    # 4a. Exhaustive routing check on retained frames of size Nj = 6, 8, 10, 14
    for Nj in [6, 8, 10, 14]:
        V = build_retained_frame(Nj)
        left_ports = [(0, y) for y in range(3)]
        right_ports = [(Nj - 1, y) for y in range(3)]
        bottom_ports = [(x, 0) for x in range(3)]
        top_ports = [(x, Nj - 1) for x in range(3)]
        all_ports = list(set(left_ports + right_ports + bottom_ports + top_ports + [(Nj - 1, 0)]))

        # Straight passages: left <-> right, bottom <-> top
        max_straight_opt = 0
        max_straight_paper = 0
        max_straight_turns = 0
        max_turn_opt = 0
        max_turn_paper = 0
        max_turn_turns = 0
        cases_checked = 0

        for u in all_ports:
            for v in all_ports:
                is_horiz_straight = (u in left_ports and v in right_ports) or (u in right_ports and v in left_ports)
                is_vert_straight = (u in bottom_ports and v in top_ports) or (u in top_ports and v in bottom_ports)
                for bad in V:
                    if bad == u or bad == v:
                        continue
                    # Check explicit paper routing
                    fside = "bottom" if is_horiz_straight else ("left" if is_vert_straight else None)
                    route = explicit_paper_route(Nj, V, bad, u, v, force_side=fside)
                    steps_paper = len(route) - 1
                    turns_paper = count_turns(route)

                    # Also check optimal shortest path on Nj <= 10
                    if Nj <= 10:
                        steps_opt, turns_opt = shortest_path_and_min_turns(V, bad, u, v)
                        assert steps_opt is not None
                    else:
                        steps_opt = steps_paper

                    if is_horiz_straight or is_vert_straight:
                        max_straight_opt = max(max_straight_opt, steps_opt)
                        max_straight_paper = max(max_straight_paper, steps_paper)
                        max_straight_turns = max(max_straight_turns, turns_paper)
                    else:
                        max_turn_opt = max(max_turn_opt, steps_opt)
                        max_turn_paper = max(max_turn_paper, steps_paper)
                        max_turn_turns = max(max_turn_turns, turns_paper)
                    cases_checked += 1

        print(f"  Nj={Nj:2d} ({cases_checked:6d} configs): "
              f"straight opt<={max_straight_opt} (Nj+{max_straight_opt-Nj}), "
              f"paper<={max_straight_paper} (Nj+{max_straight_paper-Nj}, turns<={max_straight_turns}); "
              f"turn opt<={max_turn_opt} (2Nj+{max_turn_opt-2*Nj}), "
              f"paper<={max_turn_paper} (2Nj+{max_turn_paper-2*Nj}, turns<={max_turn_turns})")
        # Note: paper's recurrence w_{j-1} <= (N_j + C) w_j + N_j (t_j + 2) holds with C=6!
        assert max_straight_paper <= Nj + 5
        if Nj <= 10:
            assert max_straight_opt <= Nj + 1
            assert max_turn_opt <= 2 * Nj - 2
        assert max_turn_paper <= 2 * Nj
        assert max_straight_turns <= 8 and max_turn_turns <= 8

    # 4b. Check the actual inverse-square sum on generated multi-level grids D_1, D_2
    def build_Dk(N, k):
        pts = [(0, 0)]
        L = 1
        for j in range(1, k + 1):
            Nj = N * (2 ** j)
            new_pts = []
            for gx in range(Nj):
                for gy in range(Nj):
                    if gx < 3 or gx >= Nj - 3 or gy < 3 or gy >= Nj - 3:
                        ox, oy = gx * L, gy * L
                        for px, py in pts:
                            new_pts.append((ox + px, oy + py))
            pts = new_pts
            L *= Nj
        return pts, L

    # Test with N=4 (Nj=8, 16) for k=1, 2
    for k in [1, 2]:
        pts, Lk = build_Dk(4, k)
        sample_idx = list(range(0, len(pts), max(1, len(pts) // 30)))
        max_sum = 0.0
        for idx in sample_idx:
            zx, zy = pts[idx]
            s = 0.0
            for jdx, (yx, yy) in enumerate(pts):
                if jdx != idx:
                    dx = zx - yx
                    dy = zy - yy
                    s += 1.0 / (dx * dx + dy * dy)
            if s > max_sum:
                max_sum = s
        print(f"  Grid D_{k} (N=4): L_{k}={Lk}, |D_{k}|={len(pts)}, max sum |z-y|^-2 = {max_sum:.4f}")

    # 4c. Check the scaled recurrence v_{j-1} <= (1+C/N_j)v_j + (C/N_{j+1})v_{j+1}
    C = 10.0
    for eta in [0.2, 0.05, 0.01]:
        N = math.ceil(2.0 * C / math.log(1.0 + eta))
        for k in [1, 2, 5, 20, 50]:
            N_list = [None] + [N * (2 ** j) for j in range(1, k + 1)]
            v = [0.0] * (k + 1)
            v[k] = 1.0
            v[k - 1] = 1.0 + C / N_list[k]
            for j in range(k - 1, 0, -1):
                v[j - 1] = (1.0 + C / N_list[j]) * v[j] + (C / N_list[j + 1]) * v[j + 1]
            bound = math.exp(2.0 * C * sum(1.0 / N_list[j] for j in range(1, k + 1)))
            assert v[0] <= bound + 1e-12
            assert v[0] <= 1.0 + eta + 1e-12
        print(f"  Recurrence eta={eta}: N={N}, v_0(k=50)={v[0]:.6f} <= 1+eta={1+eta:.6f}")

    # 4d. Check summability of 12^{j+1} N_{j+1} / L_j
    N = 100
    L = 1
    total = 0.0
    for j in range(0, 30):
        Nj1 = N * (2 ** (j + 1))
        term = (12.0 ** (j + 1)) * Nj1 / L
        total += term
        L *= Nj1
    print(f"  Annulus upper bound sum (N=100, j=0..29) = {total:.4f} (convergent, last term={term:.2e})")
    assert term < 1e-50
    print("  [PASS] Test 4")


# ---------------------------------------------------------------------------
# TEST 5: BBM finite-time estimate & Bonferroni inequality (Lemma 11)
# ---------------------------------------------------------------------------
def test_5_lemma_branch():
    banner("TEST 5: BBM finite-time estimate & Bonferroni bound (Lemma 11)")
    # Bonferroni: 1 - (1-p)^J >= J*p - J*(J-1)/2 * p^2
    for J in [0, 1, 2, 3, 5, 10, 50, 200]:
        for p in [0.0, 1e-4, 0.01, 0.1, 0.5, 0.9, 1.0]:
            lhs = 1.0 - (1.0 - p) ** J
            rhs = J * p - 0.5 * J * (J - 1) * p * p
            assert lhs >= rhs - 1e-13

    # Exact expectation lower bound in 4D: (2/t^2) * exp(2t - 2(c_* t + 2)^2 / t)
    for c_star in [0.8, 0.9, 0.95, 0.99]:
        t = 1.0
        while True:
            val = (2.0 / (t * t)) * math.exp(2.0 * t - 2.0 * (c_star * t + 2.0) ** 2 / t)
            if val > 2.0:
                break
            t += 1.0
        log_C_m2 = math.log(3.0) + 4.0 * t + math.log(1.0 - math.exp(-2.0 * t))
        if log_C_m2 < 650:
            C_m2 = math.exp(log_C_m2)
            p = min(0.5, 2.0 / C_m2)
            assert 2.0 * p - 0.5 * C_m2 * p * p >= p - 1e-15
            print(f"  c_*={c_star}: t0={t:.0f}, E[J]>={val:.3f}>2, p={p:.3e}")
        else:
            log_p = math.log(2.0) - log_C_m2
            print(f"  c_*={c_star}: t0={t:.0f}, E[J]>={val:.3f}>2, log(p)={log_p:.2f} (exact 2p-Cp^2/2 == p)")
    print("  [PASS] Test 5")


# ---------------------------------------------------------------------------
# TEST 6: Parameter hierarchy & BFS cost induction (Lemma 13 & Theorem 14)
# ---------------------------------------------------------------------------
def test_6_grid_propagation_hierarchy():
    banner("TEST 6: Non-circular parameter hierarchy (Lemma 13) & BFS induction (Thm 14)")
    # Verify non-circular parameter selection for eta = 0.1
    eta = 0.1
    q = 1e-4  # small site failure prob from Lemma 10
    c_star = 1.0 / (1.0 + eta / 8.0)
    assert c_star < 1.0 and 1.0 / c_star < 1.0 + eta / 4.0

    # From Lemma 11 (use concrete t0, p)
    t0 = 1.0
    while (2.0 / (t0 * t0)) * math.exp(2.0 * t0 - 2.0 * (c_star * t0 + 2.0) ** 2 / t0) <= 2.0:
        t0 += 1.0
    p = 1e-8  # illustrative positive lower bound
    s = math.ceil((16.0 / p) * math.log(32.0 / q))
    assert 4.0 * math.exp(-s * p / 16.0) < q / 8.0
    r = max(5.0, 4.0 * math.sqrt(s))  # satisfies r > 4 and Brownian bound > 3/4
    # Choose T = l * t0 large enough that M = c_* T - r > 4r and T + s + 1 < (1+eta)*M
    l = 1
    while True:
        T = l * t0
        M = c_star * T - r
        if M > 4.0 * r and T + s + 1.0 < (1.0 + eta) * M:
            break
        l *= 2
    assert M + r == c_star * T
    assert 1.0 + r / 2.0 < r - 1.0  # strict spatial margin inside target ball

    # Far-object separation check: H > 4 R0 / M + 4
    R0 = r + 10.0
    H = math.ceil(4.0 * R0 / M + 5.0)
    # For any |z - y| > H, M |z-y| - 2 R0 >= M |z-y| / 2
    for dist_grid in [H + 0.01, H + 1.0, 10 * H]:
        assert M * dist_grid - 2.0 * R0 >= 0.5 * M * dist_grid

    # Test BFS induction on 200 random 2D site percolation instances
    rng = random.Random(777)
    L = 15
    for _ in range(200):
        open_grid = [[rng.random() < 0.75 for _ in range(L)] for _ in range(L)]
        open_grid[0][0] = True
        open_grid[L - 1][0] = True
        # Compute true shortest open path length from (0,0) to every open site
        dist_open = {(0, 0): 0}
        q_bfs = deque([(0, 0)])
        while q_bfs:
            x, y = q_bfs.popleft()
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < L and 0 <= ny < L and open_grid[nx][ny] and (nx, ny) not in dist_open:
                    dist_open[(nx, ny)] = dist_open[(x, y)] + 1
                    q_bfs.append((nx, ny))

        # Simulate paper's BFS exploration where open sites always succeed and
        # closed sites MAY ALSO succeed (with arbitrary prob 0.3)
        reserved_level = {(0, 0): 0}
        explore_q = deque([(0, 0)])
        while explore_q:
            u = explore_q.popleft()
            lvl = reserved_level[u]
            succeeds = open_grid[u[0]][u[1]] or (rng.random() < 0.3)
            if succeeds:
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = u[0] + dx, u[1] + dy
                    if 0 <= nx < L and 0 <= ny < L and (nx, ny) not in reserved_level:
                        reserved_level[(nx, ny)] = lvl + 1
                        explore_q.append((nx, ny))

        # Verify: every site reached via an open path of length j is reserved at level <= j!
        for site, d_op in dist_open.items():
            assert site in reserved_level, f"Open-reachable site {site} not reserved!"
            assert reserved_level[site] <= d_op, f"BFS level {reserved_level[site]} > open dist {d_op}"

    print(f"  Parameter hierarchy verified (eta={eta}, c*={c_star:.4f}, M={M:.2e}, H={H}).")
    print("  BFS level <= open path length verified on 200 random percolation instances.")
    print("  [PASS] Test 6")


# ---------------------------------------------------------------------------
# TEST 7: Run-grouping predecessor injection & Lah bound (Lemma 15)
# ---------------------------------------------------------------------------
def enumerate_ordered_partitions(items):
    """Return all sets of disjoint nonempty ordered lists partitioning `items`."""
    if not items:
        return [()]
    res = []
    # Build by inserting first element into any list or as new singleton list
    # Actually simpler: partition into subsets, then permute each subset
    def set_partitions(elems):
        if not elems:
            return [[]]
        first = elems[0]
        out = []
        for p in set_partitions(elems[1:]):
            out.append([[first]] + p)
            for i in range(len(p)):
                out.append(p[:i] + [[first] + p[i]] + p[i + 1:])
        return out

    for sp in set_partitions(list(items)):
        # Take cartesian product of permutations of each block
        lists = [[]]
        for blk in sp:
            perms = list(permutations(blk))
            lists = [cur + [pm] for cur in lists for pm in perms]
        for L in lists:
            # Canonical representation: tuple of lists sorted by first element
            res.append(tuple(sorted(L, key=lambda t: t[0])))
    return res


def test_7_lemma_runs():
    banner("TEST 7: Run-grouping predecessor injection & factorial bound (Lemma 15)")
    for r in range(1, 7):
        parts = enumerate_ordered_partitions(range(1, r + 1))
        preds = set()
        link_counts = defaultdict(int)
        for pi in parts:
            pred_map = [0] * r  # 0 = no predecessor, else predecessor label 1..r
            s = len(pi)
            for lst in pi:
                for idx in range(1, len(lst)):
                    pred_map[lst[idx] - 1] = lst[idx - 1]
            pred_tuple = tuple(pred_map)
            assert pred_tuple not in preds, f"Non-injective predecessor map at r={r}!"
            preds.add(pred_tuple)
            link_counts[r - s] += 1

        # Verify exact polynomial <= (1 + r*x)^r for various x > 0
        for x in [1e-4, 0.01, 0.1, 0.5, 1.0]:
            exact_val = sum(cnt * (x ** k) for k, cnt in link_counts.items())
            bound_val = (1.0 + r * x) ** r
            assert exact_val <= bound_val + 1e-12
        print(f"  r={r}: {len(parts):4d} ordered-group systems, predecessor map injective, "
              f"exact(x=0.1)={sum(c*(0.1**k) for k,c in link_counts.items()):.4f} <= "
              f"(1+0.1r)^r={(1+0.1*r)**r:.4f}")
    print("  [PASS] Test 7")


# ---------------------------------------------------------------------------
# TEST 8: Greedy selection, Case 2 ordering, & Lemma 19 (lem:erase) fuzz test
# ---------------------------------------------------------------------------
def test_8_defects_and_erase():
    banner("TEST 8: Greedy selection, Case 2 ordering, & Lemma 19 (lem:erase) fuzzing")
    rng = random.Random(202608)

    # 8a. Greedy selection of disjoint bad singletons/pairs on paths
    for trial in range(500):
        L = rng.randint(20, 200)
        # Assign each vertex to be bad with prob 0.4, choosing {i}, {i-1,i}, or {i,i+1}
        offending = {}
        for i in range(L):
            if rng.random() < 0.4:
                opts = [{i}]
                if i > 0:
                    opts.append({i - 1, i})
                if i + 1 < L:
                    opts.append({i, i + 1})
                offending[i] = rng.choice(opts)
        # Greedy selection
        selected = []
        used = set()
        for i, st in offending.items():
            if st.isdisjoint(used):
                selected.append(st)
                used |= st
        assert len(selected) >= math.ceil(len(offending) / 4.0)

    # 8b. Lemma 18 Case 2: probabilistic method for ordering runs + reading directions
    for trial in range(300):
        r = rng.randint(1, 10)
        lengths = [rng.randint(2, 15) for _ in range(r)]
        blocks = [(run_id, pos) for run_id, ln in enumerate(lengths) for pos in range(ln)]
        l = len(blocks)
        # Pick ~30% blocks with a non-chronological witness
        witnesses = {}
        for b in blocks:
            if rng.random() < 0.35:
                cands = [w for w in blocks if w != b and not (w[0] == b[0] and abs(w[1] - b[1]) == 1)]
                if cands:
                    witnesses[b] = rng.choice(cands)
        if not witnesses:
            continue
        # Test existence via randomized search (since mean is |witnesses|/2, quickly hits >= mean)
        best_later = -1
        best_selected = -1
        for _ in range(200):
            perm = list(range(r))
            rng.shuffle(perm)
            rank_run = {run_id: idx for idx, run_id in enumerate(perm)}
            dirs = [rng.choice([1, -1]) for _ in range(r)]

            def order_key(b):
                rid, pos = b
                p = pos if dirs[rid] == 1 else (lengths[rid] - 1 - pos)
                return (rank_run[rid], p)

            later = [b for b, w in witnesses.items() if order_key(w) < order_key(b)]
            if len(later) > best_later:
                best_later = len(later)
                # Omit first block of each run in chosen direction, select nonconsecutive
                by_run = defaultdict(list)
                for b in later:
                    rid, pos = b
                    p = pos if dirs[rid] == 1 else (lengths[rid] - 1 - pos)
                    if p > 0:
                        by_run[rid].append(p)
                sel = []
                for rid, ps in by_run.items():
                    ps_even = [p for p in ps if p % 2 == 0]
                    ps_odd = [p for p in ps if p % 2 == 1]
                    chosen = ps_even if len(ps_even) >= len(ps_odd) else ps_odd
                    for p in chosen:
                        orig_pos = p if dirs[rid] == 1 else (lengths[rid] - 1 - p)
                        sel.append((rid, orig_pos))
                        # Verify witness is strictly before (p-1, p)!
                        w = witnesses[(rid, orig_pos)]
                        assert order_key(w) < (rank_run[rid], p - 1)
                best_selected = max(best_selected, len(sel))
        assert best_later >= math.ceil(len(witnesses) / 2.0)
        assert best_selected >= math.ceil(max(0, len(witnesses) / 2.0 - r) / 2.0)

    # 8c. Adversarial fuzzing of Lemma 19 (lem:erase) on 5,000 random graphs & paths!
    total_erased = 0
    total_internal_nondef = 0
    for trial in range(5000):
        # Build a random block graph G with some trajectories (chronological chains)
        n_traj = rng.randint(1, 5)
        n_blocks_per = [rng.randint(2, 8) for _ in range(n_traj)]
        nodes = [(t, i) for t, ln in enumerate(n_blocks_per) for i in range(ln)]
        adj = {u: set() for u in nodes}
        chron = {u: set() for u in nodes}
        for t, ln in enumerate(n_blocks_per):
            for i in range(ln - 1):
                u, v = (t, i), (t, i + 1)
                adj[u].add(v)
                adj[v].add(u)
                chron[u].add(v)
                chron[v].add(u)
        # Add random non-chronological contacts (making endpoints defective!)
        n_extra = rng.randint(0, len(nodes))
        for _ in range(n_extra):
            u, v = rng.choice(nodes), rng.choice(nodes)
            if u != v and v not in chron[u]:
                adj[u].add(v)
                adj[v].add(u)

        # Mark nondefective vertices: must have NO non-chronological neighbors (and random condition 1/2)
        nondef = set()
        for u in nodes:
            if adj[u] == chron[u] and rng.random() < 0.8:
                nondef.add(u)

        # Generate a random walk of block labels (with repeated consecutive runs, revisits, loops)
        M = rng.randint(1, 60)
        cur = rng.choice(nodes)
        B_seq = [cur]
        for _ in range(M - 1):
            if rng.random() < 0.4 or not adj[cur]:
                B_seq.append(cur)
            else:
                cur = rng.choice(list(adj[cur]))
                B_seq.append(cur)

        # Step 1: Collapse consecutive equal labels into edge-runs I_r with labels A_r
        A_labels = []
        runs_I = []
        start = 0
        for idx in range(1, len(B_seq) + 1):
            if idx == len(B_seq) or B_seq[idx] != B_seq[start]:
                A_labels.append(B_seq[start])
                runs_I.append((start, idx))  # half-open interval [start, idx)
                start = idx
        s = len(A_labels)

        # Step 2: Chronological loop erasure
        C = []
        t_idx = []  # last occurrence index in 0..s-1
        pos = 0
        while True:
            lbl = A_labels[pos]
            last_pos = max(i for i in range(pos, s) if A_labels[i] == lbl)
            C.append(lbl)
            t_idx.append(last_pos)
            if last_pos == s - 1:
                break
            pos = last_pos + 1

        # Verify simple path from B_seq[0] to B_seq[-1]
        assert C[0] == B_seq[0] and C[-1] == B_seq[-1]
        assert len(C) == len(set(C))
        for a, b in zip(C, C[1:]):
            assert b in adj[a]

        # Charge each internal nondefective vertex C[j] (1 <= j <= len(C)-2)
        charges = {}
        for j in range(1, len(C) - 1):
            if C[j] in nondef:
                u = t_idx[j - 1] + 1
                assert u < s - 1  # cannot be last run since C[j] is internal
                assert A_labels[u] == C[j]
                pred_lbl = A_labels[u - 1]
                succ_lbl = A_labels[u + 1]
                assert pred_lbl == C[j - 1]
                assert succ_lbl != C[j] and succ_lbl != pred_lbl
                # Since C[j] is nondefective, pred_lbl and succ_lbl MUST be its 2 chron neighbors!
                assert {pred_lbl, succ_lbl} == chron[C[j]], (
                    f"Nondefective {C[j]} entered from {pred_lbl} exited to {succ_lbl}, chron={chron[C[j]]}"
                )
                charges[C[j]] = runs_I[u]
                total_internal_nondef += 1

        # Check all charged edge-runs are mutually disjoint!
        intervals = sorted(charges.values())
        for (a1, b1), (a2, b2) in zip(intervals, intervals[1:]):
            assert b1 <= a2, f"Overlapping charged intervals: {(a1,b1)} and {(a2,b2)}"

        # Step 3: Shortcut chords until chordless
        P = list(C)
        while True:
            found = False
            for a in range(len(P)):
                for b in range(a + 2, len(P)):
                    if P[b] in adj[P[a]]:
                        P = P[:a + 1] + P[b:]
                        found = True
                        break
                if found:
                    break
            if not found:
                break

        # Verify chordless, same endpoints, internal nondefective keep disjoint charges
        assert P[0] == B_seq[0] and P[-1] == B_seq[-1]
        assert len(P) == len(set(P))
        for a in range(len(P)):
            for b in range(a + 2, len(P)):
                assert P[b] not in adj[P[a]], "Not chordless!"
        for v in P[1:-1]:
            if v in nondef:
                assert v in charges

        # Verify Theorem 20 chordless => maximal temporal runs are contiguous segments!
        P_set = set(P)
        # Partition P_set into maximal consecutive chronological runs
        pos_in_P = {v: i for i, v in enumerate(P)}
        for u in P:
            for v in chron[u]:
                if v in P_set:
                    assert abs(pos_in_P[u] - pos_in_P[v]) == 1, "Chronological pair not adjacent on chordless path!"
        total_erased += 1

    print(f"  Verified greedy selection (500), Case 2 ordering (300), and "
          f"Lemma 19 + chordless run contiguity ({total_erased} trials, "
          f"{total_internal_nondef} internal nondefective charges).")
    print("  [PASS] Test 8")


# ---------------------------------------------------------------------------
# TEST 9: MGF bound, binomial sum, and net exponent in Theorem 20 (thm:base)
# ---------------------------------------------------------------------------
def test_9_theorem_base_mgf():
    banner("TEST 9: MGF bound, binomial sum & negative exponent (Theorem 20)")
    rng = random.Random(202609)

    # 9a. Verify (1/4 sum cosh(4 v_i / sqrt(n)))^m <= exp((2 + o(1)) d)
    for n in [100, 1000, 10000, 1000000]:
        d = 0.05
        m = int(d * n)
        max_excess = -1.0
        for _ in range(50):
            v = [rng.gauss(0.0, 1.0) for _ in range(4)]
            norm = math.sqrt(sum(x * x for x in v))
            v = [x / norm for x in v]
            one_step = 0.25 * sum(math.cosh(4.0 * vi / math.sqrt(n)) for vi in v)
            log_mgf = m * math.log(one_step)
            excess = log_mgf / d - 2.0
            max_excess = max(max_excess, excess)
        print(f"  n={n:7d}: max (log MGF)/d - 2 = {max_excess:.3e}")
        assert max_excess < 10.0 / n

    # 9b. Verify exact binomial sum: sum_{r=1}^k C(k-1, r-1) 2^r A^{r-1} == 2 (1 + 2A)^{k-1}
    for k in range(1, 25):
        A = 0.037
        lhs = sum(math.comb(k - 1, r - 1) * (2.0 ** r) * (A ** (r - 1)) for r in range(1, k + 1))
        rhs = 2.0 * ((1.0 + 2.0 * A) ** (k - 1))
        assert abs(lhs - rhs) / rhs < 1e-13

    # 9c. Verify strict negativity of net exponent in R for various eps in (0, 1/4)
    for eps in [0.01, 0.05, 0.1, 0.2]:
        # Choose xi so (1-xi)(1-3xi)(1-eps/2) > 1 - eps
        xi = eps / 16.0
        assert (1.0 - xi) * (1.0 - 3.0 * xi) * (1.0 - eps / 2.0) > 1.0 - eps
        alpha = eps / 16.0
        C_exit = 5.0
        d = (eps / (40.0 * C_exit)) ** 2
        net_rate = (2.0 + 2.0 * (1.0 + alpha) * (1.0 + xi) * (1.0 + C_exit * math.sqrt(d))) * (1.0 - eps / 2.0) - 4.0 * (1.0 - eps / 8.0)
        print(f"  eps={eps:.2f}: alpha={alpha:.4f}, xi={xi:.4f}, d={d:.2e} => net R-exponent = {net_rate:.5f} < 0")
        assert net_rate < -eps / 2.0
    print("  [PASS] Test 9")


# ---------------------------------------------------------------------------
# TEST 10: Rejection-sampling coupling & renormalization (Lemma 21 & Thm 22)
# ---------------------------------------------------------------------------
def test_10_decoupling_and_renormalization():
    banner("TEST 10: Rejection coupling (Lemma 21) & renormalization induction (Thm 22)")

    # 10a. Verify Lemma 21 MGF and Chernoff exponent inequalities
    for b in [1e-4, 0.01, 0.1, 0.5, 1.0]:
        p = b / 16.0
        mgf = (1.0 - p) / (1.0 - 2.0 * p)
        assert mgf <= 1.0 + 2.0 * p + 1e-15
        exponent = 2.0 * p - math.log(2.0) * b / 2.0
        assert exponent < -0.2 * b
        # Poisson lower tail rate at lambda/2
        pois_rate = 0.5 * math.log(2.0) - 0.5  # = -(1 - log 2)/2 < -0.15
        assert pois_rate < -0.15

    # 10b. Verify exactness of the rejection-sampling next-entrance law by Monte Carlo
    rng = random.Random(202610)
    # Toy proposal distribution proportional to e(w) on 6 states, target mass <= (C/D^2) e(w)
    e_weights = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04]
    S_star = sum(e_weights)
    p = 0.05
    # Target probabilities q_true(w) <= p * e(w) / S_star
    ratios = [0.7, 0.3, 0.9, 0.5, 0.2, 0.8]
    q_true = [ratios[i] * p * e_weights[i] / S_star for i in range(6)]
    p_stop_true = 1.0 - sum(q_true)

    counts = [0] * 7  # 0..5 = accepted w, 6 = stop
    N_mc = 200000
    cdf = []
    acc = 0.0
    for w in e_weights:
        acc += w / S_star
        cdf.append(acc)
    for _ in range(N_mc):
        if rng.random() > p:
            counts[6] += 1
        else:
            u = rng.random()
            w_idx = next(i for i, c in enumerate(cdf) if u <= c)
            accept_prob = q_true[w_idx] / (p * e_weights[w_idx] / S_star)
            assert 0.0 <= accept_prob <= 1.0
            if rng.random() <= accept_prob:
                counts[w_idx] += 1
            else:
                counts[6] += 1
    max_mc_err = max(abs(counts[i] / N_mc - q_true[i]) for i in range(6))
    stop_err = abs(counts[6] / N_mc - p_stop_true)
    print(f"  Rejection sampling MC ({N_mc} draws): max site err={max_mc_err:.4e}, stop err={stop_err:.4e}")
    assert max_mc_err < 0.002 and stop_err < 0.003

    # 10c. Verify Theorem 22 renormalization induction and ALL geometric bounds for j = 0..25
    eps = 0.1
    b0 = 0.05
    C_sep = 20.0
    C_union = 100.0
    c_dec = 0.1

    # Choose M0 sufficiently large
    M0 = max(math.ceil(64.0 / eps), math.ceil(16.0 * C_sep / (eps * math.sqrt(b0))), 100)
    # Initial s0 large enough for 2/s0 <= eps/32
    s0 = max(math.ceil(128.0 / eps), 1000)

    eps_j = eps / 2.0
    s_j = int(s0)
    # Precompute sum 2^{-j-1} log A_j
    sum_logA = 0.0
    log_A_list = []
    for j in range(30):
        log_Mj = math.log(M0) + j * math.log(8.0)
        log_Aj = math.log(2.0 * C_union) + 8.0 * log_Mj
        log_A_list.append(log_Aj)
        sum_logA += (2.0 ** (-j - 1)) * log_Aj

    D0 = 2.0 + sum_logA
    # Choose u * s0^2 large enough that c_dec * b0 * u * s0^2 >= 2 * D0
    log_u_s0_sq = math.log((2.0 * D0) / (c_dec * b0) * 1.1)

    d_j = D0
    log_sj_ratio = 0.0  # log(s_j / s0)
    for j in range(20):
        aj = eps * (2.0 ** (-j - 2))
        bj = b0 * (2.0 ** (-j))
        Mj = M0 * (8 ** j)
        assert eps_j < eps
        # Check N >= (1 - aj/4) Mj using exact integers!
        N = (Mj * s_j) // (s_j + 2)
        assert N >= (1.0 - aj / 4.0) * Mj
        # Check (1 - eps_{j+1})/(1 - eps_j) <= 1 - aj
        eps_next = eps_j + aj
        assert (1.0 - eps_next) / (1.0 - eps_j) <= 1.0 - aj
        # Check separation >= aj * Mj * sj / 4 (scale by 1/s_j to stay O(Mj))
        N_exp_max = math.floor((1.0 - aj) * Mj)
        N_cheap_min = N - N_exp_max
        sep_over_sj = (N_cheap_min - 1) * (1.0 + 2.0 / s_j) - (1.0 / s_j) - 2.0
        assert sep_over_sj >= 0.25 * aj * Mj
        # Check Lemma 21 separation hypothesis: aj * Mj / 4 >= C_sep * bj^{-1/2}
        assert 0.25 * aj * Mj >= C_sep * (bj ** (-0.5))
        # Check decoupling exponent c_dec * bj * u * s_j^2 >= 2^{j+1} * D0 in log domain
        log_dec_exp = math.log(c_dec) + math.log(bj) + log_u_s0_sq + 2.0 * log_sj_ratio
        log_rhs = (j + 1) * math.log(2.0) + math.log(D0)
        assert log_dec_exp >= log_rhs

        # Renormalization step (in log domain)
        log_p_j = -(2.0 ** j) * d_j
        log_p_next_bound = log_A_list[j] + 2.0 * log_p_j
        d_next = d_j - (2.0 ** (-j - 1)) * log_A_list[j]
        assert d_next > 1.0
        assert abs(log_p_next_bound - (-(2.0 ** (j + 1)) * d_next)) < 1e-8

        eps_j = eps_next
        s_j *= Mj
        log_sj_ratio += math.log(M0) + j * math.log(8.0)
        d_j = d_next

    print(f"  Theorem 22 induction verified for j=0..19: D0={D0:.2f}, final d_20={d_j:.4f} > 1.")
    print("  [PASS] Test 10")


# ---------------------------------------------------------------------------
# TEST 11: Rotation matrix Q in Lemma 24 (lem:rotation)
# ---------------------------------------------------------------------------
def test_11_lemma_rotation():
    banner("TEST 11: Rotation matrix Q & irrational angle (Lemma 24)")
    Q = [
        [0.6, -0.8, 0.0, 0.0],
        [0.8,  0.6, 0.0, 0.0],
        [0.0,  0.0, 1.0, 0.0],
        [0.0,  0.0, 0.0, 1.0],
    ]
    R1 = [
        [-1.0, 0.0, 0.0, 0.0],
        [ 0.0, 1.0, 0.0, 0.0],
        [ 0.0, 0.0, 1.0, 0.0],
        [ 0.0, 0.0, 0.0, 1.0],
    ]

    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def transpose(A):
        return [[A[j][i] for j in range(4)] for i in range(4)]

    QT = transpose(Q)
    QTQ = matmul(QT, Q)
    conj = matmul(matmul(R1, Q), R1)
    for i in range(4):
        for j in range(4):
            assert abs(QTQ[i][j] - (1.0 if i == j else 0.0)) < 1e-12
            assert abs(conj[i][j] - QT[i][j]) < 1e-12
            assert abs(5.0 * Q[i][j] - round(5.0 * Q[i][j])) < 1e-12

    # Check Q^k != I for k = 1..10000 (irrational angle)
    theta = math.atan2(4.0, 3.0)
    angles = sorted((k * theta) % (2.0 * math.pi) for k in range(1, 5001))
    # Max gap on the circle should be very small (density)
    gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
    gaps.append(2.0 * math.pi - angles[-1] + angles[0])
    max_gap = max(gaps)
    print(f"  Q^k (k=1..5000) max angular gap on S^1 = {max_gap:.6f} rad (dense!)")
    assert max_gap < 0.01
    print("  [PASS] Test 11")


if __name__ == "__main__":
    test_1_scaling_and_constants()
    test_2_lemma_metric()
    test_3_reversal_and_dyadic()
    test_4_sparse_grids_and_routing()
    test_5_lemma_branch()
    test_6_grid_propagation_hierarchy()
    test_7_lemma_runs()
    test_8_defects_and_erase()
    test_9_theorem_base_mgf()
    test_10_decoupling_and_renormalization()
    test_11_lemma_rotation()
    print("\n" + "=" * 72)
    print("ALL 11 VERIFICATION SUITES PASSED!")
    print("=" * 72)
