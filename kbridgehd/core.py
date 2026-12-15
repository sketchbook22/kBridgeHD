#!/usr/bin/env python3
"""
kBridgeHD Core Algorithm:
  1. Per-vertex Levina-Bickel intrinsic-dimension MLE (`d_hat_i`) -> Adaptive SNG
     occlusion `alpha_i = min(1.18, 1.0 + 0.012 * max(0, d_hat_i - 4))`.
  2. Bridge-preserving sparse supergraph E_0 = CSLS(super_k) U Adaptive-SNG U F_2
     (+ 2-vertex-disjoint component bridging + Tarjan bridge repair).
  3. 40-step Polyak + LKH-momentum sparse Held-Karp 1-tree subgradient ascent
     (dynamic `Special` root, cold-start `pi_0 = 0`) using O(n) `CompactDSUBottleneck`.
  4. Ranked fixed top-k output per vertex (`[N, k]` GPU-batchable & LKH-ready).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from kbridgehd.dsu_bottleneck import (
    CompactDSUBottleneck,
    Edge,
    bridge_2_disjoint,
    nagamochi_ibaraki_f2,
    norm_e,
    repair_tarjan_bridges,
)

try:
    from scipy.spatial import cKDTree as _cKDTree  # type: ignore
except ImportError:
    _cKDTree = None


def dist_hd(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def build_ann_pool(
    points: Sequence[Sequence[float]],
    pool_k: int = 64,
) -> Tuple[List[List[Tuple[float, int]]], float]:
    """Return per-node sorted (dist, nbr) lists of length pool_k + elapsed ms."""
    n = len(points)
    pk = min(n - 1, pool_k)
    t0 = time.perf_counter()
    pool: List[List[Tuple[float, int]]] = []
    if _cKDTree is not None:
        tree = _cKDTree(points)
        dists, idxs = tree.query(points, k=pk + 1, workers=1)
        for i in range(n):
            row = [(float(d), int(j)) for d, j in zip(dists[i], idxs[i]) if int(j) != i][:pk]
            pool.append(row)
    else:
        for i in range(n):
            pi = points[i]
            row = sorted((dist_hd(pi, points[j]), j) for j in range(n) if j != i)[:pk]
            pool.append(row)
    return pool, (time.perf_counter() - t0) * 1000.0


def estimate_local_dim_lb(sorted_dists: Sequence[float], m: int = 8) -> float:
    """Levina-Bickel (2004) MLE for local intrinsic dimension from sorted pool distances."""
    k = min(m, len(sorted_dists) - 1)
    if k < 2:
        return 4.0
    rk = sorted_dists[k]
    if rk <= 1e-12:
        return 2.0
    s = 0.0
    valid = 0
    for j in range(k):
        rj = sorted_dists[j]
        if rj > 1e-12 and rj < rk:
            s += math.log(rk / rj)
            valid += 1
    if valid < 2 or s <= 1e-9:
        return 4.0
    return max(1.0, min(64.0, valid / s))


def _fast_greedy_ub(
    n: int,
    points: Sequence[Sequence[float]],
    edge_list: Sequence[Tuple[int, int, float]],
) -> float:
    adj: List[List[Tuple[float, int]]] = [[] for _ in range(n)]
    for u, v, d in edge_list:
        adj[u].append((d, v))
        adj[v].append((d, u))
    for u in range(n):
        adj[u].sort()

    used = [False] * n
    cur = 0
    used[0] = True
    tot = 0.0
    for _ in range(n - 1):
        nxt = -1
        best_d = math.inf
        for d, nb in adj[cur]:
            if not used[nb]:
                nxt = nb
                best_d = d
                break
        if nxt == -1:
            for j in range(n):
                if not used[j]:
                    dj = dist_hd(points[cur], points[j])
                    if dj < best_d:
                        best_d = dj
                        nxt = j
        tot += best_d
        used[nxt] = True
        cur = nxt
    tot += dist_hd(points[cur], points[0])
    return tot


def pick_special_root(
    n: int,
    edge_list: Sequence[Tuple[int, int, float]],
    pi: Sequence[float],
) -> int:
    """Pick LKH's `Special` 1-tree root maximizing its 2nd-cheapest incident c_pi edge."""
    b1 = [math.inf] * n
    b2 = [math.inf] * n
    for u, v, d in edge_list:
        w = d + pi[u] + pi[v]
        if w < b1[u]:
            b2[u] = b1[u]
            b1[u] = w
        elif w < b2[u]:
            b2[u] = w
        if w < b1[v]:
            b2[v] = b1[v]
            b1[v] = w
        elif w < b2[v]:
            b2[v] = w
    best_v = 0
    best_val = -math.inf
    for i in range(n):
        val = b2[i] if b2[i] < math.inf else -1e18
        if val > best_val:
            best_val = val
            best_v = i
    return best_v


def sparse_1tree_on_edges(
    n: int,
    edge_list: Sequence[Tuple[int, int, float]],
    pi: Sequence[float],
    root: int,
) -> Tuple[float, List[int], CompactDSUBottleneck, float, Set[Edge]]:
    mst_edges_in: List[Tuple[float, int, int]] = []
    root_inc: List[Tuple[float, int]] = []

    for u, v, d in edge_list:
        w = d + pi[u] + pi[v]
        if u == root:
            root_inc.append((w, v))
        elif v == root:
            root_inc.append((w, u))
        else:
            mst_edges_in.append((w, u, v))

    dsu = CompactDSUBottleneck(n, mst_edges_in)
    deg = [0] * n
    tree_edges: Set[Edge] = set()
    cost_sum = 0.0

    for i in range(n):
        if i != root and dsu.parent[i] != i:
            cost_sum += dsu.link_w[i]
    for u, v in dsu.mst_edges:
        deg[u] += 1
        deg[v] += 1
        tree_edges.add((u, v))

    root_inc.sort()
    second_r = math.inf
    for w, v in root_inc[:2]:
        deg[root] += 1
        deg[v] += 1
        tree_edges.add(norm_e(root, v))
        cost_sum += w
    if len(root_inc) >= 2:
        second_r = root_inc[1][0]

    lb = cost_sum - 2.0 * sum(pi)
    return lb, deg, dsu, second_r, tree_edges


def run_sparse_ascent_and_rank(
    n: int,
    points: Sequence[Sequence[float]],
    edge_map: Dict[Edge, float],
    f2_edges: Set[Edge],
    k_out: int,
    ascent_iters: int = 40,
    init_pi: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    e0_list = [(u, v, d) for (u, v), d in edge_map.items()]
    ub = _fast_greedy_ub(n, points, e0_list)
    pi = list(init_pi) if init_pi is not None else [0.0] * n

    best_lb = -math.inf
    best_pi = list(pi)
    best_root = 0
    best_dsu = None
    best_sec = math.inf
    best_tree: Set[Edge] = set()

    lam = 1.5
    no_improve = 0
    prev_g = [0.0] * n
    cur_root = pick_special_root(n, e0_list, pi)

    for it in range(max(1, ascent_iters)):
        if it > 0 and it % 5 == 0:
            cur_root = pick_special_root(n, e0_list, pi)

        lb, deg, dsu, sec_r, tree_e = sparse_1tree_on_edges(n, e0_list, pi, root=cur_root)
        valid_1tree = (dsu.num_components == 2 and sec_r < math.inf)
        if valid_1tree and lb > best_lb + 1e-9:
            best_lb = lb
            best_pi = list(pi)
            best_root = cur_root
            best_dsu = dsu
            best_sec = sec_r
            best_tree = tree_e
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 5:
                lam *= 0.5
                no_improve = 0
                if lam < 1e-3:
                    break

        g = [float(deg[i] - 2) for i in range(n)]
        norm2 = sum(gi * gi for gi in g)
        if norm2 == 0.0 and valid_1tree:
            break

        g_eff = [0.7 * g[i] + 0.3 * prev_g[i] for i in range(n)] if it > 0 else g
        g_eff_norm2 = sum(x * x for x in g_eff) or norm2 or 1.0
        gap = max(ub - lb, 0.05 * max(1.0, abs(ub)))
        step = lam * gap / g_eff_norm2
        for i in range(n):
            pi[i] += step * g_eff[i]
        mean_pi = sum(pi) / n
        for i in range(n):
            pi[i] -= mean_pi
        prev_g = g

    if best_dsu is None:
        lb, _, best_dsu, best_sec, best_tree = sparse_1tree_on_edges(n, e0_list, best_pi, root=best_root)
        best_lb = lb

    inc: List[List[Tuple[int, float, int]]] = [[] for _ in range(n)]
    for u, v, d in e0_list:
        e = norm_e(u, v)
        c_pi = d + best_pi[u] + best_pi[v]
        if e in best_tree:
            alpha = 0.0
        elif u == best_root or v == best_root:
            alpha = max(0.0, c_pi - best_sec)
        else:
            bn = best_dsu.bottleneck(u, v)
            alpha = 0.0 if bn == math.inf else max(0.0, c_pi - bn)
        prio = 0 if e in best_tree else 1
        inc[u].append((prio, alpha, v))
        inc[v].append((prio, alpha, u))

    fixed_k_lists: List[List[int]] = []
    sym_edges: Set[Edge] = set()
    for u in range(n):
        inc[u].sort(key=lambda x: (x[0], x[1]))
        top_nbrs = [v for _, _, v in inc[u][:k_out]]
        fixed_k_lists.append(top_nbrs)
        for v in top_nbrs:
            sym_edges.add(norm_e(u, v))

    return {
        "edges": sym_edges,
        "supergraph_edges": set(edge_map.keys()),
        "fixed_k_lists": fixed_k_lists,
        "f2_edges": f2_edges,
        "best_lb": round(best_lb, 4),
    }


def build_kbridge_hd(
    points: Sequence[Sequence[float]],
    k: int = 8,
    pool: Optional[Sequence[Sequence[Tuple[float, int]]]] = None,
    pool_k: int = 64,
    super_k: int = 12,
    ascent_iters: int = 40,
    sng_max_per_node: int = 12,
    warm_start_csls: bool = False,
) -> Dict[str, object]:
    """
    Build kBridgeHD ranked fixed-k candidate graph for high-dimensional points in R^d.

    Returns dict with:
      - `fixed_k_lists`: [N, k] ranked neighbor indices per vertex
      - `edges`: symmetric edge set union of `fixed_k_lists`
      - `supergraph_edges`: un-truncated bridge-preserving supergraph E_0
      - `f2_edges`: 2-forest skeleton F_2 = T_1 U T_2
      - `mean_d_hat`: mean Levina-Bickel local intrinsic dimension
      - `best_lb`: best sparse 1-tree Held-Karp lower bound
    """
    n = len(points)
    if pool is None:
        pool, _ = build_ann_pool(points, pool_k=min(n - 1, pool_k))

    m_scale = min(8, len(pool[0])) if n > 0 and pool[0] else 1
    r_mean = [0.0] * n
    d_hat = [4.0] * n
    for i in range(n):
        dists = [d for d, _ in pool[i]]
        r_mean[i] = sum(dists[:m_scale]) / max(1, min(m_scale, len(dists)))
        d_hat[i] = estimate_local_dim_lb(dists, m=min(10, len(dists) - 1))

    # 1. CSLS de-hubbed supergraph edges
    edge_map: Dict[Edge, float] = {}
    for i in range(n):
        scored = sorted(pool[i], key=lambda dj: dj[0] - 0.6 * (r_mean[i] + r_mean[dj[1]]))
        for d, j in scored[:super_k]:
            edge_map[norm_e(i, j)] = d

    # 2. Per-vertex Levina-Bickel Adaptive SNG
    for u in range(n):
        alpha_u = min(1.18, 1.0 + 0.012 * max(0.0, d_hat[u] - 4.0))
        selected: List[int] = []
        for duv, v in pool[u]:
            pv = points[v]
            occluded = False
            for w in selected:
                if alpha_u * dist_hd(points[w], pv) <= duv:
                    occluded = True
                    break
            if not occluded:
                selected.append(v)
                edge_map[norm_e(u, v)] = duv
                if len(selected) >= sng_max_per_node:
                    break

    # 3. Weighted 2-forest F_2 + 2-disjoint bridging + Tarjan bridge repair
    pool_map: Dict[Edge, float] = dict(edge_map)
    for u in range(n):
        for d, v in pool[u]:
            e = norm_e(u, v)
            if e not in pool_map:
                pool_map[e] = d
    _, f2_edges, dsu1 = nagamochi_ibaraki_f2(n, [(w, u, v) for (u, v), w in pool_map.items()])
    for e in f2_edges:
        edge_map[e] = pool_map[e]

    if dsu1.num_components > 1:
        edge_map = bridge_2_disjoint(points, dsu1, edge_map)
    edge_map = repair_tarjan_bridges(points, edge_map)
    _, f2_edges, _ = nagamochi_ibaraki_f2(n, [(w, u, v) for (u, v), w in edge_map.items()])

    # 4. Sparse Held-Karp 1-tree subgradient ascent & alpha_pi ranking
    if warm_start_csls:
        mean_r = sum(r_mean) / max(1, n)
        init_pi = [-0.5 * (r_mean[i] - mean_r) for i in range(n)]
    else:
        init_pi = [0.0] * n

    res = run_sparse_ascent_and_rank(
        n, points, edge_map, f2_edges,
        k_out=k, ascent_iters=ascent_iters, init_pi=init_pi,
    )
    res["mean_d_hat"] = round(sum(d_hat) / max(1, n), 2)
    return res
