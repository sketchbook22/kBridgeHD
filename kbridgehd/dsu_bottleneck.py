#!/usr/bin/env python3
"""
Memory-Optimal (O(n)) Kruskal Union-by-Rank DSU Bottleneck Tree,
Nagamochi-Ibaraki 2-Edge-Connected Skeleton (F_2 = T_1 U T_2),
Tarjan O(|E|) Bridge Detector, and 2-Vertex-Disjoint Component Bridging.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple

Edge = Tuple[int, int]


def norm_e(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


class CompactDSUBottleneck:
    """
    Uncompressed Union-by-Rank Kruskal DSU Tree:
      - O(n) memory (3 arrays: parent, link_w, merge_step — ~12 bytes/node in C)
      - Zero binary-lifting preprocessing
      - Exact minimax bottleneck B_MST(u, v) in <= log2(n) pointer hops
    """

    def __init__(self, n: int, weighted_edges: Sequence[Tuple[float, int, int]]) -> None:
        self.n = n
        self.parent = list(range(n))
        self.rank = [0] * n
        self.link_w = [math.inf] * n
        self.merge_step = [10**9] * n
        self.mst_edges: Set[Edge] = set()

        step = 0
        target = n - 1
        for w, u, v in sorted(weighted_edges, key=lambda x: x[0]):
            ru = self._find_root(u)
            rv = self._find_root(v)
            if ru != rv:
                step += 1
                if self.rank[ru] < self.rank[rv]:
                    ru, rv = rv, ru
                self.parent[rv] = ru
                self.link_w[rv] = w
                self.merge_step[rv] = step
                if self.rank[ru] == self.rank[rv]:
                    self.rank[ru] += 1
                self.mst_edges.add(norm_e(u, v))
                if step == target:
                    break

        # Assign compact component IDs
        root_to_cid: Dict[int, int] = {}
        self.comp = [0] * n
        for i in range(n):
            r = self._find_root(i)
            if r not in root_to_cid:
                root_to_cid[r] = len(root_to_cid)
            self.comp[i] = root_to_cid[r]
        self.num_components = len(root_to_cid)

    def _find_root(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            x = p[x]
        return x

    def bottleneck(self, u: int, v: int) -> float:
        """Exact max edge weight on MST path between u and v (handles negative c_pi!)."""
        if u == v:
            return 0.0
        if self.comp[u] != self.comp[v]:
            return math.inf
        res = -math.inf
        p = self.parent
        ms = self.merge_step
        lw = self.link_w
        while u != v:
            if ms[u] < ms[v]:
                if lw[u] > res:
                    res = lw[u]
                u = p[u]
            else:
                if lw[v] > res:
                    res = lw[v]
                v = p[v]
        return res


def nagamochi_ibaraki_f2(
    n: int,
    weighted_edges: Sequence[Tuple[float, int, int]],
) -> Tuple[Set[Edge], Set[Edge], CompactDSUBottleneck]:
    """
    Build weighted 2-forest 2-edge-connected skeleton F_2 = T_1 U T_2 (single sort):
      - T_1 = MST(G)
      - T_2 = MST(G \\ T_1)
    Provably preserves 2-edge-connectivity of G in O(|E| log n) time!
    Returns (T_1, F_2, dsu_T1).
    """
    sorted_e = sorted(weighted_edges, key=lambda x: x[0])
    dsu1 = CompactDSUBottleneck(n, sorted_e)
    t1 = dsu1.mst_edges
    rem = [item for item in sorted_e if norm_e(item[1], item[2]) not in t1]
    dsu2 = CompactDSUBottleneck(n, rem)
    return t1, (t1 | dsu2.mst_edges), dsu1


def find_tarjan_bridges(n: int, edges: Sequence[Edge]) -> Tuple[int, List[Edge]]:
    """
    Tarjan's O(|V| + |E|) iterative bridge & connected-component detector.
    Returns (num_components, list_of_bridge_edges).
    """
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    disc = [-1] * n
    low = [0] * n
    timer = 0
    comps = 0
    bridge_list: List[Edge] = []

    for start in range(n):
        if disc[start] != -1:
            continue
        comps += 1
        disc[start] = low[start] = timer
        timer += 1
        stack = [(start, -1, 0)]
        while stack:
            u, par, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, par, idx + 1)
                v = adj[u][idx]
                if v == par:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if par != -1:
                    if low[u] < low[par]:
                        low[par] = low[u]
                    if low[u] > disc[par]:
                        bridge_list.append(norm_e(u, par))
    return comps, bridge_list


def count_tarjan_bridges(n: int, edges: Sequence[Edge]) -> Tuple[int, int]:
    """Returns (num_components, num_bridges). A graph is 2-edge-connected iff (1, 0)."""
    comps, blist = find_tarjan_bridges(n, edges)
    return comps, len(blist)


def repair_tarjan_bridges(
    points: Sequence[Sequence[float]],
    edge_map: Dict[Edge, float],
) -> Dict[Edge, float]:
    """
    For any remaining Tarjan bridge (u, v) in a connected graph (e.g. a singleton
    outlier with 1 edge inside pool_k), add the shortest non-bridge cross-cut edge
    incident to the smaller bridge-side so every cut has >= 2 edges!
    """
    n = len(points)
    _, bridges = find_tarjan_bridges(n, list(edge_map.keys()))
    if not bridges:
        return edge_map

    def dist_hd(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))

    out = dict(edge_map)
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in out:
        adj[u].append(v)
        adj[v].append(u)

    for bu, bv in bridges:
        # BFS from bu without crossing (bu, bv) to find side A
        side_a: Set[int] = {bu}
        q = [bu]
        while q:
            cur = q.pop()
            for nb in adj[cur]:
                if (cur == bu and nb == bv) or (cur == bv and nb == bu):
                    continue
                if nb not in side_a:
                    side_a.add(nb)
                    q.append(nb)
        if bv in side_a:
            continue  # already repaired by an earlier bridge addition!

        # Pick smaller side (often a singleton or tiny cluster) and find closest vertex on other side
        small = side_a if len(side_a) <= n - len(side_a) else (set(range(n)) - side_a)
        large = set(range(n)) - small
        # Sample up to 16 from small and find best non-(bu,bv) edge to large
        small_list = list(small)[:16]
        best_d = math.inf
        best_pair: Edge = (bu, bv)
        for u in small_list:
            pu = points[u]
            for v in large:
                e = norm_e(u, v)
                if e in out:
                    continue
                d_uv = dist_hd(pu, points[v])
                if d_uv < best_d:
                    best_d = d_uv
                    best_pair = e
        if best_d < math.inf:
            out[best_pair] = best_d
            adj[best_pair[0]].append(best_pair[1])
            adj[best_pair[1]].append(best_pair[0])
    return out


def bridge_2_disjoint(
    points: Sequence[Sequence[float]],
    dsu: CompactDSUBottleneck,
    edge_map: Dict[Edge, float],
) -> Dict[Edge, float]:
    """
    Connect disconnected components with >= 2 vertex-disjoint boundary edges per
    inter-component link (guaranteeing 2-edge-connectivity and even cut parity),
    using bounded boundary sampling so large outlier counts never cause O(m * n) scans.
    """
    if dsu.num_components <= 1:
        return edge_map

    def dist_hd(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))

    n = len(points)
    d = len(points[0])
    m = dsu.num_components
    members: List[List[int]] = [[] for _ in range(m)]
    for i in range(n):
        members[dsu.comp[i]].append(i)

    # Sample up to 24 representatives per component (no full giant-component scans!)
    reps: List[List[int]] = []
    centroids: List[List[float]] = []
    for mem in members:
        step = max(1, len(mem) // 24)
        sample = mem[::step][:24]
        reps.append(sample)
        sz = len(sample)
        centroids.append([sum(points[i][j] for i in sample) / sz for j in range(d)])

    # Component graph: connect each component to its 2 nearest other components (2-NN + MST)
    comp_links: Set[Edge] = set()
    c_weighted: List[Tuple[float, int, int]] = []
    for a in range(m):
        dists = sorted((dist_hd(centroids[a], centroids[b]), b) for b in range(m) if b != a)
        for dist_ab, b in dists[: min(4, len(dists))]:
            c_weighted.append((dist_ab, a, b))
        for _, b in dists[: min(2, len(dists))]:
            comp_links.add(norm_e(a, b))
    c_mst = CompactDSUBottleneck(m, c_weighted)
    comp_links |= c_mst.mst_edges

    out = dict(edge_map)
    for ca, cb in comp_links:
        # Find 2 vertex-disjoint closest pairs between reps[ca] and reps[cb]
        pairs = sorted(
            (dist_hd(points[u], points[v]), u, v)
            for u in reps[ca]
            for v in reps[cb]
        )
        used_a: Set[int] = set()
        used_b: Set[int] = set()
        added = 0
        for dist_uv, u, v in pairs:
            if u in used_a or v in used_b:
                continue
            out[norm_e(u, v)] = dist_uv
            used_a.add(u)
            used_b.add(v)
            added += 1
            if added >= 2:
                break
        # If one component is a singleton (size 1), connect it to 2 distinct vertices in the other!
        if added < 2 and pairs:
            for dist_uv, u, v in pairs:
                e = norm_e(u, v)
                if e not in out:
                    out[e] = dist_uv
                    added += 1
                    if added >= 2:
                        break
    return out
