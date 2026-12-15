#!/usr/bin/env python3
"""
Unit & regression test suite for kBridgeHD (unittest / pytest compatible).
"""

from __future__ import annotations

import math
import random
import unittest

from kbridgehd import (
    CompactDSUBottleneck,
    build_kbridge_hd,
    count_tarjan_bridges,
    nagamochi_ibaraki_f2,
)


class TestKBridgeHD(unittest.TestCase):
    def test_dsu_bottleneck_handles_negative_weights(self) -> None:
        """CompactDSUBottleneck must not clamp negative c_pi edge weights to 0.0."""
        edges = [(-5.0, 0, 1), (-3.0, 1, 2), (-1.0, 0, 2)]
        dsu = CompactDSUBottleneck(3, edges)
        self.assertAlmostEqual(dsu.bottleneck(0, 2), -3.0, places=6)
        self.assertAlmostEqual(dsu.bottleneck(0, 0), 0.0, places=6)

    def test_horseshoe_2_edge_connected(self) -> None:
        """Dense horseshoe hairpin in R^16 must remain 2-edge-connected with fixed-k lists."""
        pts = []
        for i in range(10):
            pts.append([0.0, (9 - i) * 0.08] + [0.0] * 14)
        for k in range(1, 5):
            ang = math.pi + math.pi * k / 5.0
            pts.append([0.5 + 0.5 * math.cos(ang), 0.5 * math.sin(ang) * 0.15] + [0.0] * 14)
        for i in range(10):
            pts.append([1.0, i * 0.08] + [0.0] * 14)

        res = build_kbridge_hd(pts, k=6, pool_k=23, super_k=10, ascent_iters=45)
        self.assertEqual(len(res["fixed_k_lists"]), len(pts))
        self.assertTrue(all(len(row) == 6 for row in res["fixed_k_lists"]))
        self.assertEqual(count_tarjan_bridges(len(pts), list(res["edges"])), (1, 0))

    def test_f2_preserves_2_edge_connectivity(self) -> None:
        """Weighted 2-forest F_2 = T_1 U T_2 preserves 2-edge-connectivity of a 4-cycle."""
        weighted = [(1.0, 0, 1), (1.0, 1, 2), (1.0, 2, 3), (1.0, 3, 0), (2.0, 0, 2)]
        _, f2, _ = nagamochi_ibaraki_f2(4, weighted)
        self.assertEqual(count_tarjan_bridges(4, list(f2)), (1, 0))

    def test_unit_sphere_48d_runs_cleanly(self) -> None:
        """Normalized 48D embedding cloud produces valid 2-edge-connected fixed-k graph."""
        rng = random.Random(42)
        pts = []
        for _ in range(30):
            v = [rng.gauss(0.0, 1.0) for _ in range(48)]
            nv = math.sqrt(sum(x * x for x in v)) or 1.0
            pts.append([x / nv for x in v])
        res = build_kbridge_hd(pts, k=5, pool_k=24, super_k=10, ascent_iters=25)
        self.assertEqual(count_tarjan_bridges(30, list(res["edges"])), (1, 0))


if __name__ == "__main__":
    unittest.main()
