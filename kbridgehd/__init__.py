"""
kBridgeHD: High-Dimensional Fixed-k Bridge-Preserving Candidate Graphs for Euclidean TSP.
"""

from kbridgehd.core import build_ann_pool, build_kbridge_hd, estimate_local_dim_lb
from kbridgehd.dsu_bottleneck import (
    CompactDSUBottleneck,
    count_tarjan_bridges,
    find_tarjan_bridges,
    nagamochi_ibaraki_f2,
    repair_tarjan_bridges,
)

__all__ = [
    "build_kbridge_hd",
    "build_ann_pool",
    "estimate_local_dim_lb",
    "CompactDSUBottleneck",
    "count_tarjan_bridges",
    "find_tarjan_bridges",
    "nagamochi_ibaraki_f2",
    "repair_tarjan_bridges",
]
