# `kBridgeHD`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25218121.svg)](https://doi.org/10.5281/zenodo.25218121)

**High-Dimensional Fixed-$k$ Bridge-Preserving Candidate Graphs for Euclidean TSP**

*(Companion high-dimensional repository to [`lensGraft`](https://github.com/sketchbook22/lensGraft), which covers 2D and 3D Delaunay triangulation repair.)*

`kBridgeHD` is a triangulation-free, drop-in fixed-$k$ (`[N, k]`) replacement for `k-NN` in high-dimensional Euclidean TSP ($d \ge 4$, where $O(n^{\lceil d/2 \rceil})$ Delaunay triangulation is intractable). It builds a bridge-preserving sparse supergraph on top of an ANN candidate pool (`pool_k`) and ranks edges down to top-$k$ per vertex via sparse Held–Karp 1-tree $\alpha_\pi$-nearness.

---

## Algorithm Overview

1. **CSLS De-Hubbing:** Re-scores `pool_k` neighbors via $\tilde{d}(u,v) = d(u,v) - 0.6(\bar{r}_m(u) + \bar{r}_m(v))$ to suppress high-D cluster hubs and rescue boundary/anti-hub bridges.
2. **Per-Vertex Levina–Bickel Adaptive SNG:** Estimates local intrinsic dimension $\hat{d}_i$ from `pool[i]` (zero extra distance calls) and sets per-vertex SNG occlusion $\alpha_i = \min(1.18,\, 1.0 + 0.012\max(0, \hat{d}_i - 4))$—eliminating high-D isotropic degree bloat without a brittle global mode switch.
3. **2-Edge-Connected Skeleton ($F_2 = T_1 \cup T_2$) + Tarjan Bridge Repair:** Protects two edge-disjoint spanning trees and repairs any 1-edge cut-bridges or disconnected components with 2-vertex-disjoint bridges.
4. **Sparse Held–Karp 1-Tree $\alpha_\pi$-Ranking:** Runs 40 Polyak + LKH-momentum subgradient steps (dynamic `Special` root, cold-start $\pi_0 = 0$) using an $O(n)$-memory uncompressed Union-by-Rank Kruskal DSU bottleneck tree (`CompactDSUBottleneck`), outputting ranked `[N, k]` candidate lists.

---

## Verified Results

### 1. Zero-Leakage Blind Out-of-Distribution Test (`48` Brand-New Certified Maps, `1,152` Exact Optimal Edges)
Evaluated frozen `kBridgeHD` once (zero parameter tuning) on 4 unseen distributions: `CityRural_12D` (bimodal density mismatch), `HeavyTail_24D` (anisotropic Cauchy), `UnitSphere_48D` ($\mathbb{S}^{47}$ normalized embeddings), and `UnseenPDB_21D` (`4HHB`/`6VXX` 7-residue windows):

| `MAX_CAND` | Plain `k-NN` (deg / miss) | Sparse HK on raw `12-NN` (deg / miss) | **`kBridgeHD` (deg / miss)** | Win vs `k-NN` |
| :---: | ---: | ---: | ---: | ---: |
| **`5`** | `7.20` / `141` (`87.76%`) | `6.17` / `128` (`88.89%`) | **`6.07` / `13` (`98.87%`)** | **`10.85×` fewer misses** |
| **`8`** | `11.09` / `96` (`91.67%`) | `9.86` / `102` (`91.15%`) | **`9.80` / `3` (`99.74%`)** | **`32.00×` fewer misses** |

### 2. Held-Out Test Ablation (`108` Certified Maps, `2,808` Exact Optimal Edges, `8D–36D`)
| `MAX_CAND` | Plain `k-NN` | Sparse HK on raw `12-NN` | **`kBridgeHD` ($\pi_0 = 0$)** |
| :---: | ---: | ---: | ---: |
| **`5`** | `6.30` deg, `156` miss (`94.44%`) | `5.90` deg, `46` miss (`98.36%`) | **`5.90` deg, `41` miss (`98.54%`)** |
| **`8`** | `9.61` deg, `59` miss (`97.90%`) | `9.37` deg, `29` miss (`98.97%`) | **`9.35` deg, `19` miss (`99.32%`)** |

### Honest Limitations & Peer-Review Audit Trail
Full multi-perspective critiques (TSP Solver Architect, Graph Theory/TCS, Vector Systems/ANN, and ML/GNN-TSP) are archived in [`reviews/`](reviews/):
- **Scale & Solver Caveat:** Exact-recall benchmarks above are at `n = 24–26` (where `pool_k ≈ n - 1`). Large-scale (`n = 1,000–5,000`) end-to-end LKH-3 `CANDIDATE_FILE` tour-gap benchmarks on real `512D–768D` embeddings using HNSW/FAISS pools remain the key next validation step.
- **2D & 3D:** Use [`lensGraft`](https://github.com/sketchbook22/lensGraft) in 2D/3D (faster and higher recall via Delaunay).

---

## Quick Start

```bash
# 1. Run the unit & regression test suite
python3 -m unittest discover -s tests -v

# 2. (Optional) Compile the C99 exact 1-tree Branch-and-Bound + Held-Karp solver
gcc -O3 -shared -fPIC -Wall -Wextra -o csrc/libexact_tsp.so csrc/exact_tsp_bb.c -lm

# 3. Minimal Python usage
python3 -c "
import random
from kbridgehd import build_kbridge_hd
rng = random.Random(42)
pts = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(40)]
res = build_kbridge_hd(pts, k=8)
print('avg deg:', 2*len(res['edges'])/40, 'fixed_k shape:', len(res['fixed_k_lists']), 'x', len(res['fixed_k_lists'][0]))
"
```

---

## AI Disclosure

AI assistants (large language models) were used extensively throughout this project for research exploration, algorithm ideation, Python and C99 implementation, test and benchmark scripting, multi-perspective peer-review audits, and technical writing. The human author directed the project and ran the executable tests and benchmarks, but has **not** performed an exhaustive line-by-line human audit of all generated code or claims. Users should independently verify the code and benchmark results before relying on them. This repository is provided **"AS IS"**, without warranty or liability of any kind, under the [MIT License](LICENSE).

---

## Citation & License

Licensed under the [MIT License](LICENSE). Permanently archived on Zenodo: **[DOI: 10.5281/zenodo.25218121](https://doi.org/10.5281/zenodo.25218121)**. See [CITATION.cff](CITATION.cff) for citation metadata and [ATTRIBUTIONS.md](ATTRIBUTIONS.md) for dataset credits and prior art.
