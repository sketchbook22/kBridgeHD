# Round 1 Peer-Review Critiques (`Synth-v1`, `mstPruning`, and `Tangent3D-Bipyramid`)

*Archived from multi-perspective subagent reviews conducted prior to building `Synth-v2` (`research/v2/`).*

---

## 1. Computational Geometry Reviewer (ALENEX / INFORMS JOC / SoCG)
- **Verdict on `Synth-v1` & `Tangent3D`:** Major Revision / Not ready for public claims.
- **Key Flaws Identified:**
  1. **Severe `n = 26` small-scale bias:** `pool_k = 24` is 96% of $K_{26}$; `k_patch = 14` is 58% of the dataset; operating at 43–49% graph density does not extrapolate to `< 1%` density at $n = 10{,}000$.
  2. **Complexity mismatch:** Claimed $O(n \cdot k_{\text{pool}}^2)$ while prototype used $O(n^2)$ pairwise distances, Prim's MST, and `bneck[u][v]` (~80 GB at $n = 10^5$).
  3. **Strawman solver baselines:** `compute_1tree_alpha_on_edges` was 0-iteration `α-nearness` (no Held-Karp subgradient ascent); `popmusic_proxy_candidates` was 8 randomized 2-opt runs.
  4. **`Tangent3D-Bipyramid`:** Strictly dominated by `Synth-8` on `RealPDB` (`11.20` vs `9.42` deg at `3` misses), `24×–31×` slower at `n = 300`, and bounded by `k_patch`-NN at scale.

---

## 2. TSP Solver Architect (Concorde / LKH / EAX)
- **Fatal Counterexamples to Hard `mstPruning` ($d(e)/B_{\text{MST}}(e) > 1.75$):**
  1. **Dense Horseshoe / Hairpin:** $B_{\text{MST}} = \epsilon \implies$ mouth-closing optimal chord has $d/B_{\text{MST}} = 1/\epsilon \to \infty$.
  2. **Stepping-Stone Return Bridge:** 1 midpoint stepping stone cuts $B_{\text{MST}}$ in half ($L \to L/2$), pushing the mandatory direct return bridge to $d/B_{\text{MST}} = 2.0 > 1.75$ and making the graph non-Hamiltonian.
  3. **Multi-Arm Star Filament:** $p \ge 3$ rays force inter-ray jumps with $d/B_{\text{MST}} \to \infty$.
- **Cut-Parity Violation:** `bridge_disconnected_components` used a 1-edge centroid tree, leaving leaf clusters with cut degree $1$ (zero valid TSP tours exist).
- **Recommendation:** Drop hard ratio pruning; warm-start 20–30 sparse Held–Karp 1-tree subgradient steps with CSLS potentials $\pi_i^{(0)} = -\alpha \bar{r}_m(i)$ and rank by penalized additive $\alpha_\pi$.

---

## 3. Graph Theory & TCS Reviewer
- **Prior Art & Taxonomy:**
  - $B_{\text{MST}}(u,v)$ is the classical **maximal subdominant ultrametric** (Hu 1961; Jardine & Sibson 1971); `CSLS` in TSP is **Jonker & Volgenant (1988)** potential-shifted $k$-NN (leaving all 2-regular TSP tour rankings strictly invariant).
  - **Misnomer caught:** `alpha_rng_hd(alpha=1.0)` tests `for w in selected:`, which is Arya & Mount's (1993) **Sparse Neighborhood Graph (SNG)** / Vamana `RobustPrune(α=1)`, *not* Toussaint's Empty-Lune RNG ($\text{RNG} \subsetneq \text{SNG}$).
- **Recommendation:** Protect the **Nagamochi–Ibaraki (1992) 2-edge-connected skeleton $F_2 = T_1 \cup T_2$** ($T_1 = \text{MST}(G)$, $T_2 = \text{MST}(G \setminus T_1)$) and scale occlusion $\alpha(\hat{d}) > 1$ with intrinsic dimension.

---

## 4. Vector Systems & ANN Engineer (FAISS / DiskANN / HNSW)
- **Exact KD-trees fail in $d \ge 16$**, and approximate HNSW/IVF pools shift `r_mean` and $B_{\text{MST}}$.
- **Outlier Quadratic Bomb:** `m_comp = 2,000` singleton outliers trigger $O(m_{\text{comp}}^2)$ centroid pairs and $O(m_{\text{comp}} \cdot n \cdot d)$ giant-component scans.
- **Systems Gem:** Replace `[logn][n]` binary lifting (`1.92 GB` at $n = 10^7$) with an **uncompressed Union-by-Rank Kruskal DSU tree** (`12 bytes/node`, $O(n)$ RAM, zero preprocessing).

---

## 5. Applied ML & GNN-TSP Researcher (DIFUSCO / BQ-NCO)
- **GPU Batching:** Ragged undirected degree (`6..44`) wastes VRAM on `[B, N, K]` padding or forces slower CSR scatter kernels; fixed top-$K$ per-node ranked lists (`[N, K]`) are far better for both GNNs and LKH.
- **Benchmark Hygiene:** `RealPDB` had Train/Test residue overlap from the same 4 PDB files (`17/26` duplicates on `1CRN`), and sweeping $\tau$ on Held-Out Test leaked hyperparameters; real validation requires fold-disjoint PDB splits + $N = 200\text{–}2,000$ Concorde/LKH-3 end-to-end tour gaps.
