# Round 2 Peer-Review Critiques (`Synth-v2` — `research/v2/`)

*Three independent domain-expert subagent audits of `dsu_bottleneck.py`, `synth_v2.py`, `exp_v2_all.py`, and `v2_experiment_results.json`.*

---

## 1. TSP Solver & Polyhedral Expert

### Why `Synth-v2` Still Missed 1 Edge on All 3 Adversarial Counterexamples
- **Key finding:** On all three topologies (`Dense Horseshoe`, `Stepping-Stone Corridor`, `5-Arm Star`), **`E_0` ALREADY achieved 100% optimal recall (`opt_set - supergraph_edges == ∅`)!** Every miss happened during under-converged Held-Karp ascent + `k_out = 6` truncation:
  1. **Fixed root `v0 = 0` (`synth_v2.py:76-81`):** Hardcoding `deg[0] ≡ 2` permanently freezes `π[0]` (which is the mouth tip of the Horseshoe and the central articulation vertex of the 5-Arm Star!).
  2. **Step-size starvation (`synth_v2.py:204-220`):** Unconditional `0.88^t` decay + dividing `0.25 * avg_edge` by `√norm2` killed the step size while `LB` was still climbing (`best_it = 24/24` on all 3 maps; `LB` gap stayed `11.7%` on Horseshoe and `43.0%` on Stepping-Stone).
  3. **`F_2` is 2-edge-connected, not 2-vertex-connected:** On Stepping-Stone, both `T_1` and `T_2` funnel through the single midpoint articulation vertex `16`, missing the direct return chord until `π` converges.
- **Why Test B's 2-opt tour regressed vs `kNN-10`:**
  1. `kNN-10` had `10%–14%` higher symmetric degree (`13.4–14.1` vs `12.1–12.3`). On `Uniform_16D`, at matched degree (`kNN-9`, `12.63` deg), `Synth-v2(10)` (`48,828.3`) actually beats `kNN-9` (`48,844.8`).
  2. `candidate_2opt_tour_length` gave `kNN-10` a free exact $O(n)$ global-nearest-unvisited oracle whenever it got stuck across its 12 disconnected components (`54` fallbacks).
  3. Under-converged `π` at `n = 500` (step divided by `√500 ≈ 22`) barely moved `LB` past CSLS.
- **Exact Fixes:** Dynamic 1-tree root (`Special` = max 2nd-nearest `c_π`), Polyak step `λ * (UB - LB) / norm2` with LKH momentum `0.7 g_t + 0.3 g_{t-1}` (halving `λ` only on plateau), and consistent `fixed_k_lists` / `sym_edges`.

---

## 2. Algorithms, Complexity & Systems Architect

### Verified Code Bugs & Edge Cases
1. **Negative `c_pi` clamping bug (`dsu_bottleneck.py:72`):** `bottleneck(u, v)` initialized `res = 0.0` instead of `-math.inf`. Under CSLS warm-start and ascent, `c_pi` goes negative (verified on Test D: `min_w = -4.52`), silently clamping negative bottlenecks to `0.0` and corrupting `alpha_pi`.
2. **Why Test D left 1 Tarjan bridge `(1, 1)`:** `pool_map` was already 1 connected component containing 1 bridge, so `if dsu1.num_components > 1:` skipped `bridge_2_disjoint` entirely. Must run Tarjan bridge repair directly on `edge_map`.
3. **Hidden bottlenecks & contract issues:**
   - `CompactDSUBottleneck` lacks early exit at `step == n - 2`, and rebuilds `w_lookup` dict on every iteration.
   - `nagamochi_ibaraki_f2` sorts `pool_weighted` twice instead of once.
   - `bridge_2_disjoint` still runs $O(m^2 \cdot d)$ all-pairs centroid distances and only keeps 4-NN centroid links.
   - `sym_edges |= f2_edges` runs *after* `fixed_k_lists` is finalized, breaking the `[N, K]` contract.

### True C/C++ Runtime Projection at $n = 100{,}000$ ($d = 16$)
- Python `n = 500` profile: `262–340 ms` (~95% interpreter overhead; SNG `89–175 ms`, 20× Kruskal `104–107 ms`, `F_2` `47–51 ms`).
- **C/C++ at `n = 100,000` (excluding ANN pool):** **`~0.6–1.0 s`** optimized (4-pass float radix sort + single-sort `F_2` + OpenMP AVX2 SNG) — **genuinely competitive with LKH `ALPHA` (`3–15 s`) and `POPMUSIC` (`1–3 s`)**.

### Honest Novelty Assessment
`Synth-v2` is a well-motivated high-D systems adaptation of LKH's $\alpha$-measure rather than a brand-new TSP paradigm. Its 3 genuine engineering contributions are:
1. **CSLS $\leftrightarrow$ Held–Karp $\pi^{(0)}$ warm-start** *(needs direct ablation vs. $\pi^{(0)} = 0$)*.
2. **Zero-extra-distance Levina–Bickel $\alpha_i(\hat{d}_i)$ SNG** controlling high-D degree bloat without a global router.
3. **ANN-native high-D LKH-$\alpha$ pipeline** with $O(n)$-memory DSU bottleneck queries.

---

## 3. Empirical ML & Benchmark Rigor Reviewer

### What `Synth-v2` Genuinely Proved
- **Test C (`MAX_CAND = 5`):** `156 → 41` misses (`-73.7%`, `98.54%` recall) at lower degree (`6.20` vs `6.30`), `108/108` 2-edge-connected.
- **Test B (`Uniform_16D`, `n = 500`):** Cured degree bloat (`17.15 → 12.33` avg deg) and cut hub `max_deg` (`61 → 23`).

### Remaining Methodological Gaps
1. Test B 2-opt tour quality regressed slightly vs. `kNN-10` (confounded by unequal degree + global fallback).
2. Test C still uses `n = 26, pool_k = 24` (96% of $K_{26}$), leaked `RealPDB` splits, and lacks ablations against **sparse 20-iter Held–Karp on raw `k-NN` ($\pi^{(0)} = 0$)** and **full $O(n^2)$ 20-iter Held–Karp**.
3. No real LKH-3 (`CANDIDATE_FILE`, `EXTRA_CANDIDATES = 0`) / Concorde end-to-end run on real `512D–768D` embeddings.

### Single Highest-Leverage Decisive Experiment
Run **LKH-3 (`CANDIDATE_FILE`, `EXTRA_CANDIDATES = 0`)** at $n \in \{1000, 5000\}$ on real `768D` embeddings + `Clustered_16D` + `Uniform_16D`, strictly degree-matched ($\bar{d} \in \{6, 10\}$), comparing:
1. `Plain k-NN`
2. `Plain k-NN + F_2`
3. `Sparse Held-Karp α_π on raw k-NN` ($\pi^{(0)} = 0$)
4. `Synth-v2` (CSLS + Adaptive SNG + $F_2$ + CSLS-warm-started $\alpha_\pi$)
5. Gold standard: Full $O(n^2)$ 20-iter Held–Karp $\alpha_\pi$ (at $n = 1000$).
