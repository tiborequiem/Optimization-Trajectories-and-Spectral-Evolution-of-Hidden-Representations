# Optimization Trajectories and Spectral Evolution of Hidden Representations

**Course:** CAI3002 — Mathematical Foundations for AI (Option III, Track 4)  
**Institution:** AAST – CCIT | **Lecturer:** Muhamed Abdulhadi Obied, Ph.D.

A pure-NumPy investigation linking **loss landscape geometry** (exact Hessian spectral bounds and non-convex saddle escape) with the **spectral evolution of hidden representations** inside a 3-layer Multi-Layer Perceptron (`784 → 64 → 32 → 10`) trained on stratified MNIST.

---

## Strict Engineering & Experimental Controls

- **Pure-NumPy Core:** All forward passes, Stable Softmax, Cross-Entropy, vectorized backpropagation, Inverted Dropout, optimizers, economy SVD-PCA, Orthogonal Procrustes alignment, Effective Rank, Fisher's Discriminant Ratio, and Ridge probes are implemented from scratch in `numpy` (`float64` precision).
- **`scikit-learn` Boundary:** Restricted strictly to dataset loading/stratified splitting (`fetch_openml`, `train_test_split`) and baseline verification (`sklearn.decomposition.PCA`, `sklearn.neural_network.MLPClassifier`).
- **Reproducibility Anchors (`SEED = 42`):**
  - Stratified MNIST split: **5,000** training / **1,000** validation samples, scaled to `[0.0, 1.0]` (`float64`) with one-hot targets (`(m, 10)`).
  - Shared parameter initialization $\theta_0$ persisted to `init_weights.npz` so every optimizer starts from the exact same point in parameter space.
- **Notebook Cadence:** Each section in `Untitled.ipynb` follows a 4-cell structure: **Markdown LaTeX derivation → Pure-NumPy code → Automated `assert` verification gate → Matplotlib visualization**.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `Untitled.ipynb` | Main Jupyter Notebook containing Milestones `M0.1` through `M2.3` (21 cells total). |
| `init_weights.npz` | Persisted He-initialized starting parameters (`W1, b1, W2, b2, W3, b3`) for `784 → 64 → 32 → 10` at `SEED = 42`. |
| `.gitignore` | Excludes `.ipynb_checkpoints/`, `__pycache__/`, and `*.pyc`. |
| `LICENSE` | Repository license. |

---

## What Is Implemented & Verified (`M0.1` – `M2.3`)

### Milestone 0 — Shared Foundation & Tensor Shape Verification
- **`M0.1` — Stratified Dataset & Shared $\theta_0$ Snapshot (`f69656a`):**
  - Loads MNIST (`mnist_784`), scales pixel intensities to `[0, 1]` in `np.float64`, and performs a stratified split into `X_train: (5000, 784)`, `X_val: (1000, 784)` with integer labels `y_train, y_val` and one-hot `Y_train, Y_val`.
  - Initializes `W1: (784, 64)`, `W2: (64, 32)`, `W3: (32, 10)` via He normal scaling $\mathcal{N}(0, \sqrt{2 / n_{\text{in}}})$ and zero biases `b1..b3`, saved to `init_weights.npz`.
  - **Verified:** Identical class proportions via `np.bincount` (`493..563` train / `90..113` val), `0.0` disk reload diff, and `W1.std() = 0.050641` matching theoretical $\sqrt{2/784} = 0.050508$.
- **`M0.2` — Forward/Backprop Matrix Shape Verification:**
  - Verified all matrix multiplication and transpose dimensions from input `(m, 784)` through `(m, 64)` and `(m, 32)` to `(m, 10)` and back.

### Milestone 1 — 3D Loss Landscape Geometry & Optimization Dynamics
- **`M1.1` — 2-Parameter Convex MSE Surface & Exact Hessian (`f69656a`):**
  - Constructed a 500-sample ill-conditioned 1-feature linear regression problem (`X_aug = [x, 1]`, `loc = 2.0`, `scale = 0.75`) with `loss_mse`, `grad_mse`, exact Hessian `H_hess = (2/m) X_aug.T @ X_aug`, and normal-equation optimum `theta_star`.
  - **Verified:** Condition number `κ = 55.99` (within `[30, 100]`); eigenvalues `λ_min = 0.192234`, `λ_max = 10.763787` match empirical finite-difference directional curvature within `< 1e-6`. Includes 3D surface and 2D contour eigenvector plots.
- **`M1.2` — Vanilla GD Step-Size Stability Regimes (`7908e55`):**
  - Tested `run_vanilla_gd` at `{0.90, 1.00, 1.05} × α_crit` where `α_crit = 2 / λ_max = 0.18581`.
  - **Verified:** Converges at `0.90 × α_crit` (`L: 2.373 → 0.207`), sustains constant-amplitude sign-alternating oscillation along `v₁` at `1.00 × α_crit` (`|proj| = 0.3678`), and diverges exponentially at `1.05 × α_crit` (`L → 1491.356`).
- **`M1.3` — Polyak Heavy-Ball Momentum (`cb28cc5`):**
  - Implemented `run_momentum_mse` and closed-form minimax optimal parameters `α* = 4 / (√λ_max + √λ_min)² = 0.28916` and `β* = ((√κ − 1)/(√κ + 1))² = 0.58405`.
  - **Verified:** Polyak `(α*, β*)` reaches `L - L* < 1e-6` in **42 steps**, outperforming Vanilla GD (`219` steps) and naive momentum `β ∈ {0.50, 0.90, 0.99}` (`101`, `131`, and `>250` steps).
- **`M1.4` — Non-Convex Hyperbolic Saddle Escape (`91cb6df`):**
  - Implemented `loss_saddle` and `grad_saddle` for $L(x, y) = x^2 - y^2 + 0.1(x^4 + y^4)$ with origin Hessian $\text{diag}(+2, -2)$, starting near the unstable ridge at `(1.55, 0.002)`.
  - **Verified:** Vanilla GD stalls near `(0, 0)` (`L = -0.0022`), whereas Momentum (`L = -2.2524`) and Adam (`L = -2.4525`) escape down the negative-curvature `y`-valley toward `(0, √5)`.

### Milestone 2 — Pure-NumPy 3-Layer MLP & Gradient Verification Gate
- **`M2.1` — Forward Pass & Stable Softmax (`f6f8432`):**
  - Implemented `load_params`, `relu`, `stable_softmax` (row-wise max-shifted logits), `cross_entropy_loss`, and `mlp_forward` returning `(Y_hat, cache)` including hidden representation `A2`.
  - **Verified:** Extreme-logit stability (`±1000.0`) with zero `NaN`/`Inf`, exact `1.0` probability row-sums, and expected shapes `(1000, 10)` and `A2: (1000, 32)`.
- **`M2.2` — Vectorized Backpropagation (`8cae78a`):**
  - Implemented `mlp_backward(Y, params, cache)` returning `dW1..dW3, db1..db3`.
  - **Verified:** All 6 gradient tensors match parameter shapes and finite `float64` dtypes.
- **`M2.3` — Centered Finite-Difference Gradient Check (`033e3db`):**
  - Evaluated centered finite differences `(L(θ + ε) − L(θ − ε)) / (2ε)` (`ε = 1e-6`) across every parameter of a `4 → 5 → 3 → 3` toy MLP (`m = 5`).
  - **Verified:** Global relative L2 error **`3.349e-10`** (passing the mandatory `< 1e-7` gate), plotted on a per-tensor log-error bar chart.

---

## Roadmap: What Will Be Implemented Next (`M3.1` – `M6.2`)

### Milestone 3 — Modular Optimizers & Controlled MNIST Benchmark
- [ ] **`M3.1` — Modular Optimizer Suite:** Implement uniform `.step(params, grads)` classes for **Batch GD** (`m = 5000`), **SGD** (`m = 1`), **Mini-Batch GD** (`m = 64`), **Momentum**, and **Adam** (with bias-corrected `m̂_t, v̂_t`).
- [ ] **`M3.2` — Controlled 5-Optimizer Training Run:** Reload `init_weights.npz` for every optimizer, train for 150 epochs, and log train/val loss, accuracy, and validation penultimate activations `H = A₂ ∈ R^(1000×32)` at checkpoints **`{0, 1, 5, 15, 50, 150}`**. *(Gate: Momentum & Adam > 90% val accuracy.)*

### Milestone 4 — Spectral Algebra, Procrustes Alignment & Representation Metrics
- [ ] **`M4.1` — Scratch Economy SVD-PCA & Conditioning Proof:** Mean-center `H_c = H − μ_H`, run `np.linalg.svd(H_c, full_matrices=False)` without forming `H_cᵀ H_c`, empirically prove `κ(H_cᵀ H_c) ≈ κ(H_c)²`, and verify `< 10⁻¹⁰` agreement with `sklearn.decomposition.PCA`.
- [ ] **`M4.2` — Orthogonal Procrustes Alignment:** Align consecutive 2D PCA projections `Z_t` to `Z_{t-1}` via `M = Z_tᵀ Z_{t-1}`, `P, Σ, Qᵀ = svd(M)`, `Ω* = P Qᵀ` to eliminate arbitrary flips/rotations.
- [ ] **`M4.3` — Three Quantitative Representation Proofs:** Track **Effective Rank** $r_{\text{eff}} = \exp(-\sum p_i \ln p_i)$, **Fisher's Discriminant Ratio** $J = \text{Tr}(S_B)/\text{Tr}(S_W)$, and **Closed-Form Ridge Linear Probe** $W^* = (H_{\text{aug}}^T H_{\text{aug}} + \lambda I)^{-1} H_{\text{aug}}^T Y$ across checkpoints.
- [ ] **`M4.4` — Visual Analytics & Interactive Explorer:** Render the 2×3 Procrustes-aligned epoch evolution grid, tri-panel metric curves, and an `ipywidgets` epoch slider inside the notebook.

### Milestone 5 — Inverted Dropout & Filter-Normalized Loss Basins
- [ ] **`M5.1` — Inverted Dropout + Re-Verification:** Add Bernoulli(`1 − p`) training masks scaled by `1 / (1 − p)` (bypassed at eval) and re-pass the `< 10⁻⁷` finite-difference gate with `p = 0.3` and a frozen mask seed.
- [ ] **`M5.2` — 5-Seed Generalization Study & Baseline Benchmark:** Train `p ∈ {0.0, 0.2, 0.5}` across 5 seeds, plot mean ± 1 std train/val accuracy bands, compare hidden `r_eff`, and benchmark against `sklearn.neural_network.MLPClassifier`.
- [ ] **`M5.3` — Filter-Normalized 2D Loss Basin Slices:** Sample two Gaussian direction tensors normalized per neuron filter (`d_{l,j} ← d_{l,j} · ‖W*_{l,j}‖₂ / ‖d_{l,j}‖₂`) and evaluate Cross-Entropy over a `25 × 25` grid `(η₁, η₂) ∈ [−1, 1]²` contrasting sharp (`p = 0.0`) vs. flat (`p > 0`) minima.

### Milestone 6 — Final Integration & Technical Mini-Paper
- [ ] **`M6.1` — Clean Notebook Verification:** Verify `Kernel → Restart & Run All` executes top-to-bottom cleanly with every assertion passing.
- [ ] **`M6.2` — 2–3 Page Technical Mini-Paper:** Synthesize derivations, figures, and 5-seed benchmark tables around the four falsifiable claims (Hessian step bounds, saddle escape, rank compression/separability, and Dropout basin flatness).

---

## Running Locally & Team Handoff

1. Clone the repository and ensure `numpy`, `matplotlib`, `scikit-learn`, `jupyter`, and `ipywidgets` are installed.
2. Open `Untitled.ipynb` and run **`Kernel → Restart & Run All`** to execute all implemented sections (`M0.1` – `M2.3`).
3. To continue from **`M3.1`**, always reload starting parameters via `load_params("init_weights.npz")` and verify each milestone's `assert` gate before committing and pushing.
