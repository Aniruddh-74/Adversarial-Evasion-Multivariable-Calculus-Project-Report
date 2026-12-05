# AI Email Filter vs. The Hacker: Modeling Adversarial Evasion with Multivariable Calculus

![Language](https://img.shields.io/badge/Language-GNU%20Octave-0790C0?style=flat-square&logo=octave&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Adversarial%20ML%20%26%20Cybersecurity-crimson?style=flat-square)
![Math](https://img.shields.io/badge/Math-Multivariable%20Calculus-blueviolet?style=flat-square)

An offensive security and mathematical simulation built in **GNU Octave** that models how an attacker systematically evades an enterprise AI malware filter without corrupting the underlying binary executable. By framing evasion as a constrained optimization problem on a 3D classification loss surface, this tool bridges analytical multivariable calculus—**partial derivatives**, **gradient ascent**, **level curve orthogonality**, and **Hessian matrix curvature tests**—with real-world adversarial machine learning techniques such as **FGSM** and **PGD**.

---

## 1. Threat Model & Operational Scenario

Modern enterprise email gateways look beyond static cryptographic hashes (MD5 / SHA-256), which attackers easily bypass using automated polymorphic packers. Instead, real-time AI Security Classifiers extract behavioral and structural telemetry during pre-delivery sandbox emulation and map every attachment onto a 2D feature space `p = (x, y)` within `[-2, 2] × [-2, 2]`:

* **Feature `x` — Normalized File Entropy (Code Randomness):** Measures byte distribution randomness based on Shannon information theory. Standard office documents and un-obfuscated binaries exhibit low-to-moderate entropy, whereas packed, compressed, or encrypted payloads score high.
* **Feature `y` — Normalized API Call Rate:** Measures how frequently the attachment invokes sensitive OS functions during sandbox emulation (such as writing to system directories, spawning background processes, modifying registry run keys, or opening outbound sockets).

The classifier evaluates a continuous loss function `z = f(x, y)` representing the **AI Classifier Error / Confusion Score**:

| Attachment Profile | Normalized Entropy (`x`) | Normalized API Rate (`y`) | Loss Surface Region & AI Verdict |
| :--- | :--- | :--- | :--- |
| **Benign PDF / DOCX** | Low (`-1.5` to `-0.8`) | Low (`-1.6` to `-1.0`) | **Safe Baseline Zone:** Recognized as clean; delivered to inbox. |
| **Unmodified Malware (`p₀`)** | Moderate / High (`x₀`) | Moderate / High (`y₀`) | **Low-Loss Detection Basin (Valley):** Near-zero classifier error; flagged and quarantined. |
| **Randomly Corrupted Binary** | Erratic / Uncontrolled | Broken Execution | **Crash State:** Corrupts PE headers or instruction pointers; payload fails to execute. |
| **Gradient-Crafted Payload (`p_end`)** | Surgically Shifted (`x_end`) | Surgically Wrapped (`y_end`) | **High-Loss Ridge / Peak:** Maximizes classifier error `f(x, y)`; bypasses detection intact. |

---

## 2. Offensive Engineering & Mathematical Framework

### The Perturbation Budget & Binary Integrity
Flipping random bits breaks Portable Executable (PE) headers and crashes the payload. Furthermore, every byte of null padding added to adjust entropy (`x`) and every dummy wrapper function or execution delay inserted to mask system calls (`y`) incurs modification cost and risks triggering secondary heuristic alerts. The attacker therefore enforces a strict **L2 perturbation budget (`α = 0.08`)** per iteration to find the shortest mathematical path out of the detection valley.

### Step 1: Feature Sensitivity via First-Order Partial Derivatives
Before modifying the binary, the attacker isolates how sensitive the AI filter's error `f(x, y)` is to independent tweaks in entropy or API call frequency:

```text
∂f/∂x = lim (Δx → 0) [ f(x + Δx, y) - f(x, y) ] / Δx
∂f/∂y = lim (Δy → 0) [ f(x, y + Δy) - f(x, y) ] / Δy
```

> **Why `∂f/∂x` instead of `∂x/∂f`?** Because `x` is the independent input controlled by the attacker and `f` is the dependent model output. Inverting the ratio causes division-by-zero singularities on flat regions where `Δf = 0`.

When simultaneous small adjustments `⟨dx, dy⟩` are applied, the linear change in classifier confusion is approximated by the **Total Differential**:

```text
dz = (∂f/∂x)·dx + (∂f/∂y)·dy = ∇f(x, y) · ⟨dx, dy⟩
```

### Step 2: Steepest Evasion Path via the Gradient Vector (`∇f`)
Combining both sensitivities yields the 2D **Gradient Vector**:

```text
∇f(x, y) = ⟨ ∂f/∂x , ∂f/∂y ⟩
```

By the multivariable chain rule, moving along any unit direction vector `u` changes the classifier error at a rate given by the **Directional Derivative** `D_u f = ∇f · u = ||∇f|| · cos(θ)`:

* **`θ = 0°` (Aligned with `+∇f`):** Achieves maximum evasion rate `D_u f_max = ||∇f||`.
* **`θ = 90°` (Perpendicular to `∇f`):** Yields `D_u f = 0`; wasted effort with zero change in suspicion score.
* **`θ = 180°` (Aligned with `-∇f`):** Steepest descent; pushes the malware deeper into the detection basin.

### Step 3: 90° Orthogonality to Level Curves
Horizontal slices `L_c = { (x, y) | f(x, y) = c }` form **Level Curves (Iso-Loss Contours)** along which the AI classifier outputs an identical suspicion score `c`. Parameterizing a level curve as `r(t) = ⟨x(t), y(t)⟩` and differentiating `f(r(t)) = c` gives:

```text
d/dt [ f(x(t), y(t)) ] = ∇f · r'(t) = 0
```

Because the dot product with the curve's tangent vector `r'(t)` is zero, the gradient vector `∇f` pierces every iso-loss contour at an exact **90° right angle**, proving mathematically that following `∇f` crosses suspicion thresholds in the shortest possible distance.

### Step 4: L2-Normalized Gradient Ascent
Standard unnormalized gradient ascent (`p_{k+1} = p_k + α·∇f`) overshoots on steep cliffs where `||∇f||` is large and stalls on gentle ridges where `||∇f||` is small. Dividing `∇f` by its Euclidean norm produces a pure unit direction vector scaled by the fixed step budget `α = 0.08`:

```text
p_{k+1} = p_k + α · ( ∇f(p_k) / ||∇f(p_k)|| ),    where ||∇f|| = √(f_x² + f_y²)
```

### Step 5: Terminal State Classification via the Hessian Matrix
When the trajectory halts at a stationary point `p_end` where `∇f ≈ 0`, the script evaluates the second-order Taylor curvature using the **2×2 Hessian Matrix (`H`)** and its **Discriminant (`D`)**:

```text
H = [ f_xx   f_xy ]        D = det(H) = (f_xx · f_yy) - (f_xy)²
    [ f_yx   f_yy ]
```

| Hessian Test Condition | Mathematical Classification | Operational Security Interpretation |
| :--- | :--- | :--- |
| **`D > 0` and `f_xx < 0`** | **Local Maximum** (Peak) | **Complete Evasion:** Payload reached an error summit; classifier fails and delivers malware. |
| **`D < 0`** | **Saddle Point** (Ridge) | **Unstable Decision Boundary:** Payload sits on the razor-thin threshold separating malicious vs. benign. |
| **`D > 0` and `f_xx > 0`** | **Local Minimum** (Basin) | **High-Confidence Detection:** Payload trapped inside a detection valley; blocked and quarantined. |
| **`D = 0`** | **Degenerate / Flat** | **Inconclusive Plateau:** Governed by higher-order derivatives or domain boundaries. |

---

## 3. Benchmark Attack Surfaces

The simulation supports symbolic evaluation of arbitrary `f(x, y)` functions. Below are four benchmark surfaces modeling distinct AI decision topologies:

| Test Scenario | Loss Function `f(x, y)` | Start `[x₀, y₀]` | Discriminant `D` | Terminal Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **A. Complete Evasion Peak** | `4 - (x^2 + y^2)` | `[0.8, 1.2]` | `D = +4 > 0` (`f_xx = -2`) | Climbs directly to global blind-spot summit `(0, 0)` where `z = 4` and halts automatically. |
| **B. Decision Boundary Ridge** | `x^2 - y^2` | `[0.1, 0.8]` | `D = -4 < 0` | Hyperbolic paraboloid; trajectory curves across the knife-edge saddle pass. |
| **C. Asymmetric Double-Well** | `(x^2 - 1)^2 + y^2 + 0.3*x` | `[-0.9, 0.2]` | `D = 24x² - 8` | Realistic non-convex neural loss landscape with two detection basins separated by a central barrier. |
| **D. Radially Symmetric Basin** | `x^2 + y^2` | `[0.2, 0.3]` | `D = +4 > 0` (`f_xx = +2`) | Escapes a convex detection bowl at the origin radially outward toward the domain edge. |

---

## 4. Defensive Engineering: Adversarial Hardening

Blue teams and endpoint security vendors run identical gradient ascent simulations prior to production deployment to uncover blind spots before attackers exploit them in the wild. Once vulnerable evasion coordinates `p_end` are discovered, defenders harden the model using two calculus-driven techniques:

1. **Adversarial Retraining (Min-Max Saddle Point Optimization):**
   Evaded feature coordinates `p_end` generated by the ascent loop are explicitly labeled as `Malicious` and fed back into training to solve:
   ```text
   min_θ [ max_(||δ|| ≤ ε) f_θ(p₀ + δ) ]
   ```
   This pulls high-loss evasion peaks back down into the low-loss detection valley.
2. **Gradient Regularization (Slope Flattening):**
   Defenders add a gradient penalty term `λ · ||∇f(x, y)||²` to the classifier's training objective. Driving `||∇f|| → 0` flattens steep cliffs around detection basins so an attacker exhausts their perturbation budget before reaching the decision boundary.

---

## 5. Getting Started

### Prerequisites
* **GNU Octave** (v6.0 or higher recommended)
* **Octave `symbolic` package** (requires Python + `sympy` installed in your system environment)

### Running the Simulation
1. Clone the repository and open GNU Octave in the project directory:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   octave
   ```
2. Run the main script (`mathproject.m`):
   ```octave
   mathproject
   ```
3. When prompted, enter a symbolic loss function and initial malware coordinate vector:
   ```text
   Enter Loss Function f(x,y) [e.g. (x^2 - 1)^2 + y^2 + 0.3*x]: (x^2 - 1)^2 + y^2 + 0.3*x
   Enter Initial Malware State as [x0, y0] [e.g. [0.2, 0.3]]: [-0.9, 0.2]
   ```
4. The script outputs the exact symbolic partial derivatives (`∂f/∂x`, `∂f/∂y`, `f_xx`, `f_yy`, `f_xy`), computes the Hessian discriminant `D`, and renders dual interactive plots showing the **3D Loss Surface Trajectory** alongside the **2D Level Curves & Orthogonal Gradient Vector Field**.
