/* ══════════════════════════════════════════════════════════════════════
   viz-configs.js — Per-optimizer visualization configuration
   Updated: non-convex landscapes, slower animation, tuned convergence
   ══════════════════════════════════════════════════════════════════════ */

const VIZ_CONFIGS = {

sgd: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 100,
  demoParams: { eta: 0.06 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Double well: two equal minima at (±1,0). SGD takes the direct descent path.' },
    { at: 10, text: 'Step = −η·∇f. Fixed step size — same in every direction.' },
    { at: 40, text: 'No momentum: SGD cannot cross the ridge. It settles into whichever valley it enters.' },
  ]
},
momentum: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 120,
  demoParams: { eta: 0.04, beta: 0.9 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Double well: two valleys at (±1,0) with a ridge between. Momentum can cross the ridge.' },
    { at: 10, text: 'Velocity accumulates: v = βv + ∇f. Past gradients reinforce consistent directions.' },
    { at: 40, text: 'Momentum carries the optimizer over the ridge — SGD alone would stop at the barrier.' },
  ]
},
nesterov: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 120,
  demoParams: { eta: 0.04, beta: 0.9 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Same landscape. Nesterov evaluates gradient at the look-ahead point — anticipates the ridge.' },
    { at: 15, text: 'Corrects course before overshooting — fewer oscillations than Heavy Ball.' },
    { at: 60, text: 'O(1/t²) convergence vs momentum\'s O(1/t). Better on convex problems.' },
  ]
},
adagrad: {
  lossKey: 'rosenbrock_easy', animSpeed: 1, maxSteps: 500,
  demoParams: { eta: 0.5, eps: 1e-8 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Rosenbrock valley: curved non-convex landscape. AdaGrad gives per-parameter learning rates.' },
    { at: 20, text: 'G accumulates g² per parameter. Dividing by √G shrinks steps for high-gradient directions.' },
    { at: 100, text: 'Per-parameter adaptation: faster on flat directions, slower on steep ones.' },
    { at: 300, text: 'AdaGrad\'s LR monotonically decays — G only grows. RMSProp/Adam fix this.' },
  ]
},
rmsprop: {
  lossKey: 'rosenbrock_easy', animSpeed: 1, maxSteps: 500,
  demoParams: { eta: 0.02, rho: 0.9, eps: 1e-8 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Rosenbrock: RMSProp replaces AdaGrad\'s cumulative G with an EMA — v = ρv + (1−ρ)g².' },
    { at: 50, text: 'Old gradients are forgotten. The learning rate can recover after gradient bursts.' },
    { at: 200, text: 'Per-parameter adaptive LR: steady progress along the curved valley.' },
  ]
},
adadelta: {
  lossKey: 'double_well', animSpeed: 5, maxSteps: 1500,
  demoParams: { rho: 0.95, eps: 1e-6, eta: 1.2 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Double well: Adadelta has no global learning rate. Step = √E[Δθ²] / √E[g²].' },
    { at: 100, text: 'Initial steps are tiny — E[Δθ²] starts at zero and must warm up.' },
    { at: 500, text: 'Step size grows as the update RMS accumulates. Self-regulating rate.' },
    { at: 1000, text: 'Converging! The ratio of update RMS to gradient RMS adapts automatically per parameter.' },
  ]
},
adam: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 300,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'Himmelblau: 4 equal minima (non-convex). Adam combines momentum + adaptive LR.' },
    { at: 20, text: 'First moment m: gradient direction (momentum). Second moment v: adaptive scaling.' },
    { at: 60, text: 'Bias correction m̂ = m/(1−β₁ᵗ) keeps early steps stable — no warmup needed.' },
    { at: 150, text: 'Adam adapts step size per direction — converges to one of the 4 minima.' },
  ]
},
nadam: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 300,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'Nadam = Adam + Nesterov look-ahead. The next-step momentum prediction improves the update.' },
    { at: 20, text: 'Instead of plain m̂_t, Nadam blends future and current momentum — better navigation.' },
    { at: 100, text: 'Slightly faster convergence than Adam — the look-ahead helps navigate the 4 minima.' },
  ]
},
amsgrad: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'AMSGrad fixes Adam\'s non-convergence with a running max of the second moment.' },
    { at: 20, text: 'v̂_max = max(v̂_max, v̂_t) — effective LR is non-increasing. Convergence guaranteed.' },
    { at: 100, text: 'Similar to Adam on this landscape — the difference shows on adversarial settings.' },
  ]
},
adamw: {
  lossKey: 'rosenbrock_easy', animSpeed: 1, maxSteps: 500,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 0.05 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Rosenbrock: AdamW decouples weight decay from the gradient. L2 in Adam gets rescaled by √v̂.' },
    { at: 50, text: 'Weight decay applied directly: θ ← θ − η(Adam_step + λθ). True L2 regularization.' },
    { at: 200, text: 'Standard for LLM training (GPT, BERT, LLaMA). Decoupled decay gives better generalization.' },
  ]
},
radam: {
  lossKey: 'himmelblau', animSpeed: 2, maxSteps: 400,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'RAdam detects high variance early in training and falls back to SGD momentum.' },
    { at: 30, text: 'ρ_t < 4: using plain SGD momentum — the variance estimate isn\'t reliable yet.' },
    { at: 100, text: 'ρ_t > 4: switching to adaptive updates with variance-rectifying factor r_t.' },
    { at: 200, text: 'No manual warmup needed — RAdam automatically transitions from SGD to Adam.' },
  ]
},
adafactor: {
  lossKey: 'rosenbrock_easy', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.001, rho: 0.999 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Rosenbrock: AdaFactor factors the second moment V ≈ V_r·V_c^T for memory efficiency.' },
    { at: 100, text: 'Row and column statistics replace the full matrix — O(m+n) instead of O(mn) memory.' },
    { at: 300, text: 'Memory-efficient. Enables T5 training and large-scale LLM pretraining.' },
  ]
},
adamax: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Adamax uses L∞ norm (max of past |g|) instead of L2 for the second moment.' },
    { at: 20, text: 'u = max(β₂u, |g|) — more robust to outlier gradients than the L2 version.' },
    { at: 100, text: 'The max-based denominator prevents over-suppression by gradient spikes.' },
  ]
},
adabelief: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-16 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'AdaBelief: adapt by (g−m)² — gradient surprise — not by g² like Adam.' },
    { at: 10, text: 'When gradient ≈ momentum ("expected"): s small → confident, larger step.' },
    { at: 40, text: 'When gradient contradicts momentum ("surprise!"): s large → cautious, smaller step.' },
    { at: 100, text: 'Combines Adam\'s fast convergence with SGD\'s generalization.' },
  ]
},
yogi: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 400,
  demoParams: { eta: 0.03, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Yogi: v += (1−β₂)·sign(g²−v)·g². Additive update — v grows only as needed.' },
    { at: 20, text: 'If g² > v, increase v. If g² < v, decrease it. More controlled than Adam\'s multiplicative update.' },
    { at: 150, text: 'Better convergence on non-stationary objectives where gradient scale varies.' },
  ]
},
lars: {
  lossKey: 'elongated_bowl', animSpeed: 1, maxSteps: 300,
  demoParams: { eta: 0.01, mu: 0.9, wd: 5e-4 }, startXY: [4.0, 1.5],
  insightSteps: [
    { at: 0, text: 'LARS: at large batch, gradients become tiny relative to weights. Trust ratio per layer.' },
    { at: 15, text: 'λ^l = η·‖w‖/(‖g‖+β‖w‖) — per-layer learning rate scales with weight/gradient norm ratio.' },
    { at: 80, text: 'Each layer adapts independently. Enables batch sizes of 32K+.' },
    { at: 200, text: 'ImageNet at batch 32K in 14 epochs (2017). LAMB later brought this to LLMs.' },
  ]
},
lamb: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.1, wd: 0.01 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'LAMB = LARS + Adam. Adam gives the adaptive gradient direction; LARS gives per-layer scaling.' },
    { at: 20, text: 'u_l = m̂/(√v̂+ε)+λw → trust ratio r_l = ‖w‖/‖u‖ → θ ← θ − η·r_l·u.' },
    { at: 100, text: 'Large-batch Adam-quality convergence — BERT training in 76 minutes used LAMB at batch 32768.' },
  ]
},
lion: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.02, beta1: 0.9, beta2: 0.99, wd: 0.0 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Double well: two equal minima at (±1,0). Lion discovered by program search — only sign(EMA).' },
    { at: 20, text: 'Every step is exactly ±η. The EMA m smooths direction; sign clamps magnitude.' },
    { at: 100, text: 'Memory: one buffer (m) vs Adam\'s two (m, v). Saves ~50% optimizer memory at scale.' },
    { at: 300, text: 'Sign-based steps oscillate ±η near convergence — the chart shows the smoothed trend.' },
  ]
},
sophia: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 500,
  demoParams: { eta: 0.03, beta1: 0.9, beta2: 0.999, rho: 1 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'Himmelblau: 4 minima. Sophia uses the true Hessian diagonal, not just g².' },
    { at: 20, text: 'h ≈ diag(H) via Hutchinson: sample z~{±1}, then h = z⊙(Hz). One extra backward pass.' },
    { at: 80, text: 'High-curvature direction gets smaller step; flat direction gets larger. Better than Adam\'s proxy.' },
    { at: 200, text: '2× faster than Adam on LLM pretraining — real curvature information pays off.' },
  ]
},
adan: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 300,
  demoParams: { eta: 0.02, wd: 0.0 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Adan: gradient difference Δg = g_t − g_{t-1} ≈ H·Δθ. Free Hessian-vector product.' },
    { at: 20, text: 'Three-term momentum: current gradient, velocity, and gradient-difference. Richer signal.' },
    { at: 100, text: '~20% faster than AdamW on ViT and GPT. Gradient differences are cheaply informative.' },
  ]
},
soap: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'SOAP: run Shampoo eigendecomposition every k steps, Adam in between.' },
    { at: 20, text: 'Adam maintains momentum in the Shampoo-preconditioned basis — best of both worlds.' },
    { at: 100, text: 'Near-Shampoo quality at near-Adam cost. 30-50% fewer steps than AdamW.' },
  ]
},
muon: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.05, mu: 0.95 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Muon: orthogonalize the gradient via Newton-Schulz iteration before applying momentum.' },
    { at: 30, text: 'Orthogonalization ensures all gradient directions contribute equally — improved conditioning.' },
    { at: 200, text: 'No v vector needed — lower memory than Adam. Impressive on NanoGPT benchmarks.' },
  ]
},
prodigy: {
  lossKey: 'himmelblau', animSpeed: 3, maxSteps: 800,
  demoParams: { alpha: 1.0, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Prodigy: no learning rate to set. d_t estimates ‖θ*−θ₀‖ and grows toward the optimal LR.' },
    { at: 100, text: 'Early: d_t is small (LR tiny). But it only grows — never overshoots the true optimal LR.' },
    { at: 400, text: 'Mid-training: d_t has grown. Convergence accelerates.' },
    { at: 600, text: 'Within 10-20% of best-tuned Adam — no LR search needed. Ideal for rapid prototyping.' },
  ]
},
schedulefree: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 0.0 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Schedule-Free: no warmup, no cosine decay. Primal averaging replaces the schedule.' },
    { at: 50, text: 'z_t = moving average of iterates. Output is z — smoother, more stable than the fast iterate.' },
    { at: 200, text: 'Equivalent to LR decay in expectation — without needing to know the total training steps.' },
  ]
},
lomo: {
  lossKey: 'double_well', animSpeed: 1, maxSteps: 150,
  demoParams: { eta: 0.06 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'LOMO: fuse SGD update into backward pass — apply θ ← θ−ηg as each gradient is computed.' },
    { at: 30, text: 'Gradient freed immediately after update. Zero extra memory — O(1) optimizer state.' },
    { at: 80, text: 'Enables 65B+ full fine-tuning on 8×A100 where Adam needs 4× the hardware.' },
  ]
},
came: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.02, beta1: 0.9, rho: 0.95 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'CAME: AdaFactor + confidence signal. Low-confidence gradient updates are scaled down.' },
    { at: 50, text: 'Confidence = 1 − |g²−v|/(|g²|+ε) clamped to [0.3,1]. Early updates are more conservative.' },
    { at: 200, text: 'AdaFactor memory-efficiency with Adam-level stability — designed for large LLM training.' },
  ]
},
adahessian: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 300,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'AdaHessian: uses Hutchinson\'s estimator for diag(H) — true curvature, not just g².' },
    { at: 20, text: 'h_t = z ⊙ (Hz) with z ∼ {±1}ⁿ. E[z ⊙ Hz] = diag(H). One extra backward pass.' },
    { at: 80, text: 'Uses true H diagonal vs Adam\'s gradient-magnitude proxy. Better in high-curvature regions.' },
  ]
},
signsgd: {
  lossKey: 'double_well', animSpeed: 3, maxSteps: 600,
  demoParams: { eta: 0.005, beta: 0.95 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'Double well: two minima at (±1,0). SignSGD takes only the sign of the EMA — ±η per step.' },
    { at: 30, text: 'Scale-invariant: no exploding/vanishing gradients. 1 bit per parameter — extreme compression.' },
    { at: 200, text: 'Tiny η needed: sign can\'t converge faster than η per step. Lion\'s direct predecessor.' },
    { at: 400, text: 'Small oscillation near minimum (~±η) — sign methods never exactly converge but get very close.' },
  ]
},
newton: {
  lossKey: 'rosenbrock_easy', animSpeed: 1, maxSteps: 50,
  demoParams: { eta: 1.0, lam: 0.5 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Newton\'s method: θ ← θ − H⁻¹∇f. Uses exact Hessian inverse for the step direction.' },
    { at: 5, text: 'On non-quadratic surfaces, Newton takes multiple steps — each improving the Hessian estimate.' },
    { at: 10, text: 'All practical second-order methods (K-FAC, Shampoo, Sophia) approximate this ideal.' },
  ]
},
kfac: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'K-FAC approximates the Fisher Information Matrix via Kronecker products of layer covariances.' },
    { at: 20, text: 'F ≈ A ⊗ S per layer. Input covariance × output gradient covariance. O(m³+n³) inversion.' },
    { at: 100, text: 'Natural gradient in function space — invariant to model parameterization. Better generalization.' },
  ]
},
shampoo: {
  lossKey: 'himmelblau', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.02, eps: 1e-6, rho: 0.95 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'Shampoo: full-matrix preconditioner per layer. Captures all cross-parameter correlations.' },
    { at: 20, text: 'L and R EMA matrices. The preconditioned gradient is L^{−1/2} G R^{−1/2}.' },
    { at: 80, text: 'More information than any diagonal method (Adam). SOAP amortizes the expensive root step.' },
  ]
},
lbfgs: {
  lossKey: 'elongated_bowl', animSpeed: 1, maxSteps: 200,
  demoParams: { eta: 0.02, m: 10 }, startXY: [4.0, 1.5],
  insightSteps: [
    { at: 0, text: 'L-BFGS: quasi-Newton. Approximates H⁻¹ from the last m gradient differences — no Hessian needed.' },
    { at: 20, text: 'Two-loop recursion computes H⁻¹g in O(mn). The secant condition H·s = y is maintained.' },
    { at: 80, text: 'Gold standard for full-batch optimization. Degrades on noisy mini-batch gradients.' },
  ]
},
sam: {
  lossKey: 'double_well', animSpeed: 2, maxSteps: 500,
  demoParams: { eta: 0.03, rho: 0.005 }, startXY: [2.0, 1.5],
  insightSteps: [
    { at: 0, text: 'SAM: minimize the worst-case loss in a ρ-neighborhood. Finds flat minima, not just any minimum.' },
    { at: 20, text: 'Step 1: perturb θ to worst-case ε* = ρ·g/||g|| (gradient ascent).' },
    { at: 50, text: 'Step 2: descend using gradient at θ+ε*. This biases away from sharp valleys.' },
    { at: 200, text: 'Flat minima generalize better than sharp ones. SAM costs 2× compute for better generalization.' },
  ]
},
cadamw: {
  lossKey: 'rosenbrock_easy', animSpeed: 2, maxSteps: 400,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 0.01 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'Cautious AdamW: same as AdamW but with a sign-agreement mask applied each step.' },
    { at: 15, text: 'Mask = 1 where update and gradient agree in direction; 0 where they conflict.' },
    { at: 60, text: '~30–50% of coordinates are zeroed per step, pruning oscillatory momentum.' },
    { at: 200, text: 'Smoother descent — no wasted steps fighting the current gradient signal.' },
  ]
},
ademamix: {
  lossKey: 'rosenbrock_easy', animSpeed: 2, maxSteps: 400,
  demoParams: { eta: 0.02, beta1: 0.9, beta2: 0.999, beta3: 0.9999, alpha: 2 }, startXY: [-1.0, 0.3],
  insightSteps: [
    { at: 0, text: 'AdEMAMix: fast EMA (β₁=0.9) for direction, slow EMA (β₃=0.9999) for long-range drift.' },
    { at: 20, text: 'Early steps: slow EMA is near zero, behavior is indistinguishable from Adam.' },
    { at: 100, text: 'The slow EMA has stabilized — it now contributes a consistent long-horizon direction.' },
    { at: 250, text: 'Two-timescale momentum reaches the minimum faster than single-timescale Adam.' },
  ]
},
lookahead: {
  lossKey: 'himmelblau', animSpeed: 2, maxSteps: 300,
  demoParams: { eta: 0.05, alpha: 0.5, k: 5 }, startXY: [-2.0, 3.5],
  insightSteps: [
    { at: 0, text: 'Lookahead: fast weights (θ) explore; slow weights (φ) stabilize every k=5 steps.' },
    { at: 20, text: 'Fast weights run 5 inner Adam steps, potentially overshooting or oscillating.' },
    { at: 60, text: 'Sync: φ ← φ + α(θ−φ). Fast weights reset to φ — variance filtered out.' },
    { at: 180, text: 'The slow trajectory is markedly smoother than raw Adam on this multi-modal surface.' },
  ]
},
onebitadam: {
  lossKey: 'noisy_bowl', animSpeed: 2, maxSteps: 250,
  demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-8, warmup: 15 }, startXY: [2.0, 2.0],
  insightSteps: [
    { at: 0, text: '1-bit Adam: full-precision warmup for the first ~15 steps to stabilize v.' },
    { at: 15, text: 'v is now frozen. From here, only the sign of momentum is communicated — 1 bit/param.' },
    { at: 50, text: 'Error feedback (e ← m + e − q) prevents quantization bias from accumulating.' },
    { at: 150, text: 'Despite 1-bit momentum, convergence tracks full Adam closely. 26× less communication.' },
  ]
},

};
