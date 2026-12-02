/* ══════════════════════════════════════════════════════════════════════
   step-animations.js — Step-by-step animation configs for all 33 optimizers
   show arrays are cumulative: each step adds one new visual key.
   Last step always includes 'update'.
   ══════════════════════════════════════════════════════════════════════ */

const STEP_ANIMATIONS = {

// ── Classic First-Order ─────────────────────────────────────────────────

sgd: {
  steps: [
    { label: 'Gradient', formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Slope at $\\theta=1.6$ on $L=0.3\\theta^2$ is 0.96 — positive means we\'re to the right of the minimum. We step left.', show: ['gradient'] },
    { label: 'Update',   formula: '\\theta_{t+1} = \\theta_t - \\eta \\, g_t', desc: 'Fixed step $-\\eta g$ regardless of curvature. Simple and fast, but the same $\\eta$ everywhere can be too large in steep regions and too small in flat ones.', show: ['gradient','update'] }
  ]
},

momentum: {
  steps: [
    { label: 'Gradient',  formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Same gradient as SGD. The difference comes in the next step.', show: ['gradient'] },
    { label: 'Velocity',  formula: 'v_t = \\beta\\,v_{t-1} + g_t', desc: 'Instead of using $g$ directly, we accumulate a velocity $v = \\beta v + g$. Past gradients reinforce consistent directions — like a ball rolling downhill gaining speed.', show: ['gradient','momentum'] },
    { label: 'Update',    formula: '\\theta_{t+1} = \\theta_t - \\eta\\,v_t', desc: 'We step by $-\\eta v$, not $-\\eta g$. The accumulated velocity is larger than a single gradient, so momentum converges faster on smooth objectives and can cross shallow saddles.', show: ['gradient','momentum','update'] }
  ]
},

nesterov: {
  steps: [
    { label: 'Look-ahead',         formula: '\\tilde{\\theta} = \\theta_t - \\eta\\beta\\,v_{t-1}', desc: 'Project to where momentum will carry us ($\\tilde{\\theta} = \\theta - \\eta\\beta v$). Gradient evaluated here, not at $\\theta$, anticipates the momentum overshoot.', show: ['lookahead'] },
    { label: 'Gradient',           formula: 'g_t = \\nabla L(\\tilde{\\theta})', desc: 'Gradient at the look-ahead point is a better estimate of the gradient we\'ll actually face after moving. This is Nesterov\'s key correction over Heavy Ball.', show: ['lookahead','gradient'] },
    { label: 'Velocity',           formula: 'v_t = \\beta\\,v_{t-1} + g_t', desc: 'Velocity updated with the look-ahead gradient — the correction is baked in before the step, not after.', show: ['lookahead','gradient','momentum'] },
    { label: 'Update',             formula: '\\theta_{t+1} = \\theta_t - \\eta\\,v_t', desc: 'Because we corrected before moving, we overshoot less. Nesterov achieves $O(1/t^2)$ convergence vs $O(1/t)$ for plain momentum.', show: ['lookahead','gradient','momentum','update'] }
  ]
},

adagrad: {
  steps: [
    { label: 'Gradient',    formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual. The key is what happens to the step size next.', show: ['gradient'] },
    { label: 'Accumulate',  formula: 'G_t = G_{t-1} + g_t^2', desc: '$G$ accumulates every squared gradient seen so far: $G \\mathrel{+}= g^2$. It only grows — features that appear rarely get small $G$, so their steps stay large (good for sparse data).', show: ['gradient','second_moment'] },
    { label: 'Update',      formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{G_t+\\varepsilon}}\\,g_t', desc: 'Step $= -\\eta g/\\sqrt{G}$. High-gradient parameters get smaller steps automatically. The problem: $G$ never shrinks, so the LR eventually decays to zero — AdaGrad stalls on long training runs.', show: ['gradient','second_moment','update'] }
  ]
},

rmsprop: {
  steps: [
    { label: 'Gradient',  formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'EMA of g²', formula: 'v_t = \\rho\\,v_{t-1} + (1-\\rho)\\,g_t^2', desc: 'Replace AdaGrad\'s cumulative $G$ with an exponential moving average: $v = \\rho v + (1-\\rho) g^2$. Old gradients are forgotten, so the LR can recover after a burst of large gradients.', show: ['gradient','second_moment'] },
    { label: 'Update',    formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{v_t+\\varepsilon}}\\,g_t', desc: 'Step $= -\\eta g/\\sqrt{v}$. Same per-parameter adaptation as AdaGrad, but without the monotonic decay. The effective LR stays alive throughout training.', show: ['gradient','second_moment','update'] }
  ]
},

adadelta: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'EMA of g²',        formula: 'E[g^2]_t = \\rho\\,E[g^2]_{t-1} + (1-\\rho)\\,g_t^2', desc: 'Same EMA as RMSProp for the gradient squared.', show: ['gradient','second_moment'] },
    { label: 'Update (no η)',     formula: '\\Delta\\theta_t = -\\dfrac{\\sqrt{E[\\Delta\\theta^2]_{t-1}+\\varepsilon}}{\\sqrt{E[g^2]_t+\\varepsilon}}\\,g_t', desc: 'The step size is $\\text{RMS}(\\Delta\\theta)/\\text{RMS}(g)$ — the ratio of recent update sizes to recent gradient sizes. Dimensionally consistent, needs no global $\\eta$. The catch: it starts slow because $\\text{RMS}(\\Delta\\theta)$ initializes at zero.', show: ['gradient','second_moment','update'] }
  ]
},

adam: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient — the raw signal. Adam processes it in two ways before using it.', show: ['gradient'] },
    { label: 'First Moment',     formula: 'm_t = \\beta_1\\,m_{t-1} + (1-\\beta_1)\\,g_t', desc: '$m = \\beta_1 m + (1-\\beta_1) g$ is an EMA of gradients — a smoothed direction estimate. This is the momentum term that reduces oscillation.', show: ['gradient','momentum'] },
    { label: 'Second Moment',    formula: 'v_t = \\beta_2\\,v_{t-1} + (1-\\beta_2)\\,g_t^2', desc: '$v = \\beta_2 v + (1-\\beta_2) g^2$ is an EMA of squared gradients — measures how large the gradient typically is. Large $v$ → small step (this dimension is volatile).', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = \\dfrac{m_t}{1-\\beta_1^t},\\quad \\hat{v}_t = \\dfrac{v_t}{1-\\beta_2^t}', desc: 'At $t=1$, $m \\approx 0.1 g$ and $v \\approx 0.001 g^2$ — both biased toward zero. Dividing by $(1-\\beta^t)$ corrects this, restoring the true scale of the estimates.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t}+\\varepsilon}\\,\\hat{m}_t', desc: 'Step $= -\\eta \\hat{m}/\\sqrt{\\hat{v}}$. The numerator is the momentum direction; the denominator is the adaptive scale. Result: fast movement in consistent directions, cautious steps where gradients are noisy.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

nadam: {
  steps: [
    { label: 'Gradient',        formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'First Moment',    formula: 'm_t = \\beta_1\\,m_{t-1} + (1-\\beta_1)\\,g_t', desc: 'Standard Adam first moment (momentum).', show: ['gradient','momentum'] },
    { label: 'Second Moment',   formula: 'v_t = \\beta_2\\,v_{t-1} + (1-\\beta_2)\\,g_t^2', desc: 'Standard Adam second moment (adaptive scaling).', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction', formula: '\\hat{v}_t = \\dfrac{v_t}{1-\\beta_2^t}', desc: 'Bias-correct second moment. First moment bias correction is handled inside the update formula differently from Adam.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Nesterov Update', formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t}+\\varepsilon}\\!\\left(\\beta_1\\hat{m}_t + \\dfrac{(1-\\beta_1)g_t}{1-\\beta_1^t}\\right)', desc: 'Instead of using $\\hat{m}_t$ directly, Nadam uses the next-step momentum prediction $\\beta_1 \\hat{m}_t + (1-\\beta_1) g/(1-\\beta_1^t)$. This is Nesterov\'s look-ahead applied inside Adam — slightly lower final error on smooth objectives.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

sam: {
  steps: [
    { label: 'Gradient',           formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient at current $\\theta$ — but we don\'t use this for the update directly.', show: ['gradient'] },
    { label: 'Perturb',            formula: '\\hat{\\varepsilon} = \\rho\\,\\dfrac{g_t}{\\|g_t\\|}', desc: 'Find the worst-case perturbation $\\hat{\\varepsilon}$ within a ball of radius $\\rho$ around $\\theta$. This is the direction that maximally increases the loss — the sharpest point nearby.', show: ['gradient','perturbation'] },
    { label: 'Perturbed Gradient', formula: 'g_{\\text{SAM}} = \\nabla L(\\theta_t + \\hat{\\varepsilon})', desc: 'Compute the gradient at the perturbed (sharpest) point $\\theta + \\hat{\\varepsilon}$. This gradient points away from the sharp region — using it drives us toward flatter areas.', show: ['gradient','perturbation','sam_gradient'] },
    { label: 'Update',             formula: '\\theta_{t+1} = \\theta_t - \\eta\\,g_{\\text{SAM}}', desc: 'Descend using the perturbed gradient, not the original one. SAM provably finds flatter minima, which generalize better — sharp minima have narrow basins that don\'t transfer across the train/test gap.', show: ['gradient','perturbation','sam_gradient','update'] }
  ]
},

// ── Adam Family ─────────────────────────────────────────────────────────

amsgrad: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Moments',          formula: 'm_t = \\beta_1 m_{t-1}+(1-\\beta_1)g_t,\\quad v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Standard Adam moments — same as Adam.', show: ['gradient','momentum'] },
    { label: 'Max Second Moment',formula: '\\hat{v}_t^{\\max} = \\max(\\hat{v}_{t-1}^{\\max},\\,\\hat{v}_t)', desc: 'Adam\'s $\\hat{v}$ can fluctuate: a large gradient at step 50 may never appear again, but its effect on $v$ decays. AMSGrad fixes this by keeping the running maximum $\\hat{v}_{\\max}$. The step size never increases — this is the convergence guarantee Adam lacks.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t)', desc: 'Bias-correct $m$ as in Adam.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t^{\\max}}+\\varepsilon}\\,\\hat{m}_t', desc: 'Uses $\\sqrt{\\hat{v}_{\\max}}$ as the denominator instead of $\\sqrt{\\hat{v}}$. The effective LR is monotonically non-increasing per coordinate — provably convergent in the online convex setting.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

adamw: {
  steps: [
    { label: 'Gradient',        formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient of the task loss only — weight decay is NOT added here.', show: ['gradient'] },
    { label: 'Moments',         formula: 'm_t = \\beta_1 m_{t-1}+(1-\\beta_1)g_t,\\quad v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Same Adam moments as usual, computed on the task gradient only.', show: ['gradient','momentum'] },
    { label: 'Second Moment',   formula: '\\hat{v}_t = v_t/(1-\\beta_2^t)', desc: 'Bias-correct second moment.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction', formula: '\\hat{m}_t = m_t/(1-\\beta_1^t)', desc: 'Bias-correct first moment.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Decoupled WD',    formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\dfrac{\\hat{m}_t}{\\sqrt{\\hat{v}_t}+\\varepsilon} - \\eta\\lambda\\,\\theta_t', desc: 'The weight decay term $-\\eta\\lambda\\theta$ is applied directly to the parameters, separately from the gradient step. In vanilla Adam, adding $\\lambda\\theta$ to the gradient before computing moments changes the adaptive scaling — decoupling restores true L2 regularization.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

radam: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Moments',          formula: 'm_t = \\beta_1 m_{t-1}+(1-\\beta_1)g_t,\\quad v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Same Adam moments.', show: ['gradient','momentum'] },
    { label: 'Variance Check',   formula: '\\rho_t = \\rho_\\infty - 2t\\beta_2^t/(1-\\beta_2^t)', desc: '$\\rho_t$ estimates the variance of the adaptive LR. When $t$ is small, $\\hat{v}$ has very few samples — the adaptive step sizes are unreliable. If $\\rho_t \\leq 4$, Adam\'s adaptive scaling isn\'t trustworthy yet.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t)', desc: 'Bias-correct first moment — always used regardless of which update path we take.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\eta\\,r_t\\,\\dfrac{\\hat{m}_t}{\\sqrt{\\hat{v}_t}+\\varepsilon}', desc: 'If $\\rho_t > 4$: use full Adam with a corrected variance factor $r_t$. If $\\rho_t \\leq 4$: use SGD-M (no adaptive scaling). This automatic warm-up eliminates the need for a learning rate warm-up schedule.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

adafactor: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Factored v',       formula: 'V_t \\approx V_{r,t}\\,V_{c,t}^\\top / V_{1,t}\\quad (\\text{row}\\times\\text{col})', desc: 'Instead of storing the full $n \\times m$ second-moment matrix $v$, factor it as $V \\approx V_r V_c^T / V_1$ — just one row vector and one column vector. Memory drops from $O(nm)$ to $O(n+m)$, essential for training T5-sized models.', show: ['gradient','second_moment'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\eta_t\\,g_t/\\sqrt{V_t+\\varepsilon}', desc: 'Same adaptive step as Adam but using the factored $V$. The factored estimate is a rank-1 approximation — slightly less accurate than full $v$, but enables training models that wouldn\'t fit in memory otherwise.', show: ['gradient','second_moment','update'] }
  ]
},

adamax: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'First Moment',     formula: 'm_t = \\beta_1\\,m_{t-1} + (1-\\beta_1)\\,g_t', desc: 'Standard momentum — same as Adam.', show: ['gradient','momentum'] },
    { label: 'L∞ Second Moment', formula: 'u_t = \\max(\\beta_2\\,u_{t-1},\\,|g_t|)', desc: 'Instead of the L2 norm of past gradients ($\\sqrt{v}$ in Adam), Adamax uses the $L_\\infty$ norm: $u_t = \\max(\\beta_2 u_{t-1}, |g|)$. The max operation never shrinks, is more robust to outlier gradients, and needs no bias correction.', show: ['gradient','momentum','second_moment'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{(1-\\beta_1^t)\\,u_t}\\,m_t', desc: 'Step $= -\\eta m_t / ((1-\\beta_1^t) u)$. The $L_\\infty$ denominator means large-gradient spikes don\'t over-shrink the step as aggressively as Adam\'s L2 denominator.', show: ['gradient','momentum','second_moment','update'] }
  ]
},

adabelief: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'First Moment',     formula: 'm_t = \\beta_1\\,m_{t-1}+(1-\\beta_1)\\,g_t', desc: 'First moment $m_t$ is the "predicted" gradient direction. AdaBelief\'s key innovation is in the next step.', show: ['gradient','momentum'] },
    { label: 'Belief Variance',  formula: 's_t = \\beta_2\\,s_{t-1}+(1-\\beta_2)(g_t-m_t)^2+\\varepsilon', desc: 'Instead of $v = \\text{EMA}(g^2)$, compute $s = \\text{EMA}((g-m)^2)$ — the variance of the prediction error. If $g \\approx m$ (predictable), $s$ is tiny and we take a large confident step; if $g \\gg m$ (surprising), $s$ is large and we\'re cautious.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t),\\quad \\hat{s}_t = s_t/(1-\\beta_2^t)', desc: 'Bias-correct both moments.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{s}_t}+\\varepsilon}\\,\\hat{m}_t', desc: 'Step uses $\\sqrt{\\hat{s}}$ in the denominator. This is fundamentally different from Adam, which only cares about gradient magnitude — AdaBelief cares about gradient predictability.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

yogi: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'First Moment',     formula: 'm_t = \\beta_1\\,m_{t-1}+(1-\\beta_1)\\,g_t', desc: 'Standard momentum.', show: ['gradient','momentum'] },
    { label: 'Additive v Update',formula: 'v_t = v_{t-1}+(1-\\beta_2)\\operatorname{sign}(g_t^2-v_{t-1})\\,g_t^2', desc: 'Adam\'s multiplicative update can aggressively increase $v$ when a large gradient arrives. Yogi uses an additive update: $v \\mathrel{+}= (1-\\beta_2)\\operatorname{sign}(g^2-v) g^2$ — it only adds if $g^2 > v$ and subtracts otherwise, preventing $v$ from growing too fast.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t),\\quad \\hat{v}_t = v_t/(1-\\beta_2^t)', desc: 'Bias-correct both moments.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t}+\\varepsilon}\\,\\hat{m}_t', desc: 'Same update formula as Adam, but with the more controlled $v$. The additive update means Yogi adapts more slowly to gradient changes, giving better convergence on non-stationary objectives.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

// ── Large Batch ─────────────────────────────────────────────────────────

lars: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient of the loss plus weight decay.', show: ['gradient'] },
    { label: 'Trust Ratio',      formula: '\\lambda^l = \\eta\\,\\dfrac{\\|w^l\\|}{\\|g^l\\|+\\beta\\|w^l\\|}', desc: 'LARS computes a per-layer trust ratio: $\\lambda^l = \\eta \\|w^l\\| / (\\|g^l\\| + \\beta\\|w^l\\|)$. This scales the LR by how large the weights are relative to the gradient — if gradients are tiny compared to weights, the step is scaled up.', show: ['gradient','momentum'] },
    { label: 'Update',           formula: 'w^l_{t+1} = w^l_t - \\lambda^l\\,(g^l_t + \\beta w^l_t)', desc: 'Each layer updates with its own effective LR. Without this, large-batch training collapses: different layers have wildly different gradient magnitudes and a single global LR causes some to diverge and others to stall.', show: ['gradient','momentum','update'] }
  ]
},

lamb: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Adam Update',      formula: 'u_t^l = \\hat{m}_t^l\\,/\\,(\\sqrt{\\hat{v}_t^l}+\\varepsilon)+\\lambda w_t^l', desc: 'Compute the full Adam update direction with weight decay: $u_t = \\hat{m}/(\\sqrt{\\hat{v}}+\\varepsilon) + \\lambda w$. This is the direction before the trust ratio is applied.', show: ['gradient','momentum'] },
    { label: 'Second Moment',    formula: 'v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Standard Adam second moment.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t),\\quad \\hat{v}_t = v_t/(1-\\beta_2^t)', desc: 'Bias-correct both moments.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Trust Ratio',      formula: '\\theta_{t+1}^l = \\theta_t^l - \\eta\\,\\dfrac{\\|\\theta_t^l\\|}{\\|u_t^l\\|}\\,u_t^l', desc: 'Scale $u_t$ by $\\|\\theta\\|/\\|u_t\\|$ — the ratio of weight norm to update norm. Same idea as LARS but applied to Adam\'s update direction instead of raw gradients. This makes large-batch Adam stable, enabling BERT pre-training in 76 minutes.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

// ── Sign-Based ─────────────────────────────────────────────────────────

lion: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Interpolate',      formula: 'c_t = \\beta_1\\,m_{t-1}+(1-\\beta_1)\\,g_t', desc: 'Blend current gradient with past momentum: $c_t = \\beta_1 m_{t-1} + (1-\\beta_1) g$. This is used only to determine the update DIRECTION — the momentum $m_t$ is updated separately with a different $\\beta_2$.', show: ['gradient','momentum'] },
    { label: 'Sign Update',      formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\operatorname{sign}(c_t)', desc: 'Take $\\operatorname{sign}(c_t)$ — throw away the magnitude entirely. Every parameter moves by exactly $\\pm\\eta$, nothing more. This saves storing the second moment (50% memory vs Adam) while maintaining competitive performance.', show: ['gradient','momentum','update'] }
  ]
},

signsgd: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'EMA',              formula: 'm_t = \\beta\\,m_{t-1}+(1-\\beta)\\,g_t', desc: 'Smooth gradients with EMA to reduce noise before taking the sign.', show: ['gradient','momentum'] },
    { label: 'Sign Update',      formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\operatorname{sign}(m_t)', desc: 'Take $\\operatorname{sign}(m_t)$ — every update is $\\pm\\eta$, scale-invariant. Because all parameters move by the same amount, SignSGD is naturally suited to distributed training: each worker only needs to send 1 bit per parameter.', show: ['gradient','momentum','update'] }
  ]
},

// ── Second-Order ───────────────────────────────────────────────────────

sophia: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Hessian Estimate', formula: 'h_t = \\beta_2\\,h_{t-1}+(1-\\beta_2)\\,\\hat{h}_t,\\quad \\hat{h}_t = z\\!\\odot\\!(Hz),\\; z\\!\\sim\\!\\{\\pm 1\\}^n', desc: 'Estimate diagonal Hessian using Hutchinson\'s trick: sample random $\\pm 1$ vector $z$, compute $Hz$ (one HVP), then $h_t \\approx z \\odot Hz$. This costs one extra backward pass but gives unbiased $\\text{diag}(H)$ — the curvature per parameter.', show: ['gradient','hessian'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\eta\\cdot\\operatorname{clip}\\!\\left(\\dfrac{m_t}{\\max(h_t,\\varepsilon)},\\,\\rho\\right)', desc: 'Step $= -\\eta \\cdot \\operatorname{clip}(m/h,\\, \\rho)$. Dividing by $h$ rescales the step by actual curvature: flat directions (small $h$) get large steps, sharp directions (large $h$) get small steps. Sophia trains LLMs ~2× faster than Adam in wall-clock time.', show: ['gradient','hessian','update'] }
  ]
},

adahessian: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Hessian Diagonal', formula: '\\hat{h}_t = z\\odot(Hz),\\quad z\\sim\\{\\pm 1\\}^n \\Rightarrow \\mathbb{E}[\\hat{h}_t]=\\operatorname{diag}(H)', desc: 'Hutchinson estimator for diagonal Hessian: $\\hat{h} = z \\odot (Hz)$. This is an unbiased estimate — $\\mathbb{E}[\\hat{h}] = \\text{diag}(H)$. Like Sophia, one HVP gives the curvature for all parameters simultaneously.', show: ['gradient','hessian'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{h_t}+\\varepsilon}\\,\\hat{m}_t', desc: 'Step $= -\\eta \\hat{m}/\\sqrt{h}$. Divides by the square root of curvature rather than gradient magnitude squared (as in Adam) — gradient magnitude can be high for many reasons, but curvature specifically measures how fast the gradient changes.', show: ['gradient','hessian','update'] }
  ]
},

newton: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient — the first-order information.', show: ['gradient'] },
    { label: 'Hessian Inverse',  formula: 'H_t = \\nabla^2 L(\\theta_t)', desc: 'The Hessian $H = \\nabla^2 L$ encodes curvature in every direction. Computing it costs $O(n^2)$ memory and $O(n^3)$ to invert — completely infeasible for neural networks with millions of parameters.', show: ['gradient','hessian'] },
    { label: 'Newton Step',      formula: '\\theta_{t+1} = \\theta_t - H_t^{-1}\\,g_t', desc: 'Step $= -H^{-1}g$. For a quadratic loss this reaches the exact minimum in one step. For general losses it converges quadratically near a minimum — the curvature scaling automatically gives large steps in flat directions and small steps in sharp ones.', show: ['gradient','hessian','update'] }
  ]
},

kfac: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Fisher Approx',    formula: 'F^l \\approx A^l \\otimes S^l,\\quad A^l=\\mathbb{E}[aa^\\top],\\; S^l=\\mathbb{E}[ss^\\top]', desc: 'The Fisher $F \\approx A \\otimes S$ (Kronecker product of input covariance $A$ and output gradient covariance $S$). Store two small matrices instead of the full $n^2 \\times n^2$ Fisher — reducing memory from $O(n^4)$ to $O(n^2)$.', show: ['gradient','hessian'] },
    { label: 'Natural Gradient', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,(A^l+\\lambda I)^{-1}\\,G^l\\,(S^l+\\lambda I)^{-1}', desc: 'Natural gradient step: $\\theta \\leftarrow \\theta - \\eta F^{-1} g$. Inverting $A$ and $S$ separately costs $O(m^3+n^3)$ instead of $O((mn)^3)$. The natural gradient accounts for the geometry of the parameter space — equal Euclidean steps can have very different effects on the distribution.', show: ['gradient','hessian','update'] }
  ]
},

shampoo: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient matrix $G$ (treating weight matrix as 2D).', show: ['gradient'] },
    { label: 'Matrix Stats',     formula: 'L_t = L_{t-1}+G_t G_t^\\top,\\quad R_t = R_{t-1}+G_t^\\top G_t', desc: 'Accumulate $L \\mathrel{+}= GG^\\top$ and $R \\mathrel{+}= G^\\top G$ — the left and right gradient outer products. These capture correlations across the matrix dimensions, unlike Adam\'s diagonal approximation.', show: ['gradient','second_moment'] },
    { label: 'Precondition',     formula: '\\tilde{G}_t = L_t^{-1/4}\\,G_t\\,R_t^{-1/4}', desc: 'Preconditioned gradient $\\tilde{G} = L^{-1/4} G R^{-1/4}$. This is full-matrix preconditioning that captures all cross-parameter correlations — far more powerful than diagonal methods like Adam, at the cost of $O(m^3+n^3)$ for the matrix roots.', show: ['gradient','second_moment','update'] }
  ]
},

lbfgs: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient — and the difference from the previous gradient will be needed.', show: ['gradient'] },
    { label: 'Secant Pairs',     formula: 's_i = \\theta_{i+1}-\\theta_i,\\quad y_i = g_{i+1}-g_i', desc: 'Store the last $m$ pairs $(s_i, y_i)$ where $s_i = \\Delta\\theta$ and $y_i = \\Delta g$. These encode curvature information seen along the path — no Hessian matrix is ever formed, just $m$ vectors.', show: ['gradient','hessian'] },
    { label: 'L-BFGS Step',      formula: 'p_t = -H_t^{-1}g_t \\quad (\\text{via two-loop recursion, } O(mn))', desc: 'The two-loop recursion computes $H^{-1}g$ in $O(mn)$ using only the stored $(s,y)$ pairs. This gives near-Newton convergence (superlinear) without ever needing the $O(n^2)$ Hessian — the standard choice for small-to-medium neural networks.', show: ['gradient','hessian','update'] }
  ]
},

// ── LLM Era ───────────────────────────────────────────────────────────

adan: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient $g_t$ — and we also keep $g_{t-1}$ from the previous step.', show: ['gradient'] },
    { label: 'Gradient Diff',    formula: '\\Delta g_t = g_t - g_{t-1}', desc: '$\\Delta g = g_t - g_{t-1}$ approximates $H\\Delta\\theta$ (by the secant equation). This gives free curvature information — a rough second-order signal — with no extra backward passes.', show: ['gradient','momentum'] },
    { label: 'Three Moments',    formula: 'm_t=(1-\\beta_1)g_t+\\beta_1 m_{t-1},\\quad v_t=(1-\\beta_2)(g_t+\\beta_2\\Delta g_t)+\\beta_2 v_{t-1}', desc: 'Three distinct moments: $m_t = \\text{EMA}(g)$ for direction, $v_t = \\text{EMA}(g + \\beta_2 \\Delta g)$ blending momentum with curvature, $n_t = \\text{EMA}(g^2)$ for adaptive scaling. The gradient difference in the second moment adjusts direction based on how the gradient is changing.', show: ['gradient','momentum','second_moment'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t(1-\\lambda\\eta) - \\dfrac{\\eta(m_t+\\beta_2 v_t)}{\\sqrt{n_t}+\\varepsilon}', desc: 'Step uses $m_t + \\beta_2 v_t$ as the update direction, scaled by $1/\\sqrt{n_t}$. The gradient difference terms make Adan approximately account for curvature, which is why it converges ~20% faster than AdamW on language model training.', show: ['gradient','momentum','second_moment','update'] }
  ]
},

soap: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient matrix $G$.', show: ['gradient'] },
    { label: 'Shampoo Basis',    formula: 'L,R \\leftarrow \\operatorname{eig}(\\textstyle\\sum G_i G_i^\\top),\\; \\operatorname{eig}(\\textstyle\\sum G_i^\\top G_i)\\quad (\\text{every } k \\text{ steps})', desc: 'Every $k$ steps, compute the eigenbases of the left and right gradient statistics (like Shampoo). Computing eigendecompositions periodically, not every step, keeps the cost manageable.', show: ['gradient','momentum'] },
    { label: 'Rotate Gradient',  formula: '\\tilde{g}_t = L^\\top g_t R', desc: 'Project the gradient into the Shampoo basis: $\\tilde{G} = L^\\top G R$. In this rotated coordinate system, the gradient directions are approximately independent and well-conditioned.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{\\tilde{m}}_t,\\; \\hat{\\tilde{v}}_t \\quad (\\text{Adam on } \\tilde{g}_t)', desc: 'Run standard Adam on the rotated gradient $\\tilde{G}$. In the Shampoo basis, Adam\'s diagonal approximation is much more accurate — the basis diagonalizes the curvature, so diagonal adaptive scaling is nearly optimal.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - L\\,\\operatorname{Adam}(\\tilde{g}_t)\\,R^\\top', desc: 'Project back: $\\theta \\leftarrow \\theta - L \\cdot \\text{Adam}(\\tilde{G}) \\cdot R^\\top$. SOAP gets near-Shampoo quality at near-Adam cost. Typically 30-50% fewer steps than AdamW on language models.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

muon: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient matrix $G$.', show: ['gradient'] },
    { label: 'Orthogonalize',    formula: 'O_t = \\operatorname{NS}(g_t):\\; X \\leftarrow \\tfrac{3}{2}X - \\tfrac{1}{2}XX^\\top X \\;(\\times 5)', desc: 'Apply Newton-Schulz iteration to map $G$ to the nearest orthogonal matrix $O$. An orthogonal update has uniform singular values — it treats all gradient directions equally regardless of gradient scale.', show: ['gradient','momentum'] },
    { label: 'Nesterov Update',  formula: 'v_t = \\mu\\,v_{t-1}+O_t,\\quad \\theta_{t+1} = \\theta_t - \\eta(O_t+\\mu v_t)', desc: 'Apply Nesterov momentum to the orthogonalized gradient. The update moves $\\theta$ by an orthogonal matrix step — all parameters change by the same magnitude, avoiding the scale disparity problem where some parameters are updated much more than others.', show: ['gradient','momentum','update'] }
  ]
},

prodigy: {
  steps: [
    { label: 'Gradient',         formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'D-Estimation',     formula: 'd_t \\leftarrow \\max\\!\\left(d_{t-1},\\,\\dfrac{\\langle g_t, \\theta_0-\\theta_t\\rangle}{\\sqrt{\\hat{v}_t}\\cdot\\mathbf{1}}\\right)', desc: '$d_t = \\max(d_{t-1},\\, \\langle g, \\theta_0-\\theta \\rangle / \\|\\sqrt{\\hat{v}}\\|)$ estimates distance to the optimum. The inner product $\\langle g, \\theta_0-\\theta \\rangle$ is positive when moving toward the optimum — $d_t$ grows throughout training, converging to the optimal learning rate scale.', show: ['gradient','momentum'] },
    { label: 'Second Moment',    formula: 'v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Standard second moment for adaptive scaling.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t = m_t/(1-\\beta_1^t),\\quad \\hat{v}_t = v_t/(1-\\beta_2^t)', desc: 'Bias-correct moments.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',           formula: '\\theta_{t+1} = \\theta_t - d_t\\,\\hat{m}_t/(\\sqrt{\\hat{v}_t}+\\varepsilon)', desc: 'Step $= -d_t \\hat{m}/\\sqrt{\\hat{v}}$. The $d_t$ factor replaces the manual learning rate — you set $\\eta=1$ and $d_t$ finds the right scale automatically. No grid search needed.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

schedulefree: {
  steps: [
    { label: 'Gradient at z',    formula: 'g_t = \\nabla L(z_t)', desc: 'Gradient evaluated at $z$ (the averaged iterate), not at the fast iterate $\\theta$. The averaged point has lower variance — this is crucial for the averaging to converge.', show: ['gradient'] },
    { label: 'Adam Step',        formula: 'm_t,v_t \\leftarrow \\operatorname{Adam}(g_t);\\quad \\theta_{t+1} = z_t - \\eta\\,\\hat{m}_t/(\\sqrt{\\hat{v}_t}+\\varepsilon)', desc: 'Standard Adam update on the fast iterate $\\theta$. $\\theta$ moves quickly but noisily.', show: ['gradient','momentum'] },
    { label: 'Second Moment',    formula: 'v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Standard second moment.', show: ['gradient','momentum','second_moment'] },
    { label: 'Bias Correction',  formula: '\\hat{m}_t,\\hat{v}_t', desc: 'Bias-correct moments.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Primal Average',   formula: 'z_{t+1} = (1-c_t)z_t + c_t\\theta_{t+1},\\quad c_t=(t+1)^{-1}', desc: '$z$ is a running Polyak-Ruppert average: $z_{t+1} = (1-c_t) z_t + c_t \\theta_{t+1}$ with $c_t = 1/(t+1)$. Polyak averaging automatically achieves the same convergence rate as a cosine decay schedule, without needing to fix the total number of steps in advance.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

lomo: {
  steps: [
    { label: 'Gradient (inline)',formula: 'g^{(l)} = \\nabla_{\\theta^{(l)}} L', desc: 'For each layer $l$, compute $\\partial L/\\partial \\theta^l$ during the backward pass. Standard backprop, but we immediately use each layer\'s gradient before moving to the next.', show: ['gradient'] },
    { label: 'Fused Update',     formula: '\\theta^{(l)}_{t+1} = \\theta^{(l)}_t - \\eta\\,g^{(l)},\\quad \\text{then free } g^{(l)}', desc: '$\\theta^l \\leftarrow \\theta^l - \\eta g^l$, then immediately free $g^l$ from memory. By fusing the backward pass with the update, LOMO trains models with 7× more parameters than SGD in the same GPU memory.', show: ['gradient','update'] }
  ]
},

came: {
  steps: [
    { label: 'Gradient',   formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual. CAME also needs the factored second moment from AdaFactor.', show: ['gradient'] },
    { label: 'Factored v', formula: 'V_t \\approx V_{r,t}V_{c,t}^\\top/V_{1,t}', desc: 'Like AdaFactor, factor the second moment to save memory: $V_t \\approx V_r V_c^T / V_1$. CAME adds a confidence mechanism on top of this factored estimate.', show: ['gradient','second_moment'] },
    { label: 'Confidence', formula: 'C_t = 1 - \\operatorname{RMS}(g_t^2-V_t)/(\\operatorname{RMS}(g_t^2)+\\varepsilon)', desc: 'Confidence $C_t \\in [0.3, 1]$. When $g_t^2 \\approx V_t$ (gradient matches the running estimate), confidence is high and we take a larger step; when $g_t^2 \\gg V_t$ (gradient surprised us), confidence is low and we scale back. This is AdaFactor with signal-to-noise awareness.', show: ['gradient','second_moment','update'] }
  ]
},

// ── New optimizers ──────────────────────────────────────────────────────

cadamw: {
  steps: [
    { label: 'Gradient',      formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Standard gradient.', show: ['gradient'] },
    { label: 'Adam Moments',  formula: 'm_t = \\beta_1 m_{t-1}+(1-\\beta_1)g_t,\\quad v_t = \\beta_2 v_{t-1}+(1-\\beta_2)g_t^2', desc: 'Standard Adam first and second moments.', show: ['gradient','momentum'] },
    { label: 'Bias Correction', formula: '\\hat{m}_t,\\hat{v}_t', desc: 'Bias-correct both moments.', show: ['gradient','momentum','second_moment'] },
    { label: 'Cautious Mask', formula: '\\operatorname{mask} = \\mathbb{1}[u_t \\odot g_t > 0],\\quad u_t = \\hat{m}_t/(\\sqrt{\\hat{v}_t}+\\varepsilon)', desc: 'Zero out the update wherever Adam\'s direction and the raw gradient point opposite ways. If update and gradient agree in sign (the step is consistent with what we just measured), the mask is 1. If they disagree (momentum is fighting the current gradient), the mask is 0 — we skip that coordinate.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Update',        formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\dfrac{\\operatorname{mask}\\odot u_t}{\\overline{\\operatorname{mask}}}', desc: 'Apply the masked, renormalized update with decoupled weight decay. Dividing by $\\bar{m}$ (mean mask fraction) keeps the effective learning rate unchanged — masked-out coordinates don\'t shrink the total step size for everyone else.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

ademamix: {
  steps: [
    { label: 'Gradient',      formula: 'g_t = \\nabla L(\\theta_t)', desc: 'Gradient as usual.', show: ['gradient'] },
    { label: 'Fast Moment',   formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\,g_t', desc: 'Standard Adam fast EMA ($\\beta_1 \\approx 0.9$, ~10-step memory). This is the same $m$ as plain Adam.', show: ['gradient','momentum'] },
    { label: 'Slow Moment',   formula: 'm^{(2)}_t = \\beta_3 m^{(2)}_{t-1} + (1-\\beta_3)\\,g_t', desc: '$\\beta_3 = 0.9999$ means a ~10,000-step memory. The slow EMA essentially integrates every gradient seen since training began. It starts near zero and grows to encode the long-run drift direction — information that the fast EMA continuously discards.', show: ['gradient','momentum','second_moment'] },
    { label: 'Second Moment', formula: 'v_t = \\beta_2 v_{t-1} + (1-\\beta_2)\\,g_t^2', desc: 'Variance estimate (same as Adam). Bias-corrected $\\hat{v}_t$.', show: ['gradient','momentum','second_moment','corrected'] },
    { label: 'Mixed Update',  formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\dfrac{\\hat{m}_t + \\alpha\\,m^{(2)}_t}{\\sqrt{\\hat{v}_t}+\\varepsilon}', desc: 'The update direction is fast momentum + $\\alpha \\times$ slow momentum. $\\alpha$ is typically annealed from 0 to 5 so the slow EMA has time to warm up before contributing. Result: a gradient direction that "remembers" both short-term and long-term history.', show: ['gradient','momentum','second_moment','corrected','update'] }
  ]
},

lookahead: {
  steps: [
    { label: 'Inner Step',    formula: '\\theta_{t,i+1} = \\operatorname{InnerOpt}(\\theta_{t,i}),\\; i = 1\\dots k', desc: 'Run the inner optimizer (here, Adam) for $k$ fast steps. The fast weights $\\theta$ explore freely — they may overshoot, oscillate, or find a local descent direction. The slow weights $\\phi$ do not move during this phase.', show: ['gradient'] },
    { label: 'Slow Sync',     formula: '\\phi_{t+1} = \\phi_t + \\alpha\\,(\\theta_{t,k} - \\phi_t)', desc: 'Every $k$ steps, the slow weights take a small step toward where the fast weights ended up: $\\phi \\leftarrow \\phi + \\alpha(\\theta_k - \\phi)$. With $\\alpha=0.5$, the slow point moves halfway. If the $k$ inner steps landed in a consistently good direction, $\\phi$ follows. If they oscillated wildly, the net $\\theta_k - \\phi$ is small and $\\phi$ barely moves.', show: ['gradient','lookahead'] },
    { label: 'Reset & Repeat', formula: '\\theta_{t+1,0} = \\phi_{t+1}', desc: 'Fast weights are reset to the slow point before the next $k$ inner steps begin. This is what gives Lookahead its stability: exploration is bounded — the fast weights can never stray more than a few inner steps from the slow anchor.', show: ['gradient','lookahead','update'] }
  ]
},

onebitadam: {
  steps: [
    { label: 'Warmup Phase',   formula: 't \\leq T_{\\text{warm}}:\\; \\text{full Adam},\\; v_T\\text{ frozen at step }T', desc: 'For the first $T$ steps (typically 15–20), run standard full-precision Adam. At the end of warmup, the second moment $v_T$ is frozen — it won\'t be updated again. This gives $v$ time to stabilize so the frozen value is a reliable curvature estimate.', show: ['gradient'] },
    { label: '1-bit Quantize', formula: 'q_t = \\operatorname{sign}(m_t + e_{t-1})\\cdot\\overline{|m_t|}', desc: 'Quantize the momentum to 1 bit: the sign tells direction, the scale factor $\\overline{|m_t|}$ preserves magnitude. The error-feedback accumulator $e$ carries the quantization residual forward so systematic bias never accumulates. This is what lets 1-bit compression work without accuracy loss.', show: ['gradient','momentum'] },
    { label: 'Error Feedback', formula: 'e_t = m_t + e_{t-1} - q_t', desc: 'Store the difference between the full-precision momentum and its 1-bit approximation. At the next step this residual is added back before re-quantizing, ensuring no gradient information is permanently lost. The error buffer is per-worker and never communicated.', show: ['gradient','momentum','second_moment'] },
    { label: 'Update',         formula: '\\theta_{t+1} = \\theta_t - \\eta\\,q_t/(\\sqrt{v_{\\text{frozen}}}+\\varepsilon)', desc: 'Step with the 1-bit momentum and frozen $v$. Only $q_t$ (1 bit/param) is communicated across workers — not the 32-bit gradient. At 1000 GPUs this means 26× less bandwidth, allowing much larger effective batch sizes without communication bottleneck.', show: ['gradient','momentum','second_moment','update'] }
  ]
},

};
