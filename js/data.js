/* ══════════════════════════════════════════════════════════════════════
   data.js — Katabasis
   All 37 optimizer definitions: metadata, insight, math, pros/cons
   ══════════════════════════════════════════════════════════════════════ */

const CATEGORIES = [
  { id: 'classic',      label: 'Classic First-Order',       icon: '📐' },
  { id: 'adam-family',  label: 'Adam Family',                icon: '🔧' },
  { id: 'large-batch',  label: 'Large-Batch / Distributed', icon: '🚀' },
  { id: 'llm-era',      label: 'LLM Era',                    icon: '🧠' },
  { id: 'sign-based',   label: 'Sign-Based Methods',           icon: '±' },
  { id: 'second-order', label: 'Second-Order',               icon: '∂²' },
];

const OPTIMIZERS = [
// ────────────────────────────────────────────────────────────────────
// 1. CLASSIC FIRST-ORDER
// ────────────────────────────────────────────────────────────────────
{
  id: 'sgd', name: 'SGD', fullName: 'Stochastic Gradient Descent',
  year: null, category: 'classic', impl: 'sgd',
  paper: { title: 'Robbins & Monro (1951)', url: 'https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-3/A-Stochastic-Approximation-Method/10.1214/aoms/1177729586.full' },
  tagline: 'The foundation of all deep learning optimization.',
  insight: `
    <p>SGD replaces the full-batch gradient with an unbiased estimate computed from a
    mini-batch of examples. This single idea unlocks training on datasets of any size—
    the computational cost per step is independent of the dataset size.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Stochasticity isn't just a computational convenience—it acts as <strong>implicit regularization</strong>.
      The noise helps escape sharp minima and tends to converge to flatter, more generalizable solutions.</p>
    </div>
    <p>Despite its simplicity, SGD (with careful learning-rate schedules and momentum) remains
    competitive with far more complex optimizers on image classification tasks. Many ResNet and
    ViT SOTA results still use SGD + Momentum.</p>`,
  pros: ['Extremely simple to implement', 'Low memory footprint (no state)', 'Often generalizes well in practice', 'Well-studied theory'],
  cons: ['Sensitive to learning rate choice', 'Slow convergence in ill-conditioned landscapes', 'Requires manual LR scheduling', 'Oscillates in narrow valleys'],
  updateRules: [
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\eta \\, \\nabla_{\\theta} L(\\theta_t; \\mathcal{B}_t)' },
    { label: 'where', formula: '\\eta \\text{ is the learning rate, } \\mathcal{B}_t \\text{ is a random mini-batch}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 1], description: 'Step size. Most critical hyperparameter.' }
  ],
  pytorchCode: `class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grad):
        return params - self.lr * grad`,
  vizConfig: {
    lossKey: 'quadratic', demoParams: { eta: 0.05 }, startXY: [2.5, 1.2],
    maxSteps: 150, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Starting far from minimum at (0,0). Each step follows the steepest descent direction.' },
      { at: 10, text: 'Equal LR for all directions — slow on the flat x-axis, fast on the steep y-axis.' },
      { at: 50, text: 'Flat x-axis barely moves while y is nearly converged. This is SGD\'s core weakness.' },
      { at: 100, text: 'Near convergence on y; x still crawling. Ill-conditioning hurts SGD.' }
    ]
  }
},
{
  id: 'momentum', name: 'SGD + Momentum', fullName: 'SGD with Heavy Ball Momentum',
  year: 1964, category: 'classic', impl: 'momentum',
  paper: { title: 'Polyak (1964)', url: 'https://www.sciencedirect.com/science/article/pii/0041555364901375' },
  tagline: 'A ball rolling downhill: past gradients build up speed.',
  insight: `
    <p>Polyak's Heavy Ball method accumulates an <strong>exponential moving average</strong> of past gradients
    as a "velocity" vector. In ravine-shaped loss landscapes (common in deep networks), pure SGD
    oscillates perpendicular to the valley while making slow progress along it. Momentum dampens
    those oscillations and accelerates along the consistent gradient direction.</p>
    <div class="callout">
      <div class="callout-title">Physical Analogy</div>
      <p>Imagine a ball rolling down a hill. Even when the slope changes direction, the ball's
      inertia carries it forward. $\\beta$ controls how much "mass" the ball has — higher $\\beta$ means more momentum.</p>
    </div>
    <p>Momentum also provides implicit gradient averaging, reducing variance from stochastic gradients.
    With $\\beta=0.9$, the effective batch size is roughly 10× the nominal mini-batch.</p>`,
  pros: ['Faster convergence in ravines', 'Reduces gradient variance', 'Simple one-line addition to SGD', 'Works well with LR schedules'],
  cons: ['Can overshoot the minimum', 'Adds one hyperparameter (β)', 'Heavy ball can oscillate near minima', 'Less theoretically clean than Nesterov'],
  updateRules: [
    { label: 'Velocity accumulation', formula: 'v_t = \\beta \\, v_{t-1} + \\nabla_{\\theta} L(\\theta_t)' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\eta \\, v_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 1], description: 'Global step size.' },
    { name: 'Momentum', symbol: 'β', default: '0.9', range: [0, 0.99], description: 'Exponential decay rate for the velocity. 0.9 means ~10 step memory.' }
  ],
  pytorchCode: `class Momentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = 0

    def step(self, params, grad):
        self.velocity = self.momentum * self.velocity + grad
        return params - self.lr * self.velocity`,
  vizConfig: {
    lossKey: 'narrow_valley', demoParams: { eta: 0.05, beta: 0.9 }, startXY: [3, 1.5],
    maxSteps: 150, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Elongated valley (1:250 ratio). SGD would oscillate wildly and barely move along x.' },
      { at: 5, text: 'Velocity builds up in the flat x-direction — momentum accumulates like a rolling ball.' },
      { at: 20, text: 'Oscillation on steep y-axis dampens over time as opposing gradients cancel in velocity.' },
      { at: 60, text: 'Fast travel along the valley floor — this is the key advantage of momentum.' }
    ]
  }
},
{
  id: 'nesterov', name: 'SGD + Nesterov', fullName: 'Nesterov Accelerated Gradient',
  year: 1983, category: 'classic', impl: 'nesterov',
  paper: { title: 'Nesterov (1983)', url: 'https://www.sciencedirect.com/science/article/pii/S0012365X96009157' },
  tagline: '"Look before you leap" — evaluate gradient at the projected future point.',
  insight: `
    <p>Nesterov's key insight: instead of computing the gradient at the <em>current</em> position $\\theta_t$,
    compute it at the <strong>lookahead position</strong> $\\tilde{\\theta}_t = \\theta_t - \\eta\\beta v_{t-1}$.
    This gives the optimizer a preview of where momentum will carry it, allowing it to correct course early.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Heavy Ball adds gradient to momentum and steps. NAG steps first, then adds gradient.
      This small change gives <strong>$O(1/t^2)$</strong> convergence vs Heavy Ball's <strong>$O(1/t)$</strong> for convex problems.</p>
    </div>
    <p>In practice, the difference from standard Momentum is subtle but often measurable, especially
    in RNNs and architectures with sharp curvature changes. Nadam later brought this idea into Adam.</p>`,
  pros: ['O(1/t²) theoretical convergence guarantee', 'Better correction near optima', 'Same cost as standard momentum', 'Theoretical backing for convex problems'],
  cons: ['Harder to interpret intuitively', 'Gradient must be evaluated at lookahead point', 'Marginal practical gain over momentum for SGD', 'Same hyperparameter sensitivity as momentum'],
  updateRules: [
    { label: 'Lookahead gradient', formula: '\\tilde{\\theta}_t = \\theta_t - \\eta \\beta \\, v_{t-1}' },
    { label: 'Velocity update', formula: 'v_t = \\beta \\, v_{t-1} + \\nabla_{\\theta} L(\\tilde{\\theta}_t)' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\eta \\, v_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 1], description: 'Step size.' },
    { name: 'Momentum', symbol: 'β', default: '0.9', range: [0, 0.99], description: 'Decay rate for velocity.' }
  ],
  pytorchCode: `class Nesterov:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = 0

    def step(self, params, grad_fn, params_prev_v):
        # Evaluate gradient at look-ahead point
        lookahead = params - self.lr * self.momentum * self.velocity
        grad = grad_fn(lookahead)
        self.velocity = self.momentum * self.velocity + grad
        return params - self.lr * self.velocity`,
  vizConfig: {
    lossKey: 'narrow_valley', demoParams: { eta: 0.05, beta: 0.9 }, startXY: [3, 1.5],
    maxSteps: 120, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Same narrow valley as Momentum — but NAG evaluates the gradient at the look-ahead point.' },
      { at: 8, text: 'Gradient computed at θ−ηβv (where we\'re about to be), not at θ (where we are).' },
      { at: 15, text: 'Fewer oscillations on y-axis: the look-ahead gradient detects the upcoming overshoot and corrects.' },
      { at: 50, text: 'Faster convergence than Heavy Ball — O(1/t²) vs O(1/t) on convex problems.' }
    ]
  }
},
{
  id: 'adagrad', name: 'AdaGrad', fullName: 'Adaptive Gradient Algorithm',
  year: 2011, category: 'classic', impl: 'adagrad',
  paper: { title: 'Duchi et al. (2011)', url: 'https://jmlr.org/papers/v12/duchi11a.html' },
  tagline: 'Rare features get larger steps; frequent features get smaller ones.',
  insight: `
    <p>AdaGrad maintains a <strong>per-parameter sum of squared gradients</strong> $G_t$. Parameters
    that receive large gradients frequently accumulate a large $G$, so their effective learning rate
    shrinks. Infrequent parameters keep a small $G$ and receive larger updates.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>This is ideal for <strong>sparse features</strong> — e.g., word embeddings where most words
      appear rarely. Those rare words get large learning rates, enabling fast learning of their representations.</p>
    </div>
    <p>AdaGrad was the first widely-used adaptive optimizer and had a major impact on NLP and
    recommender systems. Its fatal flaw is that $G_t$ only grows, so the learning rate monotonically
    decays to zero — RMSProp and Adam were designed to fix this.</p>`,
  pros: ['Automatic per-parameter LR adaptation', 'Great for sparse data (NLP, reco)', 'No global LR tuning needed in theory', 'Simple and well-understood'],
  cons: ['Learning rate decays to zero (can stall training)', 'Accumulates all historical gradients (memory)', 'Poor for non-convex or dense-gradient problems', 'Outdated for deep learning'],
  updateRules: [
    { label: 'Gradient accumulation', formula: 'G_t = G_{t-1} + g_t \\odot g_t' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{G_t + \\varepsilon}} \\odot g_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 1], description: 'Global learning rate.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-8', range: [1e-10, 1e-4], description: 'Numerical stability term. Also controls initial step size.' }
  ],
  pytorchCode: `class AdaGrad:
    def __init__(self, lr=0.01, eps=1e-8):
        self.lr = lr
        self.eps = eps
        self.G = 0          # accumulated squared gradients

    def step(self, params, grad):
        self.G += grad ** 2
        return params - self.lr * grad / (np.sqrt(self.G) + self.eps)`,
  vizConfig: {
    lossKey: 'sparse_bowl', demoParams: { eta: 0.5, eps: 1e-8 }, startXY: [0.5, 2.5],
    maxSteps: 150, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Sparse bowl: x has huge gradient (100×), y has tiny gradient (1×).' },
      { at: 3, text: 'AdaGrad divides by √G — x steps shrink rapidly because G_x grows fast.' },
      { at: 15, text: 'y moves at a large relative rate despite tiny raw gradient. This is AdaGrad\'s key property.' },
      { at: 80, text: 'AdaGrad\'s learning rate is dying — G only grows. This is its fatal flaw.' }
    ]
  }
},
{
  id: 'rmsprop', name: 'RMSProp', fullName: 'Root Mean Square Propagation',
  year: 2012, category: 'classic', impl: 'rmsprop',
  paper: { title: 'Hinton, Coursera Lecture (2012)', url: 'https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf' },
  tagline: 'AdaGrad with a fading memory: exponential decay prevents learning rate collapse.',
  insight: `
    <p>RMSProp replaces AdaGrad's cumulative sum with an <strong>exponential moving average</strong>
    of squared gradients. This means only recent gradient history matters — old gradients are
    "forgotten" at rate $\\rho$. The learning rate can now recover if gradients become small again.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>RMSProp divides the gradient by the <strong>root mean square</strong> of recent gradients.
      This normalizes updates: directions that have been consistently large get smaller steps,
      preventing unstable oscillation without permanently suppressing a parameter's learning rate.</p>
    </div>
    <p>Notably unpublished — introduced in a Hinton Coursera lecture — yet became one of the most
    widely used optimizers for RNNs and RL. Adam can be seen as RMSProp + momentum + bias correction.</p>`,
  pros: ['Fixes AdaGrad\'s dying LR', 'Works well for RNNs and RL', 'Adapts to non-stationary objectives', 'Simple and effective'],
  cons: ['Still requires LR tuning', 'No bias correction (can be unstable early)', 'No momentum by default', 'Largely superseded by Adam'],
  updateRules: [
    { label: 'EMA of squared gradients', formula: 'v_t = \\rho\\, v_{t-1} + (1-\\rho)\\, g_t^2' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{v_t + \\varepsilon}}\\, g_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.001', range: [1e-4, 0.1], description: 'Global step size.' },
    { name: 'Decay rate', symbol: 'ρ', default: '0.9', range: [0.8, 0.999], description: 'EMA decay for squared gradients. Controls the effective window of history.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-8', range: [1e-10, 1e-4], description: 'Numerical stability.' }
  ],
  pytorchCode: `class RMSProp:
    def __init__(self, lr=0.001, beta=0.99, eps=1e-8):
        self.lr = lr; self.beta = beta; self.eps = eps
        self.s = 0
    def step(self, params, grad):
        self.s = self.beta * self.s + (1 - self.beta) * grad ** 2
        return params - self.lr * grad / (np.sqrt(self.s) + self.eps)`,
  vizConfig: {
    lossKey: 'oscillating', demoParams: { eta: 0.05, rho: 0.9 }, startXY: [2.5, -2.5],
    maxSteps: 120, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Oscillating landscape — AdaGrad would stall here as gradients vary wildly.' },
      { at: 5, text: 'EMA "forgets" old large gradients. The effective LR can recover when gradients shrink.' },
      { at: 20, text: 'RMSProp adapts per-dimension: noisy directions get smaller steps, smooth directions get larger.' },
      { at: 60, text: 'Smooth convergence despite the oscillating gradient field.' }
    ]
  }
},
{
  id: 'adadelta', name: 'Adadelta', fullName: 'Adadelta',
  year: 2012, category: 'classic', impl: 'adadelta',
  paper: { title: 'Zeiler (2012)', url: 'https://arxiv.org/abs/1212.5701' },
  tagline: 'No global learning rate needed — uses ratio of update to gradient RMS.',
  insight: `
    <p>Adadelta takes the adaptive idea further: instead of using a global learning rate $\\eta$,
    it replaces it with the <strong>RMS of recent parameter updates</strong>. The step size
    is now the ratio $\\text{RMS}(\\Delta\\theta) / \\text{RMS}(g)$, making units consistent and eliminating the need for $\\eta$ entirely.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>The key observation: gradient and update should have the same "units" ($\\Delta\\theta$ should scale as $\\theta/g \\times g = \\theta$).
      Replacing $\\eta$ with $\\text{RMS}(\\Delta\\theta_{t-1}) / \\text{RMS}(g_t)$ achieves this — in theory, <strong>no learning rate hyperparameter</strong>.</p>
    </div>
    <p>In practice, Adadelta often works reasonably well out of the box, but it can be slow
    to converge compared to Adam. It remains useful in transfer learning where an appropriate
    global LR is unknown.</p>`,
  pros: ['Virtually no LR hyperparameter', 'Robust to hyperparameter choice', 'Units-consistent updates', 'Adapts well to changing dynamics'],
  cons: ['Can converge slowly', 'More complex to implement', 'Less popular than Adam', 'Still needs ε and ρ tuning'],
  updateRules: [
    { label: 'EMA of squared gradients', formula: 'E[g^2]_t = \\rho\\, E[g^2]_{t-1} + (1-\\rho)\\, g_t^2' },
    { label: 'Update step', formula: '\\Delta\\theta_t = -\\frac{\\sqrt{E[\\Delta\\theta^2]_{t-1} + \\varepsilon}}{\\sqrt{E[g^2]_t + \\varepsilon}}\\, g_t' },
    { label: 'EMA of squared updates', formula: 'E[\\Delta\\theta^2]_t = \\rho\\, E[\\Delta\\theta^2]_{t-1} + (1-\\rho)\\, \\Delta\\theta_t^2' },
    { label: 'Apply update', formula: '\\theta_{t+1} = \\theta_t + \\Delta\\theta_t' }
  ],
  hyperparams: [
    { name: 'Decay rate', symbol: 'ρ', default: '0.95', range: [0.8, 0.999], description: 'EMA decay for both gradient and update running averages.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-6', range: [1e-10, 1e-4], description: 'Numerical stability. Also controls initial step magnitude.' }
  ],
  pytorchCode: `class Adadelta:
    def __init__(self, rho=0.95, eps=1e-6):
        self.rho = rho; self.eps = eps
        self.eg2 = 0    # EMA of squared gradients
        self.edx2 = 0   # EMA of squared updates

    def step(self, params, grad):
        self.eg2 = self.rho * self.eg2 + (1 - self.rho) * grad ** 2
        dx = -np.sqrt(self.edx2 + self.eps) / np.sqrt(self.eg2 + self.eps) * grad
        self.edx2 = self.rho * self.edx2 + (1 - self.rho) * dx ** 2
        return params + dx`
},
{
  id: 'adam', name: 'Adam', fullName: 'Adaptive Moment Estimation',
  year: 2014, category: 'classic', impl: 'adam',
  paper: { title: 'Kingma & Ba (2014)', url: 'https://arxiv.org/abs/1412.6980' },
  tagline: 'The default optimizer: momentum + adaptive learning rates with bias correction.',
  insight: `
    <p>Adam combines the best of Momentum and RMSProp: it maintains both a first moment estimate
    (mean of gradients, like momentum) and a second moment estimate (mean of squared gradients,
    like RMSProp). Crucially, it also applies <strong>bias correction</strong> to both estimates.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>At $t=1$, the moment estimates $m_1$ and $v_1$ are biased toward zero because they're initialized at 0.
      Dividing by $(1-\\beta^t)$ corrects this. Without bias correction, the first few steps would be erratically
      large — Adam's bias correction is why it often works well <strong>without warmup</strong>.</p>
    </div>
    <p>Adam became the de facto default for deep learning — it works well out of the box, requires
    minimal tuning, and handles sparse gradients naturally. Its main weakness is that it can generalize
    slightly worse than SGD+momentum on image tasks, and the decoupled weight decay issue (fixed by AdamW).</p>`,
  pros: ['Works well out of the box', 'Fast convergence', 'Handles sparse gradients', 'Bias correction for stable early training', 'Widely supported'],
  cons: ['Can generalize worse than SGD on some tasks', 'Coupled weight decay (use AdamW instead)', 'Higher memory (2× model params for m, v)', 'Non-convergence in some settings (see AMSGrad)'],
  updateRules: [
    { label: 'First moment (momentum)', formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\, g_t' },
    { label: 'Second moment (adaptive LR)', formula: 'v_t = \\beta_2 v_{t-1} + (1-\\beta_2)\\, g_t^2' },
    { label: 'Bias-corrected moments', formula: '\\hat{m}_t = \\frac{m_t}{1-\\beta_1^t}, \\quad \\hat{v}_t = \\frac{v_t}{1-\\beta_2^t}' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{\\hat{v}_t} + \\varepsilon}\\, \\hat{m}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size. Often set to 3e-4 (Karpathy\'s constant).' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'EMA decay for first moment. Controls momentum.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'EMA decay for second moment. Controls adaptive LR.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-8', range: [1e-10, 1e-4], description: 'Numerical stability. Some implementations use 1e-6.' }
  ],
  pytorchCode: `class Adam:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.m = 0; self.v = 0; self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)`,
  vizConfig: {
    lossKey: 'rosenbrock', demoParams: { eta: 0.01, beta1: 0.9, beta2: 0.999, eps: 1e-8 }, startXY: [-1.2, 0.5],
    maxSteps: 200, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Rosenbrock: a narrow curved valley — the hardest standard benchmark for first-order methods.' },
      { at: 8, text: 'First moment (m̂) provides momentum along the valley floor.' },
      { at: 30, text: 'Second moment (v̂) adapts step size per direction: small steps in steep directions, large in flat.' },
      { at: 80, text: 'Bias correction is active early — prevents erratic steps when m,v are near zero.' },
      { at: 150, text: 'Approaching (1,1) — the global minimum. Adam navigates the curve efficiently.' }
    ]
  }
},
{
  id: 'nadam', name: 'Nadam', fullName: 'Nesterov-accelerated Adam',
  year: 2016, category: 'classic', impl: 'nadam',
  paper: { title: 'Dozat (2016)', url: 'https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ' },
  tagline: 'Adam with Nesterov look-ahead — better gradient direction without extra cost.',
  insight: `
    <p>Nadam incorporates Nesterov momentum into Adam. In standard Adam, the parameter update
    uses the old momentum $m_{t-1}$ (via the bias-corrected $\\hat{m}_t$). Nadam replaces this with a
    <strong>one-step lookahead</strong>: instead of using the current momentum estimate, it
    uses the next step's predicted momentum.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Nesterov's trick applied to Adam: in the update step, replace $\\hat{m}_t$ with a blend of
      the current gradient and the future momentum. This gives the optimizer a slight "correction"
      at each step, improving convergence on smooth objectives.</p>
    </div>
    <p>Nadam often converges slightly faster than Adam on RNNs and some vision tasks,
    but the practical difference is often small. It's a sensible default when Adam is already working.</p>`,
  pros: ['Slightly faster convergence than Adam', 'Theoretically cleaner momentum', 'Drop-in Adam replacement', 'No extra memory cost'],
  cons: ['Small practical gain over Adam', 'Less commonly implemented', 'Lookahead can occasionally overshoot', 'Same hyperparameter sensitivity as Adam'],
  updateRules: [
    { label: 'Same as Adam, but update uses lookahead', formula: '\\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{\\hat{v}_t}+\\varepsilon}\\left(\\beta_1 \\hat{m}_t + \\frac{(1-\\beta_1)g_t}{1-\\beta_1^t}\\right)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Adaptive LR decay.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-8', range: [1e-10, 1e-4], description: 'Numerical stability.' }
  ],
  pytorchCode: `class Nadam:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.m = 0; self.v = 0; self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        # Nesterov lookahead: blend current grad into the update
        m_nesterov = self.b1 * m_hat + (1 - self.b1) * grad / (1 - self.b1 ** self.t)
        return params - self.lr * m_nesterov / (np.sqrt(v_hat) + self.eps)`
},
// ────────────────────────────────────────────────────────────────────
// 2. ADAM FAMILY
// ────────────────────────────────────────────────────────────────────
{
  id: 'amsgrad', name: 'AMSGrad', fullName: 'AMSGrad',
  year: 2018, category: 'adam-family', impl: 'amsgrad',
  paper: { title: 'Reddi et al. (2018)', url: 'https://arxiv.org/abs/1904.09237' },
  tagline: 'Fixes Adam\'s non-convergence with a monotone max constraint on the second moment.',
  insight: `
    <p>Reddi et al. showed theoretically that Adam can fail to converge on simple convex problems
    due to the exponential moving average allowing the effective learning rate to <em>increase</em>
    in some steps. AMSGrad fixes this by maintaining a <strong>running maximum</strong> of past
    second moment estimates.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Replace $\\hat{v}_t$ in Adam's update with $\\hat{v}_{\\max} = \\max(\\hat{v}_{\\max}, \\hat{v}_t)$. This ensures the
      effective learning rate $\\eta/\\sqrt{\\hat{v}_{\\max}}$ is <strong>non-increasing</strong>, restoring the
      convergence guarantees that Adam loses.</p>
    </div>
    <p>In practice, AMSGrad sometimes performs similarly to or slightly worse than Adam on large
    neural networks, suggesting Adam's non-convergence issues may rarely manifest in practice.
    Still, it's the theoretically correct version.</p>`,
  pros: ['Provably convergent', 'Simple modification to Adam', 'Monotone effective LR', 'Drop-in Adam replacement'],
  cons: ['Often similar empirical performance to Adam', 'v̂_max grows monotonically (like AdaGrad)', 'Can be slower than Adam on some tasks', 'Extra state (v̂_max) required'],
  updateRules: [
    { label: 'Same m, v as Adam, then:', formula: '\\hat{v}_t^{\\max} = \\max(\\hat{v}_{t-1}^{\\max},\\, \\hat{v}_t)' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t^{\\max}} + \\varepsilon}\\, \\hat{m}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-8', range: [1e-10, 1e-4], description: 'Numerical stability.' }
  ]
},
{
  id: 'adamw', name: 'AdamW', fullName: 'Adam with Decoupled Weight Decay',
  year: 2017, category: 'adam-family', impl: 'adamw',
  paper: { title: 'Loshchilov & Hutter (2017)', url: 'https://arxiv.org/abs/1711.05101' },
  tagline: 'Decouples weight decay from the gradient update — the correct way to do regularization with Adam.',
  insight: `
    <p>When L2 regularization (adding $\\lambda\\|\\theta\\|^2$ to the loss) is used with Adam, the regularization
    term enters the gradient and gets rescaled by Adam's adaptive denominator $\\sqrt{\\hat{v}}$. This means
    the effective weight decay is different for each parameter — not what we want.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Decouple weight decay from the gradient update: apply gradient adaptively (Adam), but
      apply weight decay <strong>directly to the weights</strong> at a fixed rate. This gives true
      L2 regularization regardless of the adaptive scaling.</p>
    </div>
    <p>AdamW is now the default optimizer for LLM training (GPT, BERT, LLaMA all use it).
    The correction is subtle but meaningful: AdamW + cosine schedule significantly outperforms
    Adam + L2 on image and language benchmarks.</p>`,
  pros: ['Correct weight decay behavior', 'Better generalization than Adam', 'Standard for LLM training', 'Same cost as Adam'],
  cons: ['Interacts poorly with some LR schedules', 'Still has Adam\'s memory overhead', 'Two regularization parameters (λ and via ε)', 'Not always better on every task'],
  updateRules: [
    { label: 'Adam gradient update', formula: '\\theta_{t+1}^{\\text{Adam}} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t} + \\varepsilon}\\, \\hat{m}_t' },
    { label: 'Decoupled weight decay (applied after)', formula: '\\theta_{t+1} = \\theta_{t+1}^{\\text{Adam}} - \\eta \\lambda\\, \\theta_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'Weight decay', symbol: 'λ', default: '0.01', range: [0, 0.1], description: 'Decoupled weight decay coefficient. Typical range: 0.01–0.1 for LLMs.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ],
  pytorchCode: `class AdamW:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.wd = weight_decay
        self.m = 0; self.v = 0; self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        # Decoupled weight decay applied separately
        return params * (1 - self.lr * self.wd) - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)`,
  vizConfig: {
    lossKey: 'rosenbrock', demoParams: { eta: 0.01, beta1: 0.9, beta2: 0.999, wd: 0.01 }, startXY: [-1.2, 0.5],
    maxSteps: 200, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Same Rosenbrock surface — AdamW adds decoupled weight decay.' },
      { at: 20, text: 'Weight decay shrinks θ toward zero at rate ηλ, independent of Adam\'s adaptive scaling.' },
      { at: 80, text: 'Unlike Adam+L2, each parameter decays at the same rate regardless of gradient magnitude.' }
    ]
  }
},
{
  id: 'radam', name: 'RAdam', fullName: 'Rectified Adam',
  year: 2019, category: 'adam-family', impl: 'radam',
  paper: { title: 'Liu et al. (2019)', url: 'https://arxiv.org/abs/1908.03265' },
  tagline: 'Automatic warmup: detects when the adaptive LR variance is too high and falls back to SGD.',
  insight: `
    <p>At the start of training, the second moment estimate $v_t$ has been computed from very few
    gradient samples, so it has high variance. Adam's adaptive learning rate is therefore
    unreliable — this is why practitioners typically add a <strong>warmup phase</strong>.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>RAdam analyzes the variance of the adaptive learning rate analytically.
      When there's insufficient history ($\\rho_t \\leq 4$), it falls back to SGD with momentum.
      When history is sufficient ($\\rho_t > 4$), it activates the adaptive update with a
      <strong>variance-rectifying factor</strong>. Warmup becomes automatic.</p>
    </div>
    <p>RAdam eliminates the need for manual warmup tuning. It's particularly useful when you
    want a more principled version of Adam without worrying about schedule design.</p>`,
  pros: ['No warmup hyperparameter needed', 'Principled variance control', 'Stable early training', 'Proven convergence properties'],
  cons: ['More complex implementation', 'Marginal benefit when careful warmup is used', 'Slightly slower than Adam per step', 'Less commonly tested in LLMs'],
  updateRules: [
    { label: 'Compute EMA length proxy', formula: '\\rho_t = \\rho_\\infty - \\dfrac{2t\\,\\beta_2^t}{1-\\beta_2^t}, \\quad \\rho_\\infty = \\dfrac{2}{1-\\beta_2} - 1' },
    { label: 'If ρ_t > 4 (adaptive step):', formula: 'r_t = \\sqrt{\\dfrac{(\\rho_t-4)(\\rho_t-2)\\rho_\\infty}{(\\rho_\\infty-4)(\\rho_\\infty-2)\\rho_t}}, \\quad \\theta_{t+1} = \\theta_t - \\eta r_t \\dfrac{\\hat{m}_t}{\\sqrt{\\hat{v}_t}+\\varepsilon}' },
    { label: 'Else (SGD-momentum step):', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\hat{m}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ],
  pytorchCode: `class RAdam:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.m = 0; self.v = 0; self.t = 0
        self.rho_inf = 2 / (1 - beta2) - 1

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        rho_t = self.rho_inf - 2 * self.t * self.b2 ** self.t / (1 - self.b2 ** self.t)
        if rho_t > 4:
            v_hat = self.v / (1 - self.b2 ** self.t)
            r = np.sqrt((rho_t - 4) * (rho_t - 2) * self.rho_inf /
                        ((self.rho_inf - 4) * (self.rho_inf - 2) * rho_t))
            return params - self.lr * r * m_hat / (np.sqrt(v_hat) + self.eps)
        else:
            return params - self.lr * m_hat   # fallback to SGD-momentum`
},
{
  id: 'adafactor', name: 'AdaFactor', fullName: 'AdaFactor',
  year: 2018, category: 'adam-family', impl: 'adafactor',
  paper: { title: 'Shazeer & Stern (2018)', url: 'https://arxiv.org/abs/1805.09843' },
  tagline: 'Factorize the second moment into row/column stats — Adam at a fraction of the memory.',
  insight: `
    <p>Adam stores a full second moment vector $v$ (same size as the model). For large models with
    billion-parameter matrices, this doubles memory usage. AdaFactor approximates $v$ as an
    <strong>outer product of row and column statistics</strong>: $V \\approx V_r \\cdot V_c^\\top / V_1$.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>For an $m \\times n$ weight matrix, instead of storing $mn$ floats for $v$, store $m + n$ floats for
      $V_r$ and $V_c$. Memory savings are dramatic for large embedding tables and dense layers.
      The factorization is lossy but works well in practice.</p>
    </div>
    <p>AdaFactor is used in T5 training and remains relevant for very large models. It also
    eliminates the first moment by default (and uses relative LR scaling), making it even more
    memory-efficient than Adam.</p>`,
  pros: ['Sub-linear memory (no full v storage)', 'No first moment by default (even less memory)', 'Supports relative LR (fewer tuning decisions)', 'Proven on T5-scale models'],
  cons: ['Lower gradient statistics quality than Adam', 'No momentum by default', 'Complex LR scaling rules', 'Can be unstable without careful settings'],
  updateRules: [
    { label: 'Factor second moment (for matrix W ∈ ℝᵐˣⁿ):', formula: 'V_t \\approx V_{r,t}\\, V_{c,t}^\\top / \\mathbf{1}^\\top V_{r,t}' },
    { label: 'Row/column stats update', formula: 'V_{r,t} = \\rho V_{r,t-1} + (1-\\rho)\\,G_t^2 \\mathbf{1}_n' },
    { label: 'Parameter update', formula: 'W_{t+1} = W_t - \\eta_t \\, G_t / \\sqrt{V_t}' }
  ],
  hyperparams: [
    { name: 'Relative step', symbol: 'ρ', default: '0.999', range: [0.9, 0.9999], description: 'EMA decay for factored second moment.' },
    { name: 'Min step', symbol: 'ε₁', default: '1e-30', range: [1e-40, 1e-10], description: 'Minimum second moment value.' }
  ]
},
{
  id: 'adamax', name: 'Adamax', fullName: 'Adamax',
  year: 2014, category: 'adam-family', impl: 'adamax',
  paper: { title: 'Kingma & Ba (2014)', url: 'https://arxiv.org/abs/1412.6980' },
  tagline: 'Adam with L∞ norm instead of L2 — max over past absolute gradients.',
  insight: `
    <p>Adamax is a variant from the original Adam paper. Instead of the L2 norm ($\\sqrt{\\sum g^2}$) used in
    Adam's second moment, Adamax uses the <strong>$L_\\infty$ norm</strong>: the maximum absolute
    gradient seen so far, decayed exponentially.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>The $L_\\infty$ norm is more robust to outlier gradients — one very large gradient won't
      dominate the running average as aggressively as with L2. This can help with
      embeddings and sparse features where occasional large gradients occur.</p>
    </div>
    <p>Adamax has similar computational cost to Adam and can outperform it on NLP tasks
    with sparse, high-dimensional gradients. It's less commonly used today but remains a
    valid alternative for embedding-heavy models.</p>`,
  pros: ['Robust to large outlier gradients', 'Similar cost to Adam', 'Can outperform Adam on NLP', 'No bias correction needed for u_t'],
  cons: ['Less commonly used and tested', 'May be slower on dense problems', 'L∞ can over-suppress updates', 'Superseded by AdamW for most tasks'],
  updateRules: [
    { label: 'First moment (same as Adam)', formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\, g_t' },
    { label: 'L∞ second moment', formula: 'u_t = \\max(\\beta_2\\, u_{t-1},\\; |g_t|)' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{(1-\\beta_1^t)\\, u_t}\\, m_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '2e-3', range: [1e-4, 0.01], description: 'Step size (typically slightly higher than Adam).' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'L∞ decay. Controls how fast old max gradients are forgotten.' }
  ]
},
{
  id: 'adabelief', name: 'AdaBelief', fullName: 'AdaBelief Optimizer',
  year: 2020, category: 'adam-family', impl: 'adabelief',
  paper: { title: 'Zhuang et al. (2020)', url: 'https://arxiv.org/abs/2010.07468' },
  tagline: 'Adapt based on gradient prediction error, not gradient magnitude.',
  insight: `
    <p>Adam's second moment $v_t$ adapts based on gradient magnitude $|g|^2$. But what matters
    more is how <em>surprising</em> the gradient is — how much it deviates from our prediction
    (the current momentum $m_t$). AdaBelief uses <strong>$(g_t - m_t)^2$</strong> instead.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>If the gradient matches momentum ("I believe this direction"): $s_t$ is small → take a
      larger, more confident step. If the gradient is unexpected ("I'm surprised"): $s_t$ is large
      → take a smaller, more cautious step. This "gradient belief" signal is more informative than raw magnitude.</p>
    </div>
    <p>AdaBelief claims to combine the fast convergence of Adam, the generalization of SGD,
    and the stability of RMSProp. It performs particularly well across diverse tasks — vision,
    NLP, and RL — with reduced hyperparameter sensitivity.</p>`,
  pros: ['Adapts based on gradient confidence', 'Better generalization than Adam on many tasks', 'More stable training', 'Elegant theoretical motivation'],
  cons: ['Requires computing (g−m)² per step', 'Less widely adopted in practice', 'Marginal over AdamW with proper tuning', 'Slightly higher implementation complexity'],
  updateRules: [
    { label: 'First moment (same as Adam)', formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\, g_t' },
    { label: 'Second moment (gradient prediction error)', formula: 's_t = \\beta_2 s_{t-1} + (1-\\beta_2)(g_t - m_t)^2 + \\varepsilon' },
    { label: 'Bias-corrected estimates', formula: '\\hat{m}_t = m_t/(1-\\beta_1^t), \\quad \\hat{s}_t = s_t/(1-\\beta_2^t)' },
    { label: 'Parameter update', formula: '\\theta_{t+1} = \\theta_t - \\eta \\cdot \\hat{m}_t / (\\sqrt{\\hat{s}_t} + \\varepsilon)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '1e-3', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Belief moment decay.' },
    { name: 'Epsilon', symbol: 'ε', default: '1e-16', range: [1e-20, 1e-8], description: 'Added inside s_t to avoid zero denominator.' }
  ]
},
{
  id: 'yogi', name: 'Yogi', fullName: 'Yogi Optimizer',
  year: 2018, category: 'adam-family', impl: 'yogi',
  paper: { title: 'Zaheer et al. (2018)', url: 'https://papers.nips.cc/paper_files/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html' },
  tagline: 'Additive second moment update for more controlled step-size adaptation.',
  insight: `
    <p>Adam's multiplicative second moment update $v_t = \beta_2 v_{t-1} + (1-\beta_2)g^2$ can cause
    rapid growth of $v_t$ when large gradients appear, leading to overly aggressive learning rate
    reduction. Yogi replaces this with an <strong>additive update</strong>.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Yogi's update: $v_t = v_{t-1} + (1-\beta_2)\cdot\text{sign}(g^2-v_{t-1})\cdot g^2$. If $g^2 > v$ (we're below
      the current estimate), increase $v$. If $g^2 &lt; v$, decrease it. This is more conservative:
      each step adds at most $(1-\beta_2)\cdot g^2$, preventing burst growth from occasional large gradients.</p>
    </div>
    <p>This more controlled update means Yogi maintains a more accurate second moment estimate
    on non-stationary objectives, and has better convergence guarantees for online learning.
    Useful in settings where gradient magnitude varies significantly over training.</p>`,
  pros: ['More controlled second moment growth', 'Better convergence on non-stationary objectives', 'Better regret bounds than Adam on non-stationary objectives', 'Drop-in Adam replacement'],
  cons: ['Marginal practical gains over Adam', 'Less commonly used', 'sign() operation adds slight complexity', 'Not widely validated on LLMs'],
  updateRules: [
    { label: 'Additive second moment update', formula: 'v_t = v_{t-1} + (1-\\beta_2)\\,\\text{sign}(g_t^2 - v_{t-1})\\, g_t^2' },
    { label: 'Rest same as Adam', formula: '\\theta_{t+1} = \\theta_t - \\dfrac{\\eta}{\\sqrt{\\hat{v}_t} + \\varepsilon}\\, \\hat{m}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '1e-2', range: [1e-4, 0.1], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ]
},
// ────────────────────────────────────────────────────────────────────
// 3. LARGE-BATCH / DISTRIBUTED
// ────────────────────────────────────────────────────────────────────
{
  id: 'lars', name: 'LARS', fullName: 'Layer-wise Adaptive Rate Scaling',
  year: 2017, category: 'large-batch', impl: 'lars',
  paper: { title: 'You et al. (2017)', url: 'https://arxiv.org/abs/1708.03888' },
  tagline: 'Scale learning rate per-layer by the ratio of weight norm to gradient norm.',
  insight: `
    <p>With very large batch sizes, gradients become small relative to weights. A global learning
    rate that worked for small batches may cause divergence or stagnation at large scale.
    LARS addresses this by computing a <strong>layer-wise trust ratio</strong>: $\\eta_l \\propto \\|w_l\\| / \\|g_l\\|$.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Each layer should take steps proportional to the <em>relative</em> size of its gradients,
      not absolute magnitude. A layer with small weights and large gradients would otherwise explode;
      a layer with large weights and tiny gradients would stagnate. LARS normalizes across layers.</p>
    </div>
    <p>LARS enabled training ImageNet with batch size 32K in 3 minutes (2017), demonstrating that
    large-batch training could match small-batch accuracy with the right per-layer scaling.
    LAMB later combined LARS with Adam for language models.</p>`,
  pros: ['Enables very large batch training', 'Layer-wise scaling prevents explosion/stagnation', 'Works with SGD momentum', 'Proven on large-scale ImageNet'],
  cons: ['Only beneficial at very large batch sizes', 'Adds per-layer norm computation', 'Less relevant for NLP/LLMs', 'Requires careful weight decay settings'],
  updateRules: [
    { label: 'Layer-wise trust ratio', formula: '\\lambda^l = \\eta \\cdot \\dfrac{\\|w^l\\|}{\\|g^l\\| + \\beta\\|w^l\\|}' },
    { label: 'Update (with momentum)', formula: 'v^l_{t+1} = \\mu v^l_t + \\lambda^l(g^l_t + \\beta w^l_t), \\quad w^l_{t+1} = w^l_t - v^l_{t+1}' }
  ],
  hyperparams: [
    { name: 'Base LR', symbol: 'η', default: '0.001', range: [1e-4, 0.1], description: 'Base learning rate, scaled per layer.' },
    { name: 'Weight decay', symbol: 'β', default: '0.0005', range: [0, 0.01], description: 'L2 regularization coefficient.' },
    { name: 'Momentum', symbol: 'μ', default: '0.9', range: [0.8, 0.999], description: 'SGD momentum.' }
  ]
},
{
  id: 'lamb', name: 'LAMB', fullName: 'Layer-wise Adaptive Moments for Batch training',
  year: 2019, category: 'large-batch', impl: 'lamb',
  paper: { title: 'You et al. (2019)', url: 'https://arxiv.org/abs/1904.00962' },
  tagline: 'Adam meets LARS — made BERT training in 76 minutes possible.',
  insight: `
    <p>LAMB combines Adam's adaptive moment estimation with LARS's layer-wise trust ratio.
    Adam provides the adaptive gradient direction; LARS-style normalization provides the
    appropriate per-layer step magnitude for large-batch training.</p>
    <div class="callout">
      <div class="callout-title">Core Insight</div>
      <p>Compute Adam's update $u_t = \\hat{m}_t/(\\sqrt{\\hat{v}_t} + \\varepsilon) + \\lambda w_t$, then scale it layer-wise by
      the trust ratio $r_l = \\|w_l\\| / \\|u_l\\|$. This gives Adam's convergence quality with
      LARS's large-batch stability — enabling BERT training in 76 minutes with batch 32768.</p>
    </div>
    <p>LAMB is the optimizer of choice for large-batch transformer pretraining. It's used in
    Google's TPU training infrastructure and has enabled significant reductions in wall-clock
    training time for models like BERT and T5.</p>`,
  pros: ['Enables large-batch LLM training', 'Adam-quality convergence', 'Layer-wise scaling for stability', 'Proven on BERT and T5'],
  cons: ['Complex implementation', 'Requires per-layer norm computation', 'Only beneficial at very large batches', 'Less tested outside BERT-like models'],
  updateRules: [
    { label: 'Adam update direction', formula: 'u_t^l = \\hat{m}_t^l / (\\sqrt{\\hat{v}_t^l} + \\varepsilon) + \\lambda w_t^l' },
    { label: 'Trust ratio', formula: 'r_t^l = \\|w_t^l\\| / \\|u_t^l\\|' },
    { label: 'Parameter update', formula: 'w_{t+1}^l = w_t^l - \\eta\\, r_t^l\\, u_t^l' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '6.25e-3', range: [1e-4, 0.1], description: 'Can use much larger LR than Adam at large batch.' },
    { name: 'Weight decay', symbol: 'λ', default: '0.01', range: [0, 0.1], description: 'L2 regularization coefficient.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ]
},
// ────────────────────────────────────────────────────────────────────
// 4. LLM ERA
// ────────────────────────────────────────────────────────────────────
{
  id: 'lion', name: 'Lion', fullName: 'EvoLved Sign Momentum',
  year: 2023, category: 'sign-based', impl: 'lion',
  paper: { title: 'Chen et al. (2023)', url: 'https://arxiv.org/abs/2302.06675' },
  tagline: 'Discovered by program search: sign of momentum is all you need.',
  insight: `<p>Lion was discovered by automated program synthesis over the space of optimizer update rules. Taking the <strong>sign</strong> of an EMA of gradients works as well or better than Adam — with <em>half</em> the memory (one moment vector instead of two).</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Adam stores $m$ and $v$ (2× model size). Lion stores only $m$ and uses $\\text{sign}(m)$. For a 7B model: ~28GB saved. $\\beta_1 \\neq \\beta_2$ is key: $\\beta_1$ blends current grad into the sign direction, $\\beta_2$ updates the momentum buffer.</p></div>`,
  pros: ['~50% less optimizer memory than Adam', 'Often matches/exceeds AdamW', 'Found automatically (no human bias)', 'Simple: one EMA + sign'],
  cons: ['Sign discards magnitude info', 'More LR-sensitive than Adam', 'Requires 10× higher weight decay than AdamW', 'Limited theoretical understanding'],
  updateRules: [
    { label: 'Blend current grad with momentum', formula: 'c_t = (1{-}\\beta_1)\\,g_t + \\beta_1 m_{t-1}' },
    { label: 'Update with sign (+ weight decay)', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,(\\operatorname{sign}(c_t) + \\lambda\\,\\theta_t)' },
    { label: 'Update momentum buffer', formula: 'm_t = (1{-}\\beta_2)\\,g_t + \\beta_2 m_{t-1}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Typically 3–10× smaller than AdamW.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.5, 0.99], description: 'Weight on past momentum for sign direction.' },
    { name: 'β₂', symbol: 'β₂', default: '0.99', range: [0.9, 0.9999], description: 'EMA decay for the momentum buffer.' },
    { name: 'Weight decay', symbol: 'λ', default: '0.1', range: [0, 1.0], description: 'Usually 10× higher than AdamW.' }
  ],
  pytorchCode: `class Lion:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.99, weight_decay=0.1):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.wd = weight_decay; self.m = 0

    def step(self, params, grad):
        # Use sign of interpolated momentum as the update direction
        c = (1 - self.b1) * grad + self.b1 * self.m
        update = np.sign(c) + self.wd * params
        self.m = (1 - self.b2) * grad + self.b2 * self.m
        return params - self.lr * update`,
  vizConfig: {
    lossKey: 'sign_landscape', demoParams: { eta: 0.3, beta1: 0.9, beta2: 0.99, wd: 0.05 }, startXY: [2.5, 2.5],
    maxSteps: 80, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Double well: two equal minima at (±1,0). Lion uses only the sign of its EMA — ignores gradient magnitude.' },
      { at: 4, text: 'Every Lion step is exactly ±η regardless of gradient magnitude — uniform step geometry.' },
      { at: 15, text: 'Only one momentum buffer (m) vs Adam\'s two (m,v). ~50% less optimizer memory.' },
      { at: 40, text: 'Sign-based updates converge reliably even where gradients are near-zero.' }
    ]
  }
},
{
  id: 'sophia', name: 'Sophia', fullName: 'Second-order Clipped Stochastic Optimizer',
  year: 2023, category: 'second-order', impl: 'sophia',
  paper: { title: 'Liu et al. (2023)', url: 'https://arxiv.org/abs/2305.14342' },
  tagline: 'Diagonal Hessian preconditioning: 2× faster LLM pretraining than Adam.',
  insight: `<p>Sophia replaces Adam's $\\sqrt{\\hat{v}}$ denominator with a <strong>diagonal Hessian estimate $h$</strong>. While $\\hat{v} \\approx \\mathbb{E}[g^2]$ is only a proxy for curvature, $h \\approx \\text{diag}(H)$ is the real thing. High-curvature directions → smaller steps; flat directions → larger steps.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Hutchinson's trick: for random $\\pm 1$ vector $z$, $\\mathbb{E}[z \\odot Hz] = \\text{diag}(H)$. One HVP (one extra backward pass, every $k$ steps) gives an unbiased estimate. GPT-2 training at 2× fewer steps than Adam.</p></div>`,
  pros: ['True second-order curvature info', '2× faster than Adam on LLM pretraining', 'Stable with clipping', 'Practical for transformers'],
  cons: ['Extra backward pass every k steps', 'More memory than Adam', 'k is another hyperparameter', 'Estimation noise on small models'],
  updateRules: [
    { label: 'First moment (Adam-style)', formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\,g_t' },
    { label: 'Hessian diagonal (Hutchinson)', formula: 'h_t = \\beta_2 h_{t-1} + (1-\\beta_2)\\,\\hat{h}_t,\\; \\hat{h}_t = z\\!\\odot\\!(Hz)' },
    { label: 'Clipped update', formula: '\\theta_{t+1} = \\theta_t - \\eta\\cdot\\operatorname{clip}\\!\\left(\\dfrac{m_t}{\\max(h_t,\\varepsilon)},\\,\\rho\\right)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Hessian EMA decay.' },
    { name: 'Clip ρ', symbol: 'ρ', default: '10', range: [1, 100], description: 'Max allowed m/h per-parameter.' }
  ]
},
{
  id: 'adan', name: 'Adan', fullName: 'Adaptive Nesterov Momentum',
  year: 2022, category: 'llm-era', impl: 'adan',
  paper: { title: 'Xie et al. (2022)', url: 'https://arxiv.org/abs/2210.10624' },
  tagline: 'Gradient differences as cheap curvature — faster than AdamW on ViT and GPT.',
  insight: `<p>Adan uses the gradient <strong>difference</strong> $\\Delta g_t = g_t - g_{t-1}$ as a free approximation of the Hessian-vector product. This cheap curvature signal is combined with Nesterov-style three-term momentum and adaptive scaling.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>No extra backward pass. The gradient from the previous step is already in memory. Taking the difference gives approximate curvature at zero additional cost. ~20% faster convergence than AdamW on ViT-B and GPT-2.</p></div>`,
  pros: ['Free curvature via gradient differences', '~20% faster than AdamW', 'Convergence guarantees for non-convex', 'No extra backward pass'],
  cons: ['Extra gradient state (g_{t-1})', 'More complex update', 'Less widely adopted', 'Noisier gradient differences early on'],
  updateRules: [
    { label: 'Gradient difference', formula: '\\Delta g_t = g_t - g_{t-1}' },
    { label: 'Three EMA terms', formula: 'm_t = (1{-}\\beta_1)g_t + \\beta_1 m_{t-1},\\; v_t = (1{-}\\beta_2)(g_t{+}\\beta_2\\Delta g_t) + \\beta_2 v_{t-1}' },
    { label: 'Adaptive second moment', formula: 'n_t = (1{-}\\beta_3)(g_t{+}\\beta_2\\Delta g_t)^2 + \\beta_3 n_{t-1}' },
    { label: 'Update', formula: '\\theta_{t+1} = \\theta_t(1{-}\\lambda\\eta) - \\dfrac{\\eta(m_t + \\beta_2 v_t)}{\\sqrt{n_t}+\\varepsilon}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.98', range: [0.8, 0.999], description: 'First EMA decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.108', range: [0, 1], description: 'Gradient-difference weight.' },
    { name: 'β₃', symbol: 'β₃', default: '0.99', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ],
  vizConfig: {
    lossKey: 'zig_zag', demoParams: { eta: 0.01, beta1: 0.98, beta2: 0.108 }, startXY: [2.5, 2.5],
    maxSteps: 120, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Zig-zag valley — gradients alternate direction each step.' },
      { at: 5, text: 'Gradient difference Δg_t = g_t − g_{t-1} captures the direction change as cheap curvature.' },
      { at: 20, text: 'Three momentum terms work together: current gradient, past gradient, and their difference.' },
      { at: 60, text: 'Stable convergence despite alternating gradients — the curvature signal prevents overshooting.' }
    ]
  }
},
{
  id: 'soap', name: 'SOAP', fullName: 'Shampoo + Adam Preconditioner',
  year: 2024, category: 'llm-era', impl: 'soap',
  paper: { title: 'Vyas et al. (2024)', url: 'https://arxiv.org/abs/2409.11321' },
  tagline: 'Amortize Shampoo: run Adam in the preconditioned basis between Shampoo steps.',
  insight: `<p>Shampoo gives the best gradient direction but computing the matrix 4th-root every step is prohibitive. SOAP computes the Shampoo <strong>eigendecomposition every $k$ steps</strong>, then runs standard Adam in that rotated basis in between.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Transform gradients into Shampoo's eigenbasis: $\\tilde{g} = L^\\top g R$. Run Adam on $\\tilde{g}$ every step (cheap). Recompute $L$, $R$ every $k$ steps (expensive but amortized). 30–50% fewer steps to target loss vs AdamW.</p></div>`,
  pros: ['Near-Shampoo convergence', '30–50% fewer steps than AdamW', 'Works well on transformers', 'Amortizes expensive computation'],
  cons: ['Complex implementation', 'L, R matrices add memory', 'k is another hyperparameter', 'Only for 2D weights'],
  updateRules: [
    { label: 'Every k steps — update Shampoo basis:', formula: 'L,R \\leftarrow \\text{eig}(\\textstyle\\sum G_i G_i^\\top),\\; \\text{eig}(\\textstyle\\sum G_i^\\top G_i)' },
    { label: 'Rotate gradient', formula: '\\tilde{g}_t = L^\\top g_t R' },
    { label: 'Adam on rotated gradients', formula: '\\text{Standard Adam step using } \\tilde{g}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'Update interval', symbol: 'k', default: '8', range: [2, 64], description: 'Shampoo eigendecomposition frequency.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Adam momentum.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Adam second moment.' }
  ]
},
{
  id: 'muon', name: 'Muon', fullName: 'Momentum + Newton-Schulz Orthogonalization',
  year: 2024, category: 'llm-era', impl: 'muon',
  paper: { title: 'Jordan et al. (2024)', url: 'https://github.com/KellerJordan/Muon' },
  tagline: 'Orthogonalize the gradient matrix before momentum — cheap but effective conditioning.',
  insight: `<p>Muon maps the gradient to the nearest orthogonal matrix using <strong>Newton-Schulz iteration</strong> (a fixed-point method converging in ~5 steps). The orthogonalized gradient enters a Nesterov momentum update, equalizing all singular directions.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>An ill-conditioned gradient has large and small singular values — dominant directions swamp the rest. Orthogonalizing forces every direction to contribute equally (all singular values = 1). Approximates second-order benefit at $O(n^2)$ vs $O(n^3)$ cost.</p></div>`,
  pros: ['Improved conditioning without Hessian', 'Lower memory than Adam (no v)', 'Strong NanoGpt benchmark results', 'Active community'],
  cons: ['Newton-Schulz adds compute', 'Only for 2D matrices', 'Very new — limited large-scale validation', 'Minimal formal theory'],
  updateRules: [
    { label: 'Newton-Schulz step (repeat 5×)', formula: 'X \\leftarrow \\tfrac{3}{2}X - \\tfrac{1}{2}X X^\\top X \\quad (X_0 = g_t)' },
    { label: 'Nesterov momentum', formula: 'v_t = \\mu v_{t-1} + X_5,\\quad \\theta_{t+1} = \\theta_t - \\eta(X_5 + \\mu v_t)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.02', range: [1e-4, 0.1], description: 'Usually 50–100× AdamW LR.' },
    { name: 'Momentum', symbol: 'μ', default: '0.95', range: [0.8, 0.999], description: 'Nesterov momentum.' }
  ]
},
{
  id: 'prodigy', name: 'Prodigy', fullName: 'Parameter-Free D-Adaptation',
  year: 2023, category: 'llm-era', impl: 'prodigy',
  paper: { title: 'Mishchenko & Defazio (2023)', url: 'https://arxiv.org/abs/2310.12435' },
  tagline: 'Estimate the optimal learning rate on-the-fly — no LR search needed.',
  insight: `<p>Prodigy maintains a running estimate $d_t$ of the <strong>distance to the optimum</strong> $D^* = \\|\\theta^* - \\theta_0\\|$ and sets $\\eta_{\\text{eff}} = d_t$. The estimate only increases (non-decreasing), ensuring the effective LR grows toward the optimal value without overshooting.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>The key invariant: $d_t \\leq D^*$ always. The update rule uses the running sum of $\\langle g_\\tau, \\theta_0 - \\theta_\\tau \\rangle$ — "how much progress am I making toward the optimum?" — divided by a normalizing factor. Converges to the theoretical optimal step size.</p></div>`,
  pros: ['No LR hyperparameter', 'Within 10–20% of best-tuned Adam', 'Great for rapid prototyping', 'Solid theory'],
  cons: ['Slower initial steps (d_t starts near 0)', '10–20% behind well-tuned Adam', 'Less control over dynamics', 'Extra state for d_t'],
  updateRules: [
    { label: 'D-estimate update', formula: 'd_t \\leftarrow \\max\\!\\left(d_{t-1},\\,\\frac{\\langle g_t, \\theta_0 - \\theta_t \\rangle}{\\sqrt{\\hat{v}_t} \\cdot \\mathbf{1}}\\right)' },
    { label: 'Adam with d_t as effective LR', formula: '\\theta_{t+1} = \\theta_t - d_t \\cdot \\hat{m}_t / (\\sqrt{\\hat{v}_t} + \\varepsilon)' }
  ],
  hyperparams: [
    { name: 'LR multiplier', symbol: 'α', default: '1.0', range: [0.1, 10], description: 'Scales estimated d_t. Leave at 1.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ]
},
{
  id: 'schedulefree', name: 'Schedule-Free', fullName: 'Schedule-Free AdamW',
  year: 2024, category: 'llm-era', impl: 'schedulefree',
  paper: { title: 'Defazio et al. (2024)', url: 'https://arxiv.org/abs/2405.15682' },
  tagline: 'Primal averaging replaces warmup + cosine — no schedule, same performance.',
  insight: `<p>Standard LR schedules encode the total training duration. Schedule-Free replaces this with <strong>primal averaging</strong>: maintain an averaged point $z_t$ = running mean of iterates, evaluate gradients at $z_t$, take optimizer steps on a fast iterate $\\theta_t$.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>The averaging is equivalent to exponentially decaying LR in expectation — without committing to a final step count. The output is always $z_t$. Matches cosine-scheduled AdamW on LLM, vision, and diffusion tasks.</p></div>`,
  pros: ['No schedule hyperparameters', 'Matches cosine AdamW performance', 'Ideal when training duration is unknown', 'Clean theory'],
  cons: ['Extra z_t state', 'Training loop differs from standard', 'Gradient at z_t not θ_t', 'Less tooling support'],
  updateRules: [
    { label: 'Gradient at averaged point', formula: 'g_t = \\nabla L(z_t)' },
    { label: 'Adam step on fast iterate', formula: '\\theta_{t+1} = z_t - \\eta\\,\\hat{m}_t/(\\sqrt{\\hat{v}_t}+\\varepsilon)' },
    { label: 'Update primal average', formula: 'z_{t+1} = (1-c_t)z_t + c_t\\theta_{t+1},\\quad c_t = (t+1)^{-1}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Constant LR — no schedule needed.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' },
    { name: 'Weight decay', symbol: 'λ', default: '0.01', range: [0, 0.1], description: 'Decoupled weight decay.' }
  ]
},
{
  id: 'lomo', name: 'LOMO', fullName: 'LOw-Memory Optimization',
  year: 2023, category: 'llm-era', impl: 'lomo',
  paper: { title: 'Lv et al. (2023)', url: 'https://arxiv.org/abs/2308.08263' },
  tagline: 'Fuse optimizer update into backprop — O(1) extra memory for full fine-tuning.',
  insight: `<p>Adam requires 2× model-size extra memory for optimizer states. LOMO fuses the SGD update <strong>directly into the backward pass</strong>: apply $\\theta \\leftarrow \\theta - \\eta g$ as each parameter's gradient is computed, then free $g$ immediately. $O(1)$ extra memory regardless of model size.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Backprop already visits each parameter's gradient once. LOMO exploits this: apply the update immediately and free the gradient. Enables 65B full fine-tuning on 8×A100 where Adam would require ~4× the hardware.</p></div>`,
  pros: ['O(1) optimizer memory', 'Full-parameter fine-tuning at huge scale', 'No optimizer state in checkpoints', 'Fuses with backward pass'],
  cons: ['Pure SGD — no momentum/adaptive LR', 'Slower convergence than AdamW', 'Sensitive to learning rate', 'Best for fine-tuning, not pretraining'],
  updateRules: [
    { label: 'Fused inline update (during backward)', formula: '\\theta^{(l)}_{t+1} = \\theta^{(l)}_t - \\eta_t\\,g^{(l)}_t \\quad \\forall l,\\text{ then free }g^{(l)}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '1e-5', range: [1e-7, 1e-3], description: 'Very small for fine-tuning stability.' }
  ]
},
{
  id: 'came', name: 'CAME', fullName: 'Confidence-guided Adaptive Memory Efficient Optimizer',
  year: 2023, category: 'llm-era', impl: 'came',
  paper: { title: 'Luo et al. (2023)', url: 'https://arxiv.org/abs/2307.02047' },
  tagline: 'AdaFactor + confidence signal: stable low-memory training for large LLMs.',
  insight: `<p>CAME adds a <strong>confidence signal</strong> to AdaFactor. After computing the factored second moment $V_t$, it measures how well $V_t$ matches the actual squared gradients. High mismatch → low confidence → conservative update. Low mismatch → high confidence → normal update.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>AdaFactor's factored $V$ can mismatch real gradient statistics, causing instability. The confidence scalar $C_t$ gates each update, adding a stabilizer with minimal extra memory, matching Adam quality at AdaFactor memory cost.</p></div>`,
  pros: ['AdaFactor-level memory efficiency', 'Confidence-gated stability', 'Competitive with Adam on GLUE/SQuAD', 'Designed for large LLMs'],
  cons: ['Complex implementation', 'Extra C_t computation', 'Less widely tested', 'Marginal over well-tuned AdaFactor'],
  updateRules: [
    { label: 'Factored second moment', formula: 'V_t \\approx V_{r,t}V_{c,t}^\\top / V_{1,t}' },
    { label: 'Confidence scalar', formula: 'C_t = 1 - \\dfrac{\\operatorname{RMS}(g_t^2 - V_t)}{\\operatorname{RMS}(g_t^2) + \\varepsilon}' },
    { label: 'Confidence-scaled update', formula: '\\theta_{t+1} = \\theta_t - \\eta\\, C_t \\cdot g_t/\\sqrt{V_t+\\varepsilon}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'Decay', symbol: 'ρ', default: '0.999', range: [0.9, 0.9999], description: 'Factored second moment EMA decay.' }
  ]
},
{
  id: 'adahessian', name: 'AdaHessian', fullName: 'Adaptive Hessian Optimizer',
  year: 2020, category: 'second-order', impl: 'adahessian',
  paper: { title: 'Yao et al. (2020)', url: 'https://arxiv.org/abs/2006.00719' },
  tagline: "Hutchinson estimator gives cheap, unbiased Hessian diagonal for adaptive scaling.",
  insight: `<p>AdaHessian uses the <strong>Hutchinson trace estimator</strong>: for a random Rademacher vector $z \\in \\{\\pm 1\\}^n$, $\\mathbb{E}[z \\odot Hz] = \\text{diag}(H)$. One Hessian-vector product (one extra backward pass) gives an unbiased estimate of the diagonal, used in Adam's denominator instead of $\\sqrt{v}$.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Adam uses $\\sqrt{\\mathbb{E}[g^2]}$ as curvature proxy. AdaHessian uses $\\text{diag}(H)$ directly. A parameter with large gradient but low curvature still gets a large step in AdaHessian ($h$ small), whereas Adam would shrink it. Better matches the ideal Newton step.</p></div>`,
  pros: ['True diagonal Hessian approximation', 'Better on ill-conditioned landscapes', 'Native HVP support in frameworks', 'Convergence guarantees'],
  cons: ['~2× compute per step', 'Hutchinson variance with 1 sample', 'More memory than Adam', 'Rarely used in standard pipelines'],
  updateRules: [
    { label: 'Hutchinson estimate', formula: '\\hat{h}_t = z\\!\\odot\\!(Hz),\\quad z\\!\\sim\\!\\{\\pm1\\}^n \\;\\Rightarrow\\; \\mathbb{E}[\\hat{h}_t]=\\operatorname{diag}(H)' },
    { label: 'EMA of Hessian diagonal', formula: 'h_t = \\beta_2 h_{t-1} + (1-\\beta_2)\\hat{h}_t' },
    { label: 'Update', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\hat{m}_t/(\\sqrt{h_t}+\\varepsilon)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '1e-3', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Hessian EMA decay.' }
  ]
},
// ────────────────────────────────────────────────────────────────────
// 5. SIGN-BASED
// ────────────────────────────────────────────────────────────────────
{
  id: 'signsgd', name: 'SignSGD / Signum', fullName: 'Sign-based SGD',
  year: 2018, category: 'sign-based', impl: 'signsgd',
  paper: { title: 'Bernstein et al. (2018)', url: 'https://arxiv.org/abs/1802.04434' },
  tagline: 'Only use the gradient sign — scale-invariant and naturally compressible.',
  insight: `<p>SignSGD takes only the <strong>sign of each gradient component</strong> as the update direction, with a fixed step size $\\pm\\eta$ per parameter. Every parameter moves the same amount regardless of gradient magnitude.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Two compelling properties: (1) <strong>scale-invariance</strong> — no exploding/vanishing gradient issues; (2) <strong>extreme compressibility</strong> — each update is 1 bit, enabling 32× communication compression for distributed training. <strong>Signum</strong> improves this by taking sign of the EMA instead of raw gradient. Lion is essentially Signum + decoupled weight decay.</p></div>`,
  pros: ['Scale-invariant (no gradient clipping needed)', '1-bit gradient compression for distributed', 'Simple and robust', 'Theoretical forerunner of Lion'],
  cons: ['Magnitude information completely discarded', 'No adaptive learning rates', 'Can oscillate near minimum', 'Weaker convergence than Adam'],
  updateRules: [
    { label: 'SignSGD', formula: '\\theta_{t+1} = \\theta_t - \\eta\\cdot\\operatorname{sign}(g_t)' },
    { label: 'Signum (sign of EMA)', formula: 'm_t = \\beta m_{t-1} + (1-\\beta)g_t,\\quad \\theta_{t+1} = \\theta_t - \\eta\\cdot\\operatorname{sign}(m_t)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 0.1], description: 'Fixed step magnitude (sensitive).' },
    { name: 'Momentum (Signum)', symbol: 'β', default: '0.9', range: [0, 0.99], description: 'EMA decay for Signum variant.' }
  ],
  pytorchCode: `class SignSGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grad):
        return params - self.lr * np.sign(grad)

class Signum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr; self.momentum = momentum; self.m = 0

    def step(self, params, grad):
        self.m = self.momentum * self.m + (1 - self.momentum) * grad
        return params - self.lr * np.sign(self.m)`,
  vizConfig: {
    lossKey: 'sign_landscape', demoParams: { eta: 0.15, beta: 0.9 }, startXY: [2.5, 2.5],
    maxSteps: 80, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Double well: two minima at (±1,0). SignSGD takes only the sign — every step is exactly ±η.' },
      { at: 3, text: 'SignSGD ignores gradient magnitude completely — only direction matters.' },
      { at: 20, text: 'Every step is ±η — constant step size regardless of loss curvature.' },
      { at: 50, text: 'Converges reliably. Each update is 1 bit per parameter — extreme compression.' }
    ]
  }
},
// ────────────────────────────────────────────────────────────────────
// 6. SECOND-ORDER / QUASI-SECOND-ORDER
// ────────────────────────────────────────────────────────────────────
{
  id: 'newton', name: "Newton's Method", fullName: "Newton's Method (Theoretical Reference)",
  year: null, category: 'second-order', impl: 'newton',
  paper: { title: 'Newton (1669) / Kantorovich (1948)', url: '' },
  tagline: 'The theoretical ideal: exact Hessian inverse, quadratic convergence.',
  insight: `<p>Newton's method multiplies the gradient by the <strong>exact inverse Hessian $H^{-1}$</strong>, transforming the gradient to account for the full curvature. Near a strict local minimum, this achieves <em>quadratic convergence</em>: the number of correct digits roughly doubles each step.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>$H^{-1}\\nabla L$ is the "natural" step: it transforms the gradient into the coordinate system where the local loss surface is a unit sphere. Every direction is equally curved. All practical second-order methods (K-FAC, Shampoo, Sophia, AdaHessian) approximate this at varying fidelity.</p></div>
    <p>Impractical for deep learning: $H$ is $n \\times n$, requiring $O(n^2)$ memory and $O(n^3)$ to invert. For 1B params, $H$ has $10^{18}$ entries. Visualizing Newton's method on a 2D surface is the clearest way to understand what all other methods approximate.</p>`,
  pros: ['Quadratic convergence near minima', 'Scale-invariant, parameterization-free', 'No step-size hyperparameter (in theory)', 'Gold standard reference'],
  cons: ['O(n²) memory, O(n³) compute', 'H may not be positive definite', 'Completely impractical for large models', 'Only well-defined near convex regions'],
  updateRules: [
    { label: 'Newton step', formula: '\\theta_{t+1} = \\theta_t - H_t^{-1}\\nabla L(\\theta_t)' },
    { label: 'Damped variant (for stability)', formula: '\\theta_{t+1} = \\theta_t - (H_t + \\lambda I)^{-1}\\nabla L(\\theta_t)' }
  ],
  hyperparams: [
    { name: 'Damping', symbol: 'λ', default: '1e-4', range: [0, 0.1], description: 'Tikhonov regularization for Hessian invertibility.' }
  ],
  vizConfig: {
    lossKey: 'quadratic', demoParams: { eta: 1.0, lam: 1e-4 }, startXY: [2.5, 1.2],
    maxSteps: 10, animSpeed: 1,
    insightSteps: [
      { at: 0, text: 'Newton computes the exact inverse Hessian. For a quadratic, this means a perfect step.' },
      { at: 1, text: 'Step 1: Newton lands almost exactly at the minimum — quadratic convergence in action.' },
      { at: 2, text: 'Step 2: Essentially converged. This is what all second-order methods try to approximate.' }
    ]
  }
},
{
  id: 'kfac', name: 'K-FAC', fullName: 'Kronecker-Factored Approximate Curvature',
  year: 2015, category: 'second-order', impl: 'kfac',
  paper: { title: 'Martens & Grosse (2015)', url: 'https://arxiv.org/abs/1503.05671' },
  tagline: "Fisher Information Matrix via Kronecker products of layer input/output covariances.",
  insight: `<p>K-FAC approximates the Fisher Information Matrix (FIM) for each layer using a Kronecker product: $F^l \\approx A^l \\otimes S^l$, where $A^l = \\mathbb{E}[aa^\\top]$ (input covariance) and $S^l = \\mathbb{E}[gg^\\top]$ (output gradient covariance). Inverting this costs $O(m^3 + n^3)$ per layer instead of $O((mn)^3)$.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>The natural gradient ($F^{-1}\\nabla L$) descends in function space rather than parameter space — invariant to model parameterization. K-FAC makes this tractable by exploiting layer structure. Used by Google/DeepMind for large-scale training, it consistently improves generalization over Adam.</p></div>`,
  pros: ['Approximate natural gradient', 'Much cheaper than exact Hessian', 'Excellent generalization on classification', 'Layer-wise Kronecker structure is principled'],
  cons: ['Still expensive at large scale', 'Periodic matrix inversions', 'Complex implementation', 'Damping is sensitive'],
  updateRules: [
    { label: 'Layer FIM approximation', formula: 'F^l \\approx A^l \\otimes S^l,\\quad A^l{=}\\mathbb{E}[a^l(a^l)^\\top],\\; S^l{=}\\mathbb{E}[\\nabla_s^l(\\nabla_s^l)^\\top]' },
    { label: 'Natural gradient step', formula: '\\Delta W^l = (A^l + \\lambda I)^{-1} G^l (S^l + \\lambda I)^{-1}' },
    { label: 'Update', formula: 'W^l_{t+1} = W^l_t - \\eta\\,\\Delta W^l' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.01', range: [1e-4, 0.1], description: 'Step size.' },
    { name: 'Damping', symbol: 'λ', default: '1e-3', range: [1e-5, 0.1], description: 'Tikhonov regularization for invertibility.' },
    { name: 'Update interval', symbol: 'T', default: '100', range: [10, 1000], description: 'Steps between FIM covariance updates.' }
  ]
},
{
  id: 'shampoo', name: 'Shampoo', fullName: 'Full-matrix Shampoo Preconditioner',
  year: 2018, category: 'second-order', impl: 'shampoo',
  paper: { title: 'Gupta et al. (2018)', url: 'https://arxiv.org/abs/1802.09568' },
  tagline: 'Full-matrix left/right preconditioners via 4th-root Kronecker structure.',
  insight: `<p>Shampoo accumulates gradient outer products $L_t = \\sum G_i G_i^\\top$ and $R_t = \\sum G_i^\\top G_i$ per layer. The preconditioned gradient is $L^{-1/4} G R^{-1/4}$, capturing the full correlation structure between both input and output dimensions — more information than any diagonal method.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Adam uses $\\text{diag}(v)$ as preconditioner — only individual parameter statistics. Shampoo uses full matrices $L$ and $R$ — capturing all cross-parameter correlations within each layer. The 4th root comes from the natural gradient derivation. Used in Google's production training.</p></div>`,
  pros: ['Full correlation info within layers', 'Excellent convergence quality', 'Used at Google scale', 'Kronecker structure reduces cost'],
  cons: ['Matrix root computation expensive', 'L, R matrices add memory', 'Update interval is a hyperparameter', 'Superseded by SOAP for mixed workloads'],
  updateRules: [
    { label: 'Accumulate gradient statistics', formula: 'L_t = L_{t-1} + G_t G_t^\\top,\\quad R_t = R_{t-1} + G_t^\\top G_t' },
    { label: 'Preconditioned gradient (every k steps)', formula: '\\tilde{G}_t = L_t^{-1/4}\\,G_t\\,R_t^{-1/4}' },
    { label: 'Parameter update', formula: 'W_{t+1} = W_t - \\eta\\,\\tilde{G}_t' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '0.001', range: [1e-4, 0.1], description: 'Step size.' },
    { name: 'Root update interval', symbol: 'k', default: '20', range: [1, 100], description: 'Steps between matrix root computations.' },
    { name: 'Damping', symbol: 'ε', default: '1e-6', range: [1e-10, 1e-3], description: 'Added to L, R before root.' }
  ]
},
{
  id: 'lbfgs', name: 'L-BFGS', fullName: 'Limited-Memory BFGS',
  year: 1989, category: 'second-order', impl: 'lbfgs',
  paper: { title: 'Liu & Nocedal (1989)', url: 'https://link.springer.com/article/10.1007/BF01589116' },
  tagline: 'Quasi-Newton with bounded memory: approximate H⁻¹ from last m gradient differences.',
  insight: `<p>L-BFGS maintains $m$ pairs $(s_i, y_i)$ where $s_i = \\theta_{i+1} - \\theta_i$ and $y_i = g_{i+1} - g_i$. These satisfy the secant condition $H_{t+1} \\cdot s_t = y_t$. The two-loop recursion computes $H^{-1}g$ in $O(mn)$ without ever forming $H$ explicitly.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>BFGS updates a rank-2 approximation to $H^{-1}$ at each step. L-BFGS stores only the last $m$ updates ($m=10$ typical), keeping memory at $O(mn)$. Combined with a line search (Wolfe conditions), it achieves near-Newton convergence for convex problems with no learning rate hyperparameter.</p></div>
    <p>L-BFGS is the gold standard for small-to-medium batch optimization (physics, classical ML). It fails for stochastic mini-batch settings because the secant condition requires consistent gradients.</p>`,
  pros: ['Near-Newton convergence with O(mn) memory', 'No learning rate (line search)', 'Well-understood theory', 'Gold standard for full-batch problems'],
  cons: ['Requires large/full batches', 'Line search is expensive', 'History length m is a hyperparameter', 'Degrades with noisy mini-batch gradients'],
  updateRules: [
    { label: 'Two-loop recursion gives search direction', formula: 'p_t = -H_t^{-1}g_t \\quad \\text{(via two-loop with }\\{(s_i,y_i)\\}\\text{)}' },
    { label: 'Wolfe line search', formula: '\\alpha^* = \\arg\\min_{\\alpha>0} L(\\theta_t + \\alpha p_t)' },
    { label: 'Update', formula: '\\theta_{t+1} = \\theta_t + \\alpha^* p_t' }
  ],
  hyperparams: [
    { name: 'History length', symbol: 'm', default: '10', range: [3, 50], description: 'Number of (s,y) pairs stored.' }
  ]
},
{
  id: 'sam', name: 'SAM', fullName: 'Sharpness-Aware Minimization',
  year: 2020, category: 'classic', impl: 'sam',
  paper: { title: 'Foret et al. (2020)', url: 'https://arxiv.org/abs/2010.01412' },
  tagline: 'Seek flat minima, not just low loss — two-step perturbation for better generalization.',
  insight: `<p>SAM redefines the objective: instead of minimizing $L(\\theta)$, minimize the <strong>worst-case loss in a $\\rho$-neighborhood</strong> of $\\theta$: $\\min_\\theta \\max_{\\|\\varepsilon\\| \\leq \\rho} L(\\theta+\\varepsilon)$. This biases the optimizer toward flat regions, which generalize better than sharp minima.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>Two-step update: (1) find the worst-case perturbation $\\varepsilon^* = \\rho \\cdot g/\\|g\\|$ (normalized gradient ascent step); (2) take a descent step using the gradient at the perturbed point $\\theta+\\varepsilon^*$. The perturbed gradient points away from sharp valleys toward flatter regions. Cost: 2× forward+backward per update. Variants: ASAM (adaptive $\\rho$), mSAM (mini-batch perturbation).</p></div>`,
  pros: ['Consistent generalization improvement', 'Works with any base optimizer', 'Simple implementation', 'Strong theoretical motivation'],
  cons: ['2× compute cost per step', 'Extra hyperparameter ρ', 'Not for tight compute budgets', 'Benefit diminishes at very large scale'],
  updateRules: [
    { label: 'Step 1: worst-case perturbation', formula: '\\hat{\\varepsilon}(\\theta) = \\rho\\,\\nabla L(\\theta)/\\|\\nabla L(\\theta)\\|_2' },
    { label: 'Step 2: gradient at perturbed point', formula: 'g_\\text{SAM} = \\nabla L(\\theta + \\hat{\\varepsilon})' },
    { label: 'Apply base optimizer with SAM gradient', formula: '\\theta_{t+1} = \\text{BaseOpt}(\\theta_t,\\, g_\\text{SAM})' }
  ],
  hyperparams: [
    { name: 'Perturbation radius', symbol: 'ρ', default: '0.05', range: [0.001, 0.5], description: 'Neighborhood size. Larger = more flatness bias.' },
    { name: 'Base LR', symbol: 'η', default: '0.05', range: [1e-4, 0.5], description: 'Step size for the base optimizer.' }
  ],
  pytorchCode: `class SAM:
    def __init__(self, base_optimizer, rho=0.05):
        self.base_opt = base_optimizer
        self.rho = rho

    def step(self, params, grad_fn):
        # Step 1: ascent to worst-case perturbation
        grad = grad_fn(params)
        eps = self.rho * grad / (np.linalg.norm(grad) + 1e-12)
        # Step 2: compute gradient at perturbed point
        grad_sam = grad_fn(params + eps)
        # Step 3: descend using base optimizer
        return self.base_opt.step(params, grad_sam)`,
  vizConfig: {
    lossKey: 'sharp_flat', demoParams: { eta: 0.05, rho: 0.05 }, startXY: [0, 1],
    maxSteps: 100, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Two minima: sharp (left, x≈−1.5) and flat (right, x≈+1.5).' },
      { at: 5, text: 'SAM first ascends to the worst-case neighbor θ+ε*, then descends from there.' },
      { at: 15, text: 'The perturbation pushes away from the sharp minimum — its neighborhood has high loss.' },
      { at: 50, text: 'Converging toward the flat minimum — it has low loss in a wide neighborhood.' }
    ]
  }
},
{
  id: 'cadamw', name: 'Cautious AdamW', fullName: 'Cautious Optimizers (C-AdamW)',
  year: 2024, category: 'adam-family', impl: 'cadamw',
  paper: { title: 'Liang et al. (2024)', url: 'https://arxiv.org/abs/2411.17592' },
  tagline: 'One line of code: zero out updates that disagree with the gradient.',
  insight: `<p>AdamW sometimes takes steps <em>against</em> the current gradient — the momentum estimate and the fresh gradient point in opposite directions. When that happens, the update usually hurts. Cautious optimizers apply a brutally simple fix: <strong>mask the update to zero wherever it disagrees with the gradient sign</strong>, then rescale by the average mask so the effective learning rate is preserved.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>The mask is $\\operatorname{mask} = \\mathbb{1}[u \\odot g > 0]$, applied elementwise to the Adam update $u$. In practice about 30–50% of coordinates get zeroed on any given step, and the survivors get a compensating $\\times 1/\\bar{m}$ boost. Training becomes more stable with zero hyperparameter cost — the paper calls it an "algorithmic free lunch".</p></div>
    <p>C-AdamW and C-SGD improve loss curves across LLM, vision, and RL benchmarks with no tuning. The elegance: it works with <em>any</em> base optimizer — AdamW, SGD, even Lion.</p>`,
  pros: ['One-line change to any optimizer', 'No new hyperparameters', 'More stable training', 'Works with SGD, AdamW, Lion alike'],
  cons: ['Masks ~30–50% of updates per step', 'Theory still young (2024)', 'Gain diminishes with long warmup', 'Renormalization can interact with weight decay'],
  updateRules: [
    { label: 'Standard AdamW update direction', formula: 'u_t = \\hat{m}_t/(\\sqrt{\\hat{v}_t}+\\varepsilon) + \\lambda\\theta_t' },
    { label: 'Cautious mask (elementwise)', formula: '\\operatorname{mask} = \\mathbb{1}\\left[u_t \\odot g_t > 0\\right]' },
    { label: 'Masked + renormalized update', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\dfrac{\\operatorname{mask} \\odot u_t}{\\overline{\\operatorname{mask}}}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' }
  ],
  pytorchCode: `class CautiousAdamW:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.wd = wd
        self.m = 0; self.v = 0; self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        u = m_hat / (np.sqrt(v_hat) + self.eps)
        # Cautious mask: zero out updates disagreeing with gradient
        mask = (u * grad > 0).astype(float)
        u = mask * u / max(mask.mean(), 1e-8)
        return params - self.lr * (u + self.wd * params)`,
  vizConfig: {
    lossKey: 'rosenbrock_easy', demoParams: { eta: 0.05, beta1: 0.9, beta2: 0.999, wd: 0.01 }, startXY: [-1.0, 0.3],
    maxSteps: 400, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Rosenbrock: C-AdamW = AdamW + a sign-agreement mask. Watch which steps survive.' },
      { at: 20, text: 'When momentum and gradient disagree, the update is zeroed — no wasted backsliding.' },
      { at: 80, text: 'Surviving steps get renormalized (×1/m̄), so effective LR stays constant.' },
      { at: 200, text: 'Smoother descent than vanilla AdamW — the mask prunes oscillatory components.' }
    ]
  }
},
{
  id: 'ademamix', name: 'AdEMAMix', fullName: 'Adaptive EMA Mix',
  year: 2024, category: 'llm-era', impl: 'ademamix',
  paper: { title: 'Pagliardini et al. (2024)', url: 'https://arxiv.org/abs/2409.03137' },
  tagline: 'Two momenta at two timescales — a slow EMA remembers what the fast one forgets.',
  insight: `<p>Adam's momentum $m$ uses $\\beta_1 = 0.9$ — a ~10-step memory. AdEMAMix adds a <strong>second, much slower EMA</strong> with $\\beta_3 = 0.9999$ (a ~10,000-step memory) and mixes it into the update with weight $\\alpha \\approx 5$. The fast EMA handles immediate direction; the slow EMA accumulates a long-run drift signal that single-timescale optimizers throw away.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>On a 1.3B LLM, AdEMAMix reaches the same loss as AdamW with <strong>substantially fewer tokens</strong> — the slow EMA acts like a learned, self-normalizing long-horizon momentum. The scheduler for $\\alpha$ (ramping from 0 to 5) matters: start with pure Adam behavior, let the slow signal grow as its estimate stabilizes.</p></div>
    <p>It drops into any Adam-family codebase: one extra buffer, one extra multiply. No architectural changes, no extra backward passes.</p>`,
  pros: ['Two-timescale momentum signal', 'Fewer tokens to target loss on LLMs', 'Trivial to implement (one buffer)', 'Drop-in for AdamW pipelines'],
  cons: ['α and β₃ need scheduling', 'Extra memory for m₂ buffer', 'New in 2024 — limited independent validation', 'Benefit mainly shows at scale'],
  updateRules: [
    { label: 'Fast EMA (Adam momentum)', formula: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\,g_t' },
    { label: 'Slow EMA', formula: 'm^{(2)}_t = \\beta_3 m^{(2)}_{t-1} + (1-\\beta_3)\\,g_t' },
    { label: 'Second moment', formula: 'v_t = \\beta_2 v_{t-1} + (1-\\beta_2)\\,g_t^2' },
    { label: 'Mixed update', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,\\dfrac{\\hat{m}_t + \\alpha\\, m^{(2)}_t}{\\sqrt{\\hat{v}_t}+\\varepsilon}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'β₁ (fast)', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Fast EMA decay (~10 steps).' },
    { name: 'β₂', symbol: 'β₂', default: '0.999', range: [0.9, 0.9999], description: 'Second moment decay.' },
    { name: 'β₃ (slow)', symbol: 'β₃', default: '0.9999', range: [0.99, 0.99999], description: 'Slow EMA decay (~10,000 steps).' },
    { name: 'Mix α', symbol: 'α', default: '5', range: [0, 15], description: 'Weight of the slow EMA in the update.' }
  ],
  pytorchCode: `class AdEMAMix:
    def __init__(self, lr=3e-4, b1=0.9, b2=0.999, b3=0.9999, alpha=5.0, eps=1e-8):
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.b3 = b3
        self.alpha = alpha; self.eps = eps
        self.m = 0; self.m2 = 0; self.v = 0; self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m  = self.b1 * self.m  + (1 - self.b1) * grad      # fast
        self.m2 = self.b3 * self.m2 + (1 - self.b3) * grad      # slow
        self.v  = self.b2 * self.v  + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        update = m_hat + self.alpha * self.m2
        return params - self.lr * update / (np.sqrt(v_hat) + self.eps)`,
  vizConfig: {
    lossKey: 'rosenbrock_easy', demoParams: { eta: 0.02, beta1: 0.9, beta2: 0.999, beta3: 0.9999, alpha: 2 }, startXY: [-1.0, 0.3],
    maxSteps: 400, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'AdEMAMix: a fast EMA (β₁=0.9) for direction, a slow EMA (β₃=0.9999) for long-range drift.' },
      { at: 20, text: 'The slow EMA starts near zero — early steps look like plain Adam.' },
      { at: 100, text: 'The slow EMA has accumulated a consistent drift signal, now mixed in with weight α.' },
      { at: 250, text: 'Two-timescale momentum accelerates through the curved valley.' }
    ]
  }
},
{
  id: 'lookahead', name: 'Lookahead', fullName: 'Lookahead Optimizer',
  year: 2019, category: 'adam-family', impl: 'lookahead',
  paper: { title: 'Zhang et al. (2019)', url: 'https://arxiv.org/abs/1907.08610' },
  tagline: 'A wrapper, not an optimizer: fast weights explore, slow weights stabilize.',
  insight: `<p>Lookahead runs any inner optimizer (SGD, Adam, anything) for $k$ steps, tracking a pair of points: the <strong>fast weights</strong> $\\theta$ (where the inner optimizer actually steps) and the <strong>slow weights</strong> $\\phi$ (an anchor). Every $k$ steps, the slow weights take a small interpolation step toward the fast weights: $\\phi \\leftarrow \\phi + \\alpha(\\theta - \\phi)$, and then the fast weights are <em>reset</em> to the slow point.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>The fast weights explore; the slow weights exploit the average of that exploration. If the fast weights found a good direction, the slow point moves along it. If they oscillated wildly, the slow point barely moves — variance is filtered out. This makes Lookahead remarkably insensitive to the inner optimizer's learning rate.</p></div>
    <p>Lookahead adds essentially nothing to compute, reduces variance, and improves stability across SGD, Adam, and every variant in between. It is one of the most-cited "just works" tricks in the field.</p>`,
  pros: ['Optimizer-agnostic wrapper', 'Filters exploration variance', 'Reduces LR sensitivity', 'Near-zero extra compute'],
  cons: ['k and α are new hyperparameters', 'Inner optimizer still does the work', 'Gain is a smoothing, not speedup', 'Rarely better than a well-tuned inner'],
  updateRules: [
    { label: 'Inner optimizer: k fast steps', formula: '\\theta_{t+1,i} = \\operatorname{InnerOpt}(\\theta_{t,i}), \\quad i = 1\\dots k' },
    { label: 'Slow weight update (every k)', formula: '\\phi_{t+1} = \\phi_t + \\alpha\\,(\\theta_{t,k} - \\phi_t)' },
    { label: 'Reset fast weights', formula: '\\theta_{t+1,0} = \\phi_{t+1}' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Inner optimizer LR.' },
    { name: 'Slow step', symbol: 'α', default: '0.5', range: [0.1, 0.9], description: 'Interpolation factor toward fast weights.' },
    { name: 'Sync period', symbol: 'k', default: '5', range: [2, 20], description: 'Inner steps between slow syncs.' }
  ],
  pytorchCode: `class Lookahead:
    def __init__(self, inner, k=5, alpha=0.5):
        self.inner = inner   # any optimizer (SGD, Adam, ...)
        self.k = k; self.alpha = alpha
        self.slow = None; self.step = 0

    def step(self, params, grad):
        fast = self.inner.step(params, grad)
        if self.slow is None: self.slow = params
        self.step += 1
        if self.step % self.k == 0:
            # sync: slow moves toward fast, fast resets to slow
            self.slow = self.slow + self.alpha * (fast - self.slow)
            return self.slow
        return fast`,
  vizConfig: {
    lossKey: 'himmelblau', demoParams: { eta: 0.05, k: 5, alpha: 0.5 }, startXY: [-2.0, 3.5],
    maxSteps: 300, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Himmelblau: Lookahead wraps Adam. Two points track the descent — fast (θ) and slow (φ).' },
      { at: 25, text: 'Fast weights oscillate between the four minima basins, exploring.' },
      { at: 80, text: 'Every k=5 steps, slow weights interpolate toward fast: φ ← φ + α(θ−φ). Fast resets to φ.' },
      { at: 180, text: 'The slow trajectory (shown) is far smoother than any raw inner run would be.' }
    ]
  }
},
{
  id: 'onebitadam', name: '1-bit Adam', fullName: '1-bit Adam (DeepSpeed)',
  year: 2021, category: 'large-batch', impl: 'onebitadam',
  paper: { title: 'Tang et al. (2021)', url: 'https://arxiv.org/abs/2102.02888' },
  tagline: 'Compress the momentum exchange to 1 bit per parameter — 26× less communication.',
  insight: `<p>Distributed data-parallel training spends most of its time communicating gradients across workers. 1-bit Adam observes that <strong>Adam's momentum is the thing that actually needs syncing</strong>, and that momentum compresses surprisingly well to a single sign bit per parameter: $q_t = \\operatorname{sign}(m_t) \\cdot \\overline{|m_t|}$.</p>
    <div class="callout"><div class="callout-title">Core Insight</div><p>After a short full-precision warmup, the second moment $v$ is <strong>frozen</strong> (it changes slowly anyway) and only the 1-bit quantized momentum is broadcast. A per-worker error-feedback accumulator $(m_t - q_t)$ carries the quantization residual forward, so no systematic bias accumulates. Communication drops from 32 bits to 1 bit per parameter per step.</p></div>
    <p>Implemented in DeepSpeed, 1-bit Adam scaled BERT- and GPT-style training to hundreds of GPUs with negligible accuracy loss. It is the industrial successor to the academic SignSGD line.</p>`,
  pros: ['26× communication reduction', 'Error feedback prevents quantization bias', 'Battle-tested in DeepSpeed', 'Compatible with large-batch schedules'],
  cons: ['Needs full-precision warmup phase', 'Frozen v degrades on non-stationary objectives', 'Custom allreduce kernels required', 'Only pays off multi-GPU'],
  updateRules: [
    { label: 'Warmup (first T steps)', formula: '\\text{Full-precision Adam; freeze } v_t \\text{ at end}' },
    { label: '1-bit quantized momentum', formula: 'q_t = \\operatorname{sign}(m_t + e_{t-1}) \\cdot \\overline{|m_t|}' },
    { label: 'Error feedback', formula: 'e_t = m_t + e_{t-1} - q_t' },
    { label: 'Update with frozen v', formula: '\\theta_{t+1} = \\theta_t - \\eta\\,q_t/(\\sqrt{v_{\\text{frozen}}}+\\varepsilon)' }
  ],
  hyperparams: [
    { name: 'Learning rate', symbol: 'η', default: '3e-4', range: [1e-5, 0.01], description: 'Step size.' },
    { name: 'Warmup steps', symbol: 'T', default: '15', range: [1, 50], description: 'Full-precision steps before 1-bit kicks in.' },
    { name: 'β₁', symbol: 'β₁', default: '0.9', range: [0.8, 0.999], description: 'Momentum decay.' }
  ],
  pytorchCode: `class OneBitAdam:
    def __init__(self, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, warmup=15):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2
        self.eps = eps; self.warmup = warmup
        self.m = 0; self.v = 0; self.t = 0
        self.err = 0; self.v_frozen = None

    def step(self, params, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        if self.t <= self.warmup:
            # full-precision phase; track v, freeze at the end
            self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
            v_hat = self.v / (1 - self.b2 ** self.t)
            m_hat = self.m / (1 - self.b1 ** self.t)
            if self.t == self.warmup: self.v_frozen = v_hat
            return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        # 1-bit phase: quantize momentum to one sign bit
        q = np.sign(self.m + self.err) * np.abs(self.m)
        self.err = self.m + self.err - q
        v = self.v_frozen if self.v_frozen is not None else self.v
        return params - self.lr * q / (np.sqrt(v) + self.eps)`,
  vizConfig: {
    lossKey: 'noisy_bowl', demoParams: { eta: 0.05, beta1: 0.9, warmup: 15 }, startXY: [2.0, 2.0],
    maxSteps: 250, animSpeed: 2,
    insightSteps: [
      { at: 0, text: 'Noisy bowl: 1-bit Adam starts in full-precision warmup (first ~15 steps).' },
      { at: 15, text: 'v is now frozen. From here on, only the momentum SIGN is communicated — 1 bit per parameter.' },
      { at: 40, text: 'Quantization error is fed back (e ← m + e − q), so no systematic drift accumulates.' },
      { at: 120, text: 'Despite 1-bit momentum, convergence tracks full Adam — the compression is nearly free.' }
    ]
  }
},
];