# Katabasis

![Katabasis](assets/hero.svg)

> *In ancient Greek, katabasis (κατάβασις) means the descent — the hero's journey downward into the underworld. Odysseus descended to consult the dead. Orpheus descended to retrieve Eurydice. Every gradient optimizer descends into the loss landscape. The question has always been the same: **how do you descend?***

**All optimizers descend. The question is how.**

---

Katabasis is an interactive visual guide to **37 deep learning optimizers** — from plain SGD to 1-bit Adam. Each optimizer is a different strategy for the same heroic task: navigate a treacherous loss surface, avoid the traps (saddle points, sharp minima, vanishing gradients), and reach the bottom.

**[Live Demo →](https://ruiyli.github.io/Katabasis)**

---

## What's inside

Each optimizer has three layers of exploration:

| Tab | Content |
|-----|---------|
| 💡 Insight | Core idea, intuition, strengths and limitations |
| ∂ Math | Full update rules, hyperparameter table, step-by-step animation |
| ▶ Visualize | 3D loss surface trajectory + log-scale convergence chart, live hyperparameter sliders |

A **Compare** mode puts up to 8 optimizers on the same surface simultaneously so you can see their paths diverge from the same starting point.

---

## The 33 optimizers

| Category | Optimizers |
|----------|------------|
| Classic First-Order | SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adadelta, Adam, Nadam |
| Adam Family | AMSGrad, AdamW, RAdam, AdaFactor, Adamax, AdaBelief, Yogi, Cautious AdamW, AdEMAMix, Lookahead |
| Large-Batch / Distributed | LARS, LAMB, 1-bit Adam |
| LLM Era | Lion, Adan, SOAP, Muon, Prodigy, Schedule-Free, LOMO, CAME |
| Sign-Based | SignSGD / Signum |
| Second-Order | Sophia, AdaHessian, Newton's Method, K-FAC, Shampoo, L-BFGS, SAM |

---

## Loss surfaces

12 surfaces covering the full range of challenges an optimizer faces in practice:

- **Rosenbrock** — narrow curved valley
- **Himmelblau** — four equal-depth minima
- **Rastrigin** — highly multimodal
- **Saddle Escape** — tests escape from saddle points
- **Sharp vs Flat Minima** — where SAM finds its advantage
- **Double Well, Narrow Valley, Sparse Bowl, Multi-Scale Bowl** — designed to isolate specific optimizer behaviors

---

## Quick start

No build step. Clone and open directly in a browser:

```bash
git clone https://github.com/your-username/Katabasis.git
cd Katabasis/optimizer-zoo
open index.html        # macOS
# or: python -m http.server 8000
```

---

## Stack

Pure frontend, no framework:

- **Plotly.js** — 3D loss surface rendering
- **KaTeX** — math typesetting
- All optimizer algorithms hand-implemented in vanilla JS in `js/implementations.js`

---

## Background

Most people use Adam for years without being able to say clearly why it beats SGD, or why AdamW and Adam differ. This project makes those answers visible. Every optimizer here has not just its formula, but its actual trajectory on surfaces that expose its strengths and weaknesses.

Watch SGD oscillate in a narrow valley. Watch Momentum overshoot and recover. Watch SAM step past the sharp minimum and settle into the flat one. The loss curve is not just a number — it is a path.

---

## License

MIT
