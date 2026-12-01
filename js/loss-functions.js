/* ══════════════════════════════════════════════════════════════════════
   loss-functions.js — Loss surface definitions + analytic gradients
   ══════════════════════════════════════════════════════════════════════ */

const LOSS_FUNCTIONS = {
  rosenbrock: {
    name: 'Rosenbrock',
    description: 'f(x,y) = (1−x)² + 100(y−x²)² — narrow curved valley, global min at (1,1)',
    domain: { x: [-2, 2], y: [-1, 3] },
    minima: [{ x: 1, y: 1, label: 'min' }],
    start: { x: -1.2, y: 0.5 },
    f(x, y) { return (1 - x) ** 2 + 100 * (y - x * x) ** 2; },
    grad(x, y) {
      const gx = -2 * (1 - x) - 400 * x * (y - x * x);
      const gy = 200 * (y - x * x);
      return { gx, gy };
    }
  },
  beale: {
    name: 'Beale',
    description: 'f(x,y) = (1.5−x+xy)² + (2.25−x+xy²)² + (2.625−x+xy³)² — global min at (3,0.5)',
    domain: { x: [-4.5, 4.5], y: [-4.5, 4.5] },
    minima: [{ x: 3, y: 0.5, label: 'min' }],
    start: { x: -2, y: -2 },
    f(x, y) {
      const a = (1.5 - x + x * y) ** 2;
      const b = (2.25 - x + x * y * y) ** 2;
      const c = (2.625 - x + x * y * y * y) ** 2;
      return a + b + c;
    },
    grad(x, y) {
      const a = 1.5 - x + x * y;
      const b = 2.25 - x + x * y * y;
      const c = 2.625 - x + x * y * y * y;
      const gx = 2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y * y * y - 1);
      const gy = 2 * a * x + 2 * b * (2 * x * y) + 2 * c * (3 * x * y * y);
      return { gx, gy };
    }
  },
  saddle: {
    name: 'Saddle Point',
    description: 'f(x,y) = x² − y² — saddle at origin, illustrates escape from saddle points',
    domain: { x: [-2, 2], y: [-2, 2] },
    minima: [],
    start: { x: 0.1, y: 0.1 },
    f(x, y) { return x * x - y * y; },
    grad(x, y) { return { gx: 2 * x, gy: -2 * y }; }
  },
  quadratic: {
    name: 'Quadratic Bowl',
    description: 'f(x,y) = x² + 10y² — elongated bowl, classic ill-conditioned problem',
    domain: { x: [-3, 3], y: [-1.5, 1.5] },
    minima: [{ x: 0, y: 0, label: 'min' }],
    start: { x: 2.5, y: 1.2 },
    f(x, y) { return x * x + 10 * y * y; },
    grad(x, y) { return { gx: 2 * x, gy: 20 * y }; }
  },
  rastrigin: {
    name: 'Rastrigin',
    description: 'f(x,y) = 20 + x² + y² − 10(cos2πx + cos2πy) — highly multimodal',
    domain: { x: [-4, 4], y: [-4, 4] },
    minima: [{ x: 0, y: 0, label: 'global min' }],
    start: { x: 2.5, y: 2.5 },
    f(x, y) {
      return 20 + x * x + y * y - 10 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y));
    },
    grad(x, y) {
      const gx = 2 * x + 10 * 2 * Math.PI * Math.sin(2 * Math.PI * x);
      const gy = 2 * y + 10 * 2 * Math.PI * Math.sin(2 * Math.PI * y);
      return { gx, gy };
    }
  },
  himmelblau: {
    name: 'Himmelblau',
    description: 'f(x,y) = (x²+y−11)² + (x+y²−7)² — four equal local minima',
    domain: { x: [-5, 5], y: [-5, 5] },
    minima: [
      { x: 3, y: 2 }, { x: -2.805, y: 3.131 },
      { x: -3.779, y: -3.283 }, { x: 3.584, y: -1.848 }
    ],
    start: { x: -2, y: 3.5 },
    f(x, y) {
      return (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2;
    },
    grad(x, y) {
      const a = x * x + y - 11;
      const b = x + y * y - 7;
      const gx = 4 * x * a + 2 * b;
      const gy = 2 * a + 4 * y * b;
      return { gx, gy };
    }
  },
  // ── New surfaces for per-optimizer demos ───────────────────────────
  narrow_valley: {
    name: 'Narrow Valley',
    description: '0.02x² + 5y² — 1:250 elongation, reveals momentum/Nesterov advantage',
    domain: { x: [-4, 4], y: [-2, 2] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 3, y: 1.5 },
    f(x, y) { return 0.02 * x * x + 5 * y * y; },
    grad(x, y) { return { gx: 0.04 * x, gy: 10 * y }; }
  },
  sparse_bowl: {
    name: 'Sparse Bowl',
    description: '50x² + 0.5y² — huge asymmetry, AdaGrad/RMSProp shine on rare dimensions',
    domain: { x: [-1, 1], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 0.5, y: 2.5 },
    f(x, y) { return 50 * x * x + 0.5 * y * y; },
    grad(x, y) { return { gx: 100 * x, gy: y }; }
  },
  sharp_flat: {
    name: 'Sharp vs Flat Minima',
    description: 'Sharp min at x=−1.5, flat min at x=+1.5 — SAM finds the flat one',
    domain: { x: [-3, 3], y: [-2, 2] },
    minima: [{ x: -1.5, y: 0, label: 'sharp' }, { x: 1.5, y: 0, label: 'flat' }],
    start: { x: 0, y: 1 },
    f(x, y) {
      const sharp = -8 * Math.exp(-8 * ((x + 1.5) ** 2 + y * y));
      const flat  = -4 * Math.exp(-1.5 * ((x - 1.5) ** 2 + y * y));
      return sharp + flat + 8 + 0.5 * y * y;
    },
    grad(x, y) {
      const es = Math.exp(-8 * ((x+1.5)**2 + y*y));
      const ef = Math.exp(-1.5 * ((x-1.5)**2 + y*y));
      const gx = -8*es*(-16*(x+1.5)) - 4*ef*(-3*(x-1.5));
      const gy = -8*es*(-16*y) - 4*ef*(-3*y) + y;
      return { gx, gy };
    }
  },
  oscillating: {
    name: 'Oscillating Landscape',
    description: 'x²+y²+1.5sin(3x)cos(3y) — noisy gradients, AdaBelief/RMSProp advantage',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: -2.5 },
    f(x, y) { return x*x + y*y + 1.5*Math.sin(3*x)*Math.cos(3*y); },
    grad(x, y) {
      return {
        gx: 2*x + 4.5*Math.cos(3*x)*Math.cos(3*y),
        gy: 2*y - 4.5*Math.sin(3*x)*Math.sin(3*y)
      };
    }
  },
  sign_landscape: {
    name: 'Log-Sum Bowl',
    description: 'log(1+x²)+log(1+y²) — flat at edges, steep near 0; sign-based optimizers shine',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 2.5 },
    f(x, y) { return Math.log1p(x*x) + Math.log1p(y*y); },
    grad(x, y) { return { gx: 2*x/(1+x*x), gy: 2*y/(1+y*y) }; }
  },
  curved: {
    name: 'Curved Ravine',
    description: 'Rotating ellipse — high curvature in one direction, tests Hessian preconditioning',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 2.5 },
    f(x, y) {
      const u = 0.707*x + 0.707*y;
      const v = -0.707*x + 0.707*y;
      return 0.1*u*u + 5*v*v;
    },
    grad(x, y) {
      const u = 0.707*x + 0.707*y;
      const v = -0.707*x + 0.707*y;
      const gu = 0.2*u; const gv = 10*v;
      return { gx: 0.707*gu - 0.707*gv, gy: 0.707*gu + 0.707*gv };
    }
  },
  zig_zag: {
    name: 'Zig-Zag Valley',
    description: 'Alternating gradient directions — tests gradient-difference methods like Adan',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 2.5 },
    f(x, y) { return x*x + y*y + 2*Math.sin(2*x)*Math.sin(2*y); },
    grad(x, y) {
      return {
        gx: 2*x + 4*Math.cos(2*x)*Math.sin(2*y),
        gy: 2*y + 4*Math.sin(2*x)*Math.cos(2*y)
      };
    }
  },
  // ─── New diverse loss surfaces ─────────────────────────────────────
  well_conditioned: {
    name: 'Isotropic Bowl',
    description: 'f = x²+y² — perfect sphere, no ill-conditioning. SGD/Newton ideal reference.',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 2.0 },
    f(x, y) { return x*x + y*y; },
    grad(x, y) { return { gx: 2*x, gy: 2*y }; }
  },
  elongated_bowl: {
    name: 'Elongated Bowl (1:25)',
    description: 'f = x²/25 + y² — momentum accelerates on flat x, dampens on steep y.',
    domain: { x: [-5, 5], y: [-2, 2] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 4.0, y: 1.5 },
    f(x, y) { return x*x/25 + y*y; },
    grad(x, y) { return { gx: 2*x/25, gy: 2*y }; }
  },
  asymmetric_sparse: {
    name: 'Asymmetric Sparse Bowl',
    description: 'f = 0.01x² + y² — x is a rare feature (tiny gradient). AdaGrad adapts per-param.',
    domain: { x: [-10, 10], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 8.0, y: 2.5 },
    f(x, y) { return 0.01*x*x + y*y; },
    grad(x, y) { return { gx: 0.02*x, gy: 2*y }; }
  },
  noisy_bowl: {
    name: 'Noisy Bowl',
    description: 'f = x²+y² + 0.3·sin(8x)·sin(8y) — high-freq noise tests adaptive methods.',
    domain: { x: [-2.5, 2.5], y: [-2.5, 2.5] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.0, y: 2.0 },
    f(x, y) { return x*x + y*y + 0.3*Math.sin(8*x)*Math.sin(8*y); },
    grad(x, y) {
      return { gx: 2*x + 2.4*Math.cos(8*x)*Math.sin(8*y), gy: 2*y + 2.4*Math.sin(8*x)*Math.cos(8*y) };
    }
  },
  rosenbrock_easy: {
    name: 'Rosenbrock Valley',
    description: 'f = (1−x)²+10(y−x²)² — curved valley, global min at (1,1). Momentum+adaptive needed.',
    domain: { x: [-1.5, 1.5], y: [-0.5, 2.0] },
    minima: [{ x: 1, y: 1 }],
    start: { x: -1.0, y: 0.3 },
    f(x, y) { return (1-x)**2 + 10*(y - x*x)**2; },
    grad(x, y) { return { gx: -2*(1-x) - 40*x*(y - x*x), gy: 20*(y - x*x) }; }
  },
  weight_decay_bowl: {
    name: 'Regularized Landscape',
    description: 'f = 2x²+0.5y²+0.1(x²+y²) — task loss + L2. AdamW decouples the regularization.',
    domain: { x: [-3, 3], y: [-4, 4] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 3.5 },
    f(x, y) { return 2*x*x + 0.5*y*y + 0.1*(x*x+y*y); },
    grad(x, y) { return { gx: (4+0.2)*x, gy: (1+0.2)*y }; }
  },
  ragged_valley: {
    name: 'Ragged Valley',
    description: 'f = x²+4y²+0.8·sin(4x+2y) — gradient noisy early on, needs variance-aware warmup.',
    domain: { x: [-3, 3], y: [-2, 2] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 1.5 },
    f(x, y) { return x*x + 4*y*y + 0.8*Math.sin(4*x + 2*y); },
    grad(x, y) { const c = 0.8*Math.cos(4*x + 2*y); return { gx: 2*x + 4*c, gy: 8*y + 2*c }; }
  },
  saddle_escape: {
    name: 'Saddle Escape',
    description: 'f = x²−y²+0.2x⁴ — saddle at (0,0), tests escape via momentum/adaptive methods.',
    domain: { x: [-2, 2], y: [-2, 2] },
    minima: [],
    start: { x: 0.05, y: 0.05 },
    f(x, y) { return x*x - y*y + 0.2*x**4; },
    grad(x, y) { return { gx: 2*x + 0.8*x**3, gy: -2*y }; }
  },
  multi_scale: {
    name: 'Multi-Scale Bowl',
    description: 'f = 0.001x²+50y² — extreme 50000:1 conditioning. LARS/LAMB layer-wise scaling.',
    domain: { x: [-10, 10], y: [-1, 1] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 8.0, y: 0.8 },
    f(x, y) { return 0.001*x*x + 50*y*y; },
    grad(x, y) { return { gx: 0.002*x, gy: 100*y }; }
  },
  flat_sharp_v2: {
    name: 'Flat vs Sharp Minima',
    description: 'Two minima: sharp at x=−1.8, flat at x=+1.8. SAM finds flat.',
    domain: { x: [-3.5, 3.5], y: [-2, 2] },
    minima: [{ x: -1.8, y: 0, label: 'sharp' }, { x: 1.8, y: 0, label: 'flat' }],
    start: { x: 0.0, y: 1.5 },
    f(x, y) {
      const sharp = -6 * Math.exp(-12 * ((x+1.8)**2 + y*y));
      const flat  = -3 * Math.exp(-2 * ((x-1.8)**2 + y*y));
      return sharp + flat + 6 + 0.3*y*y + 0.05*x*x;
    },
    grad(x, y) {
      const es = Math.exp(-12 * ((x+1.8)**2 + y*y));
      const ef = Math.exp(-2 * ((x-1.8)**2 + y*y));
      return { gx: -6*es*(-24*(x+1.8)) - 3*ef*(-4*(x-1.8)) + 0.1*x, gy: -6*es*(-24*y) - 3*ef*(-4*y) + 0.6*y };
    }
  },
  spiral_valley: {
    name: 'Rotated Ravine',
    description: 'Ellipse at 45°, condition number 20. Sophia/AdaHessian curvature adaptation.',
    domain: { x: [-3, 3], y: [-3, 3] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: -2.5 },
    f(x, y) { const u = 0.707*x + 0.707*y, v = -0.707*x + 0.707*y; return u*u/20 + v*v; },
    grad(x, y) { const u = 0.707*x + 0.707*y, v = -0.707*x + 0.707*y; const gu=u/10, gv=2*v; return { gx: 0.707*gu - 0.707*gv, gy: 0.707*gu + 0.707*gv }; }
  },
  gradient_cliff: {
    name: 'Gradient Cliff',
    description: 'f = 3·log(1+x²)+y² — bursty gradients near x=0. Yogi/Lion stable.',
    domain: { x: [-3, 3], y: [-2.5, 2.5] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.5, y: 2.0 },
    f(x, y) { return Math.log1p(x*x)*3 + y*y; },
    grad(x, y) { return { gx: 6*x/(1+x*x), gy: 2*y }; }
  },
  // ─── Multi-valley landscapes ────────────────────────────────────────
  double_well: {
    name: 'Double Well',
    description: 'f = (x²−1)² + 0.5y² — two equal minima at (±1,0). Tests valley selection.',
    domain: { x: [-2.5, 2.5], y: [-2, 2] },
    minima: [{ x: -1, y: 0 }, { x: 1, y: 0 }],
    start: { x: 2.0, y: 1.5 },
    f(x, y) { return (x*x - 1)**2 + 0.5*y*y; },
    grad(x, y) { return { gx: 4*x*(x*x - 1), gy: y }; }
  },
  triple_well: {
    name: 'Triple Well',
    description: 'f = 0.1(x²−4)(x²−1) + 0.5 + y² — two minima at x≈±1.58, saddle at origin. Tests escaping shallow minima.',
    domain: { x: [-3, 3], y: [-2, 2] },
    minima: [{ x: -1.58, y: 0 }, { x: 1.58, y: 0 }],
    start: { x: 2.5, y: 1.5 },
    f(x, y) { return 0.1*(x*x - 4)*(x*x - 1) + 0.5 + y*y; },
    grad(x, y) { return { gx: 0.1*(4*x**3 - 10*x), gy: 2*y }; }
  },
  shifted_valleys: {
    name: 'Shifted Valleys',
    description: 'f = 0.1(x²−4)² + y² — two valleys at x=±2 with a ridge at x=0.',
    domain: { x: [-4, 4], y: [-2.5, 2.5] },
    minima: [{ x: 2, y: 0 }, { x: -2, y: 0 }],
    start: { x: 3.5, y: 2.0 },
    f(x, y) { return 0.1*(x*x - 4)**2 + y*y; },
    grad(x, y) { return { gx: 0.4*x*(x*x - 4), gy: 2*y }; }
  },
  ripple: {
    name: 'Ripple Surface',
    description: 'f = x²+y² + 2·cos(πx)·cos(πy) — wave-like ripples over a bowl. Tests noise resistance.',
    domain: { x: [-2.5, 2.5], y: [-2.5, 2.5] },
    minima: [{ x: 0, y: 0 }],
    start: { x: 2.0, y: 2.0 },
    f(x, y) { return x*x + y*y + 2*Math.cos(Math.PI*x)*Math.cos(Math.PI*y); },
    grad(x, y) {
      return {
        gx: 2*x - 2*Math.PI*Math.sin(Math.PI*x)*Math.cos(Math.PI*y),
        gy: 2*y - 2*Math.PI*Math.cos(Math.PI*x)*Math.sin(Math.PI*y)
      };
    }
  },
  bowl_with_pit: {
    name: 'Bowl with Side Pit',
    description: 'f = x²+y² + 3·exp(−2((x−1.5)²+y²)) — bowl with a local pit offset to the side.',
    domain: { x: [-2.5, 2.5], y: [-2.5, 2.5] },
    minima: [{ x: 0, y: 0, label: 'global' }, { x: 1.5, y: 0, label: 'local' }],
    start: { x: 2.0, y: 1.5 },
    f(x, y) {
      const pit = 3 * Math.exp(-2 * ((x-1.5)**2 + y*y));
      return x*x + y*y - pit + 1.1; // offset so minimum >= 0
    },
    grad(x, y) {
      const e = Math.exp(-2 * ((x-1.5)**2 + y*y));
      return {
        gx: 2*x + 12*(x-1.5)*e,
        gy: 2*y + 12*y*e
      };
    }
  }
};
