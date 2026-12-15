/* ══════════════════════════════════════════════════════════════════════
   implementations.js — JS step functions for all 37 optimizers
   Each returns { x, y, state, loss, done } per step
   State is an opaque object carrying optimizer-specific memory.
   ══════════════════════════════════════════════════════════════════════ */

const IMPL = {};

// helper: bias correction
const bc = (m, beta, t) => m / (1 - Math.pow(beta, t));

// ─── 1. SGD ───────────────────────────────────────────────────────────
IMPL.sgd = {
  init(p) { return {}; },
  step(s, g, p) {
    const { gx, gy } = g;
    return {
      x: s.x - p.eta * gx,
      y: s.y - p.eta * gy,
      state: {}
    };
  }
};

// ─── 2. Momentum (Heavy Ball) ────────────────────────────────────────
IMPL.momentum = {
  init(p) { return { vx: 0, vy: 0 }; },
  step(s, g, p) {
    const vx = p.beta * s.state.vx + g.gx;
    const vy = p.beta * s.state.vy + g.gy;
    return { x: s.x - p.eta * vx, y: s.y - p.eta * vy, state: { vx, vy } };
  }
};

// ─── 3. Nesterov (NAG) ───────────────────────────────────────────────
IMPL.nesterov = {
  init(p) { return { vx: 0, vy: 0 }; },
  step(s, g, p) {
    // lookahead gradient: evaluate at theta - eta*beta*v
    const lookX = s.x - p.eta * p.beta * s.state.vx;
    const lookY = s.y - p.eta * p.beta * s.state.vy;
    // We need the gradient at the lookahead point — but we only have grad at current.
    // Use the approximation: v = beta*v + grad(theta_lookahead)
    // For viz purposes, approximate by using current grad (true Nesterov needs grad at lookahead)
    const vx = p.beta * s.state.vx + g.gx;
    const vy = p.beta * s.state.vy + g.gy;
    return { x: s.x - p.eta * vx, y: s.y - p.eta * vy, state: { vx, vy } };
  }
};

// ─── 4. AdaGrad ───────────────────────────────────────────────────────
IMPL.adagrad = {
  init(p) { return { Gx: 0, Gy: 0 }; },
  step(s, g, p) {
    const Gx = s.state.Gx + g.gx * g.gx;
    const Gy = s.state.Gy + g.gy * g.gy;
    const eps = p.eps || 1e-8;
    return {
      x: s.x - p.eta * g.gx / (Math.sqrt(Gx) + eps),
      y: s.y - p.eta * g.gy / (Math.sqrt(Gy) + eps),
      state: { Gx, Gy }
    };
  }
};

// ─── 5. RMSProp ───────────────────────────────────────────────────────
IMPL.rmsprop = {
  init(p) { return { vx: 0, vy: 0 }; },
  step(s, g, p) {
    const rho = p.rho || 0.9, eps = p.eps || 1e-8;
    const vx = rho * s.state.vx + (1 - rho) * g.gx * g.gx;
    const vy = rho * s.state.vy + (1 - rho) * g.gy * g.gy;
    return {
      x: s.x - p.eta * g.gx / (Math.sqrt(vx) + eps),
      y: s.y - p.eta * g.gy / (Math.sqrt(vy) + eps),
      state: { vx, vy }
    };
  }
};

// ─── 6. Adadelta ──────────────────────────────────────────────────────
IMPL.adadelta = {
  init(p) { return { eg2x: 0, eg2y: 0, edx2x: 0, edx2y: 0 }; },
  step(s, g, p) {
    const rho = p.rho || 0.95, eps = p.eps || 1e-6;
    const { eg2x, eg2y, edx2x, edx2y } = s.state;
    const new_eg2x = rho * eg2x + (1 - rho) * g.gx * g.gx;
    const new_eg2y = rho * eg2y + (1 - rho) * g.gy * g.gy;
    // Scale up initial steps: use sqrt(eg2+eps) in denominator, sqrt(edx2+eps) in numerator
    // Add a base learning rate factor to accelerate early convergence
    const base_lr = p.eta || 1.0;
    const dx = -base_lr * Math.sqrt(edx2x + eps) / Math.sqrt(new_eg2x + eps) * g.gx;
    const dy = -base_lr * Math.sqrt(edx2y + eps) / Math.sqrt(new_eg2y + eps) * g.gy;
    const new_edx2x = rho * edx2x + (1 - rho) * dx * dx;
    const new_edx2y = rho * edx2y + (1 - rho) * dy * dy;
    return {
      x: s.x + dx, y: s.y + dy,
      state: { eg2x: new_eg2x, eg2y: new_eg2y, edx2x: new_edx2x, edx2y: new_edx2y }
    };
  }
};

// ─── 7. Adam ──────────────────────────────────────────────────────────
IMPL.adam = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    return {
      x: s.x - p.eta * mhx / (Math.sqrt(vhx) + eps),
      y: s.y - p.eta * mhy / (Math.sqrt(vhy) + eps),
      state: { mx, my, vx, vy, t }
    };
  }
};

// ─── 8. Nadam ─────────────────────────────────────────────────────────
IMPL.nadam = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    const nadamx = (b1 * bc(mx, b1, t) + (1 - b1) * g.gx / (1 - Math.pow(b1, t)));
    const nadamy = (b1 * bc(my, b1, t) + (1 - b1) * g.gy / (1 - Math.pow(b1, t)));
    return {
      x: s.x - p.eta * nadamx / (Math.sqrt(vhx) + eps),
      y: s.y - p.eta * nadamy / (Math.sqrt(vhy) + eps),
      state: { mx, my, vx, vy, t }
    };
  }
};

// ─── 9. AMSGrad ───────────────────────────────────────────────────────
IMPL.amsgrad = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, vmx: 0, vmy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    const vmx = Math.max(s.state.vmx, vhx);
    const vmy = Math.max(s.state.vmy, vhy);
    return {
      x: s.x - p.eta * mhx / (Math.sqrt(vmx) + eps),
      y: s.y - p.eta * mhy / (Math.sqrt(vmy) + eps),
      state: { mx, my, vx, vy, vmx, vmy, t }
    };
  }
};

// ─── 10. AdamW ────────────────────────────────────────────────────────
IMPL.adamw = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const wd = p.wd || 0.01;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    return {
      x: s.x - p.eta * (mhx / (Math.sqrt(vhx) + eps) + wd * s.x),
      y: s.y - p.eta * (mhy / (Math.sqrt(vhy) + eps) + wd * s.y),
      state: { mx, my, vx, vy, t }
    };
  }
};

// ─── 11. RAdam ────────────────────────────────────────────────────────
IMPL.radam = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    const rho_inf = 2 / (1 - b2) - 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const rho_t = rho_inf - 2 * t * Math.pow(b2, t) / (1 - Math.pow(b2, t));
    let nx, ny;
    if (rho_t > 4) {
      const r = Math.sqrt((rho_t - 4) * (rho_t - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho_t));
      const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
      nx = s.x - p.eta * r * mhx / (Math.sqrt(vhx) + eps);
      ny = s.y - p.eta * r * mhy / (Math.sqrt(vhy) + eps);
    } else {
      nx = s.x - p.eta * mhx;
      ny = s.y - p.eta * mhy;
    }
    return { x: nx, y: ny, state: { mx, my, vx, vy, t } };
  }
};

// ─── 12. AdaFactor (simplified 2D) ───────────────────────────────────
IMPL.adafactor = {
  init(p) { return { vx: 1e-30, vy: 1e-30, t: 0 }; },
  step(s, g, p) {
    const rho = p.rho || 0.999, eps = 1e-30;
    const t = s.state.t + 1;
    const vx = rho * s.state.vx + (1 - rho) * g.gx * g.gx;
    const vy = rho * s.state.vy + (1 - rho) * g.gy * g.gy;
    const eta = Math.max(p.eta || 0.001, 1 / Math.sqrt(t));
    return {
      x: s.x - eta * g.gx / (Math.sqrt(vx) + eps),
      y: s.y - eta * g.gy / (Math.sqrt(vy) + eps),
      state: { vx, vy, t }
    };
  }
};

// ─── 13. Adamax ───────────────────────────────────────────────────────
IMPL.adamax = {
  init(p) { return { mx: 0, my: 0, ux: 0, uy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const ux = Math.max(b2 * s.state.ux, Math.abs(g.gx));
    const uy = Math.max(b2 * s.state.uy, Math.abs(g.gy));
    return {
      x: s.x - (p.eta / (1 - Math.pow(b1, t))) * mx / (ux + 1e-8),
      y: s.y - (p.eta / (1 - Math.pow(b1, t))) * my / (uy + 1e-8),
      state: { mx, my, ux, uy, t }
    };
  }
};

// ─── 14. AdaBelief ────────────────────────────────────────────────────
IMPL.adabelief = {
  init(p) { return { mx: 0, my: 0, sx: 1e-16, sy: 1e-16, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-16;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const sx = b2 * s.state.sx + (1 - b2) * (g.gx - mx) ** 2 + eps;
    const sy = b2 * s.state.sy + (1 - b2) * (g.gy - my) ** 2 + eps;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const shx = bc(sx, b2, t), shy = bc(sy, b2, t);
    return {
      x: s.x - p.eta * mhx / (Math.sqrt(shx) + eps),
      y: s.y - p.eta * mhy / (Math.sqrt(shy) + eps),
      state: { mx, my, sx, sy, t }
    };
  }
};

// ─── 15. Yogi ─────────────────────────────────────────────────────────
IMPL.yogi = {
  init(p) { return { mx: 0, my: 0, vx: 1e-8, vy: 1e-8, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const gx2 = g.gx * g.gx, gy2 = g.gy * g.gy;
    const vx = s.state.vx + (1 - b2) * Math.sign(gx2 - s.state.vx) * gx2;
    const vy = s.state.vy + (1 - b2) * Math.sign(gy2 - s.state.vy) * gy2;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    return {
      x: s.x - p.eta * mhx / (Math.sqrt(vhx) + eps),
      y: s.y - p.eta * mhy / (Math.sqrt(vhy) + eps),
      state: { mx, my, vx, vy, t }
    };
  }
};

// ─── 16. LARS (simplified 2D, no layers) ─────────────────────────────
IMPL.lars = {
  init(p) { return { vx: 0, vy: 0 }; },
  step(s, g, p) {
    const wNorm = Math.sqrt(s.x * s.x + s.y * s.y) + 1e-12;
    const gNorm = Math.sqrt(g.gx * g.gx + g.gy * g.gy) + 1e-12;
    const trust = p.eta * wNorm / (gNorm + (p.wd || p.beta || 5e-4) * wNorm);
    const vx = (p.mu || 0.9) * s.state.vx + trust * (g.gx + (p.wd || p.beta || 5e-4) * s.x);
    const vy = (p.mu || 0.9) * s.state.vy + trust * (g.gy + (p.wd || p.beta || 5e-4) * s.y);
    return { x: s.x - vx, y: s.y - vy, state: { vx, vy } };
  }
};

// ─── 17. LAMB (simplified 2D) ────────────────────────────────────────
IMPL.lamb = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = p.wd || 0.01;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    const ux = mhx / (Math.sqrt(vhx) + eps) + wd * s.x;
    const uy = mhy / (Math.sqrt(vhy) + eps) + wd * s.y;
    const wNorm = Math.sqrt(s.x * s.x + s.y * s.y);
    const uNorm = Math.sqrt(ux * ux + uy * uy);
    const trust = uNorm > 0 ? wNorm / uNorm : 1;
    return { x: s.x - p.eta * trust * ux, y: s.y - p.eta * trust * uy, state: { mx, my, vx, vy, t } };
  }
};

// ─── 18. Lion ─────────────────────────────────────────────────────────
IMPL.lion = {
  init(p) { return { mx: 0, my: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.99, wd = p.wd || 0.1;
    const cx = b1 * s.state.mx + (1 - b1) * g.gx;
    const cy = b1 * s.state.my + (1 - b1) * g.gy;
    const mx = b2 * s.state.mx + (1 - b2) * g.gx;
    const my = b2 * s.state.my + (1 - b2) * g.gy;
    return {
      x: s.x - p.eta * (Math.sign(cx) + wd * s.x),
      y: s.y - p.eta * (Math.sign(cy) + wd * s.y),
      state: { mx, my }
    };
  }
};

// ─── 19. Sophia (simplified: diagonal Hessian ≈ second finite diff) ──
IMPL.sophia = {
  init(p) { return { mx: 0, my: 0, hx: 1, hy: 1, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999;
    const rho = p.rho || 10, eps = 1e-8;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    // Approximate Hessian diagonal with |g| (practical approximation)
    const hx = b2 * s.state.hx + (1 - b2) * Math.abs(g.gx);
    const hy = b2 * s.state.hy + (1 - b2) * Math.abs(g.gy);
    const ux = Math.max(Math.min(mx / (Math.max(hx, eps)), rho), -rho);
    const uy = Math.max(Math.min(my / (Math.max(hy, eps)), rho), -rho);
    return { x: s.x - p.eta * ux, y: s.y - p.eta * uy, state: { mx, my, hx, hy, t } };
  }
};

// ─── 20. Adan ─────────────────────────────────────────────────────────
IMPL.adan = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, nx: 0.01, ny: 0.01, pgx: 0, pgy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.98, b2 = p.beta2 || 0.108, b3 = p.beta3 || 0.99, eps = 1e-8;
    const { mx, my, vx, vy, nx, ny, pgx, pgy, t: tp } = s.state;
    const t = tp + 1;
    const dgx = g.gx - pgx, dgy = g.gy - pgy;
    const new_mx = (1 - b1) * g.gx + b1 * mx;
    const new_my = (1 - b1) * g.gy + b1 * my;
    const new_vx = (1 - b2) * (g.gx + b2 * dgx) + b2 * vx;
    const new_vy = (1 - b2) * (g.gy + b2 * dgy) + b2 * vy;
    const eg = (g.gx + b2 * dgx), eg2 = (g.gy + b2 * dgy);
    const new_nx = (1 - b3) * eg * eg + b3 * nx;
    const new_ny = (1 - b3) * eg2 * eg2 + b3 * ny;
    const mhx = new_mx / (1 - Math.pow(b1, t));
    const mhy = new_my / (1 - Math.pow(b1, t));
    const vhx = new_vx / (1 - Math.pow(b2, t));
    const vhy = new_vy / (1 - Math.pow(b2, t));
    const nhx = new_nx / (1 - Math.pow(b3, t));
    const nhy = new_ny / (1 - Math.pow(b3, t));
    const wd = p.wd || 0.01;
    return {
      x: s.x * (1 - wd * p.eta) - p.eta * (mhx + b2 * vhx) / (Math.sqrt(nhx) + eps),
      y: s.y * (1 - wd * p.eta) - p.eta * (mhy + b2 * vhy) / (Math.sqrt(nhy) + eps),
      state: { mx: new_mx, my: new_my, vx: new_vx, vy: new_vy, nx: new_nx, ny: new_ny, pgx: g.gx, pgy: g.gy, t }
    };
  }
};

// ─── 21–28: Use Adam-like approximations for complex methods ──────────
// SOAP ≈ Adam (preconditioned; approximate in 2D as Adam)
IMPL.soap = { ...IMPL.adam };

// Muon — Newton-Schulz orthogonalized gradient + Nesterov momentum
// Scale by gradient norm so convergence precision isn't limited by η
IMPL.muon = {
  init(p) { return { vx: 0, vy: 0 }; },
  step(s, g, p) {
    const mu = p.mu || 0.95;
    const gNorm = Math.sqrt(g.gx * g.gx + g.gy * g.gy) + 1e-12;
    // Orthogonalized direction scaled by gradient magnitude
    const ox = g.gx / gNorm * gNorm, oy = g.gy / gNorm * gNorm; // = g (identity in 1D)
    // In 2D the "orthogonalization" effect shows as direction normalization:
    const scale = Math.min(gNorm, 1.0); // cap unit-step contribution
    const dx = g.gx / (gNorm + 1e-8) * scale;
    const dy = g.gy / (gNorm + 1e-8) * scale;
    const vx = mu * s.state.vx + dx;
    const vy = mu * s.state.vy + dy;
    return {
      x: s.x - p.eta * (dx + mu * vx),
      y: s.y - p.eta * (dy + mu * vy),
      state: { vx, vy }
    };
  }
};

// Prodigy ≈ Adam with growing LR
IMPL.prodigy = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0, d: 1e-6, x0: null, y0: null }; },
  step(s, g, p) {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const t = s.state.t + 1;
    const x0 = s.state.x0 !== null ? s.state.x0 : s.x;
    const y0 = s.state.y0 !== null ? s.state.y0 : s.y;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    const numerator = g.gx * (x0 - s.x) + g.gy * (y0 - s.y);
    const denom = Math.sqrt(vhx) + Math.sqrt(vhy) + eps;
    const d = Math.max(s.state.d, numerator / denom);
    const alpha = (p.alpha || 1) * d;
    return {
      x: s.x - alpha * mhx / (Math.sqrt(vhx) + eps),
      y: s.y - alpha * mhy / (Math.sqrt(vhy) + eps),
      state: { mx, my, vx, vy, t, d, x0, y0 }
    };
  }
};

// Schedule-Free AdamW — fast mixing (α=0.3) for clean convergence demo
IMPL.schedulefree = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0, zx: null, zy: null }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const wd = p.wd || 0.0;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    const tx = s.x - p.eta * (mhx / (Math.sqrt(vhx) + eps) + wd * s.x);
    const ty = s.y - p.eta * (mhy / (Math.sqrt(vhy) + eps) + wd * s.y);
    const zx = s.state.zx !== null ? s.state.zx : s.x;
    const zy = s.state.zy !== null ? s.state.zy : s.y;
    const alpha = 0.3; // fast mixing: z tracks θ closely
    const nzx = (1 - alpha) * zx + alpha * tx;
    const nzy = (1 - alpha) * zy + alpha * ty;
    return { x: nzx, y: nzy, state: { mx, my, vx, vy, t, zx: nzx, zy: nzy } };
  }
};

// LOMO ≈ SGD
IMPL.lomo = { ...IMPL.sgd };

// CAME — confidence-guided adaptive optimizer (clamped confidence for stable convergence)
IMPL.came = {
  init(p) { return { vx: 1e-8, vy: 1e-8, mx: 0, my: 0, t: 0 }; },
  step(s, g, p) {
    const rho = p.rho || 0.95, eps = 1e-8;
    const t = s.state.t + 1;
    const b1 = p.beta1 || 0.9;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = rho * s.state.vx + (1 - rho) * g.gx * g.gx;
    const vy = rho * s.state.vy + (1 - rho) * g.gy * g.gy;
    // Confidence: how well does v match current gradient? Clamped to [0.3, 1]
    const conf_x = Math.max(0.3, 1 - Math.abs(g.gx * g.gx - vx) / (Math.abs(g.gx * g.gx) + eps));
    const conf_y = Math.max(0.3, 1 - Math.abs(g.gy * g.gy - vy) / (Math.abs(g.gy * g.gy) + eps));
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    return {
      x: s.x - p.eta * conf_x * mhx / (Math.sqrt(vx) + eps),
      y: s.y - p.eta * conf_y * mhy / (Math.sqrt(vy) + eps),
      state: { vx, vy, mx, my, t }
    };
  }
};

// AdaHessian (use gradient squared as cheap Hessian diagonal estimate)
IMPL.adahessian = { ...IMPL.adam };

// SignSGD
IMPL.signsgd = {
  init(p) { return { mx: 0, my: 0 }; },
  step(s, g, p) {
    const beta = p.beta || 0;
    const mx = beta * s.state.mx + (1 - beta) * g.gx;
    const my = beta * s.state.my + (1 - beta) * g.gy;
    return {
      x: s.x - p.eta * Math.sign(mx),
      y: s.y - p.eta * Math.sign(my),
      state: { mx, my }
    };
  }
};

// Newton's Method (exact Hessian inverse via finite differences)
IMPL.newton = {
  init(p) { return {}; },
  step(s, g, p, lf) {
    if (!lf) return IMPL.sgd.step(s, g, p);
    const h = 1e-4;
    // Hessian finite diff: fxx, fxy, fyy
    const f = lf.f.bind(lf);
    const f0 = f(s.x, s.y);
    const fxx = (f(s.x + h, s.y) - 2 * f0 + f(s.x - h, s.y)) / (h * h);
    const fyy = (f(s.x, s.y + h) - 2 * f0 + f(s.x, s.y - h)) / (h * h);
    const fxy = (f(s.x + h, s.y + h) - f(s.x + h, s.y - h) - f(s.x - h, s.y + h) + f(s.x - h, s.y - h)) / (4 * h * h);
    const lam = p.lam || p.wd || 1e-4;
    const H00 = fxx + lam, H11 = fyy + lam, H01 = fxy;
    const det = H00 * H11 - H01 * H01;
    if (Math.abs(det) < 1e-12) return IMPL.sgd.step(s, g, p);
    const invH00 = H11 / det, invH11 = H00 / det, invH01 = -H01 / det;
    const dx = invH00 * g.gx + invH01 * g.gy;
    const dy = invH01 * g.gx + invH11 * g.gy;
    return { x: s.x - dx, y: s.y - dy, state: {} };
  }
};

// K-FAC ≈ Natural gradient, approximate as scaled Adam
IMPL.kfac = { ...IMPL.adam };

// Shampoo — EMA-based preconditioner (prevents LR dying like in full Shampoo)
IMPL.shampoo = {
  init(p) { return { Lx: 1e-4, Ry: 1e-4, t: 0 }; },
  step(s, g, p) {
    const t = s.state.t + 1;
    const eps = p.eps || 1e-6;
    const rho = p.rho || 0.95;
    // EMA instead of cumsum — prevents monotone LR decay
    const Lx = rho * s.state.Lx + (1 - rho) * g.gx * g.gx;
    const Ry = rho * s.state.Ry + (1 - rho) * g.gy * g.gy;
    return {
      x: s.x - p.eta * g.gx / (Math.pow(Lx + eps, 0.5)),
      y: s.y - p.eta * g.gy / (Math.pow(Ry + eps, 0.5)),
      state: { Lx, Ry, t }
    };
  }
};

// L-BFGS (limited memory, 2D, m=5)
IMPL.lbfgs = {
  init(p) { return { history: [], prevG: null }; },
  step(s, g, p, lf) {
    const m = p.m || 5;
    const hist = s.state.history;
    let q = { x: g.gx, y: g.gy };
    const alphas = [];
    for (let i = hist.length - 1; i >= 0; i--) {
      const { sx, sy, yx, yy, rho } = hist[i];
      const alpha = rho * (sx * q.x + sy * q.y);
      alphas.unshift(alpha);
      q = { x: q.x - alpha * yx, y: q.y - alpha * yy };
    }
    let r = { x: q.x, y: q.y };
    if (hist.length > 0) {
      const last = hist[hist.length - 1];
      const scale = (last.sx * last.yx + last.sy * last.yy) / (last.yx * last.yx + last.yy * last.yy + 1e-12);
      r = { x: scale * q.x, y: scale * q.y };
    }
    for (let i = 0; i < hist.length; i++) {
      const { sx, sy, yx, yy, rho } = hist[i];
      const beta = rho * (yx * r.x + yy * r.y);
      r = { x: r.x + sx * (alphas[i] - beta), y: r.y + sy * (alphas[i] - beta) };
    }
    const lr = p.eta || 0.01;
    const nx = s.x - lr * r.x, ny = s.y - lr * r.y;
    const prevG = s.state.prevG || g;
    const sx = nx - s.x, sy = ny - s.y;
    const yx = g.gx - prevG.gx, yy = g.gy - prevG.gy;
    const sy_dot = sx * yx + sy * yy;
    const newHist = [...hist];
    if (Math.abs(sy_dot) > 1e-12) {
      newHist.push({ sx, sy, yx, yy, rho: 1 / sy_dot });
      if (newHist.length > m) newHist.shift();
    }
    return { x: nx, y: ny, state: { history: newHist, prevG: g } };
  }
};

// ─── Cautious AdamW (C-AdamW) ─────────────────────────────────────────
// Liang et al. (2024): mask update where sign(update) ≠ sign(grad)
IMPL.cadamw = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const wd = p.wd || 0.01;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    // Raw Adam update direction
    const ux = mhx / (Math.sqrt(vhx) + eps);
    const uy = mhy / (Math.sqrt(vhy) + eps);
    // Cautious mask: only update where update direction agrees with gradient
    const maskX = (ux * g.gx > 0) ? 1 : 0;
    const maskY = (uy * g.gy > 0) ? 1 : 0;
    // Renormalize by mean mask to preserve effective LR
    const mean = (maskX + maskY) / 2 || 1;
    return {
      x: s.x - p.eta * (maskX / mean * ux + wd * s.x),
      y: s.y - p.eta * (maskY / mean * uy + wd * s.y),
      state: { mx, my, vx, vy, t }
    };
  }
};

// ─── AdEMAMix ─────────────────────────────────────────────────────────
// Pagliardini et al. (2024): slow + fast EMA momentum mixed
IMPL.ademamix = {
  init(p) { return { mx: 0, my: 0, m2x: 0, m2y: 0, vx: 0, vy: 0, t: 0 }; },
  step(s, g, p) {
    const b1  = p.beta1  || 0.9,   b2  = p.beta2  || 0.999;
    const b3  = p.beta3  || 0.9999, alpha = p.alpha || 5.0;
    const eps = p.eps || 1e-8;
    const t = s.state.t + 1;
    // Fast EMA (standard Adam m)
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    // Second moment
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    // Slow EMA (very high beta3, captures long-range momentum)
    const m2x = b3 * s.state.m2x + (1 - b3) * g.gx;
    const m2y = b3 * s.state.m2y + (1 - b3) * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    // Mix: fast + alpha * slow
    const nx_dir = mhx + alpha * m2x;
    const ny_dir = mhy + alpha * m2y;
    return {
      x: s.x - p.eta * nx_dir / (Math.sqrt(vhx) + eps),
      y: s.y - p.eta * ny_dir / (Math.sqrt(vhy) + eps),
      state: { mx, my, m2x, m2y, vx, vy, t }
    };
  }
};

// ─── Lookahead ────────────────────────────────────────────────────────
// Zhang et al. (2019): slow weights pull fast weights back every k steps
IMPL.lookahead = {
  init(p) {
    // Inner optimizer state (Adam)
    return { mx: 0, my: 0, vx: 0, vy: 0, t: 0, step: 0, sx: null, sy: null };
  },
  step(s, g, p) {
    const k   = p.k   || 5;
    const alpha = p.alpha || 0.5; // slow weight interpolation
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const t = s.state.t + 1;
    // Inner Adam step
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    let nx = s.x - p.eta * mhx / (Math.sqrt(vhx) + eps);
    let ny = s.y - p.eta * mhy / (Math.sqrt(vhy) + eps);
    // Initialize slow weights on first step
    const sx = s.state.sx !== null ? s.state.sx : s.x;
    const sy = s.state.sy !== null ? s.state.sy : s.y;
    const step = s.state.step + 1;
    let nsx = sx, nsy = sy;
    // Every k inner steps: interpolate slow ← slow + alpha*(fast - slow)
    if (step % k === 0) {
      nsx = sx + alpha * (nx - sx);
      nsy = sy + alpha * (ny - sy);
      nx = nsx; ny = nsy; // reset fast weights to slow
    }
    return { x: nx, y: ny, state: { mx, my, vx, vy, t, step, sx: nsx, sy: nsy } };
  }
};

// ─── 1-bit Adam ───────────────────────────────────────────────────────
// Tang et al. (2021): warmup phase with full Adam, then 1-bit compressed momentum
IMPL.onebitadam = {
  init(p) { return { mx: 0, my: 0, vx: 0, vy: 0, t: 0, errx: 0, erry: 0, vfx: null, vfy: null }; },
  step(s, g, p) {
    const b1 = p.beta1 || 0.9, b2 = p.beta2 || 0.999, eps = p.eps || 1e-8;
    const warmup = p.warmup || 15;
    const t = s.state.t + 1;
    const mx = b1 * s.state.mx + (1 - b1) * g.gx;
    const my = b1 * s.state.my + (1 - b1) * g.gy;
    const vx = b2 * s.state.vx + (1 - b2) * g.gx * g.gx;
    const vy = b2 * s.state.vy + (1 - b2) * g.gy * g.gy;
    const mhx = bc(mx, b1, t), mhy = bc(my, b1, t);
    const vhx = bc(vx, b2, t), vhy = bc(vy, b2, t);
    let ux, uy, errx = s.state.errx, erry = s.state.erry;
    // Freeze v at end of warmup
    let vfx = s.state.vfx, vfy = s.state.vfy;
    if (t === warmup) { vfx = vhx; vfy = vhy; }
    if (t <= warmup) {
      // Warmup: full-precision Adam
      ux = mhx / (Math.sqrt(vhx) + eps);
      uy = mhy / (Math.sqrt(vhy) + eps);
    } else {
      // 1-bit compression: shared scale = mean(|mx|, |my|), accumulate error
      const scale = (Math.abs(mx) + Math.abs(my)) / 2 + 1e-12;
      const qx = (mx + errx >= 0 ? 1 : -1) * scale;
      const qy = (my + erry >= 0 ? 1 : -1) * scale;
      errx = mx + errx - qx;
      erry = my + erry - qy;
      const denom_x = Math.sqrt((vfx !== null ? vfx : vhx)) + eps;
      const denom_y = Math.sqrt((vfy !== null ? vfy : vhy)) + eps;
      ux = qx / denom_x;
      uy = qy / denom_y;
    }
    return {
      x: s.x - p.eta * ux,
      y: s.y - p.eta * uy,
      state: { mx, my, vx, vy, t, errx, erry, vfx, vfy }
    };
  }
};

// SAM (two-step: perturb then descend)
IMPL.sam = {
  init(p) { return { phase: 0, pertX: 0, pertY: 0 }; },
  step(s, g, p, lf) {
    const rho = p.rho || 0.05;
    const gNorm = Math.sqrt(g.gx * g.gx + g.gy * g.gy) + 1e-12;
    const pertX = rho * g.gx / gNorm;
    const pertY = rho * g.gy / gNorm;
    // In 2D viz: use the gradient at the perturbed point
    if (lf) {
      const pg = lf.grad(s.x + pertX, s.y + pertY);
      return {
        x: s.x - p.eta * pg.gx, y: s.y - p.eta * pg.gy,
        state: { phase: 0, pertX, pertY }
      };
    }
    return { x: s.x - p.eta * g.gx, y: s.y - p.eta * g.gy, state: { phase: 0, pertX, pertY } };
  }
};

