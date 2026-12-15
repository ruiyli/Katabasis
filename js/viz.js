/* ══════════════════════════════════════════════════════════════════════
   viz.js — Plotly 3D loss surface visualization + trajectory animation
   ══════════════════════════════════════════════════════════════════════ */

/* ── Helper: build Plotly surface data ─────────────────────────────── */
function buildSurfaceData(lf, N = 80) {
  const { x: [xmin, xmax], y: [ymin, ymax] } = lf.domain;
  const x = [], y = [];
  for (let i = 0; i < N; i++) {
    x.push(xmin + (i / (N - 1)) * (xmax - xmin));
    y.push(ymin + (i / (N - 1)) * (ymax - ymin));
  }
  const Z = [];
  for (let j = 0; j < N; j++) {
    const row = [];
    for (let i = 0; i < N; i++) {
      row.push(Math.log1p(Math.abs(lf.f(x[i], y[j]))));
    }
    Z.push(row);
  }
  return { x, y, Z };
}

/* ── Helper: trajectory as 3D scatter+line ──────────────────────────── */
function trajTo3D(traj, lf, n, color) {
  const pts = traj.slice(0, n);
  return {
    x: pts.map(p => p.x),
    y: pts.map(p => p.y),
    z: pts.map(p => Math.log1p(Math.abs(lf.f(p.x, p.y)))),
    mode: 'lines+markers',
    line: { color: color, width: 3 },
    marker: { size: 3, color: color },
    type: 'scatter3d',
    showlegend: false,
    hoverinfo: 'skip',
  };
}

/* ══════════════════════════════════════════════════════════════════════
   OptimizerViz3D — single optimizer on a 3D loss surface
   ══════════════════════════════════════════════════════════════════════ */
class OptimizerViz3D {
  constructor(container, lossKey, optimizerId, hyperparams) {
    this.container = container;
    this.lossKey = lossKey;
    this.optimizerId = optimizerId;
    this.hyperparams = hyperparams;
    this.trajectory = [];
    this.animId = null;
    this.playing = false;
    this.step = 0;
    this.maxSteps = 200;
    this.animSpeed = 2;
    this.startX = null;
    this.startY = null;
    this.color = '#2563eb';
  }

  getLoss() { return LOSS_FUNCTIONS[this.lossKey]; }
  getImpl() {
    const opt = OPTIMIZERS.find(o => o.id === this.optimizerId);
    return opt ? IMPL[opt.impl] || IMPL.adam : IMPL.adam;
  }

  computeTrajectory(startX, startY) {
    const lf = this.getLoss();
    const impl = this.getImpl();
    const p = this.hyperparams;
    let state = { x: startX, y: startY, state: impl.init(p) };
    const traj = [{ x: startX, y: startY }];
    const GMAX = 8; // gradient clipping for smoother visualization
    // Compute theoretical minimum for early-stop condition
    const minLoss = lf.minima.length > 0
      ? Math.min(...lf.minima.map(m => lf.f(m.x, m.y)))
      : 0;
    for (let i = 0; i < this.maxSteps; i++) {
      const g = lf.grad(state.x, state.y);
      // Clip gradient for visual smoothness
      const gNorm = Math.sqrt(g.gx * g.gx + g.gy * g.gy) + 1e-12;
      if (gNorm > GMAX) { g.gx = g.gx / gNorm * GMAX; g.gy = g.gy / gNorm * GMAX; }
      const result = impl.step({ x: state.x, y: state.y, state: state.state }, g, p, lf);
      const { x: [xmin, xmax], y: [ymin, ymax] } = lf.domain;
      const nx = Math.max(xmin, Math.min(xmax, result.x));
      const ny = Math.max(ymin, Math.min(ymax, result.y));
      state = { x: nx, y: ny, state: result.state || {} };
      traj.push({ x: nx, y: ny });
      const loss = lf.f(nx, ny);
      if (!isFinite(loss)) break;
      // Stop when within 1e-6 of the theoretical minimum
      if (Math.abs(loss - minLoss) < 1e-6) break;
    }
    return traj;
  }

  reset(startX, startY) {
    this.stop();
    const lf = this.getLoss();
    this.startX = startX !== undefined ? startX : lf.start.x;
    this.startY = startY !== undefined ? startY : lf.start.y;
    this.trajectory = this.computeTrajectory(this.startX, this.startY);
    this.step = 0;
    this.plot();
    this.onStep && this.onStep(0, this.trajectory);
  }

  plot() {
    const lf = this.getLoss();
    const { x, y, Z } = buildSurfaceData(lf);
    const n = Math.min(this.step + 1, this.trajectory.length);
    const trajData = trajTo3D(this.trajectory, lf, n, this.color);

    // Mark minimum
    const minData = lf.minima.length > 0 ? {
      x: lf.minima.map(m => m.x),
      y: lf.minima.map(m => m.y),
      z: lf.minima.map(m => Math.log1p(Math.abs(lf.f(m.x, m.y)))),
      mode: 'markers',
      marker: { size: 8, color: '#d97706', symbol: 'star' },
      type: 'scatter3d',
      showlegend: false,
      hoverinfo: 'skip',
    } : null;

    const data = [
      {
        type: 'surface',
        x: x, y: y, z: Z,
        colorscale: 'Viridis',
        showscale: false,
        opacity: 0.85,
        contours: {
          z: { show: true, usecolormap: true, highlightcolor: '#ff6f00', project: { z: true } }
        },
        hoverinfo: 'skip',
      },
      trajData,
    ];
    if (minData) data.push(minData);

    const layout = {
      scene: {
        xaxis: { title: 'x', gridcolor: '#e0e0e0', backgroundcolor: '#fff' },
        yaxis: { title: 'y', gridcolor: '#e0e0e0', backgroundcolor: '#fff' },
        zaxis: { title: 'log(1+|f|)', gridcolor: '#e0e0e0', backgroundcolor: '#fff' },
        camera: { eye: { x: 1.6, y: -1.6, z: 0.9 } },
        aspectratio: { x: 1, y: 1, z: 0.6 },
      },
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      showlegend: false,
    };

    Plotly.react(this.container, data, layout, {
      displayModeBar: false, responsive: true,
    });
  }

  updatePlot() {
    // Only update trajectory trace, not the surface (faster)
    const lf = this.getLoss();
    const n = Math.min(this.step + 1, this.trajectory.length);
    const pts = this.trajectory.slice(0, n);
    const xs = pts.map(p => p.x);
    const ys = pts.map(p => p.y);
    const zs = pts.map(p => Math.log1p(Math.abs(lf.f(p.x, p.y))));
    Plotly.restyle(this.container, { x: [xs], y: [ys], z: [zs] }, [1]);
  }

  play() {
    if (this.playing) return;
    this.playing = true;
    const animate = () => {
      if (!this.playing) return;
      for (let i = 0; i < this.animSpeed; i++) {
        if (this.step < this.trajectory.length - 1) this.step++;
      }
      this.updatePlot();
      this.onStep && this.onStep(this.step, this.trajectory);
      if (this.step < this.trajectory.length - 1) {
        this.animId = requestAnimationFrame(animate);
      } else {
        this.playing = false;
        this.onDone && this.onDone();
      }
    };
    this.animId = requestAnimationFrame(animate);
  }

  stop() {
    this.playing = false;
    if (this.animId) { cancelAnimationFrame(this.animId); this.animId = null; }
  }

  stepForward() {
    if (this.step < this.trajectory.length - 1) {
      this.step++;
      this.updatePlot();
      this.onStep && this.onStep(this.step, this.trajectory);
    }
  }

  updateHyperparams(p) {
    this.hyperparams = { ...this.hyperparams, ...p };
    this.reset(this.startX, this.startY);
  }

  setLoss(key) {
    this.lossKey = key;
    this.reset();
  }

  destroy() {
    this.stop();
    try { Plotly.purge(this.container); } catch(e) {}
  }

  // ── Convergence chart (Canvas 2D, log scale) ──────────────────────
  drawConvergenceChart(canvas, currentStep) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const ml = 42, mr = 8, mt = 8, mb = 28;
    const lf = this.getLoss();
    ctx.clearRect(0, 0, W, H);

    const traj = this.trajectory;
    if (!traj || traj.length < 2) return;

    const losses = traj.map(pt => lf.f(pt.x, pt.y));
    const n = Math.min(currentStep !== undefined ? currentStep + 1 : traj.length, traj.length);
    const valid = losses.slice(0, n).filter(v => isFinite(v) && v > 0);
    if (!valid.length) return;

    // Use FULL-trajectory range for a stable axis — prevents the "rubber band"
    // effect where the y-axis expands as fast as the curve descends.
    const allValid = losses.filter(v => isFinite(v) && v > 0);
    const logMin = Math.log10(Math.min(...allValid) * 0.5);
    const logMax = Math.log10(Math.max(...losses.slice(0, 3).filter(v => v > 0)) * 2);
    const cW = W - ml - mr, cH = H - mt - mb;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

    // Grid
    ctx.strokeStyle = '#e5e7eb';
    ctx.lineWidth = 1;
    for (let e = Math.floor(logMin); e <= Math.ceil(logMax); e++) {
      const y = mt + cH - ((e - logMin) / (logMax - logMin)) * cH;
      ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(ml + cW, y); ctx.stroke();
      ctx.fillStyle = '#9ca3af'; ctx.font = '9px monospace'; ctx.textAlign = 'right';
      ctx.fillText(`1e${e}`, ml - 3, y + 3);
    }
    for (let i = 0; i <= 4; i++) {
      const x = ml + (i / 4) * cW;
      ctx.beginPath(); ctx.moveTo(x, mt); ctx.lineTo(x, mt + cH); ctx.stroke();
      ctx.fillStyle = '#9ca3af'; ctx.font = '9px monospace'; ctx.textAlign = 'center';
      ctx.fillText(Math.round(i / 4 * (traj.length - 1)), x, mt + cH + 15);
    }

    // Axes
    ctx.strokeStyle = '#d1d5db'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(ml, mt); ctx.lineTo(ml, mt + cH); ctx.lineTo(ml + cW, mt + cH); ctx.stroke();

    // Labels
    ctx.fillStyle = '#6b7280'; ctx.font = '10px Inter, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('step', ml + cW / 2, H - 3);
    ctx.save(); ctx.translate(11, mt + cH / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('loss', 0, 0); ctx.restore();

    // Curve (EMA smoothed for display)
    const smoothAlpha = 0.3;
    const smoothLosses = [];
    let ema = losses[0];
    losses.forEach(v => {
      if (isFinite(v) && v > 0) { ema = smoothAlpha * v + (1 - smoothAlpha) * ema; }
      smoothLosses.push(ema);
    });
    ctx.beginPath(); let moved = false;
    for (let i = 0; i < n; i++) {
      const loss = smoothLosses[i];
      if (!isFinite(loss) || loss <= 0) continue;
      const x = ml + (i / (traj.length - 1)) * cW;
      const logV = clamp(Math.log10(loss), logMin, logMax);
      const y = mt + cH - ((logV - logMin) / (logMax - logMin)) * cH;
      if (!moved) { ctx.moveTo(x, y); moved = true; } else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = this.color; ctx.lineWidth = 2; ctx.stroke();

    // Dot
    if (n > 0) {
      const i = n - 1;
      const loss = losses[i];
      if (isFinite(loss) && loss > 0) {
        const x = ml + (i / (traj.length - 1)) * cW;
        const logV = clamp(Math.log10(loss), logMin, logMax);
        const y = mt + cH - ((logV - logMin) / (logMax - logMin)) * cH;
        ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = this.color; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
      }
    }
  }
}

/* ══════════════════════════════════════════════════════════════════════
   CompareViz3D — multiple optimizers on the same 3D loss surface
   ══════════════════════════════════════════════════════════════════════ */
class CompareViz3D {
  constructor(container, lossKey, optimizerIds) {
    this.container = container;
    this.lossKey = lossKey;
    this.optimizerIds = optimizerIds;
    this.trajectories = {};
    this.playing = false;
    this.animId = null;
    this.step = 0;
    this.maxSteps = 200;
    this.currentStep = 0;
    this.COLORS = ['#2563eb','#7c3aed','#059669','#dc2626','#d97706','#ea580c','#db2777','#0891b2'];
  }

  getLoss() { return LOSS_FUNCTIONS[this.lossKey]; }

  _defaultParams(opt) {
    const p = { eta: 0.001, beta1: 0.9, beta2: 0.999, eps: 1e-8, rho: 0.9, beta: 0.9, mu: 0.9 };
    if (opt.hyperparams) opt.hyperparams.forEach(h => {
      const map = { 'η':'eta','β₁':'beta1','β₂':'beta2','ε':'eps','ρ':'rho','β':'beta','μ':'mu','λ':'wd',
                    'α':'alpha','β₃':'beta3','T':'warmup','k':'k','ε₁':'eps' };
      const k = map[h.symbol] || h.symbol;
      if (h.default) p[k] = parseFloat(h.default);
    });
    return p;
  }

  compute() {
    const lf = this.getLoss();
    this.trajectories = {};
    this.optimizerIds.forEach(id => {
      const opt = OPTIMIZERS.find(o => o.id === id);
      if (!opt) return;
      const impl = IMPL[opt.impl] || IMPL.adam;
      const p = this._defaultParams(opt);
      let state = { x: lf.start.x, y: lf.start.y, state: impl.init(p) };
      const traj = [{ x: lf.start.x, y: lf.start.y }];
      for (let i = 0; i < this.maxSteps; i++) {
        const g = lf.grad(state.x, state.y);
        const result = impl.step({ x: state.x, y: state.y, state: state.state }, g, p, lf);
        const { x: [xmin, xmax], y: [ymin, ymax] } = lf.domain;
        const nx = Math.max(xmin, Math.min(xmax, result.x || state.x));
        const ny = Math.max(ymin, Math.min(ymax, result.y || state.y));
        if (!isFinite(nx) || !isFinite(ny)) break;
        state = { x: nx, y: ny, state: result.state || {} };
        traj.push({ x: nx, y: ny });
        if (Math.abs(lf.f(nx, ny)) < 1e-10) break;
      }
      this.trajectories[id] = traj;
    });
    this.step = Math.max(...Object.values(this.trajectories).map(t => t.length));
    this.currentStep = this.step;
    this.plot();
  }

  plot() {
    const lf = this.getLoss();
    const { x, y, Z } = buildSurfaceData(lf);
    const data = [{
      type: 'surface', x, y, z: Z,
      colorscale: 'Viridis', showscale: false, opacity: 0.75,
      contours: { z: { show: true, usecolormap: true, project: { z: true } } },
      hoverinfo: 'skip',
    }];

    this.optimizerIds.forEach((id, i) => {
      const traj = this.trajectories[id];
      if (!traj) return;
      const n = Math.min(this.currentStep, traj.length);
      const pts = traj.slice(0, n);
      const color = this.COLORS[i % this.COLORS.length];
      data.push({
        x: pts.map(p => p.x), y: pts.map(p => p.y),
        z: pts.map(p => Math.log1p(Math.abs(lf.f(p.x, p.y)))),
        mode: 'lines+markers', type: 'scatter3d',
        line: { color, width: 3 },
        marker: { size: 3, color },
        name: OPTIMIZERS.find(o => o.id === id)?.name || id,
        showlegend: true,
      });
    });

    if (lf.minima.length > 0) {
      data.push({
        x: lf.minima.map(m => m.x), y: lf.minima.map(m => m.y),
        z: lf.minima.map(m => Math.log1p(Math.abs(lf.f(m.x, m.y)))),
        mode: 'markers', type: 'scatter3d',
        marker: { size: 8, color: '#d97706', symbol: 'star' },
        showlegend: false, hoverinfo: 'skip',
      });
    }

    const layout = {
      scene: {
        xaxis: { title: 'x', gridcolor: '#e0e0e0' },
        yaxis: { title: 'y', gridcolor: '#e0e0e0' },
        zaxis: { title: 'log(1+|f|)', gridcolor: '#e0e0e0' },
        camera: { eye: { x: 1.6, y: -1.6, z: 0.9 } },
        aspectratio: { x: 1, y: 1, z: 0.6 },
      },
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      showlegend: true,
      legend: { x: 0.02, y: 0.98, font: { size: 11 } },
    };

    Plotly.react(this.container, data, layout, {
      displayModeBar: false, responsive: true,
    });
  }

  play() {
    if (this.playing) return;
    this.playing = true;
    this.currentStep = 0;
    const animate = () => {
      if (!this.playing) return;
      this.currentStep = Math.min(this.currentStep + 3, this.step);
      this.plot();
      if (this.currentStep < this.step) {
        this.animId = requestAnimationFrame(animate);
      } else { this.playing = false; }
    };
    this.animId = requestAnimationFrame(animate);
  }

  stop() {
    this.playing = false;
    if (this.animId) { cancelAnimationFrame(this.animId); this.animId = null; }
  }

  destroy() {
    this.stop();
    try { Plotly.purge(this.container); } catch(e) {}
  }
}

/* ══════════════════════════════════════════════════════════════════════
   StepAnimation — Canvas-based 1D loss curve with animated arrows.
   Shows L(θ) = 0.3θ² parabola. Each step reveals a new vector on the
   curve: gradient (red), momentum (blue), 2nd-moment scale (green),
   look-ahead/perturbation (purple/amber), final update (green arrow).
   ══════════════════════════════════════════════════════════════════════ */
class StepAnimation {
  constructor(container, formulaEl, counterEl, config) {
    this.container  = container;
    this.formulaEl  = formulaEl;
    this.counterEl  = counterEl;
    this.config     = config;
    this.stepIdx    = 0;
    this.autoTimer  = null;
    this.optId      = (container.id || '').replace('step-flow-', '');
    // Demo values: θ = 1.6, L(θ) = 0.3θ²
    this.theta  = 1.6;
    this.beta1  = 0.9;  this.beta2 = 0.999;  this.eta = 0.3;
    this.g      = 0.6 * this.theta;
    this.m      = (1 - this.beta1) * this.g;
    this.v      = (1 - this.beta2) * this.g * this.g;
    this.G      = this.g * this.g;
    this.mHat   = this.m  / (1 - this.beta1);
    this.vHat   = this.v  / (1 - this.beta2);
    // Create canvas inside container
    this._setupCanvas();
    this.go(0);
  }

  _setupCanvas() {
    this.container.innerHTML = '';
    this.canvas = document.createElement('canvas');
    this.canvas.width  = 560;
    this.canvas.height = 260;
    this.canvas.style.cssText = 'width:100%;max-width:560px;border-radius:8px;display:block;';
    this.container.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');
  }

  L(x)  { return 0.3 * x * x; }
  dL(x) { return 0.6 * x; }

  _upd() {
    const id = this.optId;
    const θ = this.theta, g = this.g, e = this.eta, b1 = this.beta1, b2 = this.beta2;
    const m = this.m, v = this.v, G = this.G, mH = this.mHat, vH = this.vHat;
    const dL = x => 0.6 * x;
    // Demo conventions (all values verifiable for L=0.3θ², θ=1.6):
    const h  = 0.6;                  // Hessian diag: d²L/dθ² = 0.6
    const vPrev = g;                 // velocity history: one prior step at gradient ≈ g
    const rho = 0.9;                 // RMSProp/Adadelta decay
    const vR = (1 - rho) * g * g;    // = 0.0922
    switch (id) {
      // Heavy Ball: v = β·v_prev + g = 1.824 → step −η·v = −0.547, θ' = 1.053
      case 'momentum':  return -e * (b1 * vPrev + g);
      // NAG: g at θ~=1.341 is 0.804; v = 0.9·0.96+0.804 = 1.669 → step −0.500, θ' = 1.100
      case 'nesterov':  return -e * (b1 * vPrev + dL(θ - e * b1 * vPrev));
      // G₁ = g² = 0.9216 → −η·g/√G = −0.300, θ' = 1.300 (first AdaGrad step = η, like Adam)
      case 'adagrad':   return -e * g / (Math.sqrt(G) + 1e-8);
      // v₁ = (1−ρ)g² = 0.0922 → −η·g/√v = −0.948, θ' = 0.652
      case 'rmsprop':   return -e * g / (Math.sqrt(vR) + 1e-8);
      // Adadelta: RMS(Δθ)/RMS(g) — assume E[Δθ²] warmed to (ηg)²: ratio 0.288/0.304 → step −0.911
      case 'adadelta':  return -(Math.sqrt((e * g) ** 2) / (Math.sqrt(vR) + 1e-8)) * g;
      // Sign methods: exactly ±η → −0.300, θ' = 1.300
      case 'lion': case 'signsgd': return -e * Math.sign(b1 * m + (1 - b1) * g);
      // 1D quadratic: −H⁻¹g = −θ → lands at minimum 0 in one step
      case 'newton': case 'lbfgs': return -g / h;
      // 1D natural gradient: −η·g/F ≈ −0.480, θ' = 1.120
      case 'kfac':      return -e * g / h;
      // SAM: ε=0.4, g_SAM = 0.6·2.0 = 1.2 → −η·g_SAM = −0.360, θ' = 1.240
      case 'sam':       return -e * dL(θ + 0.4 * Math.sign(g));
      // Sophia: clip(m/h, ρ) = 0.096/0.6 = 0.16 → −0.048, θ' = 1.552 (clipped small step)
      case 'sophia':    return -e * Math.max(Math.min(m / h, 10), -10);
      // LARS: trust ratio ‖θ‖/‖g‖ = 1.667 → −0.480, θ' = 1.120
      case 'lars':      return -e * (Math.abs(θ) / (Math.abs(g) + 1e-8)) * g;
      // Muon: O = sign(g) = 1, v = O → −η(O+μv) = −0.585, θ' = 1.015
      case 'muon':      return -e * (Math.sign(g) + 0.95 * Math.sign(g));
      // Adan: v₁=(1−β₂)g=0.856, n₁=(1−β₃)g²=0.0092 → −0.588, θ' = 1.012
      case 'adan':      return -e * (m + 0.108 * (1 - 0.108) * g) / (Math.sqrt((1 - 0.99) * g * g) + 1e-8);
      // Adamax: u₁=max(β₂·0,|g|)=0.96 → −η·m/((1−β₁ᵗ)u) = −0.300
      case 'adamax':    return -e * m / ((1 - b1) * Math.max(Math.abs(g), 1e-8));
      // CAME: C = 1−RMS(g²−V)/RMS(g²) → clamped 0.3 → −0.284, θ' = 1.316
      case 'came':      return -e * 0.3 * g / (Math.sqrt(vR) + 1e-8);
      // 1D Shampoo ≈ sign-normalized: −0.300
      case 'shampoo':   return -e * Math.sign(g);
      // Plain SGD / LOMO: exactly −η·g = −0.288, θ' = 1.312 (matches gradient arrow)
      case 'sgd': case 'lomo': return -e * g;
      // AdaHessian: −η·m̂/√h, h=0.6 → −0.372, θ' = 1.228
      case 'adahessian': return -e * mH / (Math.sqrt(h) + 1e-8);
      // LAMB: u = m̂/√v̂ + λθ = 1.016, trust = ‖θ‖/‖u‖ = 1.575 → −0.480, θ' = 1.120
      case 'lamb': {
        const u = mH / (Math.sqrt(vH) + 1e-8) + 0.01 * θ;
        return -e * (Math.abs(θ) / (Math.abs(u) + 1e-8)) * u;
      }
      // Adam family (adam/adamw/nadam/amsgrad/radam/adafactor/adabelief/yogi/
      // prodigy/schedulefree/soap): m̂/√v̂ = 0.96/0.96 = 1 → −0.300, θ' = 1.300
      default:          return -e * mH / (Math.sqrt(vH) + 1e-8);
    }
  }

  // ── Arrow vectors to show per step key ────────────────────────────
  // Each entry: { dθ, color, label, alpha }  dθ = how far the arrow extends in θ-space
  _arrows(show, prevShow) {
    const e = this.eta, g = this.g, m = this.m, v = this.v, G = this.G;
    const mH = this.mHat, vH = this.vHat, b1 = this.beta1;

    const defs = {
      gradient:      { dθ: -e * g,                                      color: '#dc2626', label: 'gradient direction (×η)',           sym: 'gₜ' },
      momentum:      { dθ: -e * (b1 * m + g),                           color: '#2563eb', label: 'smoothed direction (EMA of g)',      sym: 'mₜ' },
      second_moment: { dθ: -e * g / (Math.sqrt((1 - 0.9) * g * g) + 1e-8), color: '#059669', label: 'adaptive step (η·g/√v, ρ=0.9)', sym: 'vₜ' },
      corrected:     { dθ: -e * mH / (Math.sqrt(vH) + 1e-8),            color: '#d97706', label: 'bias-corrected adaptive step',       sym: 'bias-corr' },
      hessian:       { dθ: -g / 0.6,                                     color: '#7c3aed', label: 'curvature-scaled step (H⁻¹g)', sym: 'H⁻¹g' },
      lookahead:     { dθ: -(e * b1 * m),                                color: '#7c3aed', label: 'look-ahead point',                   sym: 'θ~' },
      perturbation:  { dθ: 0.4 * Math.sign(g),                          color: '#d97706', label: 'perturbed point (sharpest nearby)',  sym: 'θₜ+ε' },
      sam_gradient:  { dθ: -e * this.dL(this.theta + 0.4*Math.sign(g)), color: '#dc2626', label: 'SAM gradient at perturbed point',    sym: 'ĝₜ' },
      update:        { dθ: this._upd(),                                  color: '#16a34a', label: 'updated parameter',                 sym: 'θₜ₊₁' },
    };

    // Adam-family: the "second moment" step should preview the bias-corrected
    // update m̂/√v̂ = 1 → −0.300 (same value the update arrow lands on).
    const adamFamIds = ['adam','adamw','nadam','amsgrad','radam','adafactor',
      'adabelief','yogi','prodigy','schedulefree','lamb','soap','adahessian'];
    if (adamFamIds.includes(this.optId)) {
      defs.second_moment = { dθ: -e * mH / (Math.sqrt(vH) + 1e-8),
        color: '#059669', label: 'adaptive step (η·m̂/√v̂)', sym: 'vₜ' };
    }

    // Symbol & value conventions per family:
    // Heavy Ball / Nesterov: accumulator is v (velocity), v₀=0 → v₁=g at first step.
    // Nesterov evaluates the gradient at the look-ahead point θ~ = θ − ηβv.
    if (this.optId === 'nesterov') {
      const vHB = g;                                  // v₁ = g (v₀ = 0)
      const θLA = this.theta - e * b1 * vHB;          // look-ahead point
      const gLA = this.dL(θLA);                       // gradient AT θ~
      defs.lookahead = { dθ: θLA - this.theta,        color: '#7c3aed', label: 'look-ahead point (where momentum will carry us)', sym: 'θ~' };
      defs.gradient  = { dθ: -e * gLA,                color: '#dc2626', label: 'gradient evaluated at θ~ (not at θₜ)', sym: 'g(θ~)', fromθ: θLA };
      defs.momentum  = { dθ: -e * (b1 * vHB + gLA),   color: '#2563eb', label: 'velocity (β-decayed sum of g)', sym: 'vₜ' };
    } else if (this.optId === 'momentum') {
      const vHB = g;                                  // v₁ = g
      defs.momentum  = { dθ: -e * (b1 * vHB + g),     color: '#2563eb', label: 'velocity (β-decayed sum of g)', sym: 'vₜ' };
    }

    const newKey = show.find(k => !prevShow.includes(k)) || show[0];
    return show.map(key => {
      const d = defs[key];
      if (!d) return null;
      return {
        key,
        dθ: d.dθ,
        fromθ: d.fromθ,
        color: d.color,
        label: d.label,
        sym: d.sym,
        isNew: key === newKey,
        isDone: prevShow.includes(key) && key !== newKey,
      };
    }).filter(Boolean);
  }

  // ── Draw the canvas for step si ────────────────────────────────────
  _draw(si) {
    const ctx = this.ctx;
    const W = this.canvas.width, H = this.canvas.height;
    const step = this.config.steps[si]; if (!step) return;
    const prevShow = si > 0 ? (this.config.steps[si-1].show || []) : [];
    const show = step.show || [];
    const arrows = this._arrows(show, prevShow);

    // Layout — extra bottom padding for annotation bar
    const PAD = { l: 50, r: 20, t: 28, b: 60 };
    const pW = W - PAD.l - PAD.r, pH = H - PAD.t - PAD.b;
    const THETA_MIN = -0.2, THETA_MAX = 2.8;
    const L_MAX = 2.4;

    const tx = θ => PAD.l + (θ - THETA_MIN) / (THETA_MAX - THETA_MIN) * pW;
    const ty = l => PAD.t + pH - Math.min(1, l / L_MAX) * pH;

    // Clear
    ctx.clearRect(0, 0, W, H);

    // Background
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath(); ctx.roundRect(0, 0, W, H, 8); ctx.fill();

    // Grid lines
    ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1;
    for (let l = 0; l <= 2; l += 0.5) {
      ctx.beginPath(); ctx.moveTo(PAD.l, ty(l)); ctx.lineTo(W - PAD.r, ty(l)); ctx.stroke();
    }

    // Axes
    ctx.strokeStyle = '#6b7280'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(PAD.l, PAD.t); ctx.lineTo(PAD.l, PAD.t + pH + 6); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(PAD.l - 4, PAD.t + pH); ctx.lineTo(W - PAD.r, PAD.t + pH); ctx.stroke();

    // Tick labels
    ctx.fillStyle = '#9ca3af'; ctx.font = '10px system-ui'; ctx.textAlign = 'center';
    for (let t = 0; t <= 2.5; t += 0.5) ctx.fillText(t.toFixed(1), tx(t), PAD.t + pH + 14);
    ctx.textAlign = 'right';
    for (let l = 0; l <= 2; l += 0.5) ctx.fillText(l.toFixed(1), PAD.l - 7, ty(l) + 4);
    ctx.fillStyle = '#374151'; ctx.font = '12px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('θ', PAD.l + pW / 2, H - PAD.b + 18);
    ctx.save(); ctx.translate(13, PAD.t + pH / 2);
    ctx.rotate(-Math.PI / 2); ctx.fillText('L(θ)', 0, 0); ctx.restore();

    // Loss curve — darker for contrast
    ctx.beginPath(); ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 3;
    for (let i = 0; i <= 160; i++) {
      const θ = THETA_MIN + (i / 160) * (THETA_MAX - THETA_MIN);
      const l = this.L(θ);
      i === 0 ? ctx.moveTo(tx(θ), ty(l)) : ctx.lineTo(tx(θ), ty(l));
    }
    ctx.stroke();

    // Minimum marker
    ctx.beginPath(); ctx.arc(tx(0), ty(0), 5, 0, Math.PI * 2);
    ctx.fillStyle = '#f59e0b'; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = '#78350f'; ctx.font = 'bold 9px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('min', tx(0), ty(0) - 9);

    // ── Arrow helpers ──────────────────────────────────────────────────
    const drawArrow = (x1, y1, x2, y2, color, alpha, width) => {
      if (!isFinite(x1)||!isFinite(y1)||!isFinite(x2)||!isFinite(y2)) return;
      const len = Math.sqrt((x2-x1)**2 + (y2-y1)**2);
      if (len < 3) return;
      ctx.save(); ctx.globalAlpha = alpha;
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
      const ang = Math.atan2(y2 - y1, x2 - x1);
      const hs = Math.min(13, len * 0.38);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2 - hs * Math.cos(ang), y2 - hs * Math.sin(ang));
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - hs*1.5*Math.cos(ang-0.32), y2 - hs*1.5*Math.sin(ang-0.32));
      ctx.lineTo(x2 - hs*1.5*Math.cos(ang+0.32), y2 - hs*1.5*Math.sin(ang+0.32));
      ctx.closePath(); ctx.fill();
      ctx.restore();
    };

    // ── Helper: draw a tilde accent above a text label (canvas-safe) ─────
    const drawTildeLabel = (text, x, y, fgColor, font, align) => {
      ctx.save();
      ctx.font = font; ctx.textAlign = align; ctx.fillStyle = fgColor;
      // Measure the text to position tilde centered over it
      const tw = ctx.measureText(text).width;
      const ox = align === 'right' ? -tw : align === 'center' ? -tw/2 : 0;
      // White background covering text + tilde
      ctx.fillStyle = 'rgba(248,250,252,0.90)';
      ctx.fillRect(x + ox - 2, y - 18, tw + 4, 21);
      // Draw the text
      ctx.fillStyle = fgColor;
      ctx.fillText(text, x, y);
      // Draw tilde above: a small bezier wave centered over the first character (θ)
      // θ is about 8px wide at 11px bold; tilde spans ~8px, sits 7px above baseline
      const θCharW = ctx.measureText('θ').width;
      const tx0 = x + ox;        // left edge of text
      const tildeY = y - 15;     // 15px above text baseline
      const tildeX = tx0 + θCharW * 0.05;
      const tildeW = θCharW * 0.9;
      ctx.strokeStyle = fgColor; ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(tildeX, tildeY + 2);
      ctx.bezierCurveTo(
        tildeX + tildeW * 0.25, tildeY - 2,
        tildeX + tildeW * 0.5,  tildeY - 2,
        tildeX + tildeW * 0.5,  tildeY + 2
      );
      ctx.bezierCurveTo(
        tildeX + tildeW * 0.5,  tildeY + 2,
        tildeX + tildeW * 0.75, tildeY + 6,
        tildeX + tildeW,        tildeY + 2
      );
      ctx.stroke();
      ctx.restore();
    };

    const textWithBg = (text, x, y, fgColor, font, align) => {
      ctx.save();
      ctx.font = font; ctx.textAlign = align;
      const tw = ctx.measureText(text).width;
      const ox = align === 'right' ? -tw : align === 'center' ? -tw/2 : 0;
      ctx.fillStyle = 'rgba(248,250,252,0.90)';
      ctx.fillRect(x + ox - 2, y - 11, tw + 4, 14);
      ctx.fillStyle = fgColor;
      ctx.fillText(text, x, y);
      ctx.restore();
    };

    const θt = this.theta, Lt = this.L(θt);
    const x0 = tx(θt), y0 = ty(Lt);

    // ── Done arrows (faded, no label) ─────────────────────────────────
    arrows.filter(a => a.isDone).forEach(a => {
      const fromθ = a.fromθ !== undefined ? a.fromθ : θt;
      const θ2 = Math.max(THETA_MIN, Math.min(THETA_MAX, fromθ + a.dθ));
      drawArrow(tx(fromθ), ty(this.L(fromθ)), tx(θ2), ty(this.L(θ2)), a.color, 0.22, 2);
    });

    // ── Active (new) arrow ─────────────────────────────────────────────
    arrows.filter(a => a.isNew).forEach(a => {
      const fromθ = a.fromθ !== undefined ? a.fromθ : θt;
      const θ2 = Math.max(THETA_MIN, Math.min(THETA_MAX, fromθ + a.dθ));
      const L2 = this.L(θ2);
      const nx = tx(θ2), ny = ty(L2);
      const fx = tx(fromθ), fy = ty(this.L(fromθ));

      // If this arrow starts from a non-θₜ point, mark that point first
      if (a.fromθ !== undefined) {
        ctx.beginPath(); ctx.arc(fx, fy, 6, 0, Math.PI*2);
        ctx.fillStyle = a.color; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
      }

      // Thick arrow from fromθ
      drawArrow(fx, fy, nx, ny, a.color, 1.0, 4);

      // If update: draw θₜ₊₁ dot, label BELOW dot (never above, avoids θₜ area)
      if (a.key === 'update') {
        ctx.beginPath(); ctx.arc(nx, ny, 10, 0, Math.PI*2);
        ctx.fillStyle = '#16a34a'; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.5; ctx.stroke();
        // Label always below the dot so it can't collide with θₜ label (which is above θₜ)
        textWithBg('θₜ₊₁', nx, ny + 24, '#14532d', 'bold 11px system-ui', 'center');
      }

      // Annotation bar at bottom: colored pip + "sym  Δθ = ±X.XXX → θₜ₊₁ = X.XXX"
      const annotY = PAD.t + pH + 34;
      ctx.save();
      // Colored pill
      ctx.fillStyle = a.color;
      ctx.beginPath(); ctx.roundRect(PAD.l, annotY, 4, 16, 2); ctx.fill();
      // Symbol — tilde-accented syms drawn with helper, others with fillText
      ctx.font = 'bold 11px system-ui'; ctx.textAlign = 'left'; ctx.fillStyle = a.color;
      const needsTilde = a.sym === 'θ~' || a.sym === 'g(θ~)';
      if (needsTilde) {
        // For 'θ~': draw θₜ with tilde above θ
        // For 'g(θ~)': draw 'g(' + θ with tilde + ')'
        const prefix = a.sym === 'g(θ~)' ? 'g(' : '';
        const suffix = a.sym === 'g(θ~)' ? ')' : '';
        const prefixW = prefix ? ctx.measureText(prefix).width : 0;
        if (prefix) ctx.fillText(prefix, PAD.l + 9, annotY + 12);
        drawTildeLabel('θ', PAD.l + 9 + prefixW, annotY + 12, a.color, 'bold 11px system-ui', 'left');
        const thetaW = ctx.measureText('θ').width;
        if (suffix) ctx.fillText(suffix, PAD.l + 9 + prefixW + thetaW, annotY + 12);
      } else {
        ctx.fillText(a.sym, PAD.l + 9, annotY + 12);
      }
      const symW = ctx.measureText(a.sym.replace('~','')).width; // approx width for spacing
      // Description (normal weight, dark)
      ctx.font = '11px system-ui'; ctx.fillStyle = '#374151';
      const dθStr = (a.dθ >= 0 ? '+' : '') + a.dθ.toFixed(3);
      const desc = `  Δθ = ${dθStr}`;
      ctx.fillText(desc, PAD.l + 9 + symW, annotY + 12);
      // If update, also show θₜ₊₁ value
      if (a.key === 'update') {
        const totalW = ctx.measureText(a.sym.replace('~','') + desc).width;
        ctx.fillStyle = '#16a34a'; ctx.font = 'bold 11px system-ui';
        ctx.fillText(`  → θₜ₊₁ = ${θ2.toFixed(3)}`, PAD.l + 9 + totalW, annotY + 12);
      }
      ctx.restore();
    });

    // ── θₜ dot (always on top, label ABOVE dot only) ──────────────────
    ctx.beginPath(); ctx.arc(x0, y0, 10, 0, Math.PI*2);
    ctx.fillStyle = '#1e40af'; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.5; ctx.stroke();
    // Label strictly above the dot — never overlaps θₜ₊₁ label (which is below its dot)
    textWithBg('θₜ', x0, y0 - 15, '#1e3a8a', 'bold 11px system-ui', 'center');
  }

  _updateFormula(si) {
    const s = this.config.steps[si]; if (!s || !this.formulaEl) return;
    let h = `<div class="step-label">${s.label}</div>`;
    if (s.formula) {
      try { h += `<div class="step-formula-math">${katex.renderToString(s.formula, {displayMode:true, throwOnError:false})}</div>`; }
      catch(e) { h += `<div class="step-formula-math"><code>${s.formula}</code></div>`; }
    }
    // Render $...$ inline math in desc text
    const rawDesc = s.desc || '';
    const renderedDesc = rawDesc.replace(/\$([^$]+)\$/g, (_, latex) => {
      try { return katex.renderToString(latex, {displayMode: false, throwOnError: false}); }
      catch(e) { return `<code>${latex}</code>`; }
    });
    h += `<div class="step-desc">${renderedDesc}</div>`;
    this.formulaEl.innerHTML = h;
    if (this.counterEl) this.counterEl.textContent = `Step ${si+1} / ${this.config.steps.length}`;
  }

  go(idx) {
    this.stepIdx = Math.max(0, Math.min(this.config.steps.length - 1, idx));
    if (!this.canvas) this._setupCanvas();
    this._draw(this.stepIdx);
    this._updateFormula(this.stepIdx);
    const prog = document.getElementById('step-progress-' + this.optId);
    if (prog) prog.querySelectorAll('.step-dot').forEach((d, i) => {
      d.classList.remove('active', 'done');
      if (i < this.stepIdx) d.classList.add('done');
      if (i === this.stepIdx) d.classList.add('active');
    });
  }

  next() { this.go(this.stepIdx + 1); }
  prev() { this.go(this.stepIdx - 1); }
  play() {
    if (this.autoTimer) { clearInterval(this.autoTimer); this.autoTimer = null; return; }
    this.stepIdx = 0; this.go(0);
    this.autoTimer = setInterval(() => {
      if (this.stepIdx < this.config.steps.length - 1) { this.stepIdx++; this.go(this.stepIdx); }
      else { clearInterval(this.autoTimer); this.autoTimer = null; }
    }, 2000);
  }
}


// Global registry for step animations
const _stepAnimInstances = {};
function getOrCreateStepAnim(optId) {
  // If cached, verify the container is still connected to the DOM.
  // renderOptimizer() uses innerHTML = ... which destroys old elements —
  // the cache would then point to a detached container and draw() would be invisible.
  if (_stepAnimInstances[optId]) {
    const cached = _stepAnimInstances[optId];
    if (document.body && document.body.contains(cached.container)) {
      return cached;  // still live — reuse it
    }
    // Stale: clean up and fall through to recreate
    if (cached.autoTimer) clearInterval(cached.autoTimer);
    delete _stepAnimInstances[optId];
  }
  const config = (typeof STEP_ANIMATIONS !== 'undefined') && STEP_ANIMATIONS[optId];
  if (!config) return null;
  const container = document.getElementById(`step-flow-${optId}`);
  const formula = document.getElementById(`step-formula-${optId}`);
  const counter = document.getElementById(`step-counter-${optId}`);
  if (!container) return null;
  const anim = new StepAnimation(container, formula, counter, config);
  _stepAnimInstances[optId] = anim;
  // Build progress dots after StepAnimation is initialized
  const progress = document.getElementById(`step-progress-${optId}`);
  if (progress && config.steps) {
    progress.innerHTML = config.steps.map((s, i) =>
      `<div class="step-dot${i === 0 ? ' active' : ''}" title="${s.label}" onclick="app.stepAnim.go('${optId}', ${i})"></div>`
    ).join('');
  }
  return anim;
}

