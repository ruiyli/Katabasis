/* ══════════════════════════════════════════════════════════════════════
   step-flow.js — New flow-diagram StepAnimation
   Replaces Canvas arrows with clean HTML nodes + SVG arrows.
   Left-to-right flow: θ_t → [ops] → θ_{t+1}
   Each step highlights the newly computed node.
   ══════════════════════════════════════════════════════════════════════ */

/* ── Node templates: map show-key → {symbol, label, color} ──────── */
const FLOW_NODES = {
  gradient:     { symbol: 'g_t',           label: 'Gradient',       color: '#dc2626' },
  momentum:     { symbol: 'm_t',           label: 'Momentum',      color: '#2563eb' },
  second_moment: { symbol: 'v_t',          label: '2nd Moment',     color: '#059669' },
  corrected:    { symbol: 'm̂_t, v̂_t',     label: 'Bias Correct',   color: '#d97706' },
  hessian:      { symbol: 'H⁻¹g',          label: 'Hessian Step',   color: '#7c3aed' },
  lookahead:    { symbol: 'θ̃',             label: 'Look-ahead',     color: '#7c3aed' },
  perturbation: { symbol: 'θ+ε̂',          label: 'Perturbed θ',     color: '#d97706' },
  sam_gradient: { symbol: 'g_SAM',         label: 'SAM Gradient',   color: '#dc2626' },
  update:       { symbol: 'θ_{t+1}',       label: 'Update',         color: '#16a34a' },
};

/* ── Node display values per optimizer (static demo θ=1.6, L=0.3θ²) ── */
const FLOW_VALUES = {
  // Common values shared across optimizers
  _base: {
    theta: 1.6,
    g: 0.96,           // 0.6 * 1.6
    m: 0.096,          // (1-0.9) * 0.96
    v: 0.000922,       // (1-0.999) * 0.96²
    G: 0.9216,         // 0.96²
    mHat: 0.96,        // 0.096 / (1-0.9)
    vHat: 0.922,       // 0.000922 / (1-0.999)
    hInv: -1.6,        // -g / 0.6 = Newton step
    thetaNext_sgd: 1.5424,  // 1.6 - 0.06 * 0.96
    thetaNext_adam: 1.472,  // 1.6 - 0.3 * 0.96 / (sqrt(0.922) + 1e-8)
    thetaNext_mom: 1.5024,  // 1.6 - 0.3 * (0.9*0.096 + 0.96)
    thetaNext_newton: 0.0,
    thetaNext_sam: 1.548,
    thetaNext_sign: 1.55,   // 1.6 - 0.3 * 0.5 = 1.45 (approx for sign methods)
  },
};

/* ── The main StepAnimation class ───────────────────────────────── */
class StepAnimation {
  constructor(container, formulaEl, counterEl, config) {
    this.container = container;
    this.formulaEl = formulaEl; this.counterEl = counterEl;
    this.config = config; this.stepIdx = 0; this.autoTimer = null;
    this.optId = (container.id || '').replace('step-canvas-', '');
    // Static demo values — θ = 1.6 on L(θ) = 0.3θ²
    this.theta = 1.6;
    this.beta1 = 0.9; this.beta2 = 0.999; this.eta = 0.3;
    this.g = 0.6 * this.theta;           // = 0.96
    this.m = (1 - this.beta1) * this.g;  // first EMA ≈ 0.096
    this.v = (1 - this.beta2) * this.g * this.g; // ≈ 0.000922
    this.G = this.g * this.g;            // AdaGrad accumulator ≈ 0.922
    this.mHat = this.m / (1 - this.beta1);    // ≈ 0.96
    this.vHat = this.v / (1 - this.beta2);    // ≈ 0.922
    this.go(0);
  }

  L(x)  { return 0.3 * x * x; }
  dL(x) { return 0.6 * x; }

  _upd() {
    const id = this.optId;
    const g = this.g, m = this.m, v = this.v, G = this.G;
    const mH = this.mHat, vH = this.vHat, e = this.eta, b1 = this.beta1;
    // Adam-family: uses bias-corrected m̂/v̂
    const adamFam = ['adam','adamw','nadam','amsgrad','radam','adafactor',
      'adahessian','kfac','soap','adabelief','yogi','prodigy','schedulefree','lamb'];
    if (adamFam.includes(id)) return -e * mH / (Math.sqrt(vH) + 1e-8);
    if (['momentum','nesterov'].includes(id)) return -e * (b1 * m + g);
    if (id === 'adagrad') return -e * g / (Math.sqrt(G) + 1e-8);
    if (['rmsprop','adadelta','shampoo','came'].includes(id))
      return -e * g / (Math.sqrt(v) + 1e-8);
    if (['lion','signsgd'].includes(id))
      return -e * Math.sign(b1 * m + (1-b1) * g) * 0.5;
    if (id === 'newton') return -g / 0.6;
    if (id === 'sam') return -e * this.dL(this.theta + 0.4*Math.sign(g)) * 0.3;
    if (['sophia','adahessian'].includes(id))
      return -e * Math.max(Math.min(m/Math.max(Math.abs(g),1e-8),10),-10);
    if (['lars','lamb'].includes(id)) return -e * mH / (Math.sqrt(vH) + 1e-8);
    if (id === 'adan') return -e * (m + 0.1*v) / (Math.sqrt(v) + 1e-8);
    if (id === 'muon') return -e*(g/(Math.abs(g)+1e-8)*Math.min(Math.abs(g),1)+0.95*m);
    return -e * g; // sgd, lomo, default
  }

  /* ── Get display value for a node key ──────────────────────────── */
  _val(key) {
    const θ = this.theta, g = this.g, m = this.m, v = this.v, G = this.G;
    const mH = this.mHat, vH = this.vHat, η = this.eta, b1 = this.beta1;
    switch(key) {
      case 'gradient':     return g.toFixed(3);
      case 'momentum':     return m.toFixed(4);
      case 'second_moment':return v.toFixed(6);
      case 'corrected':    return `${mH.toFixed(3)}, ${vH.toFixed(3)}`;
      case 'hessian':      return (-g/0.6).toFixed(3);
      case 'lookahead':     return (θ - η*b1*m).toFixed(3);
      case 'perturbation':  return (θ + 0.4*Math.sign(g)).toFixed(3);
      case 'sam_gradient': return this.dL(θ + 0.4*Math.sign(g)).toFixed(3);
      case 'update':       return (θ + this._upd()).toFixed(3);
      default: return '';
    }
  }

  /* ── Build the flow diagram HTML for step index si ─────────────── */
  _buildFlow(si) {
    const step = this.config.steps[si]; if (!step) return '';
    const prevShow = si > 0 ? (this.config.steps[si-1].show || []) : [];
    const newKey = step.show.find(k => !prevShow.includes(k)) || step.show[0];
    const show = step.show || [];

    // Build nodes: always start with θ_t, then show items, end with θ_{t+1} if update present
    const nodes = [];
    // θ_t node (always present)
    nodes.push({ key: 'theta', symbol: 'θ_t', label: 'Current', value: this.theta.toFixed(3), color: '#1e40af', isStart: true });
    // Add nodes from show array
    show.forEach(key => {
      if (key === 'update') return; // handled separately
      const tpl = FLOW_NODES[key];
      if (!tpl) return;
      nodes.push({
        key, symbol: tpl.symbol, label: tpl.label,
        value: this._val(key), color: tpl.color,
        isNew: key === newKey
      });
    });
    // θ_{t+1} node if update is shown
    if (show.includes('update')) {
      nodes.push({ key: 'update', symbol: 'θ_{t+1}', label: 'Updated', value: this._val('update'), color: '#16a34a', isNew: newKey === 'update', isEnd: true });
    }

    // Render nodes as HTML with SVG arrows between them
    const nodeWidth = 90;
    const arrowWidth = 36;
    const totalWidth = nodes.length * nodeWidth + (nodes.length - 1) * arrowWidth;

    let html = '<div class="flow-diagram" style="width:' + totalWidth + 'px;">';
    nodes.forEach((node, i) => {
      const highlight = node.isNew ? ' flow-node-active' : '';
      const startCls = node.isStart ? ' flow-node-start' : '';
      const endCls = node.isEnd ? ' flow-node-end' : '';
      html += `<div class="flow-node${highlight}${startCls}${endCls}" style="--node-color:${node.color}">`;
      html += `<div class="flow-node-symbol">${node.symbol}</div>`;
      html += `<div class="flow-node-value">${node.value}</div>`;
      html += `<div class="flow-node-label">${node.label}</div>`;
      html += '</div>';
      // Arrow between nodes (not after last)
      if (i < nodes.length - 1) {
        const arrowColor = nodes[i+1].isNew ? nodes[i+1].color : '#cbd5e1';
        html += `<div class="flow-arrow${nodes[i+1].isNew ? ' flow-arrow-active' : ''}" style="--arrow-color:${arrowColor}">`;
        html += '<svg width="36" height="40" viewBox="0 0 36 40">';
        html += '<line x1="0" y1="20" x2="28" y2="20" stroke="currentColor" stroke-width="2"/>';
        html += '<polygon points="28,14 36,20 28,26" fill="currentColor"/>';
        html += '</svg>';
        html += '</div>';
      }
    });
    html += '</div>';

    // "Current step" indicator
    if (newKey && FLOW_NODES[newKey]) {
      html += `<div class="flow-current-indicator" style="color:${FLOW_NODES[newKey].color}">`;
      html += `▶ Computing: ${FLOW_NODES[newKey].label} (${FLOW_NODES[newKey].symbol})</div>`;
    } else if (newKey === 'update') {
      html += `<div class="flow-current-indicator" style="color:#16a34a">▶ Computing: Update (θ_{t+1})</div>`;
    }

    return html;
  }

  _updateFormula(si) {
    const s = this.config.steps[si]; if (!s || !this.formulaEl) return;
    let h = `<div class="step-label">${s.label}</div>`;
    if (s.formula) {
      try { h += `<div class="step-formula-math">${katex.renderToString(s.formula, {displayMode: true, throwOnError: false})}</div>`; }
      catch(e) { h += `<div class="step-formula-math"><code>${s.formula}</code></div>`; }
    }
    h += `<div class="step-desc">${s.desc || ''}</div>`;
    this.formulaEl.innerHTML = h;
    if (this.counterEl) this.counterEl.textContent = `Step ${si+1} / ${this.config.steps.length}`;
  }

  go(idx) {
    this.stepIdx = Math.max(0, Math.min(this.config.steps.length - 1, idx));
    // Render flow diagram
    if (this.container) {
      this.container.innerHTML = this._buildFlow(this.stepIdx);
    }
    this._updateFormula(this.stepIdx);
    // Update progress dots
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
    }, 2500);
  }
}
