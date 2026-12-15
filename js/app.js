/* ══════════════════════════════════════════════════════════════════════
   app.js — Main SPA: routing, navigation, rendering
   ══════════════════════════════════════════════════════════════════════ */

const app = (() => {
  let currentViz = null;
  let compareViz = null;
  let activeOptId = null;

  // ── Render navigation tree ──────────────────────────────────────────
  function renderNav(filter = '') {
    const tree = document.getElementById('nav-tree');
    const fl = filter.toLowerCase();
    let html = '';
    CATEGORIES.forEach(cat => {
      const items = OPTIMIZERS.filter(o => o.category === cat.id &&
        (!fl || o.name.toLowerCase().includes(fl) || o.fullName.toLowerCase().includes(fl) ||
         o.tagline.toLowerCase().includes(fl)));
      if (!items.length) return;
      html += `<div class="nav-group">
        <div class="nav-group-title">${cat.icon} ${cat.label} <span class="count">${items.length}</span></div>
        ${items.map(o => `
          <div class="nav-item${o.id === activeOptId ? ' active' : ''}"
               onclick="app.showOptimizer('${o.id}')" data-id="${o.id}">
            <span>${o.name}</span>
            ${o.year ? `<span class="item-year">${o.year}</span>` : ''}
          </div>`).join('')}
      </div>`;
    });
    html += `<div class="nav-group">
      <div class="nav-group-title">🔀 <span>Compare</span></div>
      <div class="nav-item${activeOptId === '__compare__' ? ' active' : ''}" onclick="app.showCompare()">
        <span>Side-by-side compare</span>
      </div>
    </div>`;
    tree.innerHTML = html;
  }

  // ── Render KaTeX formula ────────────────────────────────────────────
  function renderMath(latex, display = false) {
    if (!latex) return '';
    try {
      return katex.renderToString(latex, { displayMode: display, throwOnError: false });
    } catch(e) { return `<code>${latex}</code>`; }
  }

  // ── Python syntax highlighting (tokenizer, not regex chain) ─────────
  function highlightPython(code) {
    const tokens = [
      { type: 'com', re: /#[^\n]*/y },
      { type: 'str', re: /"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'/y },
      { type: 'kw',  re: /\b(?:class|def|return|if|else|elif|for|in|import|from|as|with|not|and|or|True|False|None|lambda|yield|pass|raise|try|except)\b/y },
      { type: 'self', re: /\bself\b/y },
      { type: 'fn',  re: /\b(?:np|numpy|math)\b/y },
      { type: 'num', re: /\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b/y },
    ];
    let out = '', i = 0;
    while (i < code.length) {
      let matched = false;
      for (const t of tokens) {
        t.re.lastIndex = i;
        const m = t.re.exec(code);
        if (m && m.index === i) {
          const esc = m[0].replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
          out += `<span class="${t.type}">${esc}</span>`;
          i = m[0].length + i;
          matched = true;
          break;
        }
      }
      if (!matched) {
        const ch = code[i];
        out += ch === '&' ? '&amp;' : ch === '<' ? '&lt;' : ch === '>' ? '&gt;' : ch;
        i++;
      }
    }
    return out;
  }

  function renderCodeBlock(code, id) {
    const highlighted = highlightPython(code);
    return `<div class="code-block">
      <div class="code-header">
        <div class="lang-label">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14,2 14,8 20,8"/>
          </svg>
          Python · numpy
        </div>
        <button class="copy-btn" onclick="app.copyCode('${id}')">Copy</button>
      </div>
      <div class="code-body"><pre id="code-${id}">${highlighted}</pre></div>
    </div>`;
  }

  // ── Render optimizer detail page ────────────────────────────────────
  function renderOptimizer(id) {
    const opt = OPTIMIZERS.find(o => o.id === id);
    if (!opt) return;
    activeOptId = id;
    renderNav();
    document.getElementById('compare-nav-btn').classList.remove('active');

    const cat = CATEGORIES.find(c => c.id === opt.category);
    const content = document.getElementById('content');
    content.innerHTML = `
    <div class="opt-detail">
      <div class="opt-header">
        <h1>${opt.name}</h1>
        ${opt.year ? `<span class="year">${opt.year}</span>` : ''}
        <span class="category-badge">${cat ? cat.label : ''}</span>
      </div>
      ${opt.paper.url
        ? `<div class="opt-paper">📄 <a href="${opt.paper.url}" target="_blank">${opt.paper.title}</a></div>`
        : `<div class="opt-paper">📚 ${opt.paper.title}</div>`}
      <p style="color:var(--text-muted);font-size:14px;margin-bottom:20px;font-style:italic;">${opt.tagline}</p>
      <div class="tab-bar">
        <button class="tab-btn active" onclick="app.switchTab(this,'insight')">💡 Insight</button>
        <button class="tab-btn" onclick="app.switchTab(this,'math')">∂ Math</button>
        <button class="tab-btn" onclick="app.switchTab(this,'viz')">▶ Visualize</button>
      </div>
      <div id="tab-insight" class="tab-panel active">${renderInsightTab(opt)}</div>
      <div id="tab-math" class="tab-panel">${renderMathTab(opt)}</div>
      <div id="tab-viz" class="tab-panel">${renderVizTab(opt)}</div>
    </div>`;

    // Initialize visualization when tab is activated
    document.querySelector('[onclick*="viz"]').addEventListener('click', () => {
      setTimeout(() => initViz(opt), 50);
    });
    window.location.hash = `#opt/${id}`;
  }

  // ── Inline math in prose: replace $...$ with KaTeX inline renders ──────
  function renderInlineMath(html) {
    // Replace $...$ patterns (not inside existing HTML tags) with inline KaTeX
    return html.replace(/\$([^$]+)\$/g, (_, latex) => {
      try { return katex.renderToString(latex, { displayMode: false, throwOnError: false }); }
      catch(e) { return `<code>${latex}</code>`; }
    });
  }

  function renderInsightTab(opt) {
    const prosHtml = opt.pros.map(p => `<li>${p}</li>`).join('');
    const consHtml = opt.cons.map(c => `<li>${c}</li>`).join('');
    return `
      <div class="insight-section">
        ${renderInlineMath(opt.insight)}
      </div>
      <div class="pros-cons">
        <div class="col pros"><h4>✓ Strengths</h4><ul>${prosHtml}</ul></div>
        <div class="col cons"><h4>✗ Limitations</h4><ul>${consHtml}</ul></div>
      </div>`;
  }

  function renderMathTab(opt) {
    const rules = (opt.updateRules || []).map(r => `
      <div class="math-block">
        ${r.label ? `<div class="math-label">${r.label}</div>` : ''}
        ${r.formula ? renderMath(r.formula, true) : ''}
      </div>`).join('');

    const params = (opt.hyperparams || []);
    const paramsHtml = params.length ? `
      <h3 style="font-size:14px;font-weight:600;margin:20px 0 8px;">Hyperparameters</h3>
      <table class="hyperparams-table">
        <thead><tr><th>Parameter</th><th>Symbol</th><th>Default</th><th>Description</th></tr></thead>
        <tbody>${params.map(p => `
          <tr>
            <td>${p.name}</td>
            <td><code>${p.symbol}</code></td>
            <td><span class="default">${p.default}</span></td>
            <td style="color:var(--text-muted)">${p.description}</td>
          </tr>`).join('')}
        </tbody>
      </table>` : '';

    const codeHtml = opt.pytorchCode ? `
      <h3 style="font-size:14px;font-weight:600;margin:24px 0 8px;">Implementation</h3>
      <p style="color:var(--text-muted);font-size:13px;margin-bottom:8px;">
        Minimal NumPy implementation matching the update rules above.
        The same class interface is used by <a href="https://pytorch.org/docs/stable/optim.html"
        target="_blank" style="color:var(--accent)">PyTorch's optimizer API</a>.
      </p>
      ${renderCodeBlock(opt.pytorchCode, opt.id)}` : '';

    const stepAnimHtml = (typeof STEP_ANIMATIONS !== 'undefined' && STEP_ANIMATIONS[opt.id]) ? `
      <div class="step-animation">
        <h3>Step-by-Step Visualization</h3>
        <div class="step-progress" id="step-progress-${opt.id}"></div>
        <div class="step-flow-wrap">
          <div id="step-flow-${opt.id}" class="flow-diagram-container"></div>
        </div>
        <div class="step-info">
          <div id="step-formula-${opt.id}" class="step-formula"></div>
          <div class="step-controls">
            <button class="step-btn" onclick="app.stepAnim.prev('${opt.id}')">◀ Prev</button>
            <span id="step-counter-${opt.id}" class="step-counter">Step 1 / N</span>
            <button class="step-btn" onclick="app.stepAnim.next('${opt.id}')">Next ▶</button>
            <button class="step-btn primary" onclick="app.stepAnim.play('${opt.id}')" id="step-play-${opt.id}">▶ Auto</button>
          </div>
        </div>
      </div>` : '';

    return `
      <div class="insight-section">
        <h3><span class="icon">∂</span> Update Rules</h3>
        ${rules}
        ${paramsHtml}
        ${codeHtml}
        ${stepAnimHtml}
      </div>`;
  }

  function renderVizTab(opt) {
    const vc = (typeof VIZ_CONFIGS !== 'undefined' && VIZ_CONFIGS[opt.id]) || opt.vizConfig || {};
    const defaultLoss = vc.lossKey || 'quadratic';
    const lossOpts = Object.entries(LOSS_FUNCTIONS).map(([k, v]) =>
      `<option value="${k}"${k === defaultLoss ? ' selected' : ''}>${v.name}</option>`).join('');
    const params = (opt.hyperparams || []).slice(0, 3);
    const demoP = vc.demoParams || {};
    const slidersHtml = params.map(p => {
      const key = paramKey(p.symbol);
      const val = demoP[key] !== undefined ? demoP[key] : parseFloat(p.default);
      const [lo, hi] = p.range;
      const step = (hi - lo) / 100;
      return `<div class="slider-group">
        <div class="slider-label">
          <span class="name">${p.symbol}</span>
          <span class="val" id="sv-${opt.id}-${key}">${formatVal(val)}</span>
        </div>
        <input type="range" min="${lo}" max="${hi}" step="${step}" value="${val}"
          oninput="app.onSlider('${opt.id}','${key}',this.value)"
          id="sr-${opt.id}-${key}">
      </div>`;
    }).join('');

    return `
      <div class="viz-container">
        <div class="viz-row">
          <div class="viz-3d-wrap" id="viz-3d-${opt.id}" style="height:360px;"></div>
          <div class="conv-chart-wrap">
            <div class="chart-title">Loss vs Step (log scale)</div>
            <canvas id="conv-canvas-${opt.id}" width="260" height="300"></canvas>
          </div>
        </div>
        <div id="insight-box-${opt.id}" class="insight-box">
          ${vc.insightSteps && vc.insightSteps[0] ? vc.insightSteps[0].text : 'Press Play to start the animation.'}
        </div>
        <div class="viz-controls">
          <div class="ctrl-group">
            <label>Surface:</label>
            <select onchange="app.onLossChange('${opt.id}',this.value)">${lossOpts}</select>
          </div>
          <div class="ctrl-group">
            <button class="viz-btn primary" onclick="app.togglePlay('${opt.id}')" id="play-btn-${opt.id}">▶ Play</button>
            <button class="viz-btn" onclick="app.stepFwd('${opt.id}')">⊢ Step</button>
            <button class="viz-btn" onclick="app.resetViz('${opt.id}')">↺ Reset</button>
          </div>
          <div class="ctrl-group" style="font-size:11px;color:var(--text-dim)">Click surface to set start</div>
          ${slidersHtml}
        </div>
      </div>`;
  }

  // ── Viz initialization (Plotly 3D) ──────────────────────────────────
  function initViz(opt) {
    const container = document.getElementById(`viz-3d-${opt.id}`);
    if (!container || container._viz) return;
    const vc = (typeof VIZ_CONFIGS !== 'undefined' && VIZ_CONFIGS[opt.id]) || opt.vizConfig || {};
    const lossKey = vc.lossKey || 'quadratic';
    const p = defaultParams(opt);
    // Override with vizConfig demo params for guaranteed convergence
    if (vc.demoParams) Object.assign(p, vc.demoParams);
    const viz = new OptimizerViz3D(container, lossKey, opt.id, p);
    if (vc.maxSteps) viz.maxSteps = vc.maxSteps;
    if (vc.animSpeed) viz.animSpeed = vc.animSpeed;
    const insightSteps = vc.insightSteps || [];
    viz.onStep = (step, traj) => {
      const cc = document.getElementById(`conv-canvas-${opt.id}`);
      if (cc) viz.drawConvergenceChart(cc, step);
      // Update insight box
      const box = document.getElementById(`insight-box-${opt.id}`);
      if (box && insightSteps.length) {
        const active = [...insightSteps].reverse().find(s => step >= s.at);
        if (active) {
          box.classList.add('fade');
          setTimeout(() => {
            if (box.textContent !== active.text) box.textContent = active.text;
            box.classList.remove('fade');
          }, 150);
        }
      }
    };
    viz.onDone = () => {
      const btn = document.getElementById(`play-btn-${opt.id}`);
      if (btn) btn.textContent = '▶ Play';
      const cc = document.getElementById(`conv-canvas-${opt.id}`);
      if (cc) viz.drawConvergenceChart(cc, viz.trajectory.length - 1);
    };
    const [sx, sy] = vc.startXY || [null, null];
    viz.reset(sx, sy);
    container._viz = viz;
    currentViz = viz;
    // Auto-start animation so the user immediately sees the optimizer in action
    setTimeout(() => {
      if (!viz.playing && document.body.contains(container)) {
        viz.play();
        const btn = document.getElementById(`play-btn-${opt.id}`);
        if (btn) btn.textContent = '⏸ Pause';
      }
    }, 300);
  }

  function defaultParams(opt) {
    const p = { eta: 0.001, beta1: 0.9, beta2: 0.999, eps: 1e-8, rho: 0.9, beta: 0.9, mu: 0.9 };
    if (opt.hyperparams) opt.hyperparams.forEach(h => {
      const k = paramKey(h.symbol);
      if (h.default) p[k] = parseFloat(h.default);
    });
    return p;
  }

  function paramKey(sym) {
    const map = { 'η': 'eta', 'β₁': 'beta1', 'β₂': 'beta2', 'ε': 'eps', 'ρ': 'rho',
                  'β': 'beta', 'μ': 'mu', 'λ': 'wd', 'α': 'alpha',
                  'β₃': 'beta3', 'T': 'warmup', 'k': 'k', 'ε₁': 'eps' };
    return map[sym] || sym;
  }

  function formatVal(v) {
    if (v === 0) return '0';
    if (Math.abs(v) < 0.001) return v.toExponential(1);
    if (Math.abs(v) > 100) return v.toFixed(0);
    return parseFloat(v.toPrecision(3)).toString();
  }

  // ── Public API ───────────────────────────────────────────────────────
  function switchTab(btn, tabName) {
    const detail = btn.closest('.opt-detail');
    detail.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    detail.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const panel = document.getElementById(`tab-${tabName}`);
    if (panel) panel.classList.add('active');
    if (tabName === 'viz') {
      const activeOpt = OPTIMIZERS.find(o => o.id === activeOptId);
      if (activeOpt) setTimeout(() => initViz(activeOpt), 50);
    }
    if (tabName === 'math') {
      const activeOpt = OPTIMIZERS.find(o => o.id === activeOptId);
      if (activeOpt && typeof getOrCreateStepAnim === 'function') {
        setTimeout(() => { 
          const sa = getOrCreateStepAnim(activeOpt.id);
          if (sa) sa.go(0);
        }, 50);
      }
    }
  }

  function togglePlay(optId) {
    const c = document.getElementById(`viz-3d-${optId}`);
    const viz = c && c._viz;
    if (!viz) return;
    const btn = document.getElementById(`play-btn-${optId}`);
    if (viz.playing) {
      viz.stop();
      if (btn) btn.textContent = '▶ Play';
    } else {
      if (viz.step >= viz.trajectory.length - 1) viz.reset(viz.startX, viz.startY);
      viz.play();
      if (btn) btn.textContent = '⏸ Pause';
    }
  }

  function stepFwd(optId) {
    const c = document.getElementById(`viz-3d-${optId}`);
    if (c && c._viz) c._viz.stepForward();
  }

  function resetViz(optId) {
    const c = document.getElementById(`viz-3d-${optId}`);
    if (c && c._viz) {
      c._viz.reset();
      const btn = document.getElementById(`play-btn-${optId}`);
      if (btn) btn.textContent = '▶ Play';
    }
  }

  function onSlider(optId, key, val) {
    const c = document.getElementById(`viz-3d-${optId}`);
    const display = document.getElementById(`sv-${optId}-${key}`);
    if (display) display.textContent = formatVal(parseFloat(val));
    if (c && c._viz) {
      c._viz.updateHyperparams({ [key]: parseFloat(val) });
      const btn = document.getElementById(`play-btn-${optId}`);
      if (btn) btn.textContent = '▶ Play';
    }
  }

  function onLossChange(optId, lossKey) {
    const c = document.getElementById(`viz-3d-${optId}`);
    if (c && c._viz) {
      c._viz.setLoss(lossKey);
      const btn = document.getElementById(`play-btn-${optId}`);
      if (btn) btn.textContent = '▶ Play';
      const cc = document.getElementById(`conv-canvas-${optId}`);
      if (cc) c._viz.drawConvergenceChart(cc, 0);
    }
  }

  function copyCode(id) {
    const el = document.getElementById(`code-${id}`);
    if (!el) return;
    // strip HTML tags to get plain text
    const text = el.innerHTML.replace(/<[^>]+>/g, '');
    const decoded = text.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
    navigator.clipboard.writeText(decoded).then(() => {
      const btn = document.querySelector(`[onclick="app.copyCode('${id}')"]`);
      if (btn) { btn.textContent = 'Copied!'; btn.classList.add('copied'); }
      setTimeout(() => {
        if (btn) { btn.textContent = 'Copy'; btn.classList.remove('copied'); }
      }, 2000);
    }).catch(() => {});
  }

  function filterNav(q) { renderNav(q); }

  // ── Compare mode ─────────────────────────────────────────────────────
  function showCompare() {
    activeOptId = '__compare__';
    renderNav();
    document.getElementById('compare-nav-btn').classList.add('active');

    const selected = new Set(['sgd', 'momentum', 'adam', 'adamw', 'lion']);
    const lossOpts = Object.entries(LOSS_FUNCTIONS).map(([k, v]) =>
      `<option value="${k}">${v.name}</option>`).join('');
    const COLORS = ['#4f8ef7', '#a78bfa', '#34d399', '#f87171', '#fbbf24', '#fb923c', '#e879f9', '#2dd4bf'];

    const chipsHtml = OPTIMIZERS.map((o, i) => `
      <div class="compare-chip${selected.has(o.id) ? ' selected' : ''}"
           onclick="app.toggleCompareOpt('${o.id}', this)"
           data-id="${o.id}">
        <span class="dot" style="background:${COLORS[i % COLORS.length]};border-radius:50%;width:8px;height:8px;display:inline-block;"></span>
        ${o.name}
      </div>`).join('');

    document.getElementById('content').innerHTML = `
      <div class="compare-view">
        <div class="compare-header">
          <h1>Compare Optimizers</h1>
          <p>Select up to 8 optimizers to visualize their trajectories on the same loss surface.</p>
        </div>
        <div class="compare-controls">
          <label>Loss surface:</label>
          <select onchange="app.onCompareLoss(this.value)">${lossOpts}</select>
          <button class="viz-btn primary" onclick="app.runCompare()">▶ Run</button>
          <button class="viz-btn" onclick="app.playCompare()">⏩ Animate</button>
        </div>
        <div class="compare-select-grid">${chipsHtml}</div>
        <div class="compare-canvas-wrap" id="compare-canvas-wrap" style="height:480px;"></div>
        <div class="compare-legend" id="compare-legend"></div>
        <div class="compare-summary" id="compare-summary"></div>
      </div>`;

    window._compareSelected = new Set(selected);
    window._compareLoss = 'rosenbrock';
    setTimeout(() => initCompare(), 100);
    window.location.hash = '#compare';
  }

  function toggleCompareOpt(id, el) {
    if (!window._compareSelected) window._compareSelected = new Set();
    if (window._compareSelected.has(id)) {
      window._compareSelected.delete(id);
      el.classList.remove('selected');
    } else {
      if (window._compareSelected.size >= 8) return;
      window._compareSelected.add(id);
      el.classList.add('selected');
    }
  }

  function onCompareLoss(key) { window._compareLoss = key; }

  function initCompare() {
    const wrap = document.getElementById('compare-canvas-wrap');
    if (!wrap) return;
    const ids = [...(window._compareSelected || ['sgd', 'adam', 'adamw', 'lion'])];
    const lossKey = window._compareLoss || 'rosenbrock';
    if (window._compareViz) window._compareViz.destroy();
    const viz = new CompareViz3D(wrap, lossKey, ids);
    viz.compute();
    window._compareViz = viz;
    renderCompareLegend(ids);
    renderCompareSummary(ids, viz);
  }

  function runCompare() { initCompare(); }
  function playCompare() {
    if (window._compareViz) {
      if (window._compareViz.playing) window._compareViz.stop();
      else { window._compareViz.compute(); window._compareViz.play(); }
    }
  }

  function renderCompareLegend(ids) {
    const COLORS = ['#4f8ef7', '#a78bfa', '#34d399', '#f87171', '#fbbf24', '#fb923c', '#e879f9', '#2dd4bf'];
    const legend = document.getElementById('compare-legend');
    if (!legend) return;
    legend.innerHTML = ids.map((id, i) => {
      const opt = OPTIMIZERS.find(o => o.id === id);
      return opt ? `<div class="compare-legend-item">
        <div class="line" style="background:${COLORS[i]}"></div>
        <span>${opt.name}</span>
      </div>` : '';
    }).join('');
  }

  function renderCompareSummary(ids, viz) {
    const COLORS = ['#2563eb','#7c3aed','#059669','#dc2626','#d97706','#ea580c','#db2777','#0891b2'];
    const container = document.getElementById('compare-summary');
    if (!container || !viz) return;
    const lf = viz.getLoss();
    const initLoss = lf.f(lf.start.x, lf.start.y);
    const rows = ids.map((id, i) => {
      const opt = OPTIMIZERS.find(o => o.id === id);
      const traj = viz.trajectories[id];
      if (!opt || !traj) return '';
      const losses = traj.map(pt => lf.f(pt.x, pt.y));
      const find = (threshold) => {
        const idx = losses.findIndex(v => v < initLoss * threshold);
        return idx === -1 ? null : idx;
      };
      const finalLoss = losses[losses.length - 1];
      const f50 = find(0.5); const f1 = find(0.01);
      return `<tr>
        <td style="display:flex;align-items:center;gap:6px;">
          <span style="width:10px;height:10px;border-radius:50%;background:${COLORS[i % COLORS.length]};flex-shrink:0;"></span>
          ${opt.name}
        </td>
        <td class="${f50 !== null ? 'reached' : 'not-reached'}">${f50 !== null ? f50 : '>'+ traj.length}</td>
        <td class="${f1 !== null ? 'reached' : 'not-reached'}">${f1 !== null ? f1 : '>'+ traj.length}</td>
        <td class="${isFinite(finalLoss) && finalLoss < 0.01 ? 'reached' : 'not-reached'}">${isFinite(finalLoss) ? finalLoss.toExponential(2) : '—'}</td>
      </tr>`;
    }).join('');
    container.innerHTML = `
      <div class="compare-summary">
        <h3>Convergence Summary</h3>
        <table class="compare-summary-table">
          <thead><tr>
            <th>Optimizer</th><th>Steps to 50% loss</th><th>Steps to 1% loss</th><th>Final Loss</th>
          </tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  // ── Hash routing ─────────────────────────────────────────────────────
  function handleHash() {
    const hash = window.location.hash;
    if (hash.startsWith('#opt/')) {
      const id = hash.slice(5);
      if (OPTIMIZERS.find(o => o.id === id)) renderOptimizer(id);
    } else if (hash === '#compare') {
      showCompare();
    }
  }

  // ── Init ─────────────────────────────────────────────────────────────
  function init() {
    renderNav();
    handleHash();
    window.addEventListener('hashchange', handleHash);
    if (!window.location.hash) {
      renderOptimizer('adam'); // default to Adam
    }
  }

  document.addEventListener('DOMContentLoaded', init);

  return {
    showOptimizer: renderOptimizer,
    showCompare,
    switchTab,
    togglePlay,
    stepFwd,
    resetViz,
    onSlider,
    onLossChange,
    filterNav,
    toggleCompareOpt,
    onCompareLoss,
    runCompare,
    playCompare,
    copyCode,
    stepAnim: {
      prev(id) { const a = getOrCreateStepAnim(id); if (a) a.prev(); },
      next(id) { const a = getOrCreateStepAnim(id); if (a) a.next(); },
      go(id, idx) { const a = getOrCreateStepAnim(id); if (a) a.go(idx); },
      play(id) {
        const a = getOrCreateStepAnim(id);
        if (!a) return;
        const btn = document.getElementById(`step-play-${id}`);
        a.play();
        if (btn) btn.textContent = a.autoTimer ? '⏸ Pause' : '▶ Auto';
      }
    }
  };
})();
