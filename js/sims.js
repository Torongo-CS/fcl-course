{
// ---------- shared helpers ----------
let uid = 0;
const probe = document.createElement('span'); probe.style.display = 'none'; document.body.appendChild(probe);
const cv = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; };
const pal = () => ({ brand: cv('--brand'), acc: cv('--acc'), ink: cv('--ink'), mute: cv('--mute'), line: cv('--line'), bg: cv('--bg'), soft: cv('--soft'), ok: cv('--ok') });
const CLS_L = ['#47378c', '#c8365f', '#1f7a72', '#d48a1e', '#4f7fd0', '#9a56b8', '#7d6a4f', '#5f8f3a'];
const CLS_D = ['#a89af0', '#ff86a6', '#5fcfc2', '#f2b553', '#86aef5', '#cf98ec', '#c4ae8c', '#9fcf6f'];
// series colours follow the light / dark switch (read at draw time)
const CLS = new Proxy([], { get: (_, k) => (document.documentElement.dataset.theme === 'dark' ? CLS_D : CLS_L)[k] });
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
function mk(tag, html = '', cls = '') { const e = document.createElement(tag); if (cls) e.className = cls; e.innerHTML = html; return e; }
function row(parent) { const r = mk('div', '', 'row'); parent.appendChild(r); return r; }
function slider(parent, label, min, max, step, val, fmt = v => v) {
  const id = 'sim' + (++uid); const l = mk('label'); l.htmlFor = id;
  l.innerHTML = `<b>${label}: <span></span></b>`;
  const i = document.createElement('input'); Object.assign(i, { type: 'range', min, max, step, value: val, id });
  l.appendChild(i); parent.appendChild(l);
  const sp = l.querySelector('span'); const upd = () => sp.textContent = fmt(+i.value); upd(); i.addEventListener('input', upd);
  return i;
}
function select(parent, label, opts, val) {
  const id = 'sim' + (++uid); const l = mk('label'); l.htmlFor = id; l.innerHTML = `<b>${label}</b>`;
  const s = document.createElement('select'); s.id = id;
  s.innerHTML = opts.map(o => `<option value="${o[0]}">${o[1]}</option>`).join(''); s.value = val;
  l.appendChild(s); parent.appendChild(l); return s;
}
function btn(parent, text, pri) { const b = mk('button', text, pri ? 'pri' : ''); b.type = 'button'; parent.appendChild(b); return b; }
function canvasIn(el, ratio, draw) {
  const c = document.createElement('canvas'); el.appendChild(c); const ctx = c.getContext('2d');
  const o = { c, ctx, W: 300, H: 300 };
  o.fit = () => { const w = c.clientWidth || 300, dpr = window.devicePixelRatio || 1; o.W = w; o.H = Math.round(w * ratio);
    c.style.height = o.H + 'px'; c.width = Math.round(w * dpr); c.height = Math.round(o.H * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); };
  const ro = new ResizeObserver(() => { if (Math.abs((c.clientWidth || 0) - o.W) > 1) o.fit(); }); ro.observe(c);
  return o;
}
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const gauss = (r = Math.random) => { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
function gamma(a, r = Math.random) {
  if (a < 1) return gamma(a + 1, r) * Math.pow(r() || 1e-12, 1 / a);
  const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) { let x, v; do { x = gauss(r); v = 1 + c * x; } while (v <= 0); v = v ** 3; const u = r();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v; }
}
const dirichlet = (a, k, r) => { const g = Array.from({ length: k }, () => gamma(a, r)); const s = g.reduce((x, y) => x + y, 0) || 1; return g.map(x => x / s); };
function out(el) { const o = mk('div', '', 'out'); el.appendChild(o); return o; }
function mapper(o, x0, x1, y0, y1, pad = 10) { // world -> canvas, equal-ish scale
  const sx = (o.W - 2 * pad) / (x1 - x0), sy = (o.H - 2 * pad) / (y1 - y0);
  return { X: x => pad + (x - x0) * sx, Y: y => o.H - pad - (y - y0) * sy, sx, sy };
}
const S = {};

// ---------- 1. neuron ----------
S.neuron = el => {
  const r = rng(7), pts = [];
  for (let i = 0; i < 40; i++) { const c = i % 2; pts.push([(c ? 1 : -1) * 0.9 + gauss(r) * 0.9, (c ? 1 : -1) * 0.7 + gauss(r) * 0.9, c]); }
  el.appendChild(mk('p', '<b>A single neuron as a classifier.</b> Dots: nodules (orange = suspicious, teal = benign) by size x₁ and density x₂. Shaded side = neuron output above 0.5.'));
  const g = canvasIn(el, 0.75, draw);
  const r1 = row(el);
  const w1 = slider(r1, 'w₁ (size weight)', -3, 3, 0.1, 1), w2 = slider(r1, 'w₂ (density weight)', -3, 3, 0.1, 0.2), b = slider(r1, 'b (bias)', -3, 3, 0.1, 0.5);
  const o = out(el);
  [w1, w2, b].forEach(i => i.addEventListener('input', draw));
  function draw() {
    const P = pal(), ctx = g.ctx, m = mapper(g, -3.5, 3.5, -3, 3, 4);
    const W1 = +w1.value, W2 = +w2.value, B = +b.value; ctx.clearRect(0, 0, g.W, g.H);
    for (let px = 0; px < g.W; px += 6) for (let py = 0; py < g.H; py += 6) {
      const x = -3.5 + px / m.sx, y = 3 - py / m.sy, p = 1 / (1 + Math.exp(-(W1 * x + W2 * y + B)));
      ctx.globalAlpha = Math.abs(p - 0.5) * 0.35; ctx.fillStyle = p > 0.5 ? P.acc : P.brand; ctx.fillRect(px, py, 6, 6);
    }
    ctx.globalAlpha = 1; let ok = 0;
    pts.forEach(([x, y, c]) => { const pred = W1 * x + W2 * y + B > 0 ? 1 : 0; if (pred === c) ok++;
      ctx.beginPath(); ctx.arc(m.X(x), m.Y(y), 5, 0, 7); ctx.fillStyle = c ? P.acc : P.brand; ctx.fill(); ctx.strokeStyle = P.bg; ctx.stroke(); });
    if (Math.abs(W2) > 1e-6 || Math.abs(W1) > 1e-6) { ctx.strokeStyle = P.ink; ctx.lineWidth = 2; ctx.beginPath();
      if (Math.abs(W2) > 1e-6) { ctx.moveTo(m.X(-3.5), m.Y((-B - W1 * -3.5) / W2)); ctx.lineTo(m.X(3.5), m.Y((-B - W1 * 3.5) / W2)); }
      else { ctx.moveTo(m.X(-B / W1), m.Y(-3)); ctx.lineTo(m.X(-B / W1), m.Y(3)); } ctx.stroke(); }
    o.textContent = `z = ${W1.toFixed(1)}·x₁ + ${W2.toFixed(1)}·x₂ + ${B.toFixed(1)},  output = sigmoid(z)\naccuracy on these 40 nodules: ${ok}/40\nTraining = an algorithm that finds the best w₁, w₂, b for you.`;
  }
  g.fit();
};

// ---------- 2. gradient descent ----------
S.gd = el => {
  const fns = { bowl: { f: w => (w - 3) ** 2, d: w => 2 * (w - 3), start: -1 }, bumpy: { f: w => 0.3 * (w - 3) ** 2 + 1.2 * Math.sin(3 * w) + 1.5, d: w => 0.6 * (w - 3) + 3.6 * Math.cos(3 * w), start: -1.2 } };
  const g = canvasIn(el, 0.62, draw);
  const r1 = row(el); const lr = slider(r1, 'learning rate η', 0.01, 1.2, 0.01, 0.1); const pre = select(r1, 'loss shape', [['bowl', 'smooth bowl'], ['bumpy', 'bumpy (local dips)']], 'bowl');
  const r2 = row(el); const bs = btn(r2, 'Step', true), br = btn(r2, 'Run 20 steps'), bz = btn(r2, 'Reset');
  const o = out(el); let fn = fns.bowl, w, path;
  function reset() { fn = fns[pre.value]; w = fn.start; path = [w]; draw(); }
  function step() { if (!isFinite(w) || Math.abs(w) > 1e6) return; w = w - +lr.value * fn.d(w); path.push(w); draw(); }
  bs.onclick = step; bz.onclick = reset; pre.onchange = reset; lr.addEventListener('input', reset);
  br.onclick = () => { let k = 0; const tick = () => { step(); if (++k < 20) reduce ? tick() : setTimeout(tick, 70); }; tick(); };
  function draw() {
    if (!path) return; const P = pal(), ctx = g.ctx; ctx.clearRect(0, 0, g.W, g.H);
    let lo = Infinity, hi = -Infinity; for (let x = -2; x <= 8; x += 0.05) { const v = fn.f(x); lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const m = mapper(g, -2, 8, lo - 0.5, hi + 0.5, 12);
    ctx.strokeStyle = P.brand; ctx.lineWidth = 2.5; ctx.beginPath(); for (let x = -2; x <= 8; x += 0.05) { const X = m.X(x), Y = m.Y(fn.f(x)); x === -2 ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y); } ctx.stroke();
    ctx.fillStyle = P.mute; ctx.font = '13px Atkinson Hyperlegible, sans-serif'; ctx.fillText('loss L(w)', 14, 18); ctx.fillText('w', g.W - 20, g.H - 16);
    path.forEach((p, i) => { if (p < -2 || p > 8) return; ctx.globalAlpha = 0.25 + 0.75 * (i / path.length); ctx.beginPath(); ctx.arc(m.X(p), m.Y(fn.f(p)), i === path.length - 1 ? 8 : 4, 0, 7); ctx.fillStyle = P.acc; ctx.fill(); });
    ctx.globalAlpha = 1;
    const div = !isFinite(w) || w < -2 || w > 8;
    o.textContent = div ? `step ${path.length - 1}: w = ${isFinite(w) ? w.toExponential(2) : 'overflow'}  → diverged! The steps overshoot more each time.` :
      `step ${path.length - 1}: w = ${w.toFixed(3)}   L(w) = ${fn.f(w).toFixed(3)}   slope dL/dw = ${fn.d(w).toFixed(3)}\nnext step: w − η·slope = ${(w - +lr.value * fn.d(w)).toFixed(3)}`;
  }
  reset(); g.fit();
};

// ---------- 3. convolution ----------
S.conv = el => {
  const N = 8;
  const shapes = {
    square: (r, c) => r >= 2 && r <= 5 && c >= 2 && c <= 5,
    vline: (r, c) => c === 3 || c === 4,
    cross: (r, c) => r === c || r + c === 7,
    nodule: (r, c) => (r - 3.5) ** 2 + (c - 3.5) ** 2 < 5.5
  };
  const kernels = { vert: [[1, 0, -1], [1, 0, -1], [1, 0, -1]], horiz: [[1, 1, 1], [0, 0, 0], [-1, -1, -1]], blur: [[1, 1, 1], [1, 1, 1], [1, 1, 1]], sharp: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], ident: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] };
  let img = [], K = kernels.vert.map(r => r.slice()), outv = [], pos = -1;
  const setShape = s => { img = Array.from({ length: N }, (_, r) => Array.from({ length: N }, (_, c) => shapes[s](r, c) ? 1 : 0)); };
  setShape('square');
  const r1 = row(el);
  const shp = select(r1, 'input picture', [['square', 'square (bright organ)'], ['nodule', 'round nodule'], ['vline', 'vertical bar'], ['cross', 'X shape']], 'square');
  const ker = select(r1, 'kernel', [['vert', 'vertical edge'], ['horiz', 'horizontal edge'], ['blur', 'box sum (blur)'], ['sharp', 'sharpen'], ['ident', 'identity']], 'vert');
  const pad = select(r1, 'padding P', [['0', '0'], ['1', '1']], '0'), str = select(r1, 'stride S', [['1', '1'], ['2', '2']], '1');
  const panels = mk('div', '', 'panels'); el.appendChild(panels);
  const pIn = mk('div'), pK = mk('div'), pOut = mk('div'), pRel = mk('div'), pPool = mk('div');
  [pIn, pK, pOut, pRel, pPool].forEach(p => panels.appendChild(p));
  const r2 = row(el); const bs = btn(r2, 'Step', true), ba = btn(r2, 'Run all'), bz = btn(r2, 'Reset output');
  const o = out(el);
  const P_ = () => +pad.value, S_ = () => +str.value, osz = () => Math.floor((N + 2 * P_() - 3) / S_()) + 1;
  const px = (r, c) => { const p = P_(); r -= p; c -= p; return r < 0 || c < 0 || r >= N || c >= N ? 0 : img[r][c]; };
  function resetOut() { const n = osz(); outv = Array.from({ length: n * n }, () => null); pos = -1; render(); }
  function calc(k) { const n = osz(), r = Math.floor(k / n) * S_(), c = (k % n) * S_(); let s = 0; const terms = [];
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) { const a = px(r + u, c + v), b = K[u][v]; s += a * b; terms.push(`${a}×${b < 0 ? '(' + b + ')' : b}`); }
    outv[k] = s; return { r, c, s, terms }; }
  function color(v, m) { if (v == null) return ''; if (!m) return 'background:var(--bg)'; const p = Math.round(Math.min(1, Math.abs(v) / m) * 70);
    return `background:color-mix(in srgb, var(${v >= 0 ? '--brand' : '--acc'}) ${p}%, var(--bg))`; }
  function grid(n, cell) { return `<div class="grid" style="grid-template-columns:repeat(${n},30px)">${Array.from({ length: n * n }, (_, i) => cell(Math.floor(i / n), i % n)).join('')}</div>`; }
  function render(hl) {
    const p = P_(), n = N + 2 * p;
    pIn.innerHTML = `<h4>Input ${N}×${N}${p ? ' + zero padding' : ''} (click to draw)</h4>` + grid(n, (r, c) => {
      const isPad = r < p || c < p || r >= N + p || c >= N + p, v = px(r, c);
      const on = hl && r >= hl.r && r < hl.r + 3 && c >= hl.c && c < hl.c + 3;
      return `<div data-r="${r - p}" data-c="${c - p}" class="${on ? 'hl' : ''}" style="${isPad ? 'border-style:dashed;color:var(--mute)' : v ? 'background:var(--ink);color:var(--bg)' : ''}">${v}</div>`; });
    pK.innerHTML = '<h4>Kernel 3×3 (click to change)</h4>' + grid(3, (r, c) => `<div data-kr="${r}" data-kc="${c}" style="cursor:pointer;${color(K[r][c], 5)}">${K[r][c]}</div>`);
    const no = osz(), m = Math.max(1, ...outv.filter(v => v != null).map(Math.abs));
    pOut.innerHTML = `<h4>Output ${no}×${no} = ⌊(${N}+2·${p}−3)/${S_()}⌋+1</h4>` + grid(no, (r, c) => { const k = r * no + c, v = outv[k];
      return `<div class="${k === pos ? 'hl' : ''}" style="${color(v, m)}">${v == null ? '' : v}</div>`; });
    const done = outv.every(v => v != null);
    if (done) {
      const rel = outv.map(v => Math.max(0, v)), mr = Math.max(1, ...rel);
      pRel.innerHTML = '<h4>After ReLU</h4>' + grid(no, (r, c) => `<div style="${color(rel[r * no + c], mr)}">${rel[r * no + c]}</div>`);
      const q = Math.floor(no / 2);
      if (q >= 1) { const pool = []; for (let r = 0; r < q; r++) for (let c = 0; c < q; c++) pool.push(Math.max(rel[2 * r * no + 2 * c], rel[2 * r * no + 2 * c + 1], rel[(2 * r + 1) * no + 2 * c], rel[(2 * r + 1) * no + 2 * c + 1]));
        pPool.innerHTML = '<h4>Max pool 2×2</h4>' + grid(q, (r, c) => `<div style="${color(pool[r * q + c], mr)}">${pool[r * q + c]}</div>`); }
      else pPool.innerHTML = '';
    } else { pRel.innerHTML = ''; pPool.innerHTML = ''; }
  }
  pIn.addEventListener('click', e => { const d = e.target.closest('[data-r]'); if (!d) return; const r = +d.dataset.r, c = +d.dataset.c; if (r < 0 || c < 0 || r >= N || c >= N) return; img[r][c] ^= 1; resetOut(); });
  pK.addEventListener('click', e => { const d = e.target.closest('[data-kr]'); if (!d) return; const cyc = [-1, 0, 1, 2], r = +d.dataset.kr, c = +d.dataset.kc; K[r][c] = cyc[(cyc.indexOf(K[r][c]) + 1) % cyc.length] ?? 0; resetOut(); });
  shp.onchange = () => { setShape(shp.value); resetOut(); }; ker.onchange = () => { K = kernels[ker.value].map(r => r.slice()); resetOut(); };
  pad.onchange = resetOut; str.onchange = resetOut; bz.onclick = () => { resetOut(); o.textContent = 'Press Step.'; };
  bs.onclick = () => { const n = osz(); pos = (pos + 1) % (n * n); const res = calc(pos); render(res);
    o.textContent = `Output cell (${Math.floor(pos / n)}, ${pos % n}): kernel placed at input rows ${res.r - P_()}..${res.r - P_() + 2}, columns ${res.c - P_()}..${res.c - P_() + 2}\n${res.terms.join(' + ')} = ${res.s}`; };
  ba.onclick = () => { for (let k = 0; k < outv.length; k++) calc(k); pos = -1; render(); o.textContent = 'All positions computed. Large positive (teal) = strong match with the kernel pattern; negative (orange) = the opposite pattern. ReLU keeps only positive evidence; max pooling keeps the strongest response in each 2×2 window.'; };
  resetOut(); o.textContent = 'Press Step to slide the kernel one position.';
};

// ---------- 4. resnet gradients ----------
S.resnet = el => {
  const g = canvasIn(el, 0.5, draw);
  const r1 = row(el); const L = slider(r1, 'number of layers / blocks', 5, 60, 1, 30), a = slider(r1, 'plain layer gradient factor', 0.5, 1, 0.01, 0.8), e = slider(r1, 'residual branch derivative F\'(x)', -0.05, 0.05, 0.005, 0.01);
  const o = out(el); [L, a, e].forEach(i => i.addEventListener('input', draw));
  function draw() {
    const P = pal(), ctx = g.ctx, n = +L.value, A = +a.value, E = +e.value; ctx.clearRect(0, 0, g.W, g.H);
    const plain = [], res = []; for (let l = 1; l <= n; l++) { plain.push(Math.log10(A ** (n - l))); res.push(Math.log10((1 + E) ** (n - l))); }
    const lo = Math.min(-1, ...plain, ...res), hi = Math.max(1, ...res);
    const m = mapper(g, 1, n, lo, hi, 28);
    ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(m.X(1), m.Y(0)); ctx.lineTo(m.X(n), m.Y(0)); ctx.stroke();
    ctx.fillStyle = P.mute; ctx.font = '13px Atkinson Hyperlegible, sans-serif'; ctx.fillText('gradient size (log scale), 1 = healthy', 30, 16); ctx.fillText('layer 1 (input side)', 28, g.H - 6); ctx.textAlign = 'right'; ctx.fillText('layer ' + n + ' (output side)', g.W - 8, g.H - 6); ctx.textAlign = 'left';
    [[plain, P.acc, 'plain network'], [res, P.brand, 'with shortcuts']].forEach(([s, col, name]) => { ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); s.forEach((v, i) => { const X = m.X(i + 1), Y = m.Y(v); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.stroke();
      ctx.fillStyle = col; ctx.font = '600 14px Atkinson Hyperlegible, sans-serif'; ctx.fillText(name, m.X(1) + 6, m.Y(s[0]) + (s === plain ? 18 : -8)); });
    o.textContent = `Gradient reaching layer 1 after passing ${n - 1} layers:\nplain:     ${A}^${n - 1} = ${(A ** (n - 1)).toExponential(2)}\nresidual:  (1 + ${E})^${n - 1} = ${((1 + E) ** (n - 1)).toFixed(3)}\nToy model: real ResNets also use careful initialization and normalization.`;
  }
  g.fit();
};

// ---------- 5. U-Net shapes ----------
S.unet = el => {
  const r1 = row(el);
  const sz = select(r1, 'input size', [['64', '64'], ['128', '128'], ['256', '256'], ['572', '572']], '256');
  const md = select(r1, 'convolution padding', [['same', 'same (padded, modern)'], ['valid', 'valid (original 2015)']], 'same');
  const bc = select(r1, 'base channels', [['16', '16'], ['32', '32'], ['64', '64']], '64');
  const box = mk('div', '', 'scroll'); el.appendChild(box); const o = out(el);
  const info = {
    enc: 'Encoder level: two 3×3 convolutions with ReLU, learning features. Its output is saved for the skip connection, then 2×2 max pooling halves the size.',
    bott: 'Bottleneck: the deepest, smallest and most "semantic" representation, with the largest receptive field. It knows what is in the image but has lost exact positions.',
    dec: 'Decoder level: a 2×2 up-convolution doubles the size and halves channels, the saved encoder map is concatenated (copy and crop), then two 3×3 convolutions.',
    out: 'Output: a 1×1 convolution maps the channels to one score per class at every pixel. Softmax over classes gives the segmentation.'
  };
  function compute() {
    const S0 = +sz.value, b = +bc.value, valid = md.value === 'valid', enc = []; let s = S0, okv = true;
    for (let i = 0; i < 5; i++) { const e = valid ? s - 4 : s; enc.push([e, b * 2 ** i]); if (e <= 0) okv = false; if (i < 4) { if (e % 2) okv = false; s = e / 2; } }
    const dec = []; let x = enc[4][0];
    for (let i = 3; i >= 0; i--) { const up = x * 2; x = valid ? up - 4 : up; dec.push([x, b * 2 ** i, up, enc[i][0]]); if (x <= 0) okv = false; }
    return { enc, dec, okv, valid };
  }
  function draw() {
    const { enc, dec, okv, valid } = compute();
    if (!okv) { box.innerHTML = ''; o.textContent = 'This input size does not work with valid (unpadded) convolutions: some pooling step gets an odd size or the map shrinks to nothing. The original paper chose 572 × 572 so every step works out.'; return; }
    const W = 720, H = 400, bw = 170, bh = 40;
    const ey = i => 20 + i * 72, ex = i => 20 + i * 28, dx = i => W - 20 - bw - i * 28;
    let s = `<svg class="fig" viewBox="0 0 ${W} ${H}" style="min-width:560px" role="img" aria-label="U-Net shapes">`;
    enc.forEach(([e, c], i) => { const isB = i === 4, X = isB ? (W - bw) / 2 : ex(i);
      s += `<g data-k="${isB ? 'bott' : 'enc'}" style="cursor:pointer"><rect x="${X}" y="${ey(i)}" width="${bw}" height="${bh}" rx="8" class="${isB ? 'bxf' : 'bx'}"/><text x="${X + bw / 2}" y="${ey(i) + 25}" text-anchor="middle" class="${isB ? 'tf' : 'tx'}">${e}×${e}×${c}</text></g>`;
      if (i < 4) { const nx = i === 3 ? (W - bw) / 2 + 20 : ex(i + 1) + 20; s += `<path d="M${X + 20} ${ey(i) + bh} L${nx} ${ey(i + 1) - 2}" class="ln" marker-end="url(#ah)"/><text x="${X - 2}" y="${ey(i) + bh + 20}" class="tm">pool ÷2</text>`; } });
    dec.forEach(([x, c, up, skip], j) => { const i = 3 - j, X = dx(i);
      s += `<g data-k="dec" style="cursor:pointer"><rect x="${X}" y="${ey(i)}" width="${bw}" height="${bh}" rx="8" class="bx"/><text x="${X + bw / 2}" y="${ey(i) + 25}" text-anchor="middle" class="tx">${x}×${x}×${c}</text></g>`;
      const from = i === 3 ? [(W + bw) / 2 - 20, ey(4)] : [dx(i + 1) + bw - 20, ey(i + 1)];
      s += `<path d="M${from[0]} ${from[1]} L${X + bw - 20} ${ey(i) + bh + 2}" class="ln" marker-end="url(#ah)"/><text x="${X + bw - 28}" y="${ey(i) + bh + 20}" text-anchor="end" class="tm">up ×2 → ${up}</text>`;
      s += `<path d="M${ex(i) + bw} ${ey(i) + bh / 2} L${X - 4} ${ey(i) + bh / 2}" class="la" style="stroke-dasharray:6 4" marker-end="url(#aha)"/><text x="${(ex(i) + bw + X) / 2}" y="${ey(i) + bh / 2 - 6}" text-anchor="middle" class="tm">${valid ? `copy, crop ${skip}→${up}` : 'copy and concatenate'}</text>`; });
    const f = dec[3][0];
    s += `<g data-k="out" style="cursor:pointer"><rect x="${dx(0)}" y="${H - 50}" width="${bw}" height="36" rx="8" class="bxa"/><text x="${dx(0) + bw / 2}" y="${H - 27}" text-anchor="middle" class="tx">output ${f}×${f}×2</text></g>`;
    s += `<path d="M${dx(0) + bw - 4} ${ey(0) + bh} L${dx(0) + bw - 4} ${H - 52}" class="ln" marker-end="url(#ah)"/><text x="${dx(0) + bw - 12}" y="${H - 62}" text-anchor="end" class="tm">1×1 conv</text></svg>`;
    box.innerHTML = s;
    o.textContent = `Input ${sz.value}×${sz.value} → output ${f}×${f}. ${valid ? 'Valid convs lose 2 pixels each; the skip maps are cropped to match.' : 'Padding keeps sizes, so the output matches the input.'}\nClick any block to see what it does.`;
  }
  box.addEventListener('click', e => { const g = e.target.closest('[data-k]'); if (g) o.textContent = info[g.dataset.k]; });
  [sz, md, bc].forEach(s => s.onchange = draw); md.addEventListener('change', () => { if (md.value === 'valid') sz.value = '572'; draw(); });
  draw();
};

// ---------- 6. ViT attention ----------
S.vit = el => {
  const R = 224, img = new Float32Array(R * R);
  for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) {
    const u = x / R, v = y / R; let val = 0.08;
    if (((u - 0.5) / 0.46) ** 2 + ((v - 0.55) / 0.5) ** 2 < 1) val = 0.55;
    const lungL = ((u - 0.3) / 0.15) ** 2 + ((v - 0.48) / 0.3) ** 2 < 1, lungR = ((u - 0.7) / 0.15) ** 2 + ((v - 0.48) / 0.3) ** 2 < 1;
    if (lungL || lungR) val = 0.2 + 0.18 * Math.max(0, Math.sin(v * 38 + Math.abs(u - 0.5) * 9)) ** 6;
    if (Math.abs(u - 0.5) < 0.035 && v > 0.12) val = 0.85;
    if (((u - 0.44) / 0.12) ** 2 + ((v - 0.64) / 0.13) ** 2 < 1) val = Math.max(val, 0.62);
    if ((u - 0.73) ** 2 + (v - 0.42) ** 2 < 0.055 ** 2) val = 0.9;
    img[y * R + x] = val;
  }
  const G = 7, PS = R / G, means = [];
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) { let s = 0; for (let y = i * PS; y < (i + 1) * PS; y++) for (let x = j * PS; x < (j + 1) * PS; x++) s += img[y * R + x]; means.push(s / PS / PS); }
  const off = document.createElement('canvas'); off.width = off.height = R; const oc = off.getContext('2d'), id = oc.createImageData(R, R);
  for (let k = 0; k < R * R; k++) { const v = Math.round(img[k] * 255); id.data.set([v, v, v, 255], k * 4); } oc.putImageData(id, 0, 0);
  let q = 2 * G + 5;
  const wrap = mk('div', '', 'two'); el.appendChild(wrap); const left = mk('div'), right = mk('div'); wrap.appendChild(left); wrap.appendChild(right);
  const g = canvasIn(left, 1, draw);
  const tau = slider(right, 'temperature (sharpness)', 0.002, 0.1, 0.002, 0.01), pb = slider(right, 'position bias (prefer nearby)', 0, 1, 0.05, 0.1);
  const r2 = row(right); const isz = select(r2, 'image size', [['224', '224'], ['384', '384'], ['512', '512']], '224'), psz = select(r2, 'patch size', [['8', '8'], ['16', '16'], ['32', '32']], '16');
  const o = out(right);
  g.c.addEventListener('click', e => { const b = g.c.getBoundingClientRect(); const j = Math.floor((e.clientX - b.left) / b.width * G), i = Math.floor((e.clientY - b.top) / b.height * G); q = i * G + j; draw(); });
  [tau, pb].forEach(i => i.addEventListener('input', draw)); [isz, psz].forEach(s => s.onchange = draw);
  function draw() {
    const P = pal(), ctx = g.ctx, cs = g.W / G; ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, g.W, g.H);
    const qi = Math.floor(q / G), qj = q % G, t = +tau.value, B = +pb.value;
    const sc = means.map((m, k) => -((m - means[q]) ** 2) / t - B * Math.hypot(Math.floor(k / G) - qi, k % G - qj));
    const mx = Math.max(...sc), ex = sc.map(s => Math.exp(s - mx)), Z = ex.reduce((a, b) => a + b, 0), w = ex.map(x => x / Z), wm = Math.max(...w);
    w.forEach((a, k) => { ctx.globalAlpha = 0.65 * a / wm; ctx.fillStyle = P.acc; ctx.fillRect((k % G) * cs, Math.floor(k / G) * cs, cs, cs); });
    ctx.globalAlpha = 1; ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 1;
    for (let i = 1; i < G; i++) { ctx.beginPath(); ctx.moveTo(i * cs, 0); ctx.lineTo(i * cs, g.H); ctx.moveTo(0, i * cs); ctx.lineTo(g.W, i * cs); ctx.stroke(); }
    ctx.strokeStyle = P.brand; ctx.lineWidth = 4; ctx.strokeRect(qj * cs + 2, qi * cs + 2, cs - 4, cs - 4);
    const top = w.map((a, k) => [a, k]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(([a, k]) => `patch (${Math.floor(k / G)},${k % G}): ${(a * 100).toFixed(1)}%`).join('\n  ');
    const I = +isz.value, p = +psz.value, n = (I / p) ** 2;
    o.textContent = `Query: patch (${qi},${qj}) (blue box). Orange = attention weight.\nTop attended:\n  ${top}\n\nToken maths for ${I}×${I}, patch ${p}:\n  ${I / p}×${I / p} = ${n} patches + 1 CLS = ${n + 1} tokens\n  attention scores per head per layer: ${(n + 1) ** 2}`;
  }
  g.fit();
};

// ---------- 7. Dirichlet split ----------
S.dirichlet = el => {
  const r1 = row(el); const al = slider(r1, 'α (concentration)', -2, 2, 0.05, -0.3, v => (10 ** v).toFixed(v < -1 ? 3 : 2)), nk = slider(r1, 'clients', 3, 10, 1, 5);
  const r2 = row(el); const br = btn(r2, 'Resample', true);
  el.appendChild(mk('p', '8 classes (for example 8 blood cell types), 100 images each. Each bar is one hospital; colours are classes; bar length = number of images.'));
  const key = mk('div'); key.innerHTML = CLS.map((c, i) => `<span class="pill"><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${c}"></span> class ${i}</span>`).join(''); el.appendChild(key);
  const bars = mk('div'); el.appendChild(bars); const o = out(el);
  function draw() {
    const a = 10 ** +al.value, K = +nk.value, counts = Array.from({ length: K }, () => Array(8).fill(0));
    for (let c = 0; c < 8; c++) { const p = dirichlet(a, K, Math.random); let left = 100; p.forEach((x, k) => { const n = k === K - 1 ? left : Math.round(x * 100); counts[k][c] = Math.min(n, left); left -= counts[k][c]; }); }
    const tot = counts.map(r => r.reduce((x, y) => x + y, 0)), mx = Math.max(...tot, 1);
    bars.innerHTML = counts.map((r, k) => `<div style="display:grid;grid-template-columns:90px minmax(0,1fr) 44px;gap:8px;align-items:center;margin:5px 0"><span>Hospital ${k + 1}</span><div style="display:flex;height:22px;border-radius:5px;overflow:hidden;width:${tot[k] / mx * 100}%;background:var(--bg)">${r.map((n, c) => n ? `<i title="class ${c}: ${n}" style="flex:${n};background:${CLS[c]}"></i>` : '').join('')}</div><span>${tot[k]}</span></div>`).join('');
    const dom = counts.map(r => { const t = r.reduce((x, y) => x + y, 0) || 1; return Math.max(...r) / t; });
    o.textContent = `α = ${a.toFixed(3)}. Average share of the most common class per hospital: ${(dom.reduce((x, y) => x + y, 0) / K * 100).toFixed(0)}% (IID would be 12.5%).`;
  }
  [al, nk].forEach(i => i.addEventListener('input', draw)); br.onclick = draw; draw();
};

// ---------- 8. FedAvg / FedProx / SCAFFOLD ----------
S.fedavg = el => {
  const g = canvasIn(el, 0.8, draw);
  const r1 = row(el); const alg = select(r1, 'algorithm', [['fedavg', 'FedAvg'], ['fedprox', 'FedProx'], ['scaffold', 'SCAFFOLD']], 'fedavg');
  const K = slider(r1, 'hospitals', 2, 8, 1, 4), het = slider(r1, 'heterogeneity', 0, 4, 0.1, 3);
  const r2 = row(el); const E = slider(r2, 'local steps per round', 1, 50, 1, 20), lr = slider(r2, 'learning rate', 0.02, 0.3, 0.01, 0.1), mu = slider(r2, 'FedProx μ', 0, 2, 0.05, 0.5);
  const r3 = row(el); const b1 = btn(r3, 'One round', true), b30 = btn(r3, 'Run 30 rounds'), bz = btn(r3, 'Reset'), bn = btn(r3, 'New hospitals');
  const o = out(el); let seed = 3, cl, wstar, w, path, ci, c, locals, round, hist;
  function setup() { const r = rng(seed); const k = +K.value, h = +het.value; cl = [];
    for (let i = 0; i < k; i++) { const ang = 2 * Math.PI * (i / k + 0.15 * r()), rad = h * (0.6 + 0.4 * r()); cl.push({ c: [rad * Math.cos(ang), rad * Math.sin(ang)], a: [0.2 + 2.3 * r(), 0.2 + 2.3 * r()] }); }
    wstar = [0, 1].map(d => cl.reduce((s, q) => s + q.a[d] * q.c[d], 0) / cl.reduce((s, q) => s + q.a[d], 0)); reset(); }
  function reset() { w = [-4.2, 3.8]; path = [w.slice()]; ci = cl.map(() => [0, 0]); c = [0, 0]; locals = []; round = 0; hist = [dist()]; draw(); }
  const dist = () => Math.hypot(w[0] - wstar[0], w[1] - wstar[1]);
  function doRound() {
    const steps = +E.value, eta = +lr.value, m = +mu.value, a = alg.value; locals = []; const ys = [], dcs = [];
    cl.forEach((q, k) => { let y = w.slice(); const p = [y.slice()];
      for (let s = 0; s < steps; s++) { const gr = [0, 1].map(d => q.a[d] * (y[d] - q.c[d]) + (a === 'fedprox' ? m * (y[d] - w[d]) : 0) + (a === 'scaffold' ? c[d] - ci[k][d] : 0)); y = y.map((v, d) => v - eta * gr[d]); p.push(y.slice()); }
      if (a === 'scaffold') { const cn = [0, 1].map(d => ci[k][d] - c[d] + (w[d] - y[d]) / (steps * eta)); dcs.push(cn.map((v, d) => v - ci[k][d])); ci[k] = cn; }
      ys.push(y); locals.push(p); });
    w = [0, 1].map(d => ys.reduce((s, y) => s + y[d], 0) / ys.length);
    if (a === 'scaffold') c = [0, 1].map(d => c[d] + dcs.reduce((s, x) => s + x[d], 0) / dcs.length);
    path.push(w.slice()); round++; hist.push(dist()); draw();
  }
  b1.onclick = doRound; bz.onclick = reset; bn.onclick = () => { seed++; setup(); };
  b30.onclick = () => { let k = 0; const t = () => { doRound(); if (++k < 30) reduce ? t() : setTimeout(t, 60); }; t(); };
  [K, het].forEach(i => i.addEventListener('change', setup)); [alg, E, lr, mu].forEach(i => i.addEventListener('change', reset));
  function draw() {
    if (!cl) return; const P = pal(), ctx = g.ctx; ctx.clearRect(0, 0, g.W, g.H);
    const m = mapper(g, -5, 5, -4, 4, 6), F = (x, y) => cl.reduce((s, q) => s + 0.5 * (q.a[0] * (x - q.c[0]) ** 2 + q.a[1] * (y - q.c[1]) ** 2), 0);
    const f0 = F(wstar[0], wstar[1]);
    for (let px = 0; px < g.W; px += 5) for (let py = 0; py < g.H; py += 5) { const x = -5 + (px - 6) / m.sx, y = 4 - (py - 6) / m.sy, v = Math.log(1 + F(x, y) - f0);
      ctx.globalAlpha = Math.max(0, 0.32 - 0.07 * v) * (Math.floor(v * 2) % 2 ? 1 : 0.55); ctx.fillStyle = P.brand; ctx.fillRect(px, py, 5, 5); }
    ctx.globalAlpha = 1;
    locals.forEach((p, k) => { ctx.strokeStyle = CLS[k % 8]; ctx.lineWidth = 1.5; ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(m.X(q[0]), m.Y(q[1])) : ctx.moveTo(m.X(q[0]), m.Y(q[1]))); ctx.stroke(); });
    cl.forEach((q, k) => { ctx.beginPath(); ctx.arc(m.X(q.c[0]), m.Y(q.c[1]), 7, 0, 7); ctx.fillStyle = CLS[k % 8]; ctx.fill(); ctx.fillStyle = P.ink; ctx.font = '600 13px Atkinson Hyperlegible, sans-serif'; ctx.fillText('H' + (k + 1), m.X(q.c[0]) + 9, m.Y(q.c[1]) - 6); });
    ctx.strokeStyle = P.ink; ctx.lineWidth = 3; ctx.beginPath(); path.forEach((q, i) => i ? ctx.lineTo(m.X(q[0]), m.Y(q[1])) : ctx.moveTo(m.X(q[0]), m.Y(q[1]))); ctx.stroke();
    path.forEach(q => { ctx.beginPath(); ctx.arc(m.X(q[0]), m.Y(q[1]), 3, 0, 7); ctx.fillStyle = P.ink; ctx.fill(); });
    const sx = m.X(wstar[0]), sy = m.Y(wstar[1]); ctx.fillStyle = P.ink; ctx.beginPath();
    for (let i = 0; i < 10; i++) { const r = i % 2 ? 5 : 12, an = -Math.PI / 2 + i * Math.PI / 5; ctx.lineTo(sx + r * Math.cos(an), sy + r * Math.sin(an)); } ctx.closePath(); ctx.fill();
    ctx.strokeStyle = P.bg; ctx.lineWidth = 1.5; ctx.stroke();
    o.textContent = `${alg.options[alg.selectedIndex].text}, round ${round}: distance from global model to the true best (star) = ${dist().toFixed(3)}\nhistory: ${hist.slice(-8).map(v => v.toFixed(2)).join(' → ')}`;
  }
  setup(); g.fit();
};

// ---------- 9. secure aggregation ----------
S.secagg = el => {
  const r1 = row(el); const ins = [5, 7, 2].map((v, i) => { const l = mk('label', `<b>Hospital ${i + 1} secret value</b>`); const n = document.createElement('input'); n.type = 'number'; n.value = v; n.id = 'sim' + (++uid); l.htmlFor = n.id; l.appendChild(n); r1.appendChild(l); return n; });
  const r2 = row(el); const bm = btn(r2, 'New random masks', true); const t = mk('div', '', 'scroll'); el.appendChild(t); const o = out(el);
  let m = {};
  const rnd = () => Math.round((Math.random() * 2 - 1) * 50);
  function newMasks() { m = { r12: rnd(), r13: rnd(), r23: rnd() }; draw(); }
  function draw() {
    const x = ins.map(i => +i.value || 0), y = [x[0] + m.r12 + m.r13, x[1] - m.r12 + m.r23, x[2] - m.r13 - m.r23];
    t.innerHTML = `<table><thead><tr><th>Hospital</th><th>Secret x</th><th>Masks added</th><th>Sent to server</th></tr></thead><tbody>
      <tr><td>1</td><td>${x[0]}</td><td>+r₁₂ +r₁₃ = ${m.r12} + ${m.r13}</td><td><b>${y[0]}</b></td></tr>
      <tr><td>2</td><td>${x[1]}</td><td>−r₁₂ +r₂₃ = ${-m.r12} + ${m.r23}</td><td><b>${y[1]}</b></td></tr>
      <tr><td>3</td><td>${x[2]}</td><td>−r₁₃ −r₂₃ = ${-m.r13} + ${-m.r23}</td><td><b>${y[2]}</b></td></tr></tbody></table>`;
    o.textContent = `Server adds what it received: ${y.join(' + ')} = ${y[0] + y[1] + y[2]}\nTrue sum of secrets:          ${x.join(' + ')} = ${x[0] + x[1] + x[2]}\nEach sent value alone looks random; only the sum is revealed.`;
  }
  ins.forEach(i => i.addEventListener('input', draw)); bm.onclick = newMasks; newMasks();
};

// ---------- 10. differential privacy ----------
S.dp = el => {
  const g = canvasIn(el, 0.85, draw);
  const r1 = row(el); const n = slider(r1, 'clients n', 5, 200, 1, 20), C = slider(r1, 'clip norm C', 0.2, 3, 0.1, 1), sg = slider(r1, 'noise multiplier σ', 0, 3, 0.1, 1);
  const r2 = row(el); const br = btn(r2, 'Resample clients', true); const o = out(el); let seed = 1;
  [n, C, sg].forEach(i => i.addEventListener('input', draw)); br.onclick = () => { seed++; draw(); };
  function draw() {
    const P = pal(), ctx = g.ctx, r = rng(seed), N = +n.value, c = +C.value, s = +sg.value; ctx.clearRect(0, 0, g.W, g.H);
    const m = mapper(g, -3, 3, -2.5, 2.5, 6), raw = [];
    for (let i = 0; i < N; i++) { const big = r() < 0.15 ? 2.5 : 1; raw.push([0.9 * big + gauss(r) * 0.5, 0.5 * big + gauss(r) * 0.5]); }
    const clip = raw.map(([x, y]) => { const L = Math.hypot(x, y), f = Math.min(1, c / (L || 1)); return [x * f, y * f]; });
    const mean = a => [0, 1].map(d => a.reduce((t, p) => t + p[d], 0) / a.length), tm = mean(raw), cm = mean(clip);
    ctx.strokeStyle = P.mute; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(m.X(0), m.Y(0), c * m.sx, 0, 7); ctx.stroke(); ctx.setLineDash([]);
    clip.forEach(p => { ctx.beginPath(); ctx.arc(m.X(p[0]), m.Y(p[1]), 3, 0, 7); ctx.fillStyle = P.brand; ctx.fill(); });
    let err = 0; const R = rng(seed * 97);
    for (let k = 0; k < 40; k++) { const z = [cm[0] + gauss(R) * s * c / N, cm[1] + gauss(R) * s * c / N]; err += Math.hypot(z[0] - tm[0], z[1] - tm[1]);
      ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.arc(m.X(z[0]), m.Y(z[1]), 3.5, 0, 7); ctx.fillStyle = P.acc; ctx.fill(); }
    ctx.globalAlpha = 1; ctx.fillStyle = P.ink; ctx.beginPath(); ctx.arc(m.X(tm[0]), m.Y(tm[1]), 7, 0, 7); ctx.fill();
    ctx.font = '13px Atkinson Hyperlegible, sans-serif'; ctx.fillText('true average', m.X(tm[0]) + 10, m.Y(tm[1]) - 8); ctx.fillStyle = P.mute; ctx.fillText('dashed circle = clip norm C', 10, 18);
    o.textContent = `Teal dots: clipped client updates. Orange dots: 40 possible private averages (clip + noise).\nnoise std on the average = σ·C/n = ${(s * c / N).toFixed(4)}\nmean error vs true average: ${(err / 40).toFixed(3)}  (part comes from clipping bias, part from noise)\nMore clients → less noise for the same privacy. Smaller C → less noise but more clipping bias.`;
  }
  g.fit();
};

// ---------- 11. robust aggregation ----------
S.robust = el => {
  const g = canvasIn(el, 0.75, draw);
  const r1 = row(el); const nh = slider(r1, 'honest hospitals', 5, 30, 1, 12), nf = slider(r1, 'malicious', 0, 10, 1, 3), ad = slider(r1, 'attack distance', 0, 10, 0.5, 6), bt = slider(r1, 'trim fraction β', 0.05, 0.45, 0.05, 0.2);
  const r2 = row(el); const br = btn(r2, 'Resample', true); const o = out(el); let seed = 5;
  [nh, nf, ad, bt].forEach(i => i.addEventListener('input', draw)); br.onclick = () => { seed++; draw(); };
  function draw() {
    const P = pal(), ctx = g.ctx, r = rng(seed), H = +nh.value, F = +nf.value, D = +ad.value, b = +bt.value; ctx.clearRect(0, 0, g.W, g.H);
    const hon = Array.from({ length: H }, () => [gauss(r) * 0.8, gauss(r) * 0.8]), mal = Array.from({ length: F }, () => [D + gauss(r) * 0.15, 0.4 * D + gauss(r) * 0.15]), all = hon.concat(mal), n = all.length;
    const mean = a => [0, 1].map(d => a.reduce((t, p) => t + p[d], 0) / a.length), med = a => { const s = a.slice().sort((x, y) => x - y), k = s.length; return k % 2 ? s[(k - 1) / 2] : (s[k / 2 - 1] + s[k / 2]) / 2; };
    const truth = mean(hon), avg = mean(all), cmed = [0, 1].map(d => med(all.map(p => p[d])));
    const tk = Math.floor(b * n), trim = [0, 1].map(d => { const s = all.map(p => p[d]).sort((x, y) => x - y).slice(tk, n - tk); return s.reduce((x, y) => x + y, 0) / s.length; });
    let krum = avg; const nb = n - F - 2;
    if (nb >= 1) { let best = Infinity; all.forEach((p, i) => { const ds = all.filter((_, j) => j !== i).map(q => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2).sort((x, y) => x - y).slice(0, nb).reduce((x, y) => x + y, 0); if (ds < best) { best = ds; krum = p; } }); }
    const xs = all.map(p => p[0]).concat([-3, 3]), ys = all.map(p => p[1]).concat([-3, 3]);
    const x0 = Math.min(...xs) - 1, x1 = Math.max(...xs) + 1, y0 = Math.min(...ys) - 1, y1 = Math.max(...ys) + 1;
    const sc = Math.min((g.W - 20) / (x1 - x0), (g.H - 20) / (y1 - y0)), X = x => 10 + (x - x0) * sc, Y = y => g.H - 10 - (y - y0) * sc;
    hon.forEach(p => { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 4, 0, 7); ctx.fillStyle = P.brand; ctx.fill(); });
    ctx.strokeStyle = P.acc; ctx.lineWidth = 2.5; mal.forEach(p => { ctx.beginPath(); ctx.moveTo(X(p[0]) - 5, Y(p[1]) - 5); ctx.lineTo(X(p[0]) + 5, Y(p[1]) + 5); ctx.moveTo(X(p[0]) + 5, Y(p[1]) - 5); ctx.lineTo(X(p[0]) - 5, Y(p[1]) + 5); ctx.stroke(); });
    const marks = [['honest mean', truth], ['Mean', avg], ['Median', cmed], ['Trimmed', trim], ['Krum', krum]];
    ctx.font = '600 13px Atkinson Hyperlegible, sans-serif';
    marks.forEach(([name, p], i) => { ctx.fillStyle = i ? P.ink : P.ok; ctx.fillRect(X(p[0]) - 5, Y(p[1]) - 5, 10, 10); ctx.fillText(name, X(p[0]) + 8, Y(p[1]) - 6 - (i % 2) * 12); });
    const dd = p => Math.hypot(p[0] - truth[0], p[1] - truth[1]).toFixed(2);
    o.textContent = `Teal dots: honest updates. Orange crosses: attackers.\nerror vs honest mean →  Mean ${dd(avg)} | Median ${dd(cmed)} | Trimmed mean ${dd(trim)} | Krum ${nb >= 1 ? dd(krum) : 'n/a (needs n − f − 2 ≥ 1)'}\nThe plain mean moves towards the attackers; robust rules stay with the honest group while attackers are a minority.`;
  }
  g.fit();
};

// ---------- 12. CL metrics ----------
S.metrics = el => {
  const r1 = row(el); const ts = select(r1, 'number of tasks T', [['3', '3'], ['4', '4']], '3');
  const box = mk('div', '', 'scroll'); el.appendChild(box); const o = out(el);
  const def = { 3: [[.95, .10, .12], [.60, .93, .15], [.45, .70, .94]], 4: [[.95, .1, .1, .1], [.7, .93, .12, .1], [.55, .75, .92, .14], [.5, .62, .78, .95]] };
  let R, b;
  function build() { const T = +ts.value; R = def[T].map(r => r.slice()); b = Array(T).fill(0.1); render(); }
  function render() {
    const T = R.length;
    box.innerHTML = `<table><thead><tr><th>after training task ↓ / test on →</th>${R.map((_, j) => `<th>task ${j + 1}</th>`).join('')}</tr></thead><tbody>` +
      R.map((r, i) => `<tr><td>task ${i + 1}</td>${r.map((v, j) => `<td><input type="number" step="0.01" min="0" max="1" value="${v}" data-i="${i}" data-j="${j}" aria-label="R ${i + 1},${j + 1}"></td>`).join('')}</tr>`).join('') +
      `<tr><td>random-init baseline b</td>${b.map((v, j) => `<td><input type="number" step="0.01" min="0" max="1" value="${v}" data-b="${j}" aria-label="baseline ${j + 1}"></td>`).join('')}</tr></tbody></table>`;
    calc();
  }
  function calc() {
    const T = R.length, last = R[T - 1];
    const acc = last.reduce((x, y) => x + y, 0) / T;
    const bwt = last.slice(0, T - 1).reduce((s, v, j) => s + v - R[j][j], 0) / (T - 1);
    let fwt = 0; for (let j = 1; j < T; j++) fwt += R[j - 1][j] - b[j]; fwt /= T - 1;
    let fg = 0; for (let j = 0; j < T - 1; j++) { let mx = -1; for (let l = j; l < T - 1; l++) mx = Math.max(mx, R[l][j]); fg += mx - last[j]; } fg /= T - 1;
    o.textContent = `ACC (final average)  = ${acc.toFixed(3)}\nBWT (backward)       = ${bwt.toFixed(3)}  ${bwt < 0 ? '← negative: forgetting' : ''}\nFWT (forward)        = ${fwt.toFixed(3)}\nForgetting (avg max drop) = ${fg.toFixed(3)}\nEdit any cell: the diagonal is "just learned", the last row is "at the end".`;
  }
  box.addEventListener('input', e => { const t = e.target; if (t.dataset.b != null) b[+t.dataset.b] = +t.value || 0; else if (t.dataset.i != null) R[+t.dataset.i][+t.dataset.j] = +t.value || 0; calc(); });
  ts.onchange = build; build();
};

// ---------- 13. forgetting: fine-tune / L2 / EWC / replay ----------
S.forget = el => {
  const A = { c: [-1.5, 0], h: [4, 0.15] }, B = { c: [1.6, 2.2], h: [0.7, 0.7] };
  const LA = w => 0.5 * (A.h[0] * (w[0] - A.c[0]) ** 2 + A.h[1] * (w[1] - A.c[1]) ** 2), LB = w => 0.5 * (B.h[0] * (w[0] - B.c[0]) ** 2 + B.h[1] * (w[1] - B.c[1]) ** 2);
  const g = canvasIn(el, 0.72, draw);
  const r1 = row(el); const meth = select(r1, 'method while learning task B', [['ft', 'fine-tune (nothing)'], ['l2', 'uniform L2 penalty'], ['ewc', 'EWC (Fisher-weighted)'], ['replay', 'replay task A data']], 'ewc');
  const lam = slider(r1, 'strength λ (or replay ratio)', 0, 10, 0.1, 3);
  const r2 = row(el); const bt = btn(r2, 'Train A then B', true); const o = out(el);
  let p1 = [], p2 = [], anim = 1;
  function train() {
    let w = [3.5, -2.5]; p1 = [w.slice()];
    for (let s = 0; s < 120; s++) { w = [0, 1].map(d => w[d] - 0.2 * A.h[d] * (w[d] - A.c[d])); p1.push(w.slice()); }
    const star = w.slice(), m = meth.value, L = +lam.value, Fz = A.h;
    const pen = d => m === 'l2' ? L : m === 'ewc' ? L * Fz[d] : m === 'replay' ? L * A.h[d] : 0;
    const center = d => star[d];
    const curv = [0, 1].map(d => B.h[d] + pen(d)), eta = 0.9 / Math.max(...curv);
    p2 = [w.slice()];
    for (let s = 0; s < 400; s++) { w = [0, 1].map(d => w[d] - eta * (B.h[d] * (w[d] - B.c[d]) + pen(d) * (w[d] - (m === 'replay' ? A.c[d] : center(d))))); if (s % 2 === 0) p2.push(w.slice()); }
    if (reduce) { anim = 1; draw(); return; }
    anim = 0; const t0 = performance.now(); const tick = now => { anim = Math.min(1, (now - t0) / 1400); draw(); if (anim < 1) requestAnimationFrame(tick); }; requestAnimationFrame(tick);
  }
  function ell(ctx, m, T, col, lv) { ctx.strokeStyle = col; ctx.lineWidth = 1.5; lv.forEach(l => { ctx.beginPath(); ctx.ellipse(m.X(T.c[0]), m.Y(T.c[1]), Math.sqrt(2 * l / T.h[0]) * m.sx, Math.sqrt(2 * l / T.h[1]) * m.sy, 0, 0, 7); ctx.stroke(); }); }
  function draw() {
    const P = pal(), ctx = g.ctx; ctx.clearRect(0, 0, g.W, g.H);
    const m = mapper(g, -4.5, 4.5, -3.5, 3.5, 6);
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, g.W, g.H); ctx.clip();
    ell(ctx, m, A, P.brand, [0.05, 0.3, 1, 2.5]); ell(ctx, m, B, P.acc, [0.1, 0.5, 1.5, 3]); ctx.restore();
    ctx.font = '600 14px Atkinson Hyperlegible, sans-serif'; ctx.fillStyle = P.brand; ctx.fillText('task A', m.X(A.c[0]) - 22, m.Y(-3.1)); ctx.fillStyle = P.acc; ctx.fillText('task B', m.X(B.c[0]) + 14, m.Y(B.c[1]) - 8);
    const line = (p, col, wd, frac) => { const k = Math.max(1, Math.floor(p.length * frac)); ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.beginPath(); p.slice(0, k).forEach((q, i) => i ? ctx.lineTo(m.X(q[0]), m.Y(q[1])) : ctx.moveTo(m.X(q[0]), m.Y(q[1]))); ctx.stroke(); return p[k - 1]; };
    if (!p1.length) return;
    const e1 = line(p1, P.mute, 2, Math.min(1, anim * 2)); let e = e1;
    if (anim > 0.5) e = line(p2, P.ink, 3, (anim - 0.5) * 2);
    ctx.beginPath(); ctx.arc(m.X(e[0]), m.Y(e[1]), 7, 0, 7); ctx.fillStyle = P.ink; ctx.fill();
    if (anim >= 1) { const f = p2[p2.length - 1], s = p1[p1.length - 1];
      o.textContent = `After task A: loss A = ${LA(s).toFixed(2)}\nAfter task B: loss A = ${LA(f).toFixed(2)}  (forgetting)   loss B = ${LB(f).toFixed(2)}  (learning)\nTask A is very sensitive left-right (narrow rings) and almost flat up-down. EWC lets the weights move up-down freely.`; }
  }
  [meth, lam].forEach(i => i.addEventListener('change', train)); bt.onclick = train; train(); g.fit();
};

// ---------- 14. replay buffer ----------
S.replay = el => {
  const r1 = row(el); const M = slider(r1, 'buffer size M', 8, 120, 4, 40), T = slider(r1, 'show buffer after task', 1, 4, 1, 4);
  const r2 = row(el); const br = btn(r2, 'Stream again', true); const box = mk('div'); el.appendChild(box); const o = out(el);
  const names = ['task 1', 'task 2', 'task 3', 'task 4'], per = 250;
  function run() {
    const m = +M.value, upto = +T.value, res = [], fifo = []; let seen = 0;
    for (let t = 0; t < upto; t++) for (let i = 0; i < per; i++) {
      if (res.length < m) res.push(t); else { const j = Math.floor(Math.random() * (seen + 1)); if (j < m) res[j] = t; }
      fifo.push(t); if (fifo.length > m) fifo.shift(); seen++;
    }
    const panel = (title, buf) => { const cnt = [0, 0, 0, 0]; buf.forEach(t => cnt[t]++);
      return `<div style="margin:10px 0"><b>${title}</b><div style="display:flex;flex-wrap:wrap;gap:3px;margin:6px 0">${buf.map(t => `<i title="${names[t]}" style="width:14px;height:14px;border-radius:3px;background:${CLS[t]}"></i>`).join('')}</div>
      <div style="font-size:14px">${cnt.slice(0, upto).map((c, t) => `<span class="pill"><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${CLS[t]}"></span> ${names[t]}: ${(c / buf.length * 100).toFixed(0)}%</span>`).join('')}</div></div>`; };
    box.innerHTML = panel('Reservoir sampling', res) + panel('Keep only the latest (FIFO)', fifo);
    o.textContent = `${upto * per} samples streamed (${per} per task) into a buffer of ${m}.\nReservoir keeps every task at about ${(100 / upto).toFixed(0)}%; FIFO keeps only the newest task: it forgets just like the model would.`;
  }
  [M, T].forEach(i => i.addEventListener('input', run)); br.onclick = run; run();
};

// ---------- 15. knowledge distillation temperature ----------
S.kd = el => {
  const cls = ['normal', 'pneumonia', 'effusion', 'nodule', 'cardiomegaly'], zt = [1.0, 4.0, 2.5, 0.5, -1.0], zs = [0.5, 3.0, 0.5, 0.5, 0.5];
  const r1 = row(el); const T = slider(r1, 'temperature T', 1, 10, 0.5, 1);
  const box = mk('div'); el.appendChild(box); const o = out(el);
  const sm = (z, t) => { const e = z.map(v => Math.exp(v / t)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  function draw() {
    const t = +T.value, pt = sm(zt, t), ps = sm(zs, t);
    const kl = pt.reduce((s, p, i) => s + p * Math.log(p / ps[i]), 0), H = -pt.reduce((s, p) => s + p * Math.log(p), 0);
    box.innerHTML = '<p style="margin:.4em 0"><b>Teacher</b> (logits 1.0, 4.0, 2.5, 0.5, −1.0) and <span style="color:var(--acc)"><b>student</b></span> probabilities at this temperature</p>' + cls.map((c, i) => `<div style="display:grid;grid-template-columns:110px minmax(0,1fr) 56px;gap:8px;align-items:center;margin:4px 0"><span>${c}</span>
      <div><div style="height:14px;border-radius:4px;background:var(--brand);width:${pt[i] * 100}%"></div><div style="height:8px;margin-top:2px;border-radius:4px;background:var(--acc);width:${ps[i] * 100}%"></div></div><span>${(pt[i] * 100).toFixed(1)}%</span></div>`).join('');
    o.textContent = `T = ${t}: teacher entropy ${H.toFixed(2)} nats (higher = softer).\nKL(teacher || student) = ${kl.toFixed(4)},  T²·KL = ${(t * t * kl).toFixed(4)}\nAt T = 1 the teacher almost only says "pneumonia". At higher T you see it also finds effusion fairly similar: dark knowledge.`;
  }
  T.addEventListener('input', draw); draw();
};

// ---------- 16. Q-learning gridworld ----------
S.qlearn = el => {
  const N = 5, goal = 24, pits = [12, 8], arrows = ['↑', '→', '↓', '←'];
  const r1 = row(el); const al = slider(r1, 'learning rate α', 0.05, 1, 0.05, 0.5), ga = slider(r1, 'discount γ', 0, 0.99, 0.01, 0.9), ep = slider(r1, 'exploration ε', 0, 0.5, 0.01, 0.1);
  const r2 = row(el); const b1 = btn(r2, 'Train 1 episode', true), b100 = btn(r2, 'Train 100'), bz = btn(r2, 'Reset');
  const box = mk('div'); el.appendChild(box); const o = out(el);
  let Q, eps, lastLen, lastR;
  const step = (s, a) => { let r = Math.floor(s / N), c = s % N; [r, c] = [[Math.max(r - 1, 0), c], [r, Math.min(c + 1, N - 1)], [Math.min(r + 1, N - 1), c], [r, Math.max(c - 1, 0)]][a];
    const s2 = r * N + c; return s2 === goal ? [s2, 1, true] : pits.includes(s2) ? [s2, -1, true] : [s2, -0.01, false]; };
  const best = s => Q[s].indexOf(Math.max(...Q[s]));
  function reset() { Q = Array.from({ length: N * N }, () => [0, 0, 0, 0]); eps = 0; lastLen = 0; lastR = 0; draw(); }
  function episode() { let s = 0, done = false, k = 0, tot = 0; const A = +al.value, G = +ga.value, E = +ep.value;
    while (!done && k < 100) { const a = Math.random() < E ? Math.floor(Math.random() * 4) : best(s); const [s2, r, d] = step(s, a);
      Q[s][a] += A * (r + (d ? 0 : G * Math.max(...Q[s2])) - Q[s][a]); s = s2; done = d; k++; tot += r; }
    eps++; lastLen = k; lastR = tot; }
  function draw() {
    const vals = Q.map(q => Math.max(...q)), m = Math.max(0.01, ...vals.map(Math.abs));
    box.innerHTML = `<div class="grid" style="grid-template-columns:repeat(${N},56px);margin:8px 0">${vals.map((v, s) => { const sp = s === goal ? 'goal +1' : pits.includes(s) ? 'pit −1' : s === 0 ? 'start' : '';
      const bgc = s === goal ? 'var(--ok)' : pits.includes(s) ? 'var(--acc)' : `color-mix(in srgb, var(${v >= 0 ? '--brand' : '--acc'}) ${Math.round(Math.min(1, Math.abs(v) / m) * 60)}%, var(--bg))`;
      return `<div style="width:56px;height:56px;background:${bgc};font-size:${sp ? 12 : 20}px;${sp ? 'color:#fff;font-weight:600' : ''}">${sp && s !== 0 ? sp : (s === 0 ? 'S ' : '') + (Math.abs(v) > 1e-6 ? arrows[best(s)] : '·')}</div>`; }).join('')}</div>`;
    o.textContent = `episodes: ${eps}   last episode: ${lastLen} steps, total reward ${lastR.toFixed(2)}\nArrows = greedy policy (best action per cell). Colour = max Q value. The agent learns to go around the pits.`;
  }
  b1.onclick = () => { episode(); draw(); }; b100.onclick = () => { for (let i = 0; i < 100; i++) episode(); draw(); }; bz.onclick = reset; reset();
};

window.SIMS = S;
}
