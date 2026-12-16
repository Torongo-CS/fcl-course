{
const C = window.COURSE;
const $ = s => document.querySelector(s);
const deck = $('#deck'), rail = $('#rail'), sel = $('#secSel'), cnt = $('#cnt'), bar = $('#bar'), hdr = $('#hdrSec');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const store = {
  get(k, d) { try { const v = localStorage.getItem('fclc:' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('fclc:' + k, JSON.stringify(v)); } catch (e) {} }
};
let cur = 0, n = 0, idx = 0;

function dedent(s) {
  const lines = s.replace(/^\s*\n/, '').replace(/\s+$/, '').split('\n');
  const ind = Math.min(...lines.filter(l => l.trim()).map(l => l.match(/^ */)[0].length));
  return lines.map(l => l.slice(ind)).join('\n');
}
const codeBox = (c, before = '', after = '') => `<div class="code"><button class="copy" type="button">Copy</button>${
  before ? `<pre class="ctx" title="From an earlier step"><code class="nohighlight">${esc(before)}</code></pre>` : ''}<pre><code class="language-python">${esc(c)}</code></pre>${
  after ? `<pre class="ctx"><code class="nohighlight">${esc(after)}</code></pre>` : ''}</div>`;
const indentOf = l => l.match(/^ */)[0].length;
const isCode = l => l.trim() && !l.trim().startsWith('#');
// A line "#@ Title :: explanation" inside <py> starts a numbered step. Blocks without markers stay one box.
// Each step shows its own lines; the loop / function / class lines it sits inside are shown greyed above it,
// so every step reads as correctly indented Python.
function stepped(c) {
  const clean = [], steps = []; let pre = null;
  for (const l of c.split('\n')) {
    const m = l.match(/^\s*#@\s*(.*?)\s*(?:::\s*(.*))?$/);
    if (m) { steps.push({ t: m[1], d: m[2] || '', a: clean.length }); continue; }
    if (!steps.length && pre === null && l.trim()) pre = clean.length;
    clean.push(l);
  }
  if (pre !== null && (!steps.length || steps[0].a > pre)) steps.unshift({ t: 'Setup', d: '', a: 0 });
  steps.forEach((s, i) => { s.b = i + 1 < steps.length ? steps[i + 1].a : clean.length; });
  const trimEnd = a => { while (a.length && !a[a.length - 1].trim()) a.pop(); while (a.length && !a[0].trim()) a.shift(); return a; };
  const full = trimEnd(clean.slice()).join('\n');
  return `<div class="steps"><p class="steps-head">Read this code in ${steps.length} steps</p><ol class="stp">${steps.map((s, i) => {
    const own = trimEnd(clean.slice(s.a, s.b)); let box = '';
    if (own.length) {
      // enclosing headers of the step's first line; an else / elif / except header brings its if / try part along
      const anc = []; let ind = indentOf(own.find(isCode) || '');
      for (let j = s.a - 1; j >= 0 && ind > 0; j--) {
        const l = clean[j]; if (!isCode(l) || indentOf(l) >= ind) continue;
        ind = indentOf(l); let k = j;
        if (/^\s*(else|elif|except|finally)\b/.test(l)) {
          const want = /^\s*(except|finally)\b/.test(l) ? /^\s*try\s*:/ : /^\s*if\b/;
          while (k > 0 && !(indentOf(clean[k]) === ind && want.test(clean[k]))) k--;
        }
        anc.unshift(...clean.slice(k, j + 1)); j = k;
      }
      const last = own.filter(isCode).pop() || '', opens = /:\s*(#.*)?$/.test(last);
      const after = opens ? ' '.repeat(indentOf(last) + 4) + '...  # continues in the next step' : '';
      box = codeBox(anc.length ? own.join('\n') : dedent(own.join('\n')), anc.join('\n'), after);
    }
    return `<li><div class="sh"><span class="sn">${i + 1}</span><b>${s.t}</b></div>${s.d ? `<p>${s.d}</p>` : ''}${box}</li>`; }).join('')}</ol>
  <details class="whole"><summary>See the whole program in one piece</summary>${codeBox(full)}</details></div>`;
}
function prep(h) {
  return h.replace(/<py>([\s\S]*?)<\/py>/g, (m, c) => { c = dedent(c); return /^\s*#@/m.test(c) ? stepped(c) : codeBox(c); });
}
function perm(n, key) { // stable shuffle so answer positions vary but never change between visits
  let h = 2166136261; for (const ch of key) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  const r = () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909)) >>> 0) / 4294967296;
  const p = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } return p;
}
const lvl = i => i < 7 ? ['l1', 'Basic'] : i < 14 ? ['l2', 'Intermediate'] : ['l3', 'Advanced'];

function quizHTML(s) {
  return `<p class="sec-tag">Section quiz</p><h2>Check yourself: ${s.title}</h2>
  <p class="lead">${s.quiz.length} questions, from basic to advanced. Pick an answer to see if it is right and why.</p>
  <div class="qtools"><span class="score" data-score>0 correct of 0 tried</span><button type="button" data-act="reveal">Show all answers</button><button type="button" data-act="resetq">Start again</button></div>
  <ol class="quiz">${s.quiz.map((q, i) => { const [c, l] = lvl(i); const p = perm(q[1].length, s.id + i), a = p.indexOf(q[2]);
  return `<li data-a="${a}"><span class="lvl ${c}">${l}</span><p>${q[0]}</p>
  <div class="opts">${p.map((k, j) => `<button type="button" data-j="${j}">${'ABCD'[j]}. ${q[1][k]}</button>`).join('')}</div>
  <p class="why" hidden><b>Answer ${'ABCD'[a]}: ${q[1][q[2]]}.</b> ${q[3]}</p></li>`; }).join('')}</ol>`;
}
function cardsHTML(s) {
  return `<p class="sec-tag">Flashcards</p><h2>Remember: ${s.title}</h2>
  <p class="lead">Say the answer out loud, then tap the card to check. Come back to these a day later and again a week later.</p>
  <div class="qtools"><button type="button" data-act="shuffle">Shuffle</button><button type="button" data-act="flipall">Show all backs</button></div>
  <div class="cards">${s.cards.map(c => `<button type="button" class="fc"><span class="f">${c[0]}</span><span class="b">${c[1]}</span></button>`).join('')}</div>`;
}

function buildNav() {
  rail.innerHTML = C.map((s, i) => `<a href="#${s.id}" data-i="${i}"><i>${i}</i><span>${s.title}<small>${s.sub || ''}</small></span></a>`).join('');
  sel.innerHTML = C.map((s, i) => `<option value="${i}">${i}. ${esc(s.title)}</option>`).join('');
}

function show(i, slide = 0) {
  cur = Math.max(0, Math.min(C.length - 1, i));
  const s = C[cur];
  const slides = s.slides.map(prep);
  if (s.quiz && s.quiz.length) slides.push(quizHTML(s));
  if (s.cards && s.cards.length) slides.push(cardsHTML(s));
  n = slides.length;
  deck.innerHTML = slides.map((h, k) => `<section class="slide" aria-label="Slide ${k + 1} of ${n}"><div class="in">${h}</div></section>`).join('');
  deck.querySelectorAll('[data-sim]').forEach(el => {
    const f = window.SIMS && window.SIMS[el.dataset.sim];
    if (f) { try { f(el); } catch (e) { el.textContent = 'This simulation could not start: ' + e.message; } }
  });
  if (window.renderMathInElement) renderMathInElement(deck, { delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false });
  if (window.hljs) deck.querySelectorAll('pre code:not(.nohighlight)').forEach(el => hljs.highlightElement(el));
  rail.querySelectorAll('a').forEach(a => a.classList.toggle('on', +a.dataset.i === cur));
  const on = rail.querySelector('a.on'); if (on) on.scrollIntoView({ block: 'nearest' });
  sel.value = cur; hdr.textContent = '';
  try { if (location.hash.slice(1) !== s.id) history.replaceState(null, '', '#' + s.id); } catch (e) {}
  store.set('sec', cur);
  idx = Math.max(0, Math.min(n - 1, slide));
  requestAnimationFrame(() => { deck.scrollLeft = idx * deck.clientWidth; update(); markRows(); });
}
// Hide the arrow on any flow box that starts a new row, so arrows only join boxes side by side.
function markRows() {
  deck.querySelectorAll('.flow:not(.v)').forEach(f => {
    const k = f.querySelectorAll(':scope>.box').length, w = f.clientWidth;
    if (w) { // balance the rows: 4 boxes that fit 3 across become 2 + 2, not 3 + 1
      const fit = Math.max(1, Math.floor((w + 30) / (150 + 30))), rows = Math.ceil(k / fit);
      f.style.gridTemplateColumns = `repeat(${Math.ceil(k / rows)}, minmax(0, 1fr))`;
    }
    let top = null;
    f.querySelectorAll(':scope>.box').forEach(b => { b.classList.toggle('rs', top !== null && b.offsetTop > top + 4); top = b.offsetTop; });
  });
}
// Light / dark switch: remembers the choice, otherwise follows the system setting.
const themeBtn = $('#theme');
function setTheme(t, redraw) {
  document.documentElement.dataset.theme = t;
  const next = t === 'dark' ? 'light' : 'dark';
  themeBtn.innerHTML = `<span aria-hidden="true">${next === 'dark' ? '☾' : '☀'}</span> <span class="tl">${next === 'dark' ? 'Dark' : 'Light'}</span>`;
  themeBtn.setAttribute('aria-label', `Switch to ${next} mode`);
  if (redraw) show(cur, idx); // simulations read colours when they draw, so rebuild the slides
}
setTheme(store.get('theme', matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
themeBtn.addEventListener('click', () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; store.set('theme', t); setTheme(t, true); });
function update() {
  idx = Math.round(deck.scrollLeft / Math.max(1, deck.clientWidth));
  cnt.textContent = `${idx + 1} / ${n}`;
  bar.style.width = ((idx + 1) / n * 100) + '%';
  store.set('slide:' + C[cur].id, idx);
  $('#prev').disabled = cur === 0 && idx === 0;
  $('#next').textContent = idx === n - 1 ? (cur < C.length - 1 ? 'Next section →' : 'The end') : 'Next →';
}
function go(k) {
  if (k < 0) { if (cur > 0) show(cur - 1, 9999); return; }
  if (k >= n) { if (cur < C.length - 1) show(cur + 1, 0); return; }
  const sl = deck.children[k]; if (sl) sl.scrollTop = 0;
  deck.scrollTo({ left: k * deck.clientWidth, behavior: reduce ? 'auto' : 'smooth' });
}
let t; deck.addEventListener('scroll', () => { clearTimeout(t); t = setTimeout(update, 60); });
$('#prev').addEventListener('click', () => go(idx - 1));
$('#next').addEventListener('click', () => go(idx + 1));
sel.addEventListener('change', () => show(+sel.value, store.get('slide:' + C[+sel.value].id, 0)));
rail.addEventListener('click', e => { const a = e.target.closest('a'); if (!a) return; e.preventDefault(); const i = +a.dataset.i; show(i, store.get('slide:' + C[i].id, 0)); });
document.addEventListener('keydown', e => {
  if (e.target.closest('input,select,textarea')) return;
  if (e.key === 'ArrowRight') { e.preventDefault(); go(idx + 1); }
  if (e.key === 'ArrowLeft') { e.preventDefault(); go(idx - 1); }
});
addEventListener('resize', () => { deck.scrollLeft = idx * deck.clientWidth; markRows(); });
if (document.fonts) document.fonts.ready.then(markRows);
addEventListener('hashchange', () => { const i = C.findIndex(s => s.id === location.hash.slice(1)); if (i >= 0 && i !== cur) show(i, store.get('slide:' + C[i].id, 0)); });

function score(root) {
  const lis = [...root.querySelectorAll('.quiz>li')];
  const tried = lis.filter(l => l.dataset.done), ok = tried.filter(l => l.dataset.done === 'ok');
  const el = root.querySelector('[data-score]'); if (el) el.textContent = `${ok.length} correct of ${tried.length} tried`;
}
deck.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  const slide = b.closest('.slide');
  if (b.classList.contains('copy')) {
    const code = [...b.parentElement.querySelectorAll('code')].map(c => c.innerText.replace(/^\s*\.\.\.  # continues in the next step$/m, '')).join('\n').trimEnd();
    try { navigator.clipboard.writeText(code).then(() => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1400); }, () => { b.textContent = 'Select and copy'; }); } catch (err) { b.textContent = 'Select and copy'; }
    return;
  }
  if (b.parentElement.classList.contains('opts')) {
    const li = b.closest('li'); if (li.dataset.done) return;
    const a = +li.dataset.a, j = +b.dataset.j;
    li.querySelectorAll('.opts button')[a].classList.add('right');
    if (j !== a) b.classList.add('wrong');
    li.dataset.done = j === a ? 'ok' : 'no';
    li.querySelector('.why').hidden = false; score(slide); return;
  }
  if (b.classList.contains('fc')) { b.classList.toggle('on'); return; }
  const act = b.dataset.act;
  if (act === 'reveal') slide.querySelectorAll('.quiz>li').forEach(li => { li.querySelectorAll('.opts button')[+li.dataset.a].classList.add('right'); li.querySelector('.why').hidden = false; });
  if (act === 'resetq') { slide.querySelectorAll('.quiz>li').forEach(li => { delete li.dataset.done; li.querySelectorAll('.opts button').forEach(x => x.classList.remove('right', 'wrong')); li.querySelector('.why').hidden = true; }); score(slide); }
  if (act === 'shuffle') { const g = slide.querySelector('.cards'); [...g.children].sort(() => Math.random() - .5).forEach(c => g.appendChild(c)); }
  if (act === 'flipall') slide.querySelectorAll('.fc').forEach(c => c.classList.add('on'));
});

function start() {
  buildNav();
  const h = location.hash.slice(1);
  let i = C.findIndex(s => s.id === h);
  if (i < 0) i = store.get('sec', 0);
  if (!C[i]) i = 0;
  show(i, store.get('slide:' + C[i].id, 0));
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
}
