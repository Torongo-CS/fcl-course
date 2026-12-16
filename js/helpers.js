// Shared helpers used by the section files. Sections push objects into COURSE:
// {id, title, sub, slides:[html], quiz:[[question,[options],answerIndex,explanation]], cards:[[front,back]]}
window.COURSE = [];
window.esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// A row (or column) of boxes joined by arrows. items: "Text" or ["Title","small note","a|f|g"]
window.flow = (items, cls = '') => `<div class="flow ${cls}">` + items.map(it => {
  const [h, s, k] = Array.isArray(it) ? it : [it];
  return `<div class="box ${k || ''}"><b>${h}</b>${s ? `<small>${s}</small>` : ''}</div>`;
}).join('') + '</div>'; // arrows are drawn by CSS between boxes on the same row
window.ref = t => `<p class="ref">${t}</p>`;
window.sim = (name, extra = '') => `<div class="sim" data-sim="${name}" ${extra}></div>`;
window.tbl = (head, rows) => `<div class="scroll"><table><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
