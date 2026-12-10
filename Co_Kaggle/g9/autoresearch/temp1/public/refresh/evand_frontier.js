/* Frontier: the triangle n = 2..1024 on a canvas (pan / zoom), each cell drawn as the best publicly available packing,
   coloured by how it stands against the best claimed side, or both.
   Data: data/frontier.json (meta + cells) and data/frontier.bin (drawings; layout in meta.bin):
     float32 LE x, y, angle_deg per square, all drawings back to back; then uint8 r, g, b per square, same order.
   A cell: n, k, c (= k^2 - n), st (grid | match | behind | claim-only), s (best public packing side; k for the grid),
   claim {s, team, date}, gap and gn (= gap / sqrt n, behind only), cr {who, src, date, url}, off (first square in the
   blob; absent for a plain grid, which the loader generates: lt = its squares in the second grid colour), raw (1: drawn as posted, not regularized). */
(() => {
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[ch]));
const f9 = x => x.toFixed(9), e2 = x => x.toExponential(2);
const css = v => getComputedStyle(document.documentElement).getPropertyValue('--' + v).trim();

const ORDER = ['match', 'behind', 'claim-only', 'grid'];
const LABEL = {match: 'Packing at the best claim', behind: 'Smaller side claimed', 'claim-only': 'Claim, no packing', grid: 'Grid is best known'};
const TITLE = {
  match: 'The best public packing is at the smallest claimed side, or no smaller side is claimed',
  behind: 'A smaller side is claimed than any public packing has; shade = gap ÷ √n',
  'claim-only': 'A side below the grid is claimed, but no public packing beats the grid',
  grid: 'Nothing below the grid side is known publicly, as a packing or a claim'};
const BEH = [1e-5, 1e-4, 3e-4, 6e-4];
const fillVar = c => c.st === 'behind' ? (() => { let i = 0; while (i < BEH.length && c.gn >= BEH[i]) i++; return 'st-b' + (i + 1); })()
  : c.st === 'match' ? 'st-match' : c.st === 'claim-only' ? 'st-claim' : 'paper';

let D, cells, byN, XY, RGB, pos, X0, Y1, KMAX;
const PITCH = 1.12, RP = 1.22, GAP = 0.45;
const canvas = $('c'), ctx = canvas.getContext('2d'), stage = $('stage');
const S = {mode: 'both', only: null, hover: null, pin: null, z: 20, ox: 0, oy: 0, W: 0, H: 0, dpr: 1};
const MODES = [['both', 'Packing + status'], ['pack', 'Packing'], ['status', 'Status']];

// ---- layout: row k = ceil(sqrt n), right-aligned (column c = k^2 - n), a gap before each row's grid suffix
function layout() {
  KMAX = Math.max(...cells.map(c => c.k)); pos = new Map();
  for (let k = 2; k <= KMAX; k++) {
    const row = cells.filter(c => c.k === k); let g0 = k * k + 1;
    for (const c of [...row].reverse()) { if (c.st === 'grid') g0 = c.n; else break; }
    for (const c of row) pos.set(c.n, {x: -c.c * PITCH - (c.n < g0 ? GAP * PITCH : 0) - 1, y: (k - 2) * RP});
  }
  X0 = Math.min(...[...pos.values()].map(p => p.x)); Y1 = (KMAX - 1) * RP;
}

// ---- drawing a packing: squares in a px-sized square at (x0, y0), y up; k = supersampling factor
const lineW = (c, px) => Math.min(1.4, Math.max(0, 0.045 * (px - 2) / c.s));   // outline width in display px
function drawPacking(g, c, px, x0, y0, k = 1) {
  const n = c.n, s = c.s, off = c.off, u = (px - 2 * k) / s, o = k, lw = lineW(c, px / k) * k;
  const X = q => x0 + o + q * u, Y = q => y0 + px - o - q * u;
  for (let i = 0; i < n; i++) {
    const j = off + i, x = XY[3 * j], y = XY[3 * j + 1], t = XY[3 * j + 2] * Math.PI / 180;
    const ca = Math.cos(t) / 2, sa = Math.sin(t) / 2, ax = ca - sa, ay = sa + ca, bx = ca + sa, by = sa - ca;   // half-diagonals
    g.beginPath(); g.moveTo(X(x - ax), Y(y - ay)); g.lineTo(X(x + bx), Y(y + by)); g.lineTo(X(x + ax), Y(y + ay)); g.lineTo(X(x - bx), Y(y - by)); g.closePath();
    g.fillStyle = `rgb(${RGB[3 * j]},${RGB[3 * j + 1]},${RGB[3 * j + 2]})`; g.fill();
    if (lw >= 0.1 * k) { g.lineWidth = lw; g.strokeStyle = '#000'; g.stroke(); }
  }
  g.lineWidth = Math.max(0.5, Math.min(1.5, px / k / 60)) * k; g.strokeStyle = TILE.edge; g.strokeRect(x0 + k / 2, y0 + k / 2, px - k, px - k);
}
let TILE = {};
const tileColours = () => { TILE = {bg: css('tile-bg') || '#fff', edge: css('tile-edge') || '#000'}; };

// ---- tile cache: one offscreen canvas per (n, lod), drawn in time slices so panning stays smooth.  Sizes step by
// 2^(1/4) so a tile is drawn at 84-100 % of its size (2x steps alias: moire); only every 4th size is rasterized, the
// three between are derived from the octave above by 2^(-1/4) bilinear blits.
const cache = new Map(); let bytesUsed = 0, clock = 0; const BUDGET = 600e6;
const LODS = []; for (let i = 0; i <= 20; i++) LODS.push(Math.round(24 * 2 ** (i / 4)));
const lodOf = px => LODS.find(l => l >= px) ?? LODS[LODS.length - 1];
function tile(c, lod) { const t = cache.get(c.n + ':' + lod); if (t) t.used = ++clock; return t || null; }
function put(c, lod, cv) {
  const t = {cv, used: ++clock, size: lod * lod * 4}; cache.set(c.n + ':' + lod, t); bytesUsed += t.size;
  if (bytesUsed > BUDGET) { const es = [...cache.entries()].sort((a, b) => a[1].used - b[1].used);
    for (const [k, v] of es) { if (bytesUsed < BUDGET * .7) break; cache.delete(k); bytesUsed -= v.size; } }
  return t;
}
function make(c, lod) {
  const i = LODS.indexOf(lod); if (i % 4 === 0) return raster(c, lod);
  let j = i + 1; while (j % 4 && !tile(c, LODS[j])) j++;
  let src = (tile(c, LODS[j]) ?? raster(c, LODS[j])).cv;
  for (j--; j >= i; j--) {
    const m = LODS[j], h = document.createElement('canvas'); h.width = h.height = m; const hg = h.getContext('2d');
    hg.imageSmoothingEnabled = true; hg.imageSmoothingQuality = 'low'; hg.drawImage(src, 0, 0, m, m); src = put(c, m, h).cv;
  }
}
function raster(c, lod) {
  // supersample (outlines >= ~2 px at the big size), then halve exactly: each halving is a 2x2 box filter
  let ss = 1; while (ss < 8 && lineW(c, lod) * ss < 2 && lod * ss * 2 <= 4096) ss *= 2;
  let cv = document.createElement('canvas'); cv.width = cv.height = lod * ss;
  const g = cv.getContext('2d'); g.fillStyle = TILE.bg; g.fillRect(0, 0, lod * ss, lod * ss); drawPacking(g, c, lod * ss, 0, 0, ss);
  for (let m = lod * ss / 2; m >= lod; m /= 2) {
    const h = document.createElement('canvas'); h.width = h.height = m; const hg = h.getContext('2d');
    hg.imageSmoothingEnabled = true; hg.imageSmoothingQuality = 'low'; hg.drawImage(cv, 0, 0, m, m); cv = h;
  }
  return put(c, lod, cv);
}
function bestTile(c, lod) { const i = LODS.indexOf(lod);
  for (const j of [i, i - 1, i + 1, i + 2, i + 3, i + 4]) { const t = j >= 0 && j < LODS.length && tile(c, LODS[j]); if (t) return t; }
  for (let j = i - 2; j >= 0; j--) { const t = tile(c, LODS[j]); if (t) return t; } return null; }

// ---- paint
let pending = new Map(), raf = 0, work = 0;
function paint() {
  raf = 0; if (!cells) return; const {W, H, z, ox, oy, dpr} = S;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = css('paper'); ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingQuality = 'high';
  const fill = {}; for (const v of ['st-match', 'st-b1', 'st-b2', 'st-b3', 'st-b4', 'st-b5', 'st-claim', 'paper', 'rule', 'muted', 'ink']) fill[v] = css(v);
  const lod = lodOf(z * dpr); pending = new Map();
  const showPack = S.mode !== 'status';
  for (const c of cells) {
    const p = pos.get(c.n), x = ox + p.x * z, y = oy + p.y * z; if (x > W || y > H || x + z < 0 || y + z < 0) continue;
    const dim = S.only && c.st !== S.only; ctx.globalAlpha = dim ? .13 : 1;
    const fv = fillVar(c);
    if (!showPack) {
      ctx.fillStyle = fill[fv]; ctx.fillRect(x, y, z, z);
      if (c.st === 'grid') { ctx.strokeStyle = fill.muted; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, z - 1, z - 1); }
    } else {
      const t = bestTile(c, lod);
      if (t) ctx.drawImage(t.cv, x, y, z, z); else { ctx.fillStyle = fill.rule; ctx.fillRect(x, y, z, z); }
      if (!tile(c, lod) && !dim) pending.set(c.n, [c, lod, Math.hypot(x - W / 2, y - H / 2)]);
      if (S.mode === 'both' && (c.st === 'behind' || c.st === 'claim-only')) {
        const w = Math.max(1.5, z * .05); ctx.strokeStyle = fill[fv]; ctx.lineWidth = w; ctx.strokeRect(x - w / 2, y - w / 2, z + w, z + w);
      }
    }
    if (z >= 26) { ctx.fillStyle = fill.muted; ctx.font = `${Math.min(13, z * .16)}px "IBM Plex Mono",ui-monospace,monospace`; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(String(c.n), x, y + z * 1.06); }
  }
  ctx.globalAlpha = 1;
  if (z < 26) { ctx.fillStyle = fill.muted; ctx.font = '10px "IBM Plex Mono",ui-monospace,monospace'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let k = 2; k <= KMAX; k++) { const n0 = (k - 1) ** 2 + 1; if (!pos.has(n0) || (k % 2 && k > 6 && z < 16)) continue; const p = pos.get(n0); ctx.fillText(n0, ox + p.x * z - 4, oy + p.y * z + z / 2); } }
  for (const [n, w] of [[S.hover, 1.5], [S.pin, 2.5]]) if (n && pos.has(n)) { const p = pos.get(n); ctx.strokeStyle = fill.ink; ctx.lineWidth = w; ctx.strokeRect(ox + p.x * z - 2, oy + p.y * z - 2, z + 4, z + 4); }
  if (pending.size && !work) work = setTimeout(pump, 0);
}
function pump() {
  work = 0; const t0 = performance.now();
  const q = [...pending.values()].sort((a, b) => a[2] - b[2]);
  for (const [c, lod] of q) { make(c, lod); pending.delete(c.n); if (performance.now() - t0 > 24) break; }
  req();
}
const req = () => { if (!raf) raf = requestAnimationFrame(paint); };
function resize() { const r = stage.getBoundingClientRect(); S.W = r.width; S.H = r.height; S.dpr = devicePixelRatio || 1; canvas.width = r.width * S.dpr; canvas.height = r.height * S.dpr; req(); }
function fit() { const w = -X0, h = Y1 + 1; S.z = Math.min((S.W - 56) / w, (S.H - 16) / h); S.ox = 40 + w * S.z + (S.W - 56 - w * S.z) / 2; S.oy = 8; req(); }
function zoomTo(n, z) { const p = pos.get(n); if (!p) return; S.z = z; S.ox = S.W / 2 - (p.x + .5) * z; S.oy = S.H / 2 - (p.y + .5) * z; req(); }
function zoomAt(mx, my, z) { z = Math.min(1600, Math.max(3, z)); S.ox = mx - (mx - S.ox) * z / S.z; S.oy = my - (my - S.oy) * z / S.z; S.z = z; req(); }
function hit(ev) { const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const k = Math.round((my - S.oy) / S.z / RP - .4) + 2;
  for (let kk = k - 1; kk <= k + 1; kk++) for (const c of cells) if (c.k === kk) { const p = pos.get(c.n), x = S.ox + p.x * S.z, y = S.oy + p.y * S.z; if (mx >= x && mx < x + S.z && my >= y && my < y + S.z) return c.n; }
  return null; }

// ---- detail panel
const sideTxt = c => c.s < c.k ? f9(c.s) : `${c.k} (grid)`;
function creditHtml(c) {
  const r = c.cr; if (!r) return '';
  const src = r.url ? `<a href="${esc(r.url)}" rel="noopener">${esc(r.src)}</a>` : esc(r.src);
  return `<p>${r.who ? `Packing by <b>${esc(r.who)}</b>, posted in ${src}` : `Packing posted in ${src} (no finder named there)`}${r.date ? (r.date.length === 4 ? `; found ${esc(r.date)}` : `; public by ${esc(r.date)}`) : ''}.</p>`;
}
function detail(n) {
  const c = byN.get(n), el = $('detail'); if (!c) { el.innerHTML = ''; return; }
  const row = (a, b) => `<dt>${a}</dt><dd>${b}</dd>`, fv = fillVar(c);
  const sw = c.st === 'grid' ? '<span class="sw grid"></span>' : `<span class="sw" style="background:var(--${fv})"></span>`;
  let rows = row('k = ⌈√n⌉', c.k) + row('public packing', sideTxt(c)) + (c.s < c.k ? row('s − k', (c.s - c.k).toFixed(9)) : '');
  if (c.claim) rows += row('claimed side', f9(c.claim.s)) + row('claimed by', c.claim.team ? `${esc(c.claim.team)}${c.claim.date ? ', ' + esc(c.claim.date) : ''}` : '<span class="ct">listed without a team</span>');
  if (c.st === 'behind') rows += row('gap', `${e2(c.gap)} <span class="ct">(÷ √n ${e2(c.gn)})</span>`);
  let note = '';
  if (c.st === 'claim-only') note = 'A side below the grid is claimed for this n, but no public packing beats the grid, so the grid is drawn.';
  else if (c.st === 'behind') note = 'A smaller side is claimed than any public packing has: the claim\'s coordinates are not public.';
  else if (c.st === 'grid') note = n <= D.meta.claims_nmax ? 'Nothing below the grid is known publicly, as a packing or a claim.' : `Nothing below the grid is known publicly (the claimed-side list stops at n = ${D.meta.claims_nmax}).`;
  const drawn = c.s >= c.k ? 'The grid packing, drawn.' : c.raw ? 'Drawn as posted (single precision).' : 'Display drawing, regularized at the same side.';
  const links = [];
  if (n <= 324) links.push(`<a class="xbtn" href="explore.html?n=${n}">n = ${n} in Explore →</a>`, `<a class="xbtn" href="https://jlevy.github.io/squares/cases/${n}.html" rel="noopener">register case page →</a>`);
  el.innerHTML = `<h2>n = ${n} <span class="stag">${sw}${esc(LABEL[c.st])}</span></h2>
    <canvas class="big" id="bigcv" width="${Math.round(S.dpr * 380)}" height="${Math.round(S.dpr * 380)}"></canvas>
    <dl class="kv" style="margin-top:10px">${rows}</dl>
    <div class="note" style="margin-top:8px">${creditHtml(c)}${note ? `<p>${note}</p>` : ''}<p>${drawn}</p></div>
    ${links.length ? `<div class="links" style="margin-top:8px">${links.join('')}</div>` : ''}`;
  const cv = $('bigcv'), g = cv.getContext('2d'); g.fillStyle = TILE.bg; g.fillRect(0, 0, cv.width, cv.height); drawPacking(g, c, cv.width, 0, 0);
}
function pick(n, zoom) { if (!byN.has(n)) return; S.pin = n; detail(n); if (zoom) zoomTo(n, Math.max(S.z, zoom)); hash(); req(); }

// ---- controls
function hash() { const h = new URLSearchParams({mode: S.mode}); if (S.pin) h.set('n', S.pin); if (S.only) h.set('only', S.only); history.replaceState(null, '', '#' + h); }
function sync() {
  for (const b of $('mode').children) b.setAttribute('aria-pressed', String(b.dataset.v === S.mode));
  for (const b of $('legend').children) b.setAttribute('aria-pressed', String(b.dataset.v === S.only));
}
function controls() {
  for (const [v, l] of MODES) { const b = document.createElement('button'); b.type = 'button'; b.textContent = l; b.dataset.v = v;
    b.onclick = () => { S.mode = v; sync(); hash(); req(); }; $('mode').appendChild(b); }
  for (const k of ORDER) { const b = document.createElement('button'); b.className = 'chip'; b.type = 'button'; b.dataset.v = k; b.title = TITLE[k];
    const sw = k === 'grid' ? '<span class="sw grid"></span>' : `<span class="sw" style="background:var(--${k === 'behind' ? 'st-b4' : fillVar({st: k})})"></span>`;
    b.innerHTML = `${sw}${LABEL[k]} <span class="ct">${D.meta.counts[k] || 0}</span>`;
    b.onclick = () => { S.only = S.only === k ? null : k; sync(); hash(); req(); }; $('legend').appendChild(b); }
  $('scale').innerHTML = 'gap ÷ √n' + ['< 1e-5', '', '', '', '≥ 6e-4'].map((t, i) => `<span class="sw" style="background:var(--st-b${i + 1})" title="${['below 1e-5', '1e-5 to 1e-4', '1e-4 to 3e-4', '3e-4 to 6e-4', '6e-4 and up'][i]}"></span>${t ? `<span>${t}</span>` : ''}`).join('');
  const go = $('go'); go.max = D.meta.nmax;
  go.onchange = () => pick(+go.value, 120);
  const m = D.meta;
  $('asof').innerHTML = `As of: public packings ${esc(m.newest_public)}, claimed sides ${esc(m.claims_asof)}; built ${esc(m.built)}. ${m.drawn_as_posted ? `${m.drawn_as_posted} drawing${m.drawn_as_posted > 1 ? 's are' : ' is'} shown as posted, not regularized.` : ''}`;
}

// pointers: one = drag (a short press = click), two = pinch zoom about the midpoint
const ptrs = new Map(); let drag = null, moved = 0, pinch = null;
function events() {
  canvas.addEventListener('pointerdown', e => { try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic pointer */ } ptrs.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (ptrs.size === 1) { drag = {x: e.clientX, y: e.clientY, ox: S.ox, oy: S.oy}; moved = 0; stage.classList.add('drag'); }
    else if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = {d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2}; drag = null; moved = 99; } });
  canvas.addEventListener('pointermove', e => {
    if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pinch && ptrs.size >= 2) { const [a, b] = [...ptrs.values()], d = Math.hypot(a.x - b.x, a.y - b.y), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2, r = canvas.getBoundingClientRect();
      S.ox += mx - pinch.mx; S.oy += my - pinch.my; if (pinch.d > 0) zoomAt(mx - r.left, my - r.top, S.z * d / pinch.d); pinch = {d, mx, my}; req(); return; }
    if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; moved = Math.max(moved, Math.abs(dx) + Math.abs(dy)); S.ox = drag.ox + dx; S.oy = drag.oy + dy; req(); return; }
    if (e.pointerType === 'mouse') { const n = hit(e); if (n !== S.hover) { S.hover = n; if (!S.pin && n) detail(n); req(); } } });
  const up = e => { ptrs.delete(e.pointerId);
    if (pinch) { if (ptrs.size < 2) pinch = null; if (ptrs.size === 1) { const [a] = [...ptrs.values()]; drag = {x: a.x, y: a.y, ox: S.ox, oy: S.oy}; } return; }
    if (drag && moved < 5 && e.type === 'pointerup') { const n = hit(e); S.pin = n === S.pin ? null : n; if (n) detail(n); hash(); req(); }
    drag = null; stage.classList.remove('drag'); };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') { S.hover = null; req(); } });
  canvas.addEventListener('wheel', e => { e.preventDefault(); const r = canvas.getBoundingClientRect(); zoomAt(e.clientX - r.left, e.clientY - r.top, S.z * Math.exp(-e.deltaY * .0015)); }, {passive: false});
  addEventListener('keydown', e => { if (e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === '0') return fit();
    const cur = S.pin || S.hover; if (!cur) return; const c = byN.get(cur); let n = null;
    if (e.key === 'ArrowLeft') n = cur - 1; if (e.key === 'ArrowRight') n = cur + 1;
    if (e.key === 'ArrowUp') n = (c.k - 1) ** 2 - c.c; if (e.key === 'ArrowDown') n = (c.k + 1) ** 2 - c.c;
    if (n && byN.has(n)) { e.preventDefault(); S.pin = n; detail(n); hash(); const p = pos.get(n), x = S.ox + p.x * S.z, y = S.oy + p.y * S.z; if (x < 0 || y < 0 || x + S.z > S.W || y + S.z > S.H) zoomTo(n, S.z); req(); } });
  addEventListener('resize', resize);
  const mq = matchMedia('(prefers-color-scheme: dark)');
  (mq.addEventListener ? mq.addEventListener.bind(mq, 'change') : mq.addListener.bind(mq))(() => { tileColours(); cache.clear(); bytesUsed = 0; if (S.pin || S.hover) detail(S.pin || S.hover); req(); });
}

// ---- load
async function load() {
  const st = $('status');
  try {
    const rj = await fetch('data/frontier.json'); if (!rj.ok) throw new Error(`data/frontier.json: HTTP ${rj.status}`);
    D = await rj.json();
    st.textContent = 'Loading the drawings…';
    const rb = await fetch('data/' + D.meta.bin.file); if (!rb.ok) throw new Error(`data/${D.meta.bin.file}: HTTP ${rb.status}`);
    const buf = await rb.arrayBuffer(), N = D.meta.bin.squares;
    if (buf.byteLength !== 15 * N) throw new Error(`drawing file has ${buf.byteLength} bytes, expected ${15 * N}`);
    // grids are not stored: append them (cells without off; meta.bin.layout) after the stored drawings
    const G = D.cells.filter(c => c.off === undefined), M = N + G.reduce((a, c) => a + c.n, 0);
    XY = new Float32Array(3 * M); XY.set(new Float32Array(buf, 0, 3 * N)); RGB = new Uint8Array(3 * M); RGB.set(new Uint8Array(buf, 12 * N, 3 * N));
    let o = N; const gc = D.meta.grid_rgb;
    for (const c of G) { const lt = new Set(c.lt || []); c.off = o;
      for (let i = 0; i < c.n; i++, o++) { XY[3 * o] = i % c.k + .5; XY[3 * o + 1] = Math.floor(i / c.k) + .5; RGB.set(gc[lt.has(i) ? 1 : 0], 3 * o); } }
  } catch (err) {
    st.classList.add('err'); st.textContent = `Could not load the frontier data (${err.message}). Reload the page to try again.`; return;
  }
  st.textContent = '';
  cells = D.cells; byN = new Map(cells.map(c => [c.n, c]));
  tileColours(); layout(); controls(); events(); resize(); fit();
  const h = new URLSearchParams(location.hash.slice(1));
  if (MODES.some(m => m[0] === h.get('mode'))) S.mode = h.get('mode');
  if (ORDER.includes(h.get('only'))) S.only = h.get('only');
  sync();
  const n = +h.get('n');
  if (byN.has(n)) { S.pin = n; detail(n); if (h.get('z')) zoomTo(n, +h.get('z')); }
  else detail(cells.find(c => c.st === 'behind')?.n ?? 2);
}
load();
})();
