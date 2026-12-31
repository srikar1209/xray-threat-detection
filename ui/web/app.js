// Runs the detector inside the browser. The picture never leaves the computer.
// Same steps as xray_threat/inspector.py: cut to the bag, detector, three looks, honest scores, decision.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
let cfg, session, outline, img, last, busy = false;

function weights(n, from, len) {                       // how much each source pixel counts, same rule as OpenCV
  const step = len / n, out = [];
  for (let i = 0; i < n; i++) {
    const w = [];
    if (step > 1) { const a = i * step, b = Math.min(len, a + step); for (let k = Math.floor(a); k < b - 1e-6; k++) w.push([from + k, (Math.min(b, k + 1) - Math.max(a, k)) / (b - a)]); }
    else { const c = (i + .5) * step - .5, k = Math.floor(c), t = c - k, at = q => from + Math.min(len - 1, Math.max(0, q)); w.push([at(k), 1 - t], [at(k + 1), t]); }
    out.push(w);
  }
  return out;
}

function pixels(source, w, h, sx = 0, sy = 0, sw = source.width, sh = source.height) {
  const W = source.width, d = source.raw || (source.raw = source.getContext('2d', {willReadFrequently: true}).getImageData(0, 0, W, source.height).data);
  const X = weights(w, sx, sw), Y = weights(h, sy, sh), row = new Float32Array(w * sh * 3), out = new Uint8ClampedArray(w * h * 4).fill(255);
  for (let y = 0; y < sh; y++) for (let x = 0; x < w; x++) for (const [k, f] of X[x]) { const q = ((y + sy) * W + k) * 4, t = (y * w + x) * 3; row[t] += d[q] * f; row[t + 1] += d[q + 1] * f; row[t + 2] += d[q + 2] * f; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) { let v = 0; for (const [k, f] of Y[y]) v += row[((k - sy) * w + x) * 3 + c] * f; out[(y * w + x) * 4 + c] = v; }
  return out;
}

function bagWindow(im) {                               // find the bag, skip empty space
  const s = 160 / Math.max(im.width, im.height), W = Math.max(8, Math.round(im.width * s)), H = Math.max(8, Math.round(im.height * s));
  const p = pixels(im, W, H), edge = [[], [], []];
  const at = (x, y, k) => p[(y * W + x) * 4 + k];
  for (let k = 0; k < 3; k++) { for (let x = 0; x < W; x++) edge[k].push(at(x, 0, k), at(x, H - 1, k)); for (let y = 0; y < H; y++) edge[k].push(at(0, y, k), at(W - 1, y, k)); }
  const mid = edge.map(e => e.sort((a, b) => a - b)[e.length >> 1]);
  let m = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0, b = 0; for (let k = 0; k < 3; k++) { a = Math.max(a, Math.abs(at(x, y, k) - mid[k])); b = Math.max(b, 255 - at(x, y, k)); }
    m[y * W + x] = Math.min(a, b) > 14 ? 1 : 0;
  }
  const get = (q, x, y) => x < 0 || y < 0 || x >= W || y >= H ? 0 : q[y * W + x];
  const er = new Uint8Array(W * H), op = new Uint8Array(W * H), di = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) er[y * W + x] = m[y * W + x] & m[y * W + Math.max(0, x - 1)] & m[Math.max(0, y - 1) * W + x] & m[Math.max(0, y - 1) * W + Math.max(0, x - 1)];     // like OpenCV: the border does not count
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) op[y * W + x] = get(er, x, y) | get(er, x - 1, y) | get(er, x, y - 1) | get(er, x - 1, y - 1);     // OpenCV does not mirror the kernel, so everything moves by one pixel
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) v |= get(op, x + i, y + j); di[y * W + x] = v; }
  let box = [W, H, 0, 0], any = false; const seen = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) if (di[i] && !seen[i]) {
    const st = [i]; seen[i] = 1; let n = 0, b = [W, H, 0, 0];
    while (st.length) { const q = st.pop(), x = q % W, y = (q / W) | 0; n++; b = [Math.min(b[0], x), Math.min(b[1], y), Math.max(b[2], x + 1), Math.max(b[3], y + 1)];
      for (let dy = -1; dy < 2; dy++) for (let dx = -1; dx < 2; dx++) { const X = x + dx, Y = y + dy, j = Y * W + X; if (X >= 0 && Y >= 0 && X < W && Y < H && di[j] && !seen[j]) { seen[j] = 1; st.push(j); } } }
    if (n >= 14 && Math.min(b[2] - b[0], b[3] - b[1]) >= 3) { any = true; box = [Math.min(box[0], b[0]), Math.min(box[1], b[1]), Math.max(box[2], b[2]), Math.max(box[3], b[3])]; }
  }
  const f = [box[0] / W, box[1] / H, box[2] / W, box[3] / H];
  if (!any || (f[2] - f[0]) * (f[3] - f[1]) < 0.02) return [0, 0, 1, 1];
  return [Math.max(0, f[0] - .03), Math.max(0, f[1] - .03), Math.min(1, f[2] + .03), Math.min(1, f[3] + .03)].map(v => Math.round(v * 1e4) / 1e4);
}

const iou = (a, b) => { const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]); if (w <= 0 || h <= 0) return 0;
  const i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i); };

async function look(win, flip) {
  const S = cfg.size, sx = Math.trunc(win[0] * img.width), sy = Math.trunc(win[1] * img.height), sw = Math.max(sx + 8, Math.round(win[2] * img.width)) - sx, sh = Math.max(sy + 8, Math.round(win[3] * img.height)) - sy;
  const r = Math.min(S / sw, S / sh), w = Math.round(sw * r), h = Math.round(sh * r), ox = (S - w) >> 1, oy = (S - h) >> 1;
  const p = pixels(img, w, h, sx, sy, sw, sh), x = new Float32Array(3 * S * S).fill(114 / 255);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const q = ((flip === 2 ? h - 1 - j : j) * w + (flip === 1 ? w - 1 - i : i)) * 4, t = (j + oy) * S + i + ox;
    x[t] = p[q] / 255; x[t + S * S] = p[q + 1] / 255; x[t + 2 * S * S] = p[q + 2] / 255;
  }
  const out = (await session.run({[session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, S, S])}))[session.outputNames[0]];
  const d = out.data, n = out.dims[2], C = cfg.classes.length, found = [];
  for (let k = 0; k < n; k++) for (let c = 0; c < C; c++) { const s = d[(4 + c) * n + k]; if (s > 0.005) {
    const cx = d[k], cy = d[n + k], bw = d[2 * n + k] / 2, bh = d[3 * n + k] / 2;
    let b = [(cx - bw - ox) / w, (cy - bh - oy) / h, (cx + bw - ox) / w, (cy + bh - oy) / h].map(v => Math.min(1, Math.max(0, v)));
    if (flip === 1) b = [1 - b[2], b[1], 1 - b[0], b[3]]; if (flip === 2) b = [b[0], 1 - b[3], b[2], 1 - b[1]];
    found.push({c, s, b}); } }
  found.sort((a, b) => b.s - a.s);
  const keep = []; for (const f of found) { if (keep.length >= 100) break; if (!keep.some(k => k.c === f.c && iou(k.b, f.b) > .6)) keep.push(f); }
  return keep;
}

function join(views) {                                  // average over looks: a real item shows up every time
  const rows = views.flatMap((v, i) => v.map(f => ({...f, v: i}))).sort((a, b) => b.s - a.s), g = [];
  for (const f of rows) {
    let best = .55, hit = null; for (const q of g) if (q.c === f.c && !(f.v in q.seen)) { const o = iou(q.b, f.b); if (o >= best) { best = o; hit = q; } }
    if (hit) { hit.seen[f.v] = f.s; hit.sum = hit.sum.map((z, i) => z + f.b[i] * f.s); const t = Object.values(hit.seen).reduce((a, b) => a + b); hit.b = hit.sum.map(z => z / t); }
    else g.push({c: f.c, b: f.b, sum: f.b.map(z => z * f.s), seen: {[f.v]: f.s}});
  }
  return g.map(q => ({c: q.c, b: q.b, s: Object.values(q.seen).reduce((a, b) => a + b) / views.length}));
}

async function shape(d) {                               // exact outline of one item, as a small see-through picture
  const [x1, y1, x2, y2] = d.box, px = (x2 - x1) * .12 + 2, py = (y2 - y1) * .12 + 2, N = 96;
  const a = Math.max(0, Math.trunc(x1 - px)), b = Math.max(0, Math.trunc(y1 - py)), w = Math.min(img.width, Math.ceil(x2 + px)) - a, h = Math.min(img.height, Math.ceil(y2 + py)) - b;
  if (w < 4 || h < 4) return null;
  const p = pixels(img, N, N, a, b, w, h), x = new Float32Array(3 * N * N);
  for (let i = 0; i < N * N; i++) for (let c = 0; c < 3; c++) x[c * N * N + i] = p[i * 4 + 2 - c] / 255;      // blue first
  const z = (await outline.run({[outline.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, N, N])}))[outline.outputNames[0]].data;
  const c = document.createElement('canvas'), g = c.getContext('2d'), M = N * 3; c.width = c.height = N;
  const o = g.createImageData(N, N); for (let i = 0; i < N * N; i++) o.data[i * 4 + 3] = 255 / (1 + Math.exp(-4 * z[i])); g.putImageData(o, 0, 0);
  return {a, b, w, h, c, M};
}

function draw() {
  const c = $('view'), g = c.getContext('2d'); c.width = img.width; c.height = img.height; g.drawImage(img, 0, 0);
  if (!last) return;
  const u = Math.max(img.width, img.height) / 640, tone = {alarm: '#d3202a', review: '#b85c00', clear: '#1746c8'}[last.decision];
  g.lineWidth = 2.5 * u; g.font = `600 ${15 * u}px Geist, system-ui, sans-serif`; g.textBaseline = 'middle';
  for (const d of [...last.items].reverse()) {
    const [x1, y1, x2, y2] = d.box, t = `${d.label} ${Math.round(100 * d.p)}%`, w = g.measureText(t).width + 12 * u, h = 22 * u, y = Math.max(0, y1 - h);
    g.strokeStyle = g.fillStyle = d.threat ? tone : '#1746c8';
    if (d.mask) {                                       // colour the outline and lay it over the item
      const m = document.createElement('canvas'), q = m.getContext('2d'); m.width = m.height = d.mask.M; q.drawImage(d.mask.c, 0, 0, m.width, m.height);
      q.globalCompositeOperation = 'source-in'; q.fillStyle = g.fillStyle; q.fillRect(0, 0, m.width, m.height);
      g.globalAlpha = .45; g.drawImage(m, d.mask.a, d.mask.b, d.mask.w, d.mask.h); g.globalAlpha = 1;
    }
    g.strokeRect(x1, y1, x2 - x1, y2 - y1); g.fillRect(Math.min(x1, img.width - w), y, w, h);
    g.fillStyle = '#fff'; g.fillText(t, Math.min(x1, img.width - w) + 6 * u, y + h / 2);
  }
}

const SAY = {alarm: ['Alarm', 'Very likely a threat.'], review: ['Review', 'Not sure. A person should look.'], clear: ['Clear', 'No threat found.']};
async function check() {
  if (!session || !img || busy) return;
  busy = true; $('state').textContent = 'Checking the bag'; $('verdict').dataset.d = '';
  await new Promise(r => setTimeout(r, 20));
  try {
    const t = performance.now(), win = bagWindow(img), views = [];
    for (const f of $('looks').checked ? [0, 1, 2] : [0]) views.push(await look(win, f));
    const all = join(views).map(q => { const [a, b] = cfg.calibration[cfg.classes[q.c]], s = Math.min(1 - 1e-5, Math.max(1e-5, q.s)), p = 1 / (1 + Math.exp(-(a * Math.log(s / (1 - s)) + b)));
      const k = [win[0], win[1], win[0], win[1]], z = [win[2] - win[0], win[3] - win[1], win[2] - win[0], win[3] - win[1]];
      return {label: cfg.classes[q.c], threat: cfg.threats.includes(cfg.classes[q.c]), p, box: q.b.map((v, i) => (v * z[i] + k[i]) * (i % 2 ? img.height : img.width))}; }).sort((a, b) => b.p - a.p);
    const best = Math.max(0, ...all.filter(d => d.threat).map(d => d.p)), decision = best >= cfg.high ? 'alarm' : best >= cfg.low ? 'review' : 'clear', items = [];
    const why = decision === 'clear' ? null : all.find(d => d.threat);      // always show the box that decided
    for (const d of all) if ((d === why || d.p >= (d.threat ? .1 : .35)) && !items.some(k => iou(k.box, d.box) > (k.label === d.label ? .45 : .7))) items.push(d);
    last = {decision, items: items.slice(0, 10)};
    if (outline) for (const d of last.items) d.mask = await shape(d);
    $('verdict').dataset.d = decision; $('state').textContent = SAY[decision][0]; $('why').textContent = SAY[decision][1];
    $('time').textContent = `${Math.round(performance.now() - t)} ms on this device`;
    $('list').innerHTML = last.items.map(d => `<li><span>${esc(d.label)}</span><span>${d.threat ? 'threat' : 'declare'}</span><b>${Math.round(100 * d.p)}%</b><i style="width:${100 * d.p}%"></i></li>`).join('') || '<li class="none">Nothing above the limit</li>';
    draw();
  } catch (e) { $('state').textContent = 'This picture could not be checked'; $('why').textContent = String(e.message || e).slice(0, 160); }
  busy = false;
}

function show(src) {
  const i = new Image();
  i.onload = () => { const s = Math.min(1, 1600 / Math.max(i.width, i.height)), c = document.createElement('canvas'); c.width = Math.round(i.width * s); c.height = Math.round(i.height * s);
    const g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.drawImage(i, 0, 0, c.width, c.height); img = c; last = null; draw(); check(); };
  i.onerror = () => { $('state').textContent = 'This file is not a picture'; $('why').textContent = 'Try a PNG or JPG.'; };
  i.src = src;
}

async function load(url, say) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url} did not load`);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const {done, value} = await rd.read(); if (done) break; parts.push(value); n += value.length; say(n); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return url.endsWith('.txt') ? Uint8Array.from(atob(new TextDecoder().decode(out)), c => c.charCodeAt(0)) : out;     // some hosts refuse .onnx files, so text works too
}

async function start() {
  try {
    cfg = await (await fetch('config.json')).json();
    $('strip').innerHTML = cfg.examples.map((e, i) => `<button type="button" id="ex${i}" data-i="${i}"><img src="${esc(e.file)}" alt="Sample bag from ${esc(e.scanner)}"><span>${esc(e.scanner)}</span></button>`).join('');
    $('strip').onclick = ev => { const b = ev.target.closest('button'); if (b) pick(+b.dataset.i); };
    const pick = i => { for (const b of $('strip').children) b.setAttribute('aria-pressed', b.dataset.i == i); $('truth').textContent = cfg.examples[i].truth; show(cfg.examples[i].file); };
    pick(0);
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href; ort.env.wasm.numThreads = 1;
    const model = await load(cfg.model, n => { $('state').textContent = 'Loading the model'; $('why').textContent = `${(n / 1e6).toFixed(1)} MB received`; });
    $('why').textContent = 'Starting'; outline = await ort.InferenceSession.create(await load(cfg.segmenter, () => {}), {executionProviders: ['wasm']});
    session = await ort.InferenceSession.create(model, {executionProviders: ['wasm']});
    check();
  } catch (e) { $('state').textContent = 'The model did not load'; $('why').textContent = String(e.message || e).slice(0, 200); }
}
$('file').onchange = e => { const f = e.target.files[0]; if (f) { $('truth').textContent = 'Your picture'; for (const b of $('strip').children) b.setAttribute('aria-pressed', false); show(URL.createObjectURL(f)); } };
$('looks').onchange = check;
const drop = $('stage'); drop.ondragover = e => e.preventDefault(); drop.ondrop = e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) { $('truth').textContent = 'Your picture'; show(URL.createObjectURL(f)); } };
start();
}
