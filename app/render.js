// Pure drawing of the rumor on a network: little people, whispers, curves.
// Everything is a function of (model, t), so scrubbing and replay need no state.

export const STATE_COLORS = ["#257de0", "#f47230", "#00b894"]; // heard never, tells, knows
const TELL = 0;
const SHRUG = 1;
const BOTH_STOP = 2;
const WHISPER_SECONDS = 0.8; // real seconds a whisper bubble travels
const FADE_SECONDS = 0.35; // real seconds of the pop and ring after a change
const MAX_WHISPERS = 14; // more at once only makes mush
const INK = "#2b2620";
const MUTED = "#7a7266";

/** Turn the Python payload into typed arrays and per-event counts. */
export function prepare(payload) {
  const rows = payload.events;
  const m = rows.length;
  const ev = {
    t: new Float64Array(m),
    kind: new Int8Array(m),
    src: new Int32Array(m),
    dst: new Int32Array(m),
  };
  rows.forEach((row, i) => {
    [ev.t[i], ev.kind[i], ev.src[i], ev.dst[i]] = row;
  });
  const n = payload.positions.length;
  const initial = Int8Array.from(payload.initial_state);
  const model = {
    n,
    pos: payload.positions,
    edges: payload.edges,
    initial,
    ev,
    tEnd: payload.run.t_end,
    ode: payload.ode,
    run: payload.run,
    theory: payload.theory,
    n0: [0, 1, 2].map((s) => initial.filter((x) => x === s).length),
    // draw lower people last so they overlap the ones behind them
    order: [...Array(n).keys()].sort((a, b) => payload.positions[a][1] - payload.positions[b][1]),
    cur: new Int8Array(n),
    prev: new Int8Array(n),
    since: new Float64Array(n),
    sinceKind: new Int8Array(n),
  };
  model.counts = countsOverEvents(model);
  return model;
}

function countsOverEvents(model) {
  const { n, ev, initial } = model;
  const m = ev.t.length;
  const t = new Float64Array(m + 1);
  const c = [new Float64Array(m + 1), new Float64Array(m + 1), new Float64Array(m + 1)];
  const state = Int8Array.from(initial);
  const now = [...model.n0];
  const record = (k) => c.forEach((arr, s) => (arr[k] = now[s] / n));
  const move = (node, to) => {
    now[state[node]] -= 1;
    now[to] += 1;
    state[node] = to;
  };
  record(0);
  for (let k = 0; k < m; k++) {
    t[k + 1] = ev.t[k];
    applyEvent(ev.kind[k], ev.src[k], ev.dst[k], move);
    record(k + 1);
  }
  return { t, i: c[0], s: c[1], r: c[2] };
}

function applyEvent(kind, src, dst, move) {
  if (kind === TELL) {
    move(dst, 1);
    return;
  }
  move(src, 2);
  if (kind === BOTH_STOP) move(dst, 2);
}

/** Index of the first event later than t, and node states after all events up to t. */
export function stateAt(model, t) {
  const { ev, cur, prev, since, sinceKind } = model;
  cur.set(model.initial);
  prev.set(model.initial);
  since.fill(-1e9);
  const move = (kind) => (node, to) => {
    prev[node] = cur[node];
    cur[node] = to;
    since[node] = lastTime;
    sinceKind[node] = kind;
  };
  let lastTime = 0;
  let k = 0;
  for (; k < ev.t.length && ev.t[k] <= t; k++) {
    lastTime = ev.t[k];
    applyEvent(ev.kind[k], ev.src[k], ev.dst[k], move(ev.kind[k]));
  }
  return k;
}

/** Share of people who heard the rumor at time t (prebunked people did not hear it). */
export function heardAt(model, t) {
  const { t: ct, r } = model.counts;
  let lo = 0;
  let hi = ct.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ct[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return r[lo] - model.n0[2] / model.n;
}

function glyph(ctx, x, y, r, color, squash, lean) {
  const bottom = y + 1.85 * r;
  const bodyH = 1.5 * r * (1 - 0.18 * squash);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x + lean[0] * 0.5, bottom, 1.35 * r, bodyH, 0, Math.PI, 2 * Math.PI);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.arc(x + lean[0], y - 0.9 * r + lean[1] + squash * 0.25 * r, r, 0, 2 * Math.PI);
  ctx.fill();
}

/** Draw the network at model time t; `unit` is model time per real second. */
export function drawScene(ctx, w, h, model, t, unit) {
  const { n, pos, edges, ev, cur, prev, since, sinceKind } = model;
  const next = stateAt(model, t);
  const r = Math.min(9, Math.max(3.5, 0.17 * Math.sqrt((w * h) / n)));
  const pad = 2.6 * r + 8;
  const px = (v) => pad + v[0] * (w - 2 * pad);
  const py = (v) => pad + v[1] * (h - 2 * pad);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(60,50,40,0.11)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [u, v] of edges) {
    ctx.moveTo(px(pos[u]), py(pos[u]));
    ctx.lineTo(px(pos[v]), py(pos[v]));
  }
  ctx.stroke();

  // whispers in flight: events that happen within the next WHISPER_SECONDS
  const window_ = WHISPER_SECONDS * unit;
  const flights = [];
  for (let k = next; k < ev.t.length && ev.t[k] <= t + window_; k++) {
    if (ev.kind[k] <= BOTH_STOP) flights.push(k);
  }
  const shown = flights.slice(0, MAX_WHISPERS);
  const lean = new Map();
  for (const k of shown) {
    const a = pos[ev.src[k]];
    const b = pos[ev.dst[k]];
    const dx = px(b) - px(a);
    const dy = py(b) - py(a);
    const len = Math.hypot(dx, dy) || 1;
    const prog = 1 - (ev.t[k] - t) / window_;
    const bump = Math.sin(Math.PI * Math.min(1, prog)) * 0.9 * r;
    lean.set(ev.src[k], [(dx / len) * bump, (dy / len) * bump * 0.5]);
    ctx.strokeStyle = ev.kind[k] === TELL ? "rgba(244,114,48,0.45)" : "rgba(122,114,102,0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(px(a), py(a) - 0.9 * r);
    ctx.lineTo(px(b), py(b) - 0.9 * r);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const fade = FADE_SECONDS * unit;
  const noLean = [0, 0];
  for (const i of model.order) {
    const since_ = t - since[i];
    // the new color shows at once; a short pop and a ring make the change visible
    const q = since_ >= 0 && since_ < fade ? since_ / fade : 1;
    const pop = 1 + 0.4 * (1 - q) * (1 - q);
    const shrug = cur[i] === 2 && sinceKind[i] <= BOTH_STOP && sinceKind[i] !== TELL;
    const squash = shrug && since_ < 2 * fade ? Math.sin((Math.PI * since_) / (2 * fade)) : 0;
    glyph(ctx, px(pos[i]), py(pos[i]), r * pop, STATE_COLORS[cur[i]], squash, lean.get(i) ?? noLean);
    if (since_ >= 0 && since_ < 1.4 * fade && prev[i] !== cur[i]) {
      const q = since_ / (1.4 * fade);
      ctx.strokeStyle = STATE_COLORS[cur[i]];
      ctx.globalAlpha = 1 - q;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px(pos[i]), py(pos[i]) - 0.9 * r, r * (1.2 + 1.8 * q), 0, 2 * Math.PI);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1;
    }
  }

  for (const k of shown) drawBubble(ctx, px, py, pos, ev, k, t, window_, r);
}

function drawBubble(ctx, px, py, pos, ev, k, t, window_, r) {
  const a = pos[ev.src[k]];
  const b = pos[ev.dst[k]];
  const q = Math.min(1, Math.max(0, 1 - (ev.t[k] - t) / window_));
  const x = px(a) + (px(b) - px(a)) * q;
  const y = py(a) + (py(b) - py(a)) * q - 0.9 * r - 1.2 * r;
  const tell = ev.kind[k] === TELL;
  const bw = 1.7 * r;
  const bh = 1.05 * r;
  ctx.fillStyle = "#fffdf8";
  ctx.strokeStyle = tell ? STATE_COLORS[1] : MUTED;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(x - bw, y - bh, 2 * bw, 2 * bh, bh);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = ctx.strokeStyle;
  for (const dx of [-0.7, 0, 0.7]) {
    ctx.beginPath();
    ctx.arc(x + dx * r, y, 0.2 * r, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.lineWidth = 1;
}

/** I, S, R of the run up to time t, the ODE dashed, the debunking moment dotted. */
export function drawCurves(ctx, w, h, model, t, cutAt) {
  const m = { l: 34, r: 10, t: 10, b: 24 };
  const tMax = model.tEnd * 1.02 || 1; // the ODE is clipped to the run's time span
  const x = (v) => m.l + (v / tMax) * (w - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (h - m.t - m.b);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.fillStyle = MUTED;
  ctx.strokeStyle = "rgba(60,50,40,0.12)";
  ctx.lineWidth = 1;
  for (const v of [0, 0.5, 1]) {
    ctx.beginPath();
    ctx.moveTo(m.l, y(v));
    ctx.lineTo(w - m.r, y(v));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${v * 100}%`, m.l - 5, y(v) + 4);
  }
  ctx.textAlign = "center";
  const step = tMax > 12 ? 5 : tMax > 6 ? 2 : 1;
  for (let v = 0; v <= tMax; v += step) ctx.fillText(String(v), x(v), h - 8);
  ctx.textAlign = "left";
  ctx.fillText("час", w - m.r - 22, h - 8);

  const names = [["i", 0], ["s", 1], ["r", 2]];
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.5;
  ctx.globalAlpha = 0.55;
  for (const [key, s] of names) {
    ctx.strokeStyle = STATE_COLORS[s];
    ctx.beginPath();
    model.ode.t.forEach((tt, j) => {
      if (tt > tMax) return;
      ctx[j === 0 ? "moveTo" : "lineTo"](x(tt), y(model.ode[key][j]));
    });
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);

  if (cutAt !== null) {
    ctx.strokeStyle = INK;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(x(cutAt), m.t);
    ctx.lineTo(x(cutAt), h - m.b);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = INK;
    ctx.textAlign = "left";
    ctx.fillText("дебанкінг", x(cutAt) + 4, m.t + 10);
  }

  const { t: ct, i, s, r } = model.counts;
  ctx.lineWidth = 2.2;
  for (const [arr, color] of [[i, 0], [s, 1], [r, 2]]) {
    ctx.strokeStyle = STATE_COLORS[color];
    ctx.beginPath();
    ctx.moveTo(x(0), y(arr[0]));
    for (let k = 1; k < ct.length && ct[k] <= t; k++) {
      ctx.lineTo(x(ct[k]), y(arr[k - 1]));
      ctx.lineTo(x(ct[k]), y(arr[k]));
    }
    ctx.lineTo(x(Math.min(t, tMax)), y(arr[lastIndex(ct, t)]));
    ctx.stroke();
  }
}

function lastIndex(sorted, t) {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (sorted[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Final counts replayed in JS must match what Python reported. */
export function selfCheck(model) {
  stateAt(model, Infinity);
  const heard = (model.cur.filter((s) => s === 2).length - model.n0[2]) / model.n;
  if (Math.abs(heard - model.run.r_inf) > 1e-9) {
    console.error("replay mismatch: JS", heard, "Python", model.run.r_inf);
    return false;
  }
  return true;
}
