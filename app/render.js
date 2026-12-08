// Pure drawing of the rumor on a network: little people, whispers, curves.
// Everything is a function of (model, t, clock), so scrubbing and replay need no state.

export const STATE_COLORS = ["#257de0", "#f47230", "#00b894"]; // heard never, tells, knows
export const TELL = 0;
export const BOTH_STOP = 2;
export const APPROACH_S = 0.9; // real seconds a teller walks over before the state changes
export const RETURN_S = 0.45; // real seconds a teller walks back after it
export const RING_S = 1.0; // real seconds the spreading ring lives
export const POP_S = 0.35; // real seconds of the pop after a change
const MAX_TALKS = 16; // more at once only makes mush
const INK = "#2b2620";
export const MUTED = "#7a7266";
export const SKIN = "#ffd9c4";

export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export const ease = (x) => {
  const v = clamp(x, 0, 1);
  return v * v * (3 - 2 * v);
};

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
    pos3: payload.positions3,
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
    xs: new Float64Array(n),
    ys: new Float64Array(n),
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
  let lastTime = 0;
  const move = (kind) => (node, to) => {
    prev[node] = cur[node];
    cur[node] = to;
    since[node] = lastTime;
    sinceKind[node] = kind;
  };
  let k = 0;
  for (; k < ev.t.length && ev.t[k] <= t; k++) {
    lastTime = ev.t[k];
    applyEvent(ev.kind[k], ev.src[k], ev.dst[k], move(ev.kind[k]));
  }
  return k;
}

/** Last index i with sorted[i] <= t (0 when none). */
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

/** Share of people who heard the rumor at time t (prebunked people did not hear it). */
export function heardAt(model, t) {
  return model.counts.r[lastIndex(model.counts.t, t)] - model.n0[2] / model.n;
}

/** One little person; o carries the head shift and the shrug squash. */
function glyph(ctx, x, y, r, color, o) {
  const bottom = y + 1.85 * r;
  const bodyH = 1.5 * r * (1 - 0.18 * o.squash);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x + o.headDx * 0.4, bottom, 1.35 * r, bodyH, 0, Math.PI, 2 * Math.PI);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.arc(x + o.headDx, y - 0.9 * r + o.headDy + o.squash * 0.25 * r, r, 0, 2 * Math.PI);
  ctx.fill();
}

function bubble(ctx, x, y, r, color, alpha) {
  const bw = 1.7 * r;
  const bh = 1.05 * r;
  ctx.globalAlpha = alpha;
  ctx.fillStyle = "#fffdf8";
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, 0.16 * r);
  ctx.beginPath();
  ctx.roundRect(x - bw, y - bh, 2 * bw, 2 * bh, bh);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  for (const dx of [-0.7, 0, 0.7]) {
    ctx.beginPath();
    ctx.arc(x + dx * r, y, 0.2 * r, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1;
}

/**
 * Draw the network at model time t. `unit` is model time per real second,
 * `view` {k, x, y} the camera, `clock` real seconds for idle motion (null: none).
 */
export function drawScene(ctx, w, h, model, t, unit, view, clock) {
  const { n, pos, edges, ev, cur, prev, since, sinceKind, xs, ys } = model;
  stateAt(model, t);
  const r0 = clamp(0.17 * Math.sqrt((w * h) / n), 3.5, 9);
  const r = r0 * view.k;
  const pad = 2.6 * r0 + 8;
  for (let i = 0; i < n; i++) {
    xs[i] = (pad + pos[i][0] * (w - 2 * pad)) * view.k + view.x;
    ys[i] = (pad + pos[i][1] * (h - 2 * pad)) * view.k + view.y;
  }
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(60,50,40,0.11)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [u, v] of edges) {
    ctx.moveTo(xs[u], ys[u]);
    ctx.lineTo(xs[v], ys[v]);
  }
  ctx.stroke();

  const talks = activeTalks(model, t, unit, xs, ys, r);
  const walkers = new Map(); // teller -> {dx, dy}
  const tilts = new Map(); // listener -> sideways head shift
  for (const talk of talks) {
    const best = walkers.get(talk.src);
    if (!best || talk.f > best.f) walkers.set(talk.src, talk);
    tilts.set(talk.dst, { dx: -talk.ux * 0.55 * r * talk.f, f: talk.f });
  }

  for (const talk of talks) {
    ctx.strokeStyle = talk.tell ? "rgba(244,114,48,0.5)" : "rgba(122,114,102,0.4)";
    ctx.globalAlpha = talk.f;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xs[talk.src] + talk.dx, ys[talk.src] + talk.dy - 0.9 * r);
    ctx.lineTo(xs[talk.dst], ys[talk.dst] - 0.9 * r);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  const sway = clock !== null;
  const margin = 4 * r;
  const drawPerson = (i) => {
    const walk = walkers.get(i);
    const tilt = tilts.get(i);
    const since_ = t - since[i];
    const q = since_ >= 0 && since_ < POP_S * unit ? since_ / (POP_S * unit) : 1;
    const shrug = cur[i] === 2 && sinceKind[i] <= BOTH_STOP && sinceKind[i] !== TELL;
    const squash = shrug && since_ >= 0 && since_ < 2 * POP_S * unit
      ? Math.sin((Math.PI * since_) / (2 * POP_S * unit))
      : 0;
    const bob = sway ? Math.sin(clock * 1.7 + i * 1.9) * 0.07 * r : 0;
    const drift = sway ? Math.sin(clock * 1.1 + i * 2.3) * 0.05 * r : 0;
    const x = xs[i] + drift + (walk ? walk.dx : 0);
    const y = ys[i] + bob + (walk ? walk.dy : 0);
    if (x < -margin || y < -margin || x > w + margin || y > h + margin) return;
    const pop = 1 + 0.4 * (1 - q) * (1 - q);
    glyph(ctx, x, y, r * pop, STATE_COLORS[cur[i]], {
      squash,
      headDx: tilt ? tilt.dx : 0,
      headDy: 0,
    });
    if (since_ >= 0 && since_ < RING_S * unit && prev[i] !== cur[i]) {
      const p = since_ / (RING_S * unit);
      ctx.strokeStyle = STATE_COLORS[cur[i]];
      ctx.globalAlpha = 0.6 * (1 - p);
      ctx.lineWidth = Math.max(1.5, 0.25 * r);
      ctx.beginPath();
      ctx.arc(x, y - 0.9 * r, r * (1.2 + 3.4 * ease(p)), 0, 2 * Math.PI);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1;
    }
  };
  for (const i of model.order) if (!walkers.has(i)) drawPerson(i);
  for (const i of model.order) if (walkers.has(i)) drawPerson(i);

  for (const talk of talks) drawWhisper(ctx, talk, xs, ys, r, tilts, clock ?? 0);
}

/**
 * Talks that are happening now, with how far each teller has walked over:
 * f goes 0 -> 1 while approaching and back to 0 while returning.
 */
export function talkPhases(model, t, unit) {
  const { ev } = model;
  const before = APPROACH_S * unit;
  const after = RETURN_S * unit;
  const total = before + after;
  const share = APPROACH_S / (APPROACH_S + RETURN_S);
  const found = [];
  let k = lastIndex(ev.t, t - after);
  if (ev.t[k] < t - after) k += 1;
  for (; k < ev.t.length && ev.t[k] - before <= t; k++) {
    if (ev.kind[k] > BOTH_STOP) continue;
    const phase = (t - (ev.t[k] - before)) / total;
    const f = phase < share ? ease(phase / share) : ease((1 - phase) / (1 - share));
    found.push({
      src: ev.src[k], dst: ev.dst[k], f, phase, tell: ev.kind[k] === TELL,
      gap: Math.abs(ev.t[k] - t),
    });
  }
  return found.sort((a, b) => a.gap - b.gap).slice(0, MAX_TALKS);
}

/** Talks with screen geometry: unit vector to the listener and the walk offset. */
function activeTalks(model, t, unit, xs, ys, r) {
  return talkPhases(model, t, unit).map((talk) => {
    const vx = xs[talk.dst] - xs[talk.src];
    const vy = ys[talk.dst] - ys[talk.src];
    const dist = Math.hypot(vx, vy) || 1;
    const stop = Math.max(0, dist - 2.8 * r);
    return {
      ...talk,
      ux: vx / dist, uy: vy / dist,
      dx: (vx / dist) * stop * talk.f, dy: (vy / dist) * stop * talk.f,
    };
  });
}

/** Cupped hand, sound arcs, bubble over the teller, glowing ear on the listener. */
function drawWhisper(ctx, talk, xs, ys, r, tilts, clock) {
  const { src, dst, f, ux, uy, tell } = talk;
  const color = tell ? STATE_COLORS[1] : MUTED;
  const hx = xs[src] + talk.dx;
  const hy = ys[src] + talk.dy - 0.9 * r;
  if (f > 0.55) {
    const strength = (f - 0.55) / 0.45;
    ctx.fillStyle = SKIN;
    ctx.beginPath();
    ctx.arc(hx + ux * r * 0.95, hy + uy * r * 0.95 + 0.35 * r, 0.33 * r, 0, 2 * Math.PI);
    ctx.fill();
    const angle = Math.atan2(uy, ux);
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.2, 0.17 * r);
    for (let j = 0; j < 3; j++) {
      const wave = (clock * 2.4 + j / 3) % 1;
      ctx.globalAlpha = strength * (1 - wave) * 0.9;
      ctx.beginPath();
      ctx.arc(hx + ux * r * 1.1, hy + uy * r * 1.1, r * (0.45 + 1.0 * wave), angle - 0.75, angle + 0.75);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
  }
  const tilt = tilts.get(dst);
  const lx = xs[dst] + (tilt ? tilt.dx : 0);
  const ly = ys[dst] - 0.9 * r;
  const ex = lx - ux * r * 0.98;
  const ey = ly - uy * r * 0.98;
  ctx.fillStyle = SKIN;
  ctx.beginPath();
  ctx.arc(ex, ey, 0.26 * r, 0, 2 * Math.PI);
  ctx.fill();
  if (f > 0.6) {
    const pulse = 0.5 + 0.5 * Math.sin(clock * 9);
    ctx.strokeStyle = STATE_COLORS[1];
    ctx.globalAlpha = 0.7 * (f - 0.6) / 0.4;
    ctx.lineWidth = Math.max(1, 0.15 * r);
    ctx.beginPath();
    ctx.arc(ex, ey, r * (0.45 + 0.25 * pulse), 0, 2 * Math.PI);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
  }
  if (f > 0.3) bubble(ctx, hx, hy - 2.1 * r, r, color, clamp((f - 0.3) / 0.4, 0, 1));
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

  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.5;
  ctx.globalAlpha = 0.55;
  for (const [key, s] of [["i", 0], ["s", 1], ["r", 2]]) {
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
