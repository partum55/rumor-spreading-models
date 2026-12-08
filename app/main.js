import { drawCurves, drawScene, heardAt, prepare, selfCheck } from "./render.js";

const PLAY_SECONDS = 18; // a whole run lasts this long at speed x1

// ---------- worker bridge ----------
const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
const loading = document.getElementById("loading");
const loadingText = document.getElementById("loading-text");
let latestId = 0;
const waiting = new Map();

worker.onmessage = ({ data }) => {
  if (data.type === "progress") loadingText.textContent = data.text;
  else if (data.type === "ready") loading.hidden = true;
  else if (data.type === "fatal") showFatal(data.error);
  else {
    const job = waiting.get(data.id);
    waiting.delete(data.id);
    if (!job) return;
    if (data.id !== latestId) job.resolve(null); // a newer request replaced this one
    else if (data.ok) job.resolve(data.payloads);
    else job.reject(new Error(data.error));
  }
};
worker.onerror = (event) => showFatal(event.message);

function showFatal(text) {
  const reason = text || "не вдалося завантажити файли з мережі";
  loadingText.textContent = `Не вдалося запустити Python (${reason}). Перевірте інтернет і спробуйте ще раз.`;
  const retry = document.getElementById("retry");
  retry.hidden = false;
  retry.onclick = () => location.reload();
  document.querySelector(".whisper").hidden = true;
}

/** Send one batch of scenarios; resolves to null if a newer batch was sent meanwhile. */
function requestRuns(jobs) {
  const id = ++latestId;
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, jobs });
  });
}

// ---------- configuration ----------
const DEFAULTS = {
  graph: "ba", n: 200, model: "MT", rho: 3, delta: 0, p: 0, k: 1, seed: 1,
  cut: false, tc: 1.5, af: 4, compare: false,
};

const PRESETS = [
  {
    name: "Банківська паніка",
    note: "SVB, 2023: чутка ходила в приватних чатах, соцмережа стала гучномовцем.",
    cfg: { graph: "ba", n: 200, rho: 3, seed: 3 },
  },
  {
    name: "Фейк у соцмережі",
    note: "Примітка з поясненням з'являється надто пізно, коли найвірусніша фаза минула.",
    cfg: { graph: "ba", n: 250, rho: 3, delta: 0.2, cut: true, tc: 2, af: 4, seed: 2 },
  },
  {
    name: "Плітка в групі",
    note: "Тісна компанія: чутка йде від сусіда до сусіда. Спробуйте ρ = 1: формула обіцяє 80%, а тут чутка майже гасне.",
    cfg: { graph: "ws", n: 150, rho: 2, seed: 1 },
  },
  {
    name: "Ціна запізнення",
    note: "Та сама чутка двічі: без втручання і з дебанкінгом. Рано чи пізно?",
    cfg: { graph: "ba", n: 200, rho: 3, cut: true, tc: 1.5, af: 4, compare: true, seed: 3 },
  },
];

const SLIDERS = [
  { key: "rho", label: "ρ: наскільки охоче розповідають", min: 0.2, max: 8, step: 0.1, fmt: (v) => num(v, 1) },
  { key: "delta", label: "δ/α: забування без розмови", min: 0, max: 1, step: 0.05, fmt: (v) => num(v, 2) },
  { key: "p", label: "p: частка, що не повірить із самого початку", min: 0, max: 0.9, step: 0.01, fmt: pct },
  { key: "k", label: "Скільки людей знає спочатку", min: 1, max: 10, step: 1, fmt: (v) => String(v) },
  { key: "n", label: "Людей у мережі", min: 50, max: 300, step: 10, fmt: (v) => String(v) },
];

function num(v, digits) {
  return Number(v).toFixed(digits).replace(".", ",");
}
function pct(v) {
  return `${Math.round(v * 100)}%`;
}

let cfg = { ...DEFAULTS, ...PRESETS[0].cfg };
let activePreset = 0;

// ---------- controls ----------
const controlsEl = document.getElementById("controls");
const inputs = {};

function field(labelHtml, control) {
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.innerHTML = labelHtml;
  wrap.append(control);
  return wrap;
}

function buildControls() {
  const select = (key, options) => {
    const el = document.createElement("select");
    el.innerHTML = options.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    el.onchange = () => change(key, el.value);
    inputs[key] = el;
    return el;
  };
  controlsEl.append(
    field("<label>Мережа знайомств</label>", select("graph", [
      ["ba", "З хабами (Барабаші–Альберт)"],
      ["ws", "Тісна група (малий світ)"],
      ["er", "Випадкова (Ердеш–Реньї)"],
    ])),
    field("<label>Правило розмови</label>", select("model", [
      ["MT", "Макі–Томпсон"],
      ["DK", "Дейлі–Кендалл"],
    ])),
  );
  for (const s of SLIDERS) {
    const el = document.createElement("input");
    Object.assign(el, { type: "range", min: s.min, max: s.max, step: s.step });
    el.oninput = () => change(s.key, Number(el.value));
    inputs[s.key] = el;
    const wrap = field(`<label>${s.label}<output id="out-${s.key}"></output></label>`, el);
    controlsEl.append(wrap);
  }
  controlsEl.append(Object.assign(document.createElement("div"), { className: "rule" }));
  controlsEl.append(checkbox("cut", "Втручання: дебанкінг підвищує α"));
  const row = document.createElement("div");
  row.className = "row";
  row.append(slider("tc", "t_c: коли", 0, 8, 0.1, (v) => num(v, 1)), slider("af", "підняти α у", 1.5, 8, 0.5, (v) => `×${num(v, 1)}`));
  controlsEl.append(row);
  controlsEl.append(checkbox("compare", "Показати поруч без втручання"));
  const seed = document.createElement("input");
  Object.assign(seed, { type: "number", min: 0, step: 1 });
  seed.oninput = () => change("seed", Math.max(0, Math.floor(Number(seed.value) || 0)));
  inputs.seed = seed;
  const dice = document.createElement("button");
  dice.className = "icon-btn";
  dice.setAttribute("aria-label", "Інший випадковий запуск");
  dice.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1"/><circle cx="15.5" cy="15.5" r="1"/><circle cx="15.5" cy="8.5" r="1"/><circle cx="8.5" cy="15.5" r="1"/></svg>';
  dice.onclick = () => change("seed", Math.floor(Math.random() * 10000));
  const seedRow = document.createElement("div");
  seedRow.className = "seed-row";
  seedRow.append(field("<label>Номер запуску (seed)</label>", seed), dice);
  controlsEl.append(seedRow);
}

function slider(key, label, min, max, step, fmt) {
  const el = document.createElement("input");
  Object.assign(el, { type: "range", min, max, step });
  el.oninput = () => change(key, Number(el.value));
  inputs[key] = el;
  SLIDERS.push({ key, fmt });
  return field(`<label>${label}<output id="out-${key}"></output></label>`, el);
}

function checkbox(key, text) {
  const label = document.createElement("label");
  label.className = "check";
  const el = document.createElement("input");
  el.type = "checkbox";
  el.onchange = () => change(key, el.checked);
  inputs[key] = el;
  label.append(el, text);
  return label;
}

function syncControls() {
  for (const [key, el] of Object.entries(inputs)) {
    if (el.type === "checkbox") el.checked = Boolean(cfg[key]);
    else el.value = cfg[key];
  }
  for (const s of SLIDERS) {
    const out = document.getElementById(`out-${s.key}`);
    if (out) out.textContent = s.fmt(cfg[s.key]);
  }
  inputs.cut.disabled = cfg.compare;
  if (cfg.compare) inputs.cut.checked = true;
  document.querySelectorAll(".preset").forEach((el, i) => el.setAttribute("aria-pressed", String(i === activePreset)));
}

function change(key, value) {
  cfg = { ...cfg, [key]: value };
  activePreset = -1;
  syncControls();
  schedule();
}

function buildPresets() {
  const host = document.getElementById("presets");
  PRESETS.forEach((preset, i) => {
    const btn = document.createElement("button");
    btn.className = "preset";
    btn.innerHTML = `<b>${preset.name}</b><span>${preset.note}</span>`;
    btn.onclick = () => {
      cfg = { ...DEFAULTS, ...preset.cfg };
      activePreset = i;
      syncControls();
      schedule(0);
    };
    host.append(btn);
  });
}

// ---------- running scenarios ----------
let timer = null;
function schedule(delay = 300) {
  clearTimeout(timer);
  timer = setTimeout(run, delay);
}

function jobsFromConfig() {
  const base = {
    model: cfg.model, rho: cfg.rho, delta_ratio: cfg.delta, p: cfg.p, n_people: cfg.n,
    graph_kind: cfg.graph, k: cfg.k, seed: cfg.seed, t_c: null, alpha_factor: 1,
  };
  const cut = { ...base, t_c: cfg.tc, alpha_factor: cfg.af };
  if (cfg.compare) return { jobs: [base, cut], titles: ["Без втручання", `Дебанкінг у t = ${num(cfg.tc, 1)}`] };
  if (cfg.cut) return { jobs: [cut], titles: [`Дебанкінг у t = ${num(cfg.tc, 1)}`] };
  return { jobs: [base], titles: ["Чутка без втручання"] };
}

const errorEl = document.getElementById("error");
let stages = [];

/** Python's ValueError texts are English; say the common ones in Ukrainian. */
function explain(message) {
  if (message.includes("k + p * n_people")) {
    return "Так не вийде: разом ті, хто знає чутку, і ті, хто не повірить із самого початку, не вміщаються в мережу. Зменште p або кількість перших поширювачів.";
  }
  if (message.includes("non-isolated")) {
    return "Так не вийде: у цій мережі замало людей, які мають сусідів. Збільште кількість людей або зменште кількість перших поширювачів.";
  }
  return `Так не вийде: ${message.replace(/^ValueError: /, "")}`;
}

async function run() {
  const { jobs, titles } = jobsFromConfig();
  let payloads;
  try {
    payloads = await requestRuns(jobs);
  } catch (error) {
    errorEl.textContent = explain(error.message);
    errorEl.hidden = false;
    return;
  }
  if (!payloads) return;
  errorEl.hidden = true;
  for (const old of stages) old.scene3d?.dispose();
  stages = payloads.map((payload, i) => {
    const model = prepare(payload);
    if (!selfCheck(model)) errorEl.hidden = false;
    return { model, title: titles[i], cutAt: jobs[i].t_c };
  });
  Object.assign(view, { k: 1, x: 0, y: 0 });
  buildStages();
  await applyMode();
  renderTheory();
  restart(true);
}

// ---------- stages and drawing ----------
const stagesEl = document.getElementById("stages");

function buildStages() {
  stagesEl.replaceChildren();
  for (const stage of stages) {
    const section = document.createElement("section");
    section.className = "stage";
    section.innerHTML = `<header><h2>${stage.title}</h2><span class="stat"></span></header>
      <canvas class="scene"></canvas><canvas class="scene3d" hidden></canvas>
      <canvas class="curves"></canvas>`;
    stage.stat = section.querySelector(".stat");
    stage.scene = section.querySelector(".scene");
    stage.canvas3d = section.querySelector(".scene3d");
    stage.curves = section.querySelector(".curves");
    attachCamera(stage.scene);
    stagesEl.append(section);
  }
}

// ---------- 2D / 3D ----------
let mode3d = false;
let module3d = null;
const hintEl = document.getElementById("hint");
const HINT_2D = "Колесо миші наближає, перетягування рухає камеру, подвійний клік повертає. Кільця розходяться від тих, хто щойно дізнався.";
const HINT_3D = "Перетягніть, щоб обертати сцену, колесо наближає, права кнопка зсуває. Помаранчеві крапки між людьми це шепіт.";

/** Show the canvases of the current mode; the 3D scenes are built on first use. */
async function applyMode() {
  if (mode3d && !module3d) {
    try {
      module3d = await import("./render3d.js");
    } catch (error) {
      return fallbackTo2D(`Не вдалося завантажити 3D (${error.message}). Спробуйте ще раз із інтернетом.`);
    }
  }
  for (const stage of stages) {
    if (mode3d && !stage.scene3d) {
      try {
        stage.scene3d = new module3d.Scene3D(stage.canvas3d, stage.model, { autoRotate: !reduceMotion });
      } catch (error) {
        return fallbackTo2D(`Цей браузер не дає запустити 3D (${error.message}).`);
      }
    }
    stage.scene.hidden = mode3d;
    stage.canvas3d.hidden = !mode3d;
  }
  document.getElementById("view2d").setAttribute("aria-pressed", String(!mode3d));
  document.getElementById("view3d").setAttribute("aria-pressed", String(mode3d));
  hintEl.textContent = mode3d ? HINT_3D : HINT_2D;
}

function fallbackTo2D(message) {
  mode3d = false;
  errorEl.textContent = message;
  errorEl.hidden = false;
  return applyMode();
}

document.getElementById("view2d").onclick = () => {
  mode3d = false;
  applyMode();
};
document.getElementById("view3d").onclick = () => {
  mode3d = true;
  errorEl.hidden = true;
  applyMode();
};

function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, h];
}

// ---------- playback ----------
const play = { t: 0, playing: false, mul: 1, end: 1 };
const playBtn = document.getElementById("play");
const scrub = document.getElementById("scrub");
const clock = document.getElementById("clock");
const ICON_PLAY = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M7 4.5v15l12-7.5z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><rect x="6" y="4.5" width="4.5" height="15" rx="1"/><rect x="13.5" y="4.5" width="4.5" height="15" rx="1"/></svg>';
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function restart(autoplay) {
  play.end = Math.max(...stages.map((s) => s.model.tEnd)) * 1.02 || 1;
  play.t = 0;
  play.playing = autoplay && !reduceMotion;
  if (reduceMotion) play.t = play.end; // show the final picture, let the user scrub
  draw();
}

function unit() {
  return (play.end / PLAY_SECONDS) * play.mul;
}

function draw() {
  playBtn.innerHTML = play.playing ? ICON_PAUSE : ICON_PLAY;
  scrub.value = Math.round((play.t / play.end) * 1000);
  clock.textContent = `t = ${num(play.t, 1)}`;
  for (const stage of stages) {
    if (mode3d && stage.scene3d) {
      const c = stage.canvas3d;
      stage.scene3d.draw(c.clientWidth, c.clientHeight, play.t, unit(), reduceMotion ? null : seconds);
    } else {
      const [sctx, sw, sh] = fit(stage.scene);
      drawScene(sctx, sw, sh, stage.model, play.t, unit(), view, reduceMotion ? null : seconds);
    }
    const [cctx, cw, ch] = fit(stage.curves);
    drawCurves(cctx, cw, ch, stage.model, play.t, stage.cutAt);
    const heard = heardAt(stage.model, play.t);
    const done = play.t >= stage.model.tEnd;
    const text = `${done ? "дізналось" : "дізнались зараз"}: <b>${pct(heard)}</b>`;
    if (stage.statText !== text) stage.stat.innerHTML = stage.statText = text;
  }
}

// ---------- camera: wheel zooms, drag pans, double click resets ----------
const view = { k: 1, x: 0, y: 0 };
let seconds = 0; // real time for idle sway

function clampView(canvas) {
  view.k = Math.min(6, Math.max(1, view.k));
  // keep the picture covering the canvas
  view.x = Math.min(0, Math.max(canvas.clientWidth * (1 - view.k), view.x));
  view.y = Math.min(0, Math.max(canvas.clientHeight * (1 - view.k), view.y));
}

function attachCamera(canvas) {
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    const next = Math.min(6, Math.max(1, view.k * Math.exp(-event.deltaY * 0.0015)));
    view.x = mx - ((mx - view.x) * next) / view.k;
    view.y = my - ((my - view.y) * next) / view.k;
    view.k = next;
    clampView(canvas);
  }, { passive: false });
  let drag = null;
  canvas.addEventListener("pointerdown", (event) => {
    drag = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    view.x = drag.vx + event.clientX - drag.x;
    view.y = drag.vy + event.clientY - drag.y;
    clampView(canvas);
  });
  canvas.addEventListener("pointerup", () => (drag = null));
  canvas.addEventListener("dblclick", () => Object.assign(view, { k: 1, x: 0, y: 0 }));
}

let last = performance.now();
function frame(now) {
  const dt = (now - last) / 1000;
  last = now;
  seconds = now / 1000;
  if (play.playing) {
    play.t = Math.min(play.end, play.t + dt * unit());
    if (play.t >= play.end) play.playing = false;
  }
  if (stages.length) draw(); // every frame: people sway and the camera moves even when paused
  requestAnimationFrame(frame);
}

playBtn.onclick = () => {
  if (play.t >= play.end) play.t = 0;
  play.playing = !play.playing;
  draw();
};
document.getElementById("restart").onclick = () => restart(true);
scrub.oninput = () => {
  play.playing = false;
  play.t = (Number(scrub.value) / 1000) * play.end;
  draw();
};
document.getElementById("speed").onchange = (event) => {
  play.mul = Number(event.target.value);
};
window.addEventListener("resize", () => stages.length && draw());
window.addEventListener("keydown", (event) => {
  if (event.code === "Space" && event.target === document.body) {
    event.preventDefault();
    playBtn.click();
  }
});

// ---------- theory panel ----------
function renderTheory() {
  const [main, cut] = [stages[0].model, stages[1]?.model];
  const withCut = cfg.compare ? cut : cfg.cut ? main : null;
  const rows = [
    ["Дізнається за формулою", pct(main.theory.r_inf)],
    ["У цьому запуску", pct(main.run.r_inf)],
  ];
  if (withCut) {
    rows[1] = ["У запуску без втручання", pct(main.run.r_inf)];
    rows.push(["За рівняннями з дебанкінгом", pct(withCut.theory.r_inf_ode)]);
    rows.push(["У запуску з дебанкінгом", pct(withCut.run.r_inf)]);
  }
  rows.push(["Пік поширювачів: формула", pct(main.theory.s_max)], ["Пік поширювачів: запуск", pct(main.run.s_max)]);
  const stopped = cfg.p >= main.theory.p_star && main.theory.p_star > 0;
  const badge = stopped
    ? '<span class="badge">Чутка не розгориться: p вище порогу</span>'
    : "";
  document.getElementById("theory-body").innerHTML =
    rows.map(([a, b]) => `<div class="theory-row"><span>${a}</span><b>${b}</b></div>`).join("") +
    `<div class="theory-row"><span>Поріг prebunking p*</span><b>${pct(main.theory.p_star)}</b></div>${badge}` +
    '<p class="note">Формула вважає, що кожен може зустріти кожного. У мережі знайомств люди зустрічають лише сусідів, тому результат відрізняється.</p>';
}

// ---------- start ----------
buildControls();
buildPresets();
syncControls();
requestAnimationFrame(frame);
run();
