import { clamp, drawCurves, drawScene, heardAt, prepare, selfCheck } from "./render.js";
import { belief, crowd, dice, dimension, forget, presetArt, refute, voice } from "./art.js";
import { radioGroup, switchRow } from "./ui.js";

const PLAY_SECONDS = 18; // a whole run lasts this long at speed x1
const $ = (id) => document.getElementById(id);

// ---------- three pages: loading -> choose -> run ----------
const views = { loading: $("view-loading"), setup: $("view-setup"), run: $("view-run"), play: $("view-play") };
let current = "loading";
let playground = null; // playground.js, loaded on first visit

function show(name) {
  if (current === "run" && name !== "run") play.playing = false;
  if (current === "play" && name !== "play") playground?.close();
  current = name;
  document.body.dataset.view = name;
  for (const [key, el] of Object.entries(views)) {
    el.hidden = key !== name;
    el.classList.remove("enter");
  }
  void views[name].offsetWidth; // restart the entrance animation
  views[name].classList.add("enter");
  window.scrollTo(0, 0);
}
document.body.dataset.view = "loading";

// ---------- loading: worker bridge and progress bar ----------
const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
let latestId = 0;
const waiting = new Map();
let shown = 0; // percent the bar shows
let cap = 0; // where the current step ends; the bar creeps toward it between messages

function paintProgress() {
  $("progress-bar").style.width = `${shown}%`;
  $("progress-pct").textContent = `${Math.floor(shown)}%`;
  $("progress").setAttribute("aria-valuenow", String(Math.floor(shown)));
}

const creep = setInterval(() => {
  if (shown < cap - 1) {
    shown += (cap - shown) * 0.04;
    paintProgress();
  }
}, 150);

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    $("loading-text").textContent = data.text;
    shown = Math.max(shown, data.pct);
    cap = data.next;
    paintProgress();
  } else if (data.type === "ready") {
    clearInterval(creep);
    shown = 100;
    paintProgress();
    setTimeout(() => show("setup"), 300);
  } else if (data.type === "fatal") {
    showFatal(data.error);
  } else {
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
  clearInterval(creep);
  const reason = text || "не вдалося завантажити файли з мережі";
  $("loading-text").textContent = `Не вдалося запустити Python (${reason}). Перевірте інтернет і спробуйте ще раз.`;
  $("retry").hidden = false;
  $("retry").onclick = () => location.reload();
  document.querySelector(".boot-logo").style.animation = "none";
  $("progress").hidden = true;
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
const GRAPH_NAMES = { ba: "З хабами", ws: "Тісна група", er: "Випадкова" };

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
let mode3d = true; // 3D is the default view; the choice page has the toggle

// ---------- choose page: the parameter form ----------
const controlsEl = $("controls");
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
    controlsEl.append(field(`<label>${s.label}<output id="out-${s.key}"></output></label>`, el));
  }
  controlsEl.append(checkbox("cut", "Втручання: дебанкінг підвищує α"));
  controlsEl.append(
    slider("tc", "t_c: коли", 0, 8, 0.1, (v) => num(v, 1)),
    slider("af", "підняти α у", 1.5, 8, 0.5, (v) => `×${num(v, 1)}`),
  );
  controlsEl.append(checkbox("compare", "Показати поруч без втручання"));
  const seed = document.createElement("input");
  Object.assign(seed, { type: "number", min: 0, step: 1 });
  seed.oninput = () => change("seed", Math.max(0, Math.floor(Number(seed.value) || 0)));
  inputs.seed = seed;
  controlsEl.append(field("<label>Номер запуску (seed)</label>", seed));
}

// ---------- choose page: plain questions with a few answers each ----------
const MINI = {
  // nodes [x, y, hot?], edges as index pairs: tiny pictures of the three kinds of networks
  ba: {
    nodes: [[60, 32, 1], [60, 8], [88, 18], [96, 44], [60, 56], [30, 46], [22, 20], [100, 12, 1], [114, 26], [112, 4]],
    edges: [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [2, 7], [7, 8], [7, 9]],
  },
  ws: {
    nodes: Array.from({ length: 10 }, (_, i) => [60 + 26 * Math.cos((i / 10) * 2 * Math.PI) * 1.5, 32 + 24 * Math.sin((i / 10) * 2 * Math.PI), i === 0 ? 1 : 0]),
    edges: [...Array.from({ length: 10 }, (_, i) => [i, (i + 1) % 10]), [0, 5], [2, 7]],
  },
  er: {
    nodes: [[16, 14], [48, 8, 1], [82, 16], [112, 10], [28, 44], [60, 34], [96, 46], [114, 36], [70, 58]],
    edges: [[0, 1], [1, 2], [2, 3], [0, 4], [1, 5], [5, 6], [2, 6], [3, 7], [5, 8], [4, 8]],
  },
};

function miniNet(kind) {
  const { nodes, edges } = MINI[kind];
  const lines = edges.map(([a, b]) => `<line x1="${nodes[a][0]}" y1="${nodes[a][1]}" x2="${nodes[b][0]}" y2="${nodes[b][1]}"/>`);
  const dots = nodes.map(([x, y, hot], i) => `<circle class="n${hot ? " hot" : ""}" cx="${x}" cy="${y}" r="4.2" style="--d:${(i % 4) * 0.5}s"/>`);
  return `<svg class="mini" viewBox="0 0 128 64" aria-hidden="true">${lines.join("")}${dots.join("")}</svg>`;
}

const NETWORKS = [
  { key: "ba", name: "З хабами", sub: "Кілька «зірок», яких чує багато людей" },
  { key: "ws", name: "Тісна компанія", sub: "Усі знають найближчих сусідів" },
  { key: "er", name: "Випадкові знайомства", sub: "Хто кого знає, вийшло навмання" },
];

// each answer sets some parameters; an answer is highlighted when cfg already has them
const QUESTIONS = [
  {
    title: "Скільки людей?",
    why: "Більше людей, довше розходиться.",
    answers: [
      { label: "100 людей", hint: "невелика компанія", art: crowd(100), set: { n: 100 } },
      { label: "200 людей", hint: "звичайна мережа", art: crowd(200), set: { n: 200 } },
      { label: "300 людей", hint: "велика, розходиться довше", art: crowd(300), set: { n: 300 } },
    ],
  },
  {
    title: "Наскільки охоче розповідають?",
    why: "Чим охочіше, тим більше людей дізнається.",
    answers: [
      { label: "Неохоче", hint: "ледве згадують", art: voice(1), set: { rho: 1 } },
      { label: "Звичайно", hint: "розкажуть, якщо зайшла мова", art: voice(2), set: { rho: 2 } },
      { label: "Охоче", hint: "переказують усім підряд", art: voice(3), set: { rho: 3 } },
      { label: "Дуже охоче", hint: "не можуть змовчати", art: voice(4), set: { rho: 5 } },
    ],
  },
  {
    title: "Чи забувають чутку самі?",
    why: "Люди можуть втратити інтерес, навіть нікого не зустрівши.",
    answers: [
      { label: "Ні", hint: "самі інтерес не втрачають", art: forget(0), set: { delta: 0 } },
      { label: "Іноді", hint: "інколи втрачають інтерес", art: forget(1), set: { delta: 0.2 } },
      { label: "Часто", hint: "інтерес швидко згасає", art: forget(2), set: { delta: 0.5 } },
    ],
  },
  {
    title: "Чи всі вірять?",
    why: "Хто вже знає, що це неправда, чутку не поширить.",
    answers: [
      { label: "Усі вірять", hint: "чутка йде без перешкод", art: belief(0), set: { p: 0 } },
      { label: "Кожен п'ятий не вірить", hint: "частина людей мовчить", art: belief(2), set: { p: 0.2 } },
      { label: "Половина не вірить", hint: "чутка гасне швидше", art: belief(5), set: { p: 0.5 } },
    ],
  },
  {
    title: "Чи втручаємось?",
    why: "Спростування змушує людей швидше втрачати інтерес.",
    answers: [
      { label: "Ні", hint: "ніхто не спростовує", art: refute("none"), set: { cut: false, compare: false } },
      { label: "Спростуємо вчасно", hint: "до піку чутки", art: refute("early"), set: { cut: true, tc: 1.5, af: 4 } },
      { label: "Спростуємо запізно", hint: "коли її вже знають", art: refute("late"), set: { cut: true, tc: 4, af: 4 } },
    ],
  },
];

const matches = (set) => Object.entries(set).every(([key, value]) => cfg[key] === value);
const syncers = []; // repaint every form control after cfg changed

function group(title, why) {
  const el = document.createElement("div");
  el.className = "group";
  el.innerHTML = `<h3>${title}</h3><p class="why">${why}</p>`;
  return el;
}

/** The guided form: which question goes on which step page. */
const STEPS = [
  { title: "Люди", questions: [0] },
  { title: "Чутка", questions: [1, 2] },
  { title: "Віра і спростування", questions: [3, 4] },
  { title: "Запуск", questions: [] },
];

// each question has its own tint, the same ones as the doors on the home page
const BLUE_TONE = { tone: "#257de0", soft: "#e6f0fd" };
const ORANGE_TONE = { tone: "#f47230", soft: "#fff0e6" };
const GREEN_TONE = { tone: "#00b894", soft: "#e2f6f0" };
const TONES = {
  network: GREEN_TONE, view: { tone: "#2b2620", soft: "#f1ece0" },
  0: BLUE_TONE, 1: ORANGE_TONE, 2: ORANGE_TONE, 3: GREEN_TONE, 4: BLUE_TONE,
};

function buildBuilder() {
  const hosts = STEPS.map((_, i) => document.querySelector(`#wp-${i} .builder-body`));

  const nets = group("Як вони знайомі?", "Тут видно, як влаштовані знайомства: кому хто розповідає.");
  const tiles = document.createElement("div");
  nets.append(tiles);
  syncers.push(radioGroup(tiles, NETWORKS.map((net) => ({
    label: net.name, hint: net.sub, art: miniNet(net.key), ...TONES.network, value: net.key,
  })), { variant: "art", label: "Мережа знайомств", isOn: (key) => cfg.graph === key, onPick: (key) => change("graph", key) }).sync);
  hosts[0].append(nets);

  STEPS.forEach((step, stepIndex) => {
    for (const q of step.questions) {
      const question = QUESTIONS[q];
      const box = group(question.title, question.why);
      const row = document.createElement("div");
      box.append(row);
      syncers.push(radioGroup(row, question.answers.map((a) => ({ label: a.label, hint: a.hint, art: a.art, ...TONES[q], value: a })), {
        variant: "art", label: question.title, isOn: (a) => matches(a.set), onPick: (a) => patch(a.set),
      }).sync);
      if (question === QUESTIONS[4]) {
        const compare = document.createElement("div");
        compare.className = "switches";
        box.append(compare);
        syncers.push(switchRow(compare, {
          label: "Показати поруч без втручання", hint: "два екрани: з дебанкінгом і без нього",
          get: () => cfg.compare, set: (on) => change("compare", on), disabled: () => !cfg.cut && !cfg.compare,
        }).sync);
      }
      hosts[stepIndex].append(box);
    }
  });

  const view = document.createElement("div");
  $("view-choice").replaceWith(view);
  syncers.push(radioGroup(view, [
    { label: "3D", hint: "люди ходять по землі", art: dimension(true), ...TONES.view, value: true },
    { label: "2D", hint: "плоска схема", art: dimension(false), ...TONES.view, value: false },
  ], { variant: "art", label: "Вигляд сцени", isOn: (v) => v === mode3d, onPick: (v) => { mode3d = v; } }).sync);
  $("dice-icon").innerHTML = dice();
}

// ---------- the guided form: a few short steps with a progress bar ----------
const pages = STEPS.map((_, i) => $(`wp-${i}`));
let step = 0;

function showStep(i) {
  step = clamp(i, 0, STEPS.length - 1);
  const last = step === STEPS.length - 1;
  pages.forEach((page, k) => {
    page.hidden = k !== step;
    page.classList.remove("enter");
  });
  void pages[step].offsetWidth;
  pages[step].classList.add("enter");
  $("wiz-title").textContent = STEPS[step].title;
  $("wiz-count").textContent = `Крок ${step + 1} з ${STEPS.length}`;
  $("wiz-fill").style.width = `${((step + 1) / STEPS.length) * 100}%`;
  document.querySelector(".wiz-progress").setAttribute("aria-valuenow", String(step + 1));
  [...$("wiz-dots").children].forEach((li, k) => {
    li.dataset.state = k < step ? "done" : k === step ? "now" : "next";
  });
  $("wiz-back").hidden = step === 0;
  $("wiz-next").hidden = last;
  $("start").hidden = !last;
  if (last) renderPlan();
  window.scrollTo(0, 0);
}

function buildSteps() {
  STEPS.forEach((s, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.textContent = s.title;
    btn.onclick = () => showStep(i);
    li.append(btn);
    $("wiz-dots").append(li);
  });
  $("wiz-next").onclick = () => showStep(step + 1);
  $("wiz-back").onclick = () => showStep(step - 1);
  $("open-wizard").onclick = () => {
    setupPage("wizard");
    showStep(0);
  };
  $("open-library").onclick = () => setupPage("library");
  $("lib-home").onclick = () => setupPage("home");
  $("wiz-home").onclick = () => setupPage("home");
}

/** The setup view has three pages: the home with three big doors, the ready scenarios, the guided form. */
function setupPage(name) {
  for (const id of ["home", "library", "wizard"]) $(id).hidden = id !== name;
  window.scrollTo(0, 0);
}

/** The last page repeats the choices in words. */
function renderPlan() {
  const intervention = cfg.compare ? "два екрани: з дебанкінгом і без" : cfg.cut ? `дебанкінг у t = ${num(cfg.tc, 1)}` : "без втручання";
  const rows = [
    ["Мережа", GRAPH_NAMES[cfg.graph]],
    ["Людей", String(cfg.n)],
    ["Охота розповідати", `ρ = ${num(cfg.rho, 1)}`],
    ["Забувають самі", cfg.delta === 0 ? "ні" : `δ/α = ${num(cfg.delta, 2)}`],
    ["Не вірять із самого початку", pct(cfg.p)],
    ["Втручання", intervention],
  ];
  $("wiz-summary").innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function patch(set) {
  cfg = { ...cfg, ...set };
  syncControls();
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
    const out = $(`out-${s.key}`);
    if (out) out.textContent = s.fmt(cfg[s.key]);
  }
  inputs.cut.disabled = cfg.compare;
  if (cfg.compare) inputs.cut.checked = true;
  for (const sync of syncers) sync();
}

function change(key, value) {
  cfg = { ...cfg, [key]: value };
  syncControls();
}

const syncView = syncControls; // the 3D/2D choice is one of the form controls

/** Small tags with the main parameters of a scenario. */
function pills(c) {
  const extra = c.compare ? ["два екрани"] : c.cut ? ["з дебанкінгом"] : [];
  return [GRAPH_NAMES[c.graph], `${c.n} людей`, `ρ = ${num(c.rho, 1)}`, ...extra].map((t) => `<i>${t}</i>`).join("");
}

// picture and tint of each scenario, in the order of PRESETS
const PRESET_LOOKS = [
  { art: "bank", tone: "#f47230", soft: "#fff0e6" },
  { art: "fake", tone: "#257de0", soft: "#e6f0fd" },
  { art: "gossip", tone: "#00b894", soft: "#e2f6f0" },
  { art: "late", tone: "#2b2620", soft: "#f1ece0" },
];

function buildPresets() {
  const host = $("presets");
  PRESETS.forEach((preset, index) => {
    const look = PRESET_LOOKS[index];
    const btn = document.createElement("button");
    btn.className = "preset gate-card";
    btn.style.cssText = `--i:${index}; --soft:${look.soft}; --tone:${look.tone}`;
    btn.innerHTML = `<span class="gate-art">${presetArt(look.art)}</span>
      <span class="gate-body"><b>${preset.name}</b><span>${preset.note}</span>
      <span class="facts">${pills({ ...DEFAULTS, ...preset.cfg })}</span><i class="gate-go">Запустити <em>→</em></i></span>`;
    btn.onclick = () => {
      cfg = { ...DEFAULTS, ...preset.cfg };
      syncControls();
      launch();
    };
    host.append(btn);
  });
}

$("dice").onclick = () => change("seed", Math.floor(Math.random() * 10000));

// ---------- running scenarios ----------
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

const setupError = $("error");
const runError = $("run-error");
let stages = [];
let busy = false;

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

function setBusy(on) {
  busy = on;
  document.querySelectorAll(".preset, #start, #reroll").forEach((el) => (el.disabled = on));
  $("start").textContent = on ? "Рахую…" : "Запустити";
}

/** Compute the run for the current parameters and open the run page. */
async function launch() {
  if (busy) return;
  setBusy(true);
  setupError.hidden = true;
  runError.hidden = true;
  try {
    await run();
  } finally {
    setBusy(false);
  }
}

async function run() {
  const { jobs, titles } = jobsFromConfig();
  let payloads;
  try {
    payloads = await requestRuns(jobs);
  } catch (error) {
    const target = current === "run" ? runError : setupError;
    target.textContent = explain(error.message);
    target.hidden = false;
    return;
  }
  if (!payloads) return;
  for (const old of stages) old.scene3d?.dispose();
  stages = payloads.map((payload, i) => {
    const model = prepare(payload);
    if (!selfCheck(model)) {
      runError.textContent = "Розбіжність між Python і сторінкою: перевірте консоль браузера.";
      runError.hidden = false;
    }
    return { model, title: titles[i], cutAt: jobs[i].t_c };
  });
  Object.assign(view, { k: 1, x: 0, y: 0 });
  show("run"); // before building: canvases need a visible, sized page
  buildStages();
  await applyMode();
  renderTheory();
  renderSummary();
  restart(true);
}

$("open-playground").onclick = async () => {
  setupError.hidden = true;
  try {
    playground ??= await import("./playground.js");
    show("play"); // the canvas needs a visible, sized page before the 3D scene is built
    playground.open();
  } catch (error) {
    show("setup");
    setupError.textContent = `Не вдалося відкрити пісочницю (${error.message}). Цей браузер може не вміти 3D.`;
    setupError.hidden = false;
  }
};
$("pg-back").onclick = () => show("setup");
$("start").onclick = launch;
$("back").onclick = () => show("setup");
$("reroll").onclick = () => {
  change("seed", Math.floor(Math.random() * 10000));
  launch();
};

// ---------- stages and drawing ----------
const stagesEl = $("stages");

function buildStages() {
  stagesEl.replaceChildren();
  $("charts").replaceChildren();
  stagesEl.style.setProperty("--n", stages.length);
  for (const stage of stages) {
    const section = document.createElement("section");
    section.className = "stage";
    section.innerHTML = `<div class="stage-title"><h2>${stage.title}</h2><span class="stat"></span></div>
      <canvas class="scene"></canvas><canvas class="scene3d" hidden></canvas>`;
    stage.stat = section.querySelector(".stat");
    stage.scene = section.querySelector(".scene");
    stage.canvas3d = section.querySelector(".scene3d");
    attachCamera(stage.scene);
    stagesEl.append(section);
    // the curves live in their own window, one chart per scene
    const chart = document.createElement("div");
    chart.className = "chart";
    chart.innerHTML = `${stages.length > 1 ? `<h3>${stage.title}</h3>` : ""}<canvas class="curves"></canvas>`;
    stage.curves = chart.querySelector(".curves");
    $("charts").append(chart);
  }
}

// ---------- floating windows: fold with the button in the header, hide with the dock ----------
const dockButtons = [...document.querySelectorAll(".dock-btn[data-win]")];

function setWindow(name, visible) {
  $(`win-${name}`).hidden = !visible;
  document.querySelector(`.dock-btn[data-win="${name}"]`).setAttribute("aria-pressed", String(visible));
  const any = dockButtons.some((b) => b.getAttribute("aria-pressed") === "true");
  $("dock-all").textContent = any ? "Сховати все" : "Показати все";
}

for (const btn of dockButtons) {
  btn.onclick = () => setWindow(btn.dataset.win, btn.getAttribute("aria-pressed") !== "true");
}
$("dock-all").onclick = () => {
  const anyShown = dockButtons.some((b) => b.getAttribute("aria-pressed") === "true");
  for (const btn of dockButtons) setWindow(btn.dataset.win, !anyShown);
};
for (const win of document.querySelectorAll(".win")) {
  const fold = win.querySelector(".win-fold");
  fold.onclick = () => {
    const folded = win.classList.toggle("folded");
    fold.setAttribute("aria-expanded", String(!folded));
    fold.setAttribute("aria-label", folded ? "Розгорнути" : "Згорнути");
  };
}
// on a narrow screen the windows would cover the scene: start with the essentials only
if (window.matchMedia("(max-width: 900px)").matches) {
  setWindow("theory", false);
  setWindow("charts", false);
}

// ---------- 2D / 3D ----------
let module3d = null;
const hintEl = $("hint");
const HINT_2D = "Колесо миші наближає, перетягування рухає камеру, подвійний клік повертає. Кільця розходяться від тих, хто щойно дізнався.";
const HINT_3D = "Перетягніть, щоб обертати сцену, колесо наближає, права кнопка зсуває. Хто вже розповів, іде гуляти.";

/** Show the canvases of the chosen view; the 3D scenes are built on first use. */
async function applyMode() {
  if (mode3d && !module3d) {
    try {
      module3d = await import("./render3d.js");
    } catch (error) {
      return fallbackTo2D(`Не вдалося завантажити 3D (${error.message}). Показую 2D.`);
    }
  }
  for (const stage of stages) {
    if (mode3d && !stage.scene3d) {
      try {
        stage.scene3d = new module3d.Scene3D(stage.canvas3d, stage.model, { autoRotate: !reduceMotion });
      } catch (error) {
        return fallbackTo2D(`Цей браузер не дає запустити 3D (${error.message}). Показую 2D.`);
      }
    }
    stage.scene.hidden = mode3d;
    stage.canvas3d.hidden = !mode3d;
  }
  hintEl.textContent = mode3d ? HINT_3D : HINT_2D;
}

function fallbackTo2D(message) {
  mode3d = false;
  syncView();
  runError.textContent = message;
  runError.hidden = false;
  return applyMode();
}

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
const playBtn = $("play");
const scrub = $("scrub");
const clock = $("clock");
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

// ---------- camera (2D): wheel zooms, drag pans, double click resets ----------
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
  if (current === "run" && stages.length) {
    if (play.playing) {
      play.t = Math.min(play.end, play.t + dt * unit());
      if (play.t >= play.end) play.playing = false;
    }
    draw(); // every frame: people sway and the camera moves even when paused
  }
  requestAnimationFrame(frame);
}

playBtn.onclick = () => {
  if (play.t >= play.end) play.t = 0;
  play.playing = !play.playing;
  draw();
};
$("restart").onclick = () => restart(true);
scrub.oninput = () => {
  play.playing = false;
  play.t = (Number(scrub.value) / 1000) * play.end;
  draw();
};
$("speed").onchange = (event) => {
  play.mul = Number(event.target.value);
};
window.addEventListener("keydown", (event) => {
  if (event.code === "Space" && event.target === document.body && current === "run") {
    event.preventDefault();
    playBtn.click();
  }
});

// ---------- run page: parameters and theory ----------
function renderSummary() {
  const cut = cfg.compare
    ? `α ×${num(cfg.af, 1)} у t = ${num(cfg.tc, 1)}, поруч без нього`
    : cfg.cut ? `α ×${num(cfg.af, 1)} у t = ${num(cfg.tc, 1)}` : "немає";
  const rows = [
    ["Мережа", GRAPH_NAMES[cfg.graph]],
    ["Людей", cfg.n],
    ["Правило", cfg.model === "MT" ? "Макі–Томпсон" : "Дейлі–Кендалл"],
    ["ρ", num(cfg.rho, 1)],
    ["δ/α", num(cfg.delta, 2)],
    ["p", pct(cfg.p)],
    ["Знає спочатку", cfg.k],
    ["Втручання", cut],
    ["Номер запуску", cfg.seed],
  ];
  $("summary").innerHTML = rows.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("");
}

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
  $("theory-body").innerHTML =
    rows.map(([a, b]) => `<div class="theory-row"><span>${a}</span><b>${b}</b></div>`).join("") +
    `<div class="theory-row"><span>Поріг prebunking p*</span><b>${pct(main.theory.p_star)}</b></div>${badge}` +
    '<p class="note">Формула вважає, що кожен може зустріти кожного. У мережі знайомств люди зустрічають лише сусідів, тому результат відрізняється.</p>';
}

// ---------- start ----------
buildControls();
buildBuilder();
buildSteps();
buildPresets();
syncControls();
requestAnimationFrame(frame);
