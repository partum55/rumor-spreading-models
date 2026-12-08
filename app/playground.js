// Playground page: a living 3D world (world.js) with tools to start rumors by hand.
// Loaded on demand, like render3d.js, so the other pages never download Three.js for it.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { MUTED, RING_S, STATE_COLORS, clamp, ease } from "./render.js";
import { bubbleTexture } from "./render3d.js";
import { tool as toolIcon } from "./art.js";
import { radioGroup, switchRow } from "./ui.js";
import { IGNORANT, SPREADER, STIFLER, World } from "./world.js";

const $ = (id) => document.getElementById(id);
const BODY = 0.75; // body radius of a person
const HEAD_HEIGHT = 2.95; // head centre above the feet, in body radii
const PEOPLE_MESH = 240; // alive plus just-left, never more
const EDGE_MESH = 900;
const MAX_RINGS = 28;
const MAX_TALKS = 16;
const PARTICLES_PER_TALK = 3;
const POP_S = 0.35;
const GROUND = new THREE.Color(0xf3eee1);
const INK = new THREE.Color(0x3c3228);
const ORANGE = new THREE.Color(STATE_COLORS[1]);

class PlayScene {
  constructor(canvas, world) {
    this.world = world;
    this.size = [0, 0];
    const R = world.radius;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0xfffdf8, R * 2.2, R * 4.2);
    this.camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 400);
    this.camera.position.set(0, R * 1.45, R * 1.75);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, BODY * 2, 0);
    this.controls.enableDamping = true;
    this.controls.minDistance = 6;
    this.controls.maxDistance = R * 3;
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xe8e2d4, 1.15));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(R * 0.4, R, R * 0.3);
    this.scene.add(sun);

    this.colors = STATE_COLORS.map((hex) => new THREE.Color(hex));
    this.muted = new THREE.Color(MUTED);
    this.tmp = {
      m: new THREE.Matrix4(), q: new THREE.Quaternion(), p: new THREE.Vector3(), s: new THREE.Vector3(),
      up: new THREE.Vector3(0, 1, 0), v: new THREE.Vector3(), c: new THREE.Color(),
      e: new THREE.Euler(-Math.PI / 2, 0, 0), plane: new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
      ray: new THREE.Raycaster(),
    };
    this.heads = []; // head centre per drawn person, for whispers and picking
    this.slot = new Map(); // person id -> index in the meshes
    this.buildGround();
    this.buildPeople();
    this.buildEdges();
    this.buildEffects();
    this.hover = null; // { x, z, color } or null
  }

  buildGround() {
    const R = this.world.radius;
    const disc = new THREE.Mesh(new THREE.CircleGeometry(R + 9, 80), new THREE.MeshBasicMaterial({ color: GROUND }));
    disc.rotation.x = -Math.PI / 2;
    this.scene.add(disc);
    const grid = new THREE.GridHelper((R + 9) * 2, 22, 0xd8d1bf, 0xe6e0d0);
    grid.position.y = 0.02;
    grid.material.transparent = true;
    grid.material.opacity = 0.55;
    this.scene.add(grid);
  }

  buildPeople() {
    const material = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0 });
    this.bodies = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.9, 0.7, 6, 16), material, PEOPLE_MESH);
    this.headMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.78, 20, 14), material, PEOPLE_MESH);
    this.shadows = new THREE.InstancedMesh(
      new THREE.CircleGeometry(1, 20),
      new THREE.MeshBasicMaterial({ color: 0x2b2620, transparent: true, opacity: 0.16, depthWrite: false }),
      PEOPLE_MESH,
    );
    for (const mesh of [this.bodies, this.headMesh, this.shadows]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      mesh.count = 0;
      this.scene.add(mesh);
    }
    this.bodies.setColorAt(0, this.colors[0]); // creates instanceColor
    this.headMesh.setColorAt(0, this.colors[0]);
  }

  buildEdges() {
    this.edgePos = new THREE.BufferAttribute(new Float32Array(EDGE_MESH * 6), 3);
    this.edgeCol = new THREE.BufferAttribute(new Float32Array(EDGE_MESH * 6), 3);
    this.edgePos.setUsage(THREE.DynamicDrawUsage);
    this.edgeCol.setUsage(THREE.DynamicDrawUsage);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", this.edgePos);
    geometry.setAttribute("color", this.edgeCol);
    this.edgeLines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true }));
    this.edgeLines.frustumCulled = false;
    this.scene.add(this.edgeLines);
  }

  buildEffects() {
    const earTexture = (() => {
      const c = document.createElement("canvas");
      c.width = c.height = 128;
      const g = c.getContext("2d");
      g.strokeStyle = "#ffffff";
      g.lineWidth = 8;
      g.beginPath();
      g.arc(64, 64, 52, 0, 2 * Math.PI);
      g.stroke();
      return new THREE.CanvasTexture(c);
    })();
    const sprite = (map, tint) => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, color: tint }));
      s.visible = false;
      this.scene.add(s);
      return s;
    };
    this.ears = [];
    this.bubbles = [];
    for (let i = 0; i < MAX_TALKS; i++) {
      this.ears.push(sprite(earTexture, STATE_COLORS[1]));
      this.bubbles.push({ tell: sprite(bubbleTexture(STATE_COLORS[1]), 0xffffff), shrug: sprite(bubbleTexture(MUTED), 0xffffff) });
    }
    const ringGeometry = new THREE.RingGeometry(0.9, 1, 56);
    const ring = () => {
      const mesh = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide }));
      mesh.rotation.x = -Math.PI / 2;
      mesh.visible = false;
      this.scene.add(mesh);
      return mesh;
    };
    this.rings = Array.from({ length: MAX_RINGS }, ring);
    this.cursor = ring(); // follows the pointer
    this.particles = new THREE.InstancedMesh(new THREE.SphereGeometry(0.2, 10, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }), MAX_TALKS * PARTICLES_PER_TALK);
    this.particles.frustumCulled = false;
    this.particles.count = 0;
    this.scene.add(this.particles);
    this.particles.setColorAt(0, this.colors[1]);
  }

  // ---------- picking ----------

  rayFrom(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.tmp.ray.setFromCamera(ndc, this.camera);
    return this.tmp.ray.ray;
  }

  /** The nearest standing person whose head or body the pointer is over. */
  personAt(clientX, clientY) {
    const ray = this.rayFrom(clientX, clientY);
    const reach = (1.5 * BODY) ** 2;
    let best = null;
    let bestDistance = Infinity;
    for (const person of this.world.people) {
      const i = this.slot.get(person.id);
      if (i === undefined || person.leftAt !== null || person.leaving) continue;
      const body = this.tmp.p.set(person.x, 1.3 * BODY, person.z);
      const head = this.heads[i];
      for (const point of [head, body]) {
        if (ray.distanceSqToPoint(point) > reach) continue;
        const d = ray.origin.distanceTo(point);
        if (d < bestDistance) [best, bestDistance] = [person, d];
      }
    }
    return best;
  }

  /** Where the pointer touches the ground, or null when it points at the sky or beyond the edge. */
  groundAt(clientX, clientY) {
    const point = this.rayFrom(clientX, clientY).intersectPlane(this.tmp.plane, new THREE.Vector3());
    return point && Math.hypot(point.x, point.z) < this.world.radius ? point : null;
  }

  // ---------- drawing ----------

  draw(w, h, seconds) {
    if (this.size[0] !== w || this.size[1] !== h) {
      this.size = [w, h];
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    this.placePeople(seconds);
    this.placeEdges();
    this.placeEffects(seconds);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  placePeople(seconds) {
    const { world, tmp } = this;
    const r = BODY;
    const walkers = new Map();
    const listeners = new Map();
    for (const talk of world.talks) {
      const f = world.talkPhase(talk);
      const dir = new THREE.Vector3(talk.dst.x - talk.src.x, 0, talk.dst.z - talk.src.z);
      const dist = dir.length() || 1;
      dir.divideScalar(dist);
      walkers.set(talk.src, { f, dir, offset: dir.clone().multiplyScalar(Math.max(0, dist - 2.9 * r) * f) });
      listeners.set(talk.dst, { f, toward: dir.clone().negate() });
    }
    const people = world.people;
    this.slot.clear();
    people.forEach((person, i) => {
      this.slot.set(person.id, i);
      const walk = walkers.get(person);
      const listen = listeners.get(person);
      const presence = ease(world.presence(person));
      const sinceChange = world.time - person.since;
      const q = clamp(sinceChange / POP_S, 0, 1);
      const pop = (1 + 0.4 * (1 - q) * (1 - q)) * (0.05 + 0.95 * presence);
      const shrug = person.state === STIFLER && person.prev === SPREADER && sinceChange >= 0 && sinceChange < 2 * POP_S;
      const squash = shrug ? Math.sin((Math.PI * sinceChange) / (2 * POP_S)) : 0;
      const step = (0.5 - 0.5 * Math.cos(seconds * 9 + person.id)) * 0.12 * r * person.gait; // a soft bob, no hard bounce
      const breathe = Math.sin(seconds * 1.7 + person.id * 1.9) * 0.03 * r;
      const base = new THREE.Vector3(person.x, step + breathe, person.z);
      if (walk) base.add(walk.offset);
      // lean into the walk, or toward the listener while whispering
      const lean = new THREE.Vector3(Math.cos(person.heading), 0, Math.sin(person.heading)).multiplyScalar(0.2 * person.gait);
      if (walk) lean.lerp(tmp.v.copy(walk.dir).multiplyScalar(0.32), walk.f);
      tmp.q.setFromUnitVectors(tmp.up, tmp.v.copy(tmp.up).add(lean).normalize());
      tmp.s.set(r * pop, r * pop * (1 - 0.18 * squash), r * pop);
      tmp.v.set(0, 1.25 * r * pop * (1 - 0.09 * squash), 0).applyQuaternion(tmp.q);
      this.bodies.setMatrixAt(i, tmp.m.compose(tmp.p.copy(base).add(tmp.v), tmp.q, tmp.s));
      const head = (this.heads[i] ??= new THREE.Vector3());
      head.set(0, (HEAD_HEIGHT - 0.25 * squash) * r * pop, 0).applyQuaternion(tmp.q).add(base);
      if (listen) head.addScaledVector(listen.toward, 0.45 * r * listen.f);
      tmp.s.setScalar(r * pop);
      this.headMesh.setMatrixAt(i, tmp.m.compose(head, tmp.q.identity(), tmp.s));
      tmp.q.setFromEuler(tmp.e);
      tmp.s.setScalar(1.25 * r * pop);
      this.shadows.setMatrixAt(i, tmp.m.compose(tmp.p.set(base.x, 0.03, base.z), tmp.q, tmp.s));
      // the color eases from the old state to the new one
      tmp.c.copy(this.colors[person.prev]).lerp(this.colors[person.state], ease(clamp(sinceChange / 0.35, 0, 1)));
      this.bodies.setColorAt(i, tmp.c);
      this.headMesh.setColorAt(i, tmp.c);
    });
    for (const mesh of [this.bodies, this.headMesh, this.shadows]) {
      mesh.count = people.length;
      mesh.instanceMatrix.needsUpdate = true;
    }
    this.bodies.instanceColor.needsUpdate = true;
    this.headMesh.instanceColor.needsUpdate = true;
  }

  /** Friendships as thin lines that fade in and out; the ones a spreader could use right now glow orange. */
  placeEdges() {
    const edges = this.world.edges.slice(0, EDGE_MESH);
    const y = 1.6 * BODY;
    const { c } = this.tmp;
    edges.forEach((edge, k) => {
      const { a, b } = edge;
      this.edgePos.setXYZ(2 * k, a.x, y, a.z);
      this.edgePos.setXYZ(2 * k + 1, b.x, y, b.z);
      const strength = this.world.lineStrength(edge);
      const risky = edge.cutAt === null && (a.state === SPREADER) !== (b.state === SPREADER) && (a.state === IGNORANT || b.state === IGNORANT);
      c.copy(GROUND).lerp(risky ? ORANGE : INK, (risky ? 0.7 : 0.26) * strength);
      this.edgeCol.setXYZ(2 * k, c.r, c.g, c.b);
      this.edgeCol.setXYZ(2 * k + 1, c.r, c.g, c.b);
    });
    this.edgeLines.geometry.setDrawRange(0, edges.length * 2);
    this.edgePos.needsUpdate = true;
    this.edgeCol.needsUpdate = true;
  }

  placeEffects(seconds) {
    const { world, tmp } = this;
    const r = BODY;
    let used = 0;
    for (const person of world.people) {
      const since = world.time - person.since;
      if (used >= MAX_RINGS) break;
      if (since < 0 || since >= RING_S || person.prev === person.state || person.leftAt !== null) continue;
      const p = since / RING_S;
      const ring = this.rings[used++];
      ring.visible = true;
      ring.position.set(person.x, 0.05, person.z);
      ring.scale.setScalar(r * (1.4 + 6.5 * ease(p)));
      ring.material.color.copy(this.colors[person.state]);
      ring.material.opacity = 0.75 * (1 - p);
    }
    for (let k = used; k < MAX_RINGS; k++) this.rings[k].visible = false;

    if (this.hover) {
      this.cursor.visible = true;
      this.cursor.position.set(this.hover.x, 0.06, this.hover.z);
      this.cursor.scale.setScalar(r * (2.1 + 0.25 * Math.sin(seconds * 6)));
      this.cursor.material.color.set(this.hover.color);
      this.cursor.material.opacity = 0.9;
    } else {
      this.cursor.visible = false;
    }

    let count = 0;
    world.talks.forEach((talk, j) => {
      const f = world.talkPhase(talk);
      const mouthHead = this.heads[this.slot.get(talk.src.id)];
      const earHead = this.heads[this.slot.get(talk.dst.id)];
      const dir = tmp.v.subVectors(earHead, mouthHead).normalize().clone();
      const mouth = mouthHead.clone().addScaledVector(dir, 0.8 * r);
      const ear = earHead.clone().addScaledVector(dir, -0.85 * r);
      const bubble = this.bubbles[j];
      const on = f > 0.3;
      bubble.tell.visible = on && talk.tell;
      bubble.shrug.visible = on && !talk.tell;
      const sprite = talk.tell ? bubble.tell : bubble.shrug;
      sprite.position.copy(mouthHead).addScaledVector(tmp.up, 1.9 * r);
      sprite.scale.set(3.2 * r, 1.6 * r, 1);
      sprite.material.opacity = clamp((f - 0.3) / 0.4, 0, 1);
      const earSprite = this.ears[j];
      earSprite.visible = f > 0.6;
      earSprite.position.copy(ear);
      earSprite.scale.setScalar(r * (1.1 + 0.6 * (0.5 + 0.5 * Math.sin(seconds * 9))));
      earSprite.material.opacity = clamp((f - 0.6) / 0.4, 0, 1) * 0.8;
      if (f > 0.55) {
        const strength = (f - 0.55) / 0.45;
        for (let a = 0; a < PARTICLES_PER_TALK; a++) {
          const s = (seconds * 1.8 + a / PARTICLES_PER_TALK) % 1;
          tmp.p.copy(mouth).lerp(ear, s);
          tmp.s.setScalar(r * strength * (1 - 0.6 * s) * (talk.tell ? 1 : 0.8));
          this.particles.setMatrixAt(count, tmp.m.compose(tmp.p, tmp.q.identity(), tmp.s));
          this.particles.setColorAt(count, talk.tell ? this.colors[1] : this.muted);
          count += 1;
        }
      }
    });
    for (let j = world.talks.length; j < MAX_TALKS; j++) {
      this.bubbles[j].tell.visible = false;
      this.bubbles[j].shrug.visible = false;
      this.ears[j].visible = false;
    }
    this.particles.count = count;
    this.particles.instanceMatrix.needsUpdate = true;
    this.particles.instanceColor.needsUpdate = true;
  }

  dispose() {
    this.controls.dispose();
    this.scene.traverse((object) => {
      object.geometry?.dispose();
      for (const material of [object.material].flat().filter(Boolean)) {
        material.map?.dispose();
        material.dispose();
      }
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss(); // browsers allow only ~16 live WebGL contexts
  }
}

// ---------- the page ----------

const TOOLS = {
  rumor: { color: STATE_COLORS[1], soft: "#fff0e6", label: "Розповісти чутку", sub: "людина, на яку натиснеш, почне переказувати", hint: "Натисни на людину, щоб розповісти їй чутку." },
  add: { color: STATE_COLORS[2], soft: "#e2f6f0", label: "Додати людину", sub: "з'явиться там, куди натиснеш", hint: "Натисни на землю, щоб додати людину." },
  remove: { color: "#d9534f", soft: "#fbe9e7", label: "Прибрати людину", sub: "вона піде геть із майданчика", hint: "Натисни на людину, щоб вона пішла." },
};

let world = null;
let scene = null;
let tool = "rumor";
let speed = 1;
let paused = false;
let frameId = 0;
let lastFrame = 0;
let lastPanel = 0;
let uiBuilt = false;
let rumorStarted = false;
let noticeUntil = 0;

function newWorld() {
  world = new World({ people: 60, seed: Math.floor(Math.random() * 1e6) });
  rumorStarted = false;
}

function setPaused(on) {
  paused = on;
  $("pg-pause").textContent = on ? "Продовжити" : "Пауза";
}

function say(text) {
  const hint = $("pg-hint");
  hint.textContent = text;
  hint.classList.toggle("off", !text);
}

function buildUi() {
  uiBuilt = true;
  $("pg-random").onclick = () => {
    const pool = world.alive().filter((p) => p.state === IGNORANT && !p.leaving);
    if (pool.length === 0) return;
    world.seed(pool[Math.floor(Math.random() * pool.length)]);
    rumorStarted = true;
  };
  $("pg-reset").onclick = () => {
    world.reset();
    rumorStarted = false;
  };
  $("pg-pause").onclick = () => setPaused(!paused);
  for (const btn of document.querySelectorAll(".dock-btn[data-pwin]")) {
    btn.onclick = () => setWindow(btn.dataset.pwin, btn.getAttribute("aria-pressed") !== "true");
  }
  $("pg-dock-all").onclick = () => {
    const anyShown = [...document.querySelectorAll(".dock-btn[data-pwin]")].some((b) => b.getAttribute("aria-pressed") === "true");
    for (const btn of document.querySelectorAll(".dock-btn[data-pwin]")) setWindow(btn.dataset.pwin, !anyShown);
  };
  window.addEventListener("keydown", (event) => {
    if (event.code !== "Space" || $("view-play").hidden || event.target.closest("button, select, input")) return;
    event.preventDefault();
    setPaused(!paused);
  });
  if (window.matchMedia("(max-width: 900px)").matches) setWindow("stats", false);
}

function setWindow(name, visible) {
  $(`pg-${name}`).hidden = !visible;
  document.querySelector(`.dock-btn[data-pwin="${name}"]`).setAttribute("aria-pressed", String(visible));
  const any = [...document.querySelectorAll(".dock-btn[data-pwin]")].some((b) => b.getAttribute("aria-pressed") === "true");
  $("pg-dock-all").textContent = any ? "Сховати все" : "Показати все";
}

function setTool(name) {
  tool = name;
  $("pg-canvas").style.cursor = "crosshair";
  if (scene) scene.hover = null;
  syncHint();
}

/** A tap (not a drag) uses the current tool; moving the pointer shows where it would act. */
function attachPointer(canvas) {
  let down = null;
  canvas.addEventListener("pointerdown", (event) => {
    down = { x: event.clientX, y: event.clientY, at: performance.now() };
  });
  canvas.addEventListener("pointerup", (event) => {
    const tap = down && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 6 && performance.now() - down.at < 600;
    down = null;
    if (tap && scene) useTool(event.clientX, event.clientY);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!scene) return;
    scene.hover = event.buttons ? null : hoverTarget(event.clientX, event.clientY);
    canvas.style.cursor = scene.hover ? "pointer" : "crosshair";
  });
  canvas.addEventListener("pointerleave", () => scene && (scene.hover = null));
}

function hoverTarget(x, y) {
  const color = TOOLS[tool].color;
  if (tool === "add") {
    const point = scene.groundAt(x, y);
    return point && { x: point.x, z: point.z, color };
  }
  const person = scene.personAt(x, y);
  return person && { x: person.x, z: person.z, color };
}

function useTool(x, y) {
  if (tool === "add") {
    const point = scene.groundAt(x, y);
    if (!point) return;
    const person = world.addPerson(point.x, point.z);
    if (!person) return notice("Тут уже тісно: більше людей не вміщається.");
    world.befriendNearest(person, 2);
    return;
  }
  const person = scene.personAt(x, y);
  if (!person) return;
  if (tool === "remove") return world.send(person);
  if (world.seed(person)) rumorStarted = true;
}

/** A message that stays for a few seconds before the usual hint returns. */
function notice(text) {
  noticeUntil = performance.now() + 3000;
  say(text);
}

/** What to say on the floating line: how to begin, or how the rumor ended. */
function syncHint() {
  if (performance.now() < noticeUntil) return;
  const [ignorant, spreaders, stiflers] = world.counts();
  const total = ignorant + spreaders + stiflers;
  if (spreaders > 0) return say("");
  if (stiflers > 0 && rumorStarted) {
    return say(`Чутка згасла: знають ${stiflers} з ${total}. Підкинь її ще комусь або почни нову.`);
  }
  say(TOOLS[tool].hint);
}

function paintStats() {
  const [ignorant, spreaders, stiflers] = world.counts();
  const total = ignorant + spreaders + stiflers;
  const known = total === 0 ? 0 : Math.round((100 * (spreaders + stiflers)) / total);
  $("pg-stats-text").innerHTML =
    `<div><span>Людей</span><b>${total}</b></div>` +
    `<div><span>Знають чутку</span><b>${known}%</b></div>` +
    `<div><span>Розповідають зараз</span><b>${spreaders}</b></div>` +
    `<div><span>Знають і мовчать</span><b>${stiflers}</b></div>`;
  paintChart($("pg-chart"));
  syncHint();
}

/** Last minutes as stacked shares: green knows and is silent, orange tells, blue never heard. */
function paintChart(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const rows = world.series;
  if (rows.length < 2) return;
  const x = (k) => (k / (rows.length - 1)) * w; // the whole history, squeezed to fit until it starts to scroll
  const layers = [[2, STATE_COLORS[2]], [1, STATE_COLORS[1]], [0, STATE_COLORS[0]]]; // bottom to top
  const share = (row, upTo) => {
    const total = row[1] + row[2] + row[3] || 1;
    return layers.slice(0, upTo + 1).reduce((s, [idx]) => s + row[idx + 1], 0) / total;
  };
  for (let layer = layers.length - 1; layer >= 0; layer--) {
    ctx.beginPath();
    ctx.moveTo(x(0), h);
    rows.forEach((row, k) => ctx.lineTo(x(k), h * (1 - share(row, layer))));
    ctx.lineTo(x(rows.length - 1), h);
    ctx.closePath();
    ctx.fillStyle = layers[layer][1];
    ctx.fill();
  }
}

function frame(now) {
  frameId = requestAnimationFrame(frame);
  const dt = clamp((now - lastFrame) / 1000, 0, 0.1); // the first frame can come before `lastFrame`
  lastFrame = now;
  if (!paused) world.step(dt, speed);
  const canvas = $("pg-canvas");
  scene.draw(canvas.clientWidth, canvas.clientHeight, now / 1000);
  if (now - lastPanel > 200) {
    lastPanel = now;
    paintStats();
  }
}

/** Show the world; builds the 3D scene on first use and after each close. */
export function open() {
  if (!world) newWorld();
  if (!uiBuilt) buildUi();
  radioGroup($("pg-tool"), Object.entries(TOOLS).map(([value, t]) => ({
    label: t.label, hint: t.sub, art: toolIcon(value), tone: t.color, soft: t.soft, value,
  })), {
    variant: "list", label: "Що робить клік", isOn: (v) => v === tool, onPick: setTool,
  });
  const seg = (host, label, options, key, set) => radioGroup(host, options.map(([text, value]) => ({ label: text, value })), {
    variant: "seg", label, isOn: (v) => v === key(), onPick: set,
  });
  seg($("pg-rho"), "Наскільки охоче розповідають", [["Мало", 1], ["Середньо", 2], ["Охоче", 3], ["Дуже", 5]], () => world.rho, (v) => (world.rho = v));
  seg($("pg-delta"), "Чи забувають самі", [["Ні", 0], ["Іноді", 0.2], ["Часто", 0.5]], () => world.delta, (v) => (world.delta = v));
  seg($("pg-speed"), "Швидкість", [["×0,5", 0.5], ["×1", 1], ["×2", 2], ["×4", 4]], () => speed, (v) => (speed = v));
  $("pg-life").replaceChildren();
  for (const [key, label] of [["walk", "Люди ходять"], ["churn", "Приходять і йдуть"], ["friends", "Знайомства змінюються"]]) {
    switchRow($("pg-life"), { label, get: () => world.life[key], set: (on) => (world.life[key] = on) });
  }
  // a canvas whose WebGL context was released by close() cannot get a new one: swap in a fresh canvas
  const canvas = $("pg-canvas").cloneNode(false);
  $("pg-canvas").replaceWith(canvas);
  attachPointer(canvas);
  scene = new PlayScene(canvas, world);
  setTool(tool);
  lastFrame = performance.now();
  frameId = requestAnimationFrame(frame);
}

export function close() {
  cancelAnimationFrame(frameId);
  scene?.dispose();
  scene = null;
}
