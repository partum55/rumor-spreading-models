// The same rumor in 3D: little people standing on the ground, whispering, then wandering off.
// Loaded on demand, so the 2D page never downloads Three.js.
// Every position is a function of model time t, so scrubbing and replay need no state.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  MUTED, POP_S, RETURN_S, RING_S, STATE_COLORS, clamp, ease, stateAt, talkPhases,
} from "./render.js";

const MAX_RINGS = 28;
const MAX_TALKS = 16;
const PARTICLES_PER_TALK = 3;
const PLAY_SECONDS = 18; // same as main.js: a whole run at speed x1
const HEAD_HEIGHT = 2.95; // head centre above the feet, in body radii
const GAP = 4.6; // minimum distance between two standing people, in body radii

function bubbleTexture(color) {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = "#fffdf8";
  g.strokeStyle = color;
  g.lineWidth = 5;
  g.beginPath();
  g.roundRect(5, 8, 118, 40, 20);
  g.fill();
  g.stroke();
  g.fillStyle = color;
  for (const x of [38, 64, 90]) {
    g.beginPath();
    g.arc(x, 28, 7, 0, 2 * Math.PI);
    g.fill();
  }
  return new THREE.CanvasTexture(c);
}

function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Spread the 2D layout over the ground and push apart anyone standing too close. */
function layoutOnGround(pos, side, minGap) {
  const n = pos.length;
  const x = Float64Array.from(pos, (p) => (p[0] - 0.5) * side);
  const z = Float64Array.from(pos, (p) => (p[1] - 0.5) * side);
  const rng = mulberry(7);
  for (let iter = 0; iter < 90; iter++) {
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = x[j] - x[i];
        let dz = z[j] - z[i];
        let d = Math.hypot(dx, dz);
        if (d >= minGap) continue;
        if (d < 1e-6) {
          const a = rng() * 2 * Math.PI;
          dx = Math.cos(a);
          dz = Math.sin(a);
          d = 1;
        }
        const push = (minGap - d) / 2 / d;
        x[i] -= dx * push;
        z[i] -= dz * push;
        x[j] += dx * push;
        z[j] += dz * push;
      }
    }
  }
  return { x, z };
}

export class Scene3D {
  constructor(canvas, model, { autoRotate }) {
    this.model = model;
    this.size = [0, 0];
    const n = model.n;
    this.side = clamp(Math.sqrt(n) * 3.6, 26, 64);
    this.r = (0.16 * this.side) / Math.sqrt(n);
    this.baseUnit = model.tEnd / PLAY_SECONDS; // model time per real second at speed x1
    this.home = layoutOnGround(model.pos, this.side, GAP * this.r);
    this.cur = Array.from({ length: n }, () => new THREE.Vector3());
    this.headPos = Array.from({ length: n }, () => new THREE.Vector3());
    this.vx = new Float64Array(n);
    this.vz = new Float64Array(n);
    this.speed = new Float64Array(n);
    this.initWander(model);

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0xfffdf8, this.side * 1.3, this.side * 2.8);
    this.camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 400);
    this.camera.position.set(0, this.side * 0.62, this.side * 0.98);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, this.r * 2, 0);
    this.controls.enableDamping = true;
    this.controls.minDistance = 5;
    this.controls.maxDistance = this.side * 2;
    this.controls.maxPolarAngle = Math.PI * 0.48; // never go under the ground
    this.controls.autoRotate = autoRotate;
    this.controls.autoRotateSpeed = 0.6;
    this.controls.addEventListener("start", () => (this.controls.autoRotate = false));

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xe8e2d4, 1.15));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(this.side * 0.4, this.side, this.side * 0.3);
    this.scene.add(sun);

    this.colors = STATE_COLORS.map((hex) => new THREE.Color(hex));
    this.muted = new THREE.Color(MUTED);
    this.buildGround();
    this.buildPeople(n);
    this.buildEdges(model);
    this.buildEffects();
    this.tmp = {
      m: new THREE.Matrix4(), q: new THREE.Quaternion(), p: new THREE.Vector3(),
      s: new THREE.Vector3(), up: new THREE.Vector3(0, 1, 0), v: new THREE.Vector3(),
      e: new THREE.Euler(-Math.PI / 2, 0, 0),
    };
  }

  /** Per-person random walk, switched on after the person's first whisper. */
  initWander(model) {
    const { n, ev } = model;
    const make = () => new Float64Array(n);
    this.w = { a1: make(), p1: make(), a2: make(), p2: make(), b1: make(), q1: make(), b2: make(), q2: make() };
    for (let i = 0; i < n; i++) {
      const rng = mulberry(i * 9973 + 1);
      this.w.a1[i] = 0.35 + 0.4 * rng();
      this.w.p1[i] = 6.28 * rng();
      this.w.a2[i] = 0.9 + 0.7 * rng();
      this.w.p2[i] = 6.28 * rng();
      this.w.b1[i] = 0.35 + 0.4 * rng();
      this.w.q1[i] = 6.28 * rng();
      this.w.b2[i] = 0.9 + 0.7 * rng();
      this.w.q2[i] = 6.28 * rng();
    }
    // free once the first whisper is over and the teller is back
    this.freeAt = new Float64Array(n).fill(Infinity);
    for (let k = 0; k < ev.t.length; k++) {
      if (ev.kind[k] > 2) continue;
      const done = ev.t[k] + RETURN_S * this.baseUnit;
      this.freeAt[ev.src[k]] = Math.min(this.freeAt[ev.src[k]], done);
    }
  }

  buildGround() {
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(this.side * 0.95, 72),
      new THREE.MeshBasicMaterial({ color: 0xf3eee1 }),
    );
    disc.rotation.x = -Math.PI / 2;
    this.scene.add(disc);
    const grid = new THREE.GridHelper(this.side * 1.9, 19, 0xd8d1bf, 0xe6e0d0);
    grid.position.y = 0.02;
    grid.material.transparent = true;
    grid.material.opacity = 0.55;
    this.scene.add(grid);
  }

  buildPeople(n) {
    const material = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0 });
    this.bodies = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.9, 0.7, 6, 16), material, n);
    this.heads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.78, 20, 14), material, n);
    this.shadows = new THREE.InstancedMesh(
      new THREE.CircleGeometry(1, 20),
      new THREE.MeshBasicMaterial({ color: 0x2b2620, transparent: true, opacity: 0.16, depthWrite: false }),
      n,
    );
    for (const mesh of [this.bodies, this.heads, this.shadows]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      this.scene.add(mesh);
    }
    // instanceColor exists only after the first setColorAt
    for (let i = 0; i < n; i++) {
      this.bodies.setColorAt(i, this.colors[0]);
      this.heads.setColorAt(i, this.colors[0]);
    }
  }

  buildEdges(model) {
    this.edgeCount = model.edges.length;
    const positions = new THREE.BufferAttribute(new Float32Array(this.edgeCount * 6), 3);
    positions.setUsage(THREE.DynamicDrawUsage);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", positions);
    const lines = new THREE.LineSegments(
      geometry, new THREE.LineBasicMaterial({ color: 0x3c3228, transparent: true, opacity: 0.12 }),
    );
    lines.frustumCulled = false;
    this.edgeLines = lines;
    this.scene.add(lines);
  }

  buildEffects() {
    this.ears = [];
    this.bubbles = [];
    this.rings = [];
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
    const makeSprite = (map, tint) => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map, transparent: true, depthWrite: false, color: tint,
      }));
      sprite.visible = false;
      this.scene.add(sprite);
      return sprite;
    };
    for (let i = 0; i < MAX_TALKS; i++) {
      this.ears.push(makeSprite(earTexture, STATE_COLORS[1]));
      this.bubbles.push({
        tell: makeSprite(bubbleTexture(STATE_COLORS[1]), 0xffffff),
        shrug: makeSprite(bubbleTexture(MUTED), 0xffffff),
      });
    }
    // ripples on the ground where someone has just heard the rumor
    const ringGeometry = new THREE.RingGeometry(0.9, 1, 56);
    for (let i = 0; i < MAX_RINGS; i++) {
      const ring = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({
        transparent: true, depthWrite: false, side: THREE.DoubleSide,
      }));
      ring.rotation.x = -Math.PI / 2;
      ring.visible = false;
      this.scene.add(ring);
      this.rings.push(ring);
    }
    this.particles = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.2, 10, 8),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      MAX_TALKS * PARTICLES_PER_TALK,
    );
    this.particles.frustumCulled = false;
    this.particles.count = 0;
    this.scene.add(this.particles);
    this.particles.setColorAt(0, this.colors[1]);
  }

  /** Move and recolor everyone for model time t, then render. */
  draw(w, h, t, unit, seconds) {
    if (this.size[0] !== w || this.size[1] !== h) {
      this.size = [w, h];
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    stateAt(this.model, t);
    this.updateWander(t);
    const talks = talkPhases(this.model, t, unit);
    this.placePeople(t, unit, seconds, talks);
    this.placeEffects(t, unit, seconds, talks);
    this.updateEdges();
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Home spot plus a smooth random walk that fades in after the first whisper. */
  updateWander(t) {
    const { n } = this.model;
    const { w, home, cur, freeAt, baseUnit, r } = this;
    const radius = 3.2 * r;
    const tau = t / baseUnit; // seconds at speed x1; walking speed follows playback speed
    for (let i = 0; i < n; i++) {
      const amp = clamp((t - freeAt[i]) / (2 * baseUnit), 0, 1);
      const s = amp * amp * (3 - 2 * amp) * radius;
      const dx = Math.sin(w.a1[i] * tau + w.p1[i]) + 0.6 * Math.sin(w.a2[i] * tau + w.p2[i]);
      const dz = Math.sin(w.b1[i] * tau + w.q1[i]) + 0.6 * Math.sin(w.b2[i] * tau + w.q2[i]);
      cur[i].set(home.x[i] + s * dx, 0, home.z[i] + s * dz);
      this.vx[i] = s * (w.a1[i] * Math.cos(w.a1[i] * tau + w.p1[i]) + 0.6 * w.a2[i] * Math.cos(w.a2[i] * tau + w.p2[i]));
      this.vz[i] = s * (w.b1[i] * Math.cos(w.b1[i] * tau + w.q1[i]) + 0.6 * w.b2[i] * Math.cos(w.b2[i] * tau + w.q2[i]));
      this.speed[i] = clamp(Math.hypot(this.vx[i], this.vz[i]) / (radius * 1.6), 0, 1) * amp;
    }
  }

  placePeople(t, unit, seconds, talks) {
    const { model, r, tmp, cur } = this;
    const { cur: state, since, sinceKind, n } = model;
    const walkers = new Map();
    const listeners = new Map();
    for (const talk of talks) {
      const dir = new THREE.Vector3().subVectors(cur[talk.dst], cur[talk.src]);
      const dist = dir.length() || 1;
      dir.divideScalar(dist);
      const stop = Math.max(0, dist - 2.9 * r);
      const old = walkers.get(talk.src);
      if (!old || talk.f > old.f) {
        walkers.set(talk.src, { f: talk.f, dir, offset: dir.clone().multiplyScalar(stop * talk.f) });
      }
      listeners.set(talk.dst, { f: talk.f, toward: dir.clone().negate() });
    }
    const lean = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      const walk = walkers.get(i);
      const listen = listeners.get(i);
      const since_ = t - since[i];
      const q = since_ >= 0 && since_ < POP_S * unit ? since_ / (POP_S * unit) : 1;
      const pop = 1 + 0.4 * (1 - q) * (1 - q);
      const shrug = state[i] === 2 && (sinceKind[i] === 1 || sinceKind[i] === 2);
      const squash = shrug && since_ >= 0 && since_ < 2 * POP_S * unit
        ? Math.sin((Math.PI * since_) / (2 * POP_S * unit)) : 0;
      const sp = this.speed[i];
      const tau = t / this.baseUnit;
      const step = Math.abs(Math.sin(tau * 5 + i)) * 0.16 * r * sp;
      const breathe = seconds === null ? 0 : Math.sin(seconds * 1.7 + i * 1.9) * 0.03 * r;
      const feet = tmp.p.copy(cur[i]);
      if (walk) feet.add(walk.offset);
      feet.y = step + breathe;
      const base = feet.clone();
      // lean into the walk, or toward the listener while whispering
      const vn = Math.hypot(this.vx[i], this.vz[i]) || 1;
      lean.set((this.vx[i] / vn) * 0.22 * sp, 0, (this.vz[i] / vn) * 0.22 * sp);
      if (walk) lean.lerp(tmp.v.copy(walk.dir).multiplyScalar(0.32), walk.f);
      tmp.q.setFromUnitVectors(tmp.up, tmp.v.copy(tmp.up).add(lean).normalize());
      tmp.s.set(r * pop, r * pop * (1 - 0.18 * squash), r * pop);
      tmp.v.set(0, 1.25 * r * pop * (1 - 0.09 * squash), 0).applyQuaternion(tmp.q);
      this.bodies.setMatrixAt(i, tmp.m.compose(tmp.p.copy(base).add(tmp.v), tmp.q, tmp.s));
      const head = this.headPos[i];
      head.set(0, (HEAD_HEIGHT - 0.25 * squash) * r * pop, 0).applyQuaternion(tmp.q).add(base);
      if (listen) head.addScaledVector(listen.toward, 0.45 * r * listen.f);
      tmp.s.setScalar(r * pop);
      this.heads.setMatrixAt(i, tmp.m.compose(head, tmp.q.identity(), tmp.s));
      // soft shadow on the ground
      tmp.q.setFromEuler(tmp.e);
      tmp.s.setScalar(1.25 * r * pop);
      this.shadows.setMatrixAt(i, tmp.m.compose(tmp.p.set(base.x, 0.03, base.z), tmp.q, tmp.s));
      this.bodies.setColorAt(i, this.colors[state[i]]);
      this.heads.setColorAt(i, this.colors[state[i]]);
    }
    for (const mesh of [this.bodies, this.heads, this.shadows]) mesh.instanceMatrix.needsUpdate = true;
    this.bodies.instanceColor.needsUpdate = true;
    this.heads.instanceColor.needsUpdate = true;
  }

  updateEdges() {
    const out = this.edgeLines.geometry.attributes.position;
    const height = 1.6 * this.r;
    this.model.edges.forEach(([u, v], k) => {
      out.setXYZ(2 * k, this.cur[u].x, height, this.cur[u].z);
      out.setXYZ(2 * k + 1, this.cur[v].x, height, this.cur[v].z);
    });
    out.needsUpdate = true;
  }

  placeEffects(t, unit, seconds, talks) {
    const { model, r, tmp, cur } = this;
    const { cur: state, prev, since, n } = model;
    let used = 0;
    for (let i = 0; i < n && used < MAX_RINGS; i++) {
      const since_ = t - since[i];
      if (since_ < 0 || since_ >= RING_S * unit || prev[i] === state[i]) continue;
      const p = since_ / (RING_S * unit);
      const ring = this.rings[used++];
      ring.visible = true;
      ring.position.set(cur[i].x, 0.05, cur[i].z);
      ring.scale.setScalar(r * (1.4 + 6.5 * ease(p)));
      ring.material.color.copy(this.colors[state[i]]);
      ring.material.opacity = 0.75 * (1 - p);
    }
    for (let k = used; k < MAX_RINGS; k++) this.rings[k].visible = false;

    const clock = seconds ?? 0;
    let count = 0;
    talks.forEach((talk, j) => {
      const mouthHead = this.headPos[talk.src];
      const earHead = this.headPos[talk.dst];
      const dir = tmp.v.subVectors(earHead, mouthHead).normalize().clone();
      const mouth = mouthHead.clone().addScaledVector(dir, 0.8 * r);
      const ear = earHead.clone().addScaledVector(dir, -0.85 * r);
      const bubble = this.bubbles[j];
      const bubbleOn = talk.f > 0.3;
      bubble.tell.visible = bubbleOn && talk.tell;
      bubble.shrug.visible = bubbleOn && !talk.tell;
      const sprite = talk.tell ? bubble.tell : bubble.shrug;
      sprite.position.copy(mouthHead).addScaledVector(tmp.up, 1.9 * r);
      sprite.scale.set(3.2 * r, 1.6 * r, 1);
      sprite.material.opacity = clamp((talk.f - 0.3) / 0.4, 0, 1);

      const earSprite = this.ears[j];
      earSprite.visible = talk.f > 0.6;
      earSprite.position.copy(ear);
      const pulse = 0.5 + 0.5 * Math.sin(clock * 9);
      earSprite.scale.setScalar(r * (1.1 + 0.6 * pulse));
      earSprite.material.opacity = clamp((talk.f - 0.6) / 0.4, 0, 1) * 0.8;

      if (talk.f > 0.55) {
        const strength = (talk.f - 0.55) / 0.45;
        for (let a = 0; a < PARTICLES_PER_TALK; a++) {
          const s = (clock * 1.8 + a / PARTICLES_PER_TALK) % 1;
          tmp.p.copy(mouth).lerp(ear, s);
          tmp.s.setScalar(r * strength * (1 - 0.6 * s) * (talk.tell ? 1 : 0.8));
          this.particles.setMatrixAt(count, tmp.m.compose(tmp.p, tmp.q.identity(), tmp.s));
          this.particles.setColorAt(count, talk.tell ? this.colors[1] : this.muted);
          count += 1;
        }
      }
    });
    for (let j = talks.length; j < MAX_TALKS; j++) {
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
      const materials = [object.material].flat().filter(Boolean);
      for (const material of materials) {
        material.map?.dispose();
        material.dispose();
      }
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss(); // browsers allow only ~16 live WebGL contexts
  }
}
