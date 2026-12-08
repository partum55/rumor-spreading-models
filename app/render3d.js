// The same rumor in 3D: little people on a 3D layout, whisper particles, rings, orbit camera.
// Loaded on demand, so the 2D page never downloads Three.js.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  MUTED, POP_S, RING_S, STATE_COLORS, clamp, ease, stateAt, talkPhases,
} from "./render.js";

const WORLD = 20; // width of the layout cube in scene units
const MAX_RINGS = 28;
const MAX_TALKS = 16;
const PARTICLES_PER_TALK = 3;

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

function ringTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  g.strokeStyle = "#ffffff";
  g.lineWidth = 8;
  g.beginPath();
  g.arc(64, 64, 52, 0, 2 * Math.PI);
  g.stroke();
  return new THREE.CanvasTexture(c);
}

export class Scene3D {
  constructor(canvas, model, { autoRotate }) {
    this.model = model;
    this.size = [0, 0];
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 300);
    this.camera.position.set(WORLD * 0.9, WORLD * 0.5, WORLD * 1.15);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 5;
    this.controls.maxDistance = 70;
    this.controls.autoRotate = autoRotate;
    this.controls.autoRotateSpeed = 0.7;
    this.controls.addEventListener("start", () => (this.controls.autoRotate = false));

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xe8e2d4, 1.15));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(12, 22, 10);
    this.scene.add(sun);

    const n = model.n;
    this.r = clamp(0.16 * Math.cbrt(WORLD ** 3 / n), 0.35, 0.95);
    this.base = model.pos3.map(([x, y, z]) => new THREE.Vector3(
      (x - 0.5) * WORLD, (y - 0.5) * WORLD, (z - 0.5) * WORLD,
    ));
    this.colors = STATE_COLORS.map((hex) => new THREE.Color(hex));
    this.muted = new THREE.Color(MUTED);
    this.buildPeople(n);
    this.buildEdges(model);
    this.buildFloor();
    this.buildEffects();
    this.tmp = {
      m: new THREE.Matrix4(), q: new THREE.Quaternion(), p: new THREE.Vector3(),
      s: new THREE.Vector3(), up: new THREE.Vector3(0, 1, 0), v: new THREE.Vector3(),
    };
  }

  buildPeople(n) {
    const material = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0 });
    this.bodies = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.9, 0.7, 6, 16), material, n);
    this.heads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.78, 20, 14), material, n);
    for (const mesh of [this.bodies, this.heads]) {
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
    const points = [];
    for (const [u, v] of model.edges) points.push(this.base[u], this.base[v]);
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    this.scene.add(new THREE.LineSegments(
      geometry, new THREE.LineBasicMaterial({ color: 0x3c3228, transparent: true, opacity: 0.13 }),
    ));
  }

  buildFloor() {
    const grid = new THREE.GridHelper(WORLD * 1.7, 17, 0xcfc8b8, 0xe2dccd);
    grid.position.y = -WORLD / 2 - this.r * 2.2;
    grid.material.transparent = true;
    grid.material.opacity = 0.7;
    this.scene.add(grid);
  }

  buildEffects() {
    this.rings = [];
    this.ears = [];
    this.bubbles = [];
    const ring = ringTexture();
    const makeSprite = (map, tint) => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map, transparent: true, depthWrite: false, color: tint,
      }));
      sprite.visible = false;
      this.scene.add(sprite);
      return sprite;
    };
    for (let i = 0; i < MAX_RINGS; i++) this.rings.push(makeSprite(ring, 0xffffff));
    for (let i = 0; i < MAX_TALKS; i++) {
      this.ears.push(makeSprite(ring, STATE_COLORS[1]));
      this.bubbles.push({
        tell: makeSprite(bubbleTexture(STATE_COLORS[1]), 0xffffff),
        shrug: makeSprite(bubbleTexture(MUTED), 0xffffff),
      });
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
    const talks = talkPhases(this.model, t, unit);
    this.placePeople(t, unit, seconds, talks);
    this.placeEffects(t, unit, seconds, talks);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  head(i, offset) {
    return this.tmp.v.copy(this.base[i]).add(offset).addScaledVector(this.tmp.up, 1.25 * this.r);
  }

  placePeople(t, unit, seconds, talks) {
    const { model, r, tmp } = this;
    const { cur, since, sinceKind, n } = model;
    const walkers = new Map();
    const listeners = new Map();
    for (const talk of talks) {
      const from = this.base[talk.src];
      const to = this.base[talk.dst];
      const dir = to.clone().sub(from);
      const dist = dir.length() || 1;
      dir.divideScalar(dist);
      const stop = Math.max(0, dist - 2.9 * r);
      const old = walkers.get(talk.src);
      if (!old || talk.f > old.f) {
        walkers.set(talk.src, { f: talk.f, dir, offset: dir.clone().multiplyScalar(stop * talk.f) });
      }
      listeners.set(talk.dst, { f: talk.f, toward: dir.clone().negate() });
    }
    const pose = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      const walk = walkers.get(i);
      const listen = listeners.get(i);
      const since_ = t - since[i];
      const q = since_ >= 0 && since_ < POP_S * unit ? since_ / (POP_S * unit) : 1;
      const pop = 1 + 0.4 * (1 - q) * (1 - q);
      const shrug = cur[i] === 2 && (sinceKind[i] === 1 || sinceKind[i] === 2);
      const squash = shrug && since_ >= 0 && since_ < 2 * POP_S * unit
        ? Math.sin((Math.PI * since_) / (2 * POP_S * unit)) : 0;
      const bob = seconds === null ? 0 : Math.sin(seconds * 1.7 + i * 1.9) * 0.08 * r;
      pose.set(0, bob, 0);
      if (walk) pose.add(walk.offset);
      // body: leans toward the listener while whispering
      tmp.q.identity();
      if (walk) tmp.q.setFromUnitVectors(tmp.up, tmp.v.copy(tmp.up).addScaledVector(walk.dir, 0.32 * walk.f).normalize());
      tmp.s.set(r * pop, r * pop * (1 - 0.18 * squash), r * pop);
      tmp.p.copy(this.base[i]).add(pose).addScaledVector(tmp.up, -0.6 * r);
      this.bodies.setMatrixAt(i, tmp.m.compose(tmp.p, tmp.q, tmp.s));
      // head: tilts toward the teller when listening
      tmp.p.copy(this.base[i]).add(pose).addScaledVector(tmp.up, (1.25 - 0.25 * squash) * r * pop);
      if (listen) tmp.p.addScaledVector(listen.toward, 0.45 * r * listen.f);
      if (walk) tmp.p.addScaledVector(walk.dir, 0.5 * r * walk.f);
      tmp.s.set(r * pop, r * pop, r * pop);
      this.heads.setMatrixAt(i, tmp.m.compose(tmp.p, tmp.q.identity(), tmp.s));
      this.bodies.setColorAt(i, this.colors[cur[i]]);
      this.heads.setColorAt(i, this.colors[cur[i]]);
    }
    for (const mesh of [this.bodies, this.heads]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }
    this.walkers = walkers;
  }

  placeEffects(t, unit, seconds, talks) {
    const { model, r, tmp } = this;
    const { cur, prev, since, n } = model;
    let used = 0;
    for (let i = 0; i < n && used < MAX_RINGS; i++) {
      const since_ = t - since[i];
      if (since_ < 0 || since_ >= RING_S * unit || prev[i] === cur[i]) continue;
      const p = since_ / (RING_S * unit);
      const sprite = this.rings[used++];
      sprite.visible = true;
      sprite.position.copy(this.base[i]).addScaledVector(tmp.up, 1.2 * r);
      sprite.scale.setScalar(r * (2.6 + 7 * ease(p)));
      sprite.material.color.copy(this.colors[cur[i]]);
      sprite.material.opacity = 0.7 * (1 - p);
    }
    for (let k = used; k < MAX_RINGS; k++) this.rings[k].visible = false;

    const clock = seconds ?? 0;
    let count = 0;
    talks.forEach((talk, j) => {
      const walk = this.walkers.get(talk.src);
      const offset = walk && walk.f === talk.f ? walk.offset : new THREE.Vector3();
      const mouthOf = this.head(talk.src, offset).clone();
      const earOf = this.head(talk.dst, new THREE.Vector3()).clone();
      const dir = earOf.clone().sub(mouthOf).normalize();
      const mouth = mouthOf.clone().addScaledVector(dir, 0.8 * r);
      const ear = earOf.clone().addScaledVector(dir, -0.85 * r);
      const bubble = this.bubbles[j];
      const bubbleOn = talk.f > 0.3;
      bubble.tell.visible = bubbleOn && talk.tell;
      bubble.shrug.visible = bubbleOn && !talk.tell;
      const sprite = talk.tell ? bubble.tell : bubble.shrug;
      sprite.position.copy(mouthOf).addScaledVector(tmp.up, 2.3 * r);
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
          const size = strength * (1 - 0.6 * s) * (talk.tell ? 1 : 0.8);
          tmp.s.setScalar(r * size);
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
