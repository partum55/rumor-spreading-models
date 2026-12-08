// The playground world: people wander, meet and lose touch, come and go, and a rumor runs through them live.
// No DOM and no Three.js here, so the rules can be tested in Node.
// The rumor rules are those of simulation/network.py (Maki-Thompson, alpha = 1, beta = rho):
// a spreader calls a random neighbor at rate beta + alpha; with chance beta/(beta+alpha) the call tells
// an ignorant neighbor, otherwise a spreader who reaches someone who already knows stops; delta forgets on its own.

export const IGNORANT = 0;
export const SPREADER = 1;
export const STIFLER = 2;

export const SEC_PER_UNIT = 2; // real seconds per unit of model time at speed x1
export const APPROACH_S = 0.9; // a teller walks up to the listener
export const HOLD_S = 0.25; // and whispers
export const BACK_S = 0.45; // then walks off again
const FADE_S = 0.7; // people and lines fade in and out this long
const SUBSTEP = 0.02; // longest model-time step of the rumor rules
const TARGET_DEGREE = 3;
const MAX_FRIEND_DISTANCE = 15;
const PEOPLE_CAP = 160;

export function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const ease = (x) => x * x * (3 - 2 * x);

export class World {
  /** `instant`: whispers apply at once with no walking, for tests and fast runs. */
  constructor({ radius = 24, people = 60, seed = 1, rho = 3, delta = 0, instant = false } = {}) {
    this.radius = radius;
    this.rng = mulberry(seed);
    this.rho = rho;
    this.delta = delta;
    this.instant = instant;
    this.life = { walk: true, churn: true, friends: true };
    this.target = people;
    this.time = 0; // animation clock, seconds
    this.clock = 0; // model clock, seconds at speed x1
    this.people = []; // alive and just-left, in creation order
    this.edges = []; // alive and just-cut
    this.edgeMap = new Map();
    this.talks = [];
    this.series = []; // [clock, ignorants, spreaders, stiflers]
    this.sampleAt = 0;
    this.nextId = 0;
    this.spawnInitial(people);
  }

  // ---------- people and friendships ----------

  spawnInitial(n) {
    for (let i = 0; i < n; i++) {
      for (let tries = 0; tries < 40; tries++) {
        const a = this.rng() * 2 * Math.PI;
        const d = this.radius * 0.92 * Math.sqrt(this.rng());
        const x = Math.cos(a) * d;
        const z = Math.sin(a) * d;
        const crowded = this.people.some((p) => Math.hypot(p.x - x, p.z - z) < 3.6);
        if (!crowded || tries === 39) {
          this.addPerson(x, z, { settled: true });
          break;
        }
      }
    }
    for (const person of this.people) this.befriendNearest(person, 2);
  }

  addPerson(x, z, { settled = false, heading = null } = {}) {
    if (this.alive().length >= PEOPLE_CAP) return null;
    const person = {
      id: this.nextId++, x, z,
      heading: heading ?? this.rng() * 2 * Math.PI,
      pace: 0.5 + 0.6 * this.rng(),
      state: IGNORANT, prev: IGNORANT, since: -1e9,
      born: settled ? -1e9 : this.time, // settled people are drawn at full size at once
      leftAt: null, leaving: false, entering: false,
      nbrs: new Set(), busy: false,
      turn: 0, // how fast the heading changes, rad/s: smooth, so the path has no kinks
      gait: 1, // 0 standing .. 1 walking, eased so starting and stopping are not jumps
    };
    this.people.push(person);
    return person;
  }

  alive() {
    return this.people.filter((p) => p.leftAt === null);
  }

  nearest(person, k) {
    return this.alive()
      .filter((p) => p !== person && !p.leaving)
      .map((p) => [Math.hypot(p.x - person.x, p.z - person.z), p])
      .sort((a, b) => a[0] - b[0])
      .slice(0, k)
      .map(([, p]) => p);
  }

  befriendNearest(person, count) {
    const near = this.nearest(person, 6).filter((p) => !person.nbrs.has(p));
    for (let i = 0; i < count && near.length > 0; i++) {
      this.link(person, near.splice(Math.floor(this.rng() * near.length), 1)[0]);
    }
  }

  link(a, b) {
    const key = a.id < b.id ? `${a.id}-${b.id}` : `${b.id}-${a.id}`;
    if (a === b || this.edgeMap.has(key)) return;
    const edge = { a, b, key, born: this.time, cutAt: null };
    this.edgeMap.set(key, edge);
    this.edges.push(edge);
    a.nbrs.add(b);
    b.nbrs.add(a);
  }

  cut(edge) {
    edge.cutAt = this.time;
    this.edgeMap.delete(edge.key);
    edge.a.nbrs.delete(edge.b);
    edge.b.nbrs.delete(edge.a);
  }

  /** Link everyone to everyone: the well-mixed case the closed formulas describe. */
  linkAll() {
    const alive = this.alive();
    for (let i = 0; i < alive.length; i++) {
      for (let j = i + 1; j < alive.length; j++) this.link(alive[i], alive[j]);
    }
  }

  /** The person walks off the ground (or is simply removed at once if `instantly`). */
  send(person, { instantly = false } = {}) {
    if (person.leftAt !== null) return;
    person.leaving = true;
    for (const edge of this.edges) {
      if (edge.cutAt === null && (edge.a === person || edge.b === person)) this.cut(edge);
    }
    for (const talk of this.talks) {
      if (talk.src === person || talk.dst === person) talk.src.busy = talk.dst.busy = false;
    }
    this.talks = this.talks.filter((t) => t.src !== person && t.dst !== person);
    if (instantly) person.leftAt = this.time;
    else person.heading = Math.atan2(person.z, person.x);
  }

  // ---------- the rumor ----------

  /** Tell this person the rumor now: they start spreading it. */
  seed(person) {
    if (person.state === SPREADER || person.leftAt !== null) return false;
    this.setState(person, SPREADER);
    return true;
  }

  /** Everyone forgets; a new rumor can start from scratch. */
  reset() {
    this.talks = [];
    for (const p of this.people) {
      p.busy = false;
      if (p.state !== IGNORANT) this.setState(p, IGNORANT);
    }
  }

  setState(person, state) {
    person.prev = person.state;
    person.state = state;
    person.since = this.time;
  }

  counts() {
    const out = [0, 0, 0];
    for (const p of this.people) if (p.leftAt === null) out[p.state] += 1;
    return out;
  }

  spreaders() {
    return this.people.filter((p) => p.leftAt === null && p.state === SPREADER);
  }

  /** How far along a whisper is, 0 = standing, 1 = at the listener's ear. */
  talkPhase(talk) {
    const a = talk.age;
    if (a < APPROACH_S) return ease(a / APPROACH_S);
    if (a < APPROACH_S + HOLD_S) return 1;
    return 1 - ease(clamp((a - APPROACH_S - HOLD_S) / BACK_S, 0, 1));
  }

  /** One round of calls over `dtm` units of model time. */
  advanceRumor(dtm) {
    const callRate = this.rho + 1;
    const pCall = 1 - Math.exp(-callRate * dtm);
    const pForget = 1 - Math.exp(-this.delta * dtm);
    for (const caller of this.spreaders()) {
      if (caller.busy) continue;
      if (this.rng() < pForget) {
        this.setState(caller, STIFLER);
        continue;
      }
      if (this.rng() >= pCall) continue;
      const friends = [...caller.nbrs].filter((p) => p.leftAt === null);
      if (friends.length === 0) continue;
      const callee = friends[Math.floor(this.rng() * friends.length)];
      const transmit = this.rng() * callRate < this.rho;
      if (transmit && callee.state === IGNORANT) this.begin(caller, callee, true);
      else if (!transmit && callee.state !== IGNORANT) this.begin(caller, callee, false);
    }
  }

  begin(src, dst, tell) {
    if (this.instant) return this.finish({ src, dst, tell });
    if (dst.busy || this.talks.length >= 16) return null;
    src.busy = dst.busy = true;
    this.talks.push({ src, dst, tell, age: 0, applied: false });
    return null;
  }

  /** The whisper reaches the ear: the state changes. Returns false if the world changed meanwhile. */
  finish(talk) {
    const { src, dst, tell } = talk;
    if (src.leftAt !== null || dst.leftAt !== null) return false;
    if (tell && dst.state === IGNORANT && src.state === SPREADER) this.setState(dst, SPREADER);
    else if (!tell && src.state === SPREADER && dst.state !== IGNORANT) this.setState(src, STIFLER);
    else return false;
    return true;
  }

  advanceTalks(dta) {
    for (const talk of this.talks) {
      talk.age += dta;
      if (!talk.applied && talk.age >= APPROACH_S) {
        talk.applied = true;
        this.finish(talk);
      }
    }
    this.talks = this.talks.filter((talk) => {
      const done = talk.age >= APPROACH_S + HOLD_S + BACK_S;
      if (done) talk.src.busy = talk.dst.busy = false;
      return !done;
    });
  }

  // ---------- one frame ----------

  /** Advance by `dt` real seconds at playback `speed`. */
  step(dt, speed = 1) {
    const anim = clamp(speed, 0.5, 2); // walking and whispering never get faster than readable
    this.time += dt * anim;
    this.clock += dt * speed;
    let left = (dt * speed) / SEC_PER_UNIT;
    while (left > 1e-9) {
      const dtm = Math.min(left, SUBSTEP);
      this.advanceRumor(dtm);
      left -= dtm;
    }
    this.advanceTalks(dt * anim);
    if (this.life.churn) this.churn(dt * anim);
    if (this.life.friends) this.churnFriends(dt * anim);
    this.dropStaleEdges();
    this.move(dt * anim);
    this.tidy();
    this.sample();
  }

  churn(dta) {
    const arrivals = 0.4; // per second
    if (this.rng() < arrivals * dta) {
      const a = this.rng() * 2 * Math.PI;
      const newcomer = this.addPerson(Math.cos(a) * (this.radius + 3), Math.sin(a) * (this.radius + 3), {
        heading: a + Math.PI + (this.rng() - 0.5),
      });
      if (newcomer) {
        newcomer.entering = true; // gets friends once inside
      }
    }
    const leave = (arrivals / this.target) * dta; // each person's chance, so the crowd stays near its size
    for (const p of this.people) {
      if (p.leftAt === null && !p.leaving && !p.busy && !p.entering && this.rng() < leave) this.send(p);
    }
  }

  churnFriends(dta) {
    const alive = this.alive().filter((p) => !p.leaving);
    const lifetime = 22; // seconds a friendship lasts on average
    const births = (TARGET_DEGREE * alive.length) / 2 / lifetime;
    if (alive.length > 2 && this.rng() < births * dta) {
      this.befriendNearest(alive[Math.floor(this.rng() * alive.length)], 1);
    }
    for (const edge of this.edges) {
      if (edge.cutAt === null && this.rng() < dta / lifetime) this.cut(edge);
    }
  }

  /** Friends who wandered far apart lose touch. */
  dropStaleEdges() {
    if (!this.life.friends) return;
    for (const edge of this.edges) {
      if (edge.cutAt === null && Math.hypot(edge.a.x - edge.b.x, edge.a.z - edge.b.z) > MAX_FRIEND_DISTANCE) {
        this.cut(edge);
      }
    }
  }

  move(dta) {
    const people = this.people;
    const walking = new Set(this.talks.flatMap((t) => [t.src, t.dst]));
    for (const p of people) {
      if (p.leftAt !== null) continue;
      const rushing = p.leaving || p.entering;
      const wants = !walking.has(p) && (this.life.walk || rushing);
      p.gait += ((wants ? 1 : 0) - p.gait) * (1 - Math.exp(-4 * dta));
      if (p.gait < 0.01) continue;
      // the turning speed drifts like a slow random process; heading is its integral
      p.turn += -1.5 * p.turn * dta + (this.rng() - 0.5) * 3.6 * Math.sqrt(dta);
      if (!rushing && Math.hypot(p.x, p.z) > this.radius - 2) {
        // near the edge steer back by speeding up the turn, never by snapping the heading
        const home = Math.atan2(-p.z, -p.x);
        p.turn += Math.atan2(Math.sin(home - p.heading), Math.cos(home - p.heading)) * 3 * dta;
      }
      p.turn = clamp(p.turn, -1.3, 1.3);
      p.heading += p.turn * dta * (rushing ? 0.2 : 1);
      const pace = (rushing ? 1.4 : p.pace) * p.gait;
      p.x += Math.cos(p.heading) * pace * dta;
      p.z += Math.sin(p.heading) * pace * dta;
      if (p.entering && Math.hypot(p.x, p.z) < this.radius - 3) {
        p.entering = false;
        this.befriendNearest(p, 2);
      }
      if (p.leaving && Math.hypot(p.x, p.z) > this.radius + 3) p.leftAt = this.time;
    }
    if (people.some((p) => p.gait > 0.01)) this.separate(people, dta);
  }

  /** Nobody walks through anybody: close people ease apart like on springs, never in one jump. */
  separate(people, dta) {
    const gap = 3.2;
    const ease = Math.min(1, 5 * dta);
    for (let i = 0; i < people.length; i++) {
      const a = people[i];
      if (a.leftAt !== null) continue;
      for (let j = i + 1; j < people.length; j++) {
        const b = people[j];
        if (b.leftAt !== null) continue;
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const d = Math.hypot(dx, dz);
        if (d >= gap || d < 1e-6) continue;
        const push = ((gap - d) / 2 / d) * ease;
        a.x -= dx * push;
        a.z -= dz * push;
        b.x += dx * push;
        b.z += dz * push;
      }
    }
  }

  /** Forget people and lines that have finished fading out. */
  tidy() {
    this.people = this.people.filter((p) => p.leftAt === null || this.time - p.leftAt < FADE_S);
    this.edges = this.edges.filter((e) => e.cutAt === null || this.time - e.cutAt < FADE_S);
  }

  sample() {
    if (this.clock < this.sampleAt) return;
    this.sampleAt = this.clock + 0.5;
    this.series.push([this.clock, ...this.counts()]);
    if (this.series.length > 240) this.series.shift();
  }

  /** 0..1 size for fading people in and out. */
  presence(person) {
    if (person.leftAt !== null) return 1 - clamp((this.time - person.leftAt) / FADE_S, 0, 1);
    return clamp((this.time - person.born) / FADE_S, 0, 1);
  }

  /** 0..1 strength for fading lines in and out. */
  lineStrength(edge) {
    if (edge.cutAt !== null) return 1 - clamp((this.time - edge.cutAt) / FADE_S, 0, 1);
    return clamp((this.time - edge.born) / FADE_S, 0, 1);
  }
}
