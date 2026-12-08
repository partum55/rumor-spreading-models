// Run with: node app/world.test.mjs
// The playground rules must agree with the closed formulas the Python package is tested against.
import assert from "node:assert/strict";
import { IGNORANT, SPREADER, STIFLER, World } from "./world.js";

/** Everyone knows everyone, nobody moves: the well-mixed case. Returns the share who ever heard the rumor. */
function wellMixedRun({ rho, delta = 0, seed, people = 150 }) {
  const world = new World({ people, seed, rho, delta, instant: true });
  world.life = { walk: false, churn: false, friends: false };
  world.linkAll();
  world.seed(world.people[0]);
  for (let guard = 0; guard < 5000 && world.spreaders().length > 0; guard++) world.step(0.05, 1);
  const [ignorant, spreaders, stiflers] = world.counts();
  assert.equal(spreaders, 0, "the rumor must die out");
  assert.equal(ignorant + stiflers, people);
  return stiflers / people;
}

/** Root of R = 1 - exp(-(1 + rho) R), the final size of Maki-Thompson with one initial spreader in a large crowd. */
function finalSize(rho) {
  let r = 0.9;
  for (let i = 0; i < 200; i++) r = 1 - Math.exp(-(1 + rho) * r);
  return r;
}

function meanOfBigOutbreaks(rho) {
  const sizes = [];
  for (let seed = 1; seed <= 60; seed++) sizes.push(wellMixedRun({ rho, seed }));
  const big = sizes.filter((x) => x > 0.2); // the rest died after a few calls
  return big.reduce((a, b) => a + b, 0) / big.length;
}

assert.ok(Math.abs(finalSize(1) - 0.797) < 1e-3);
for (const rho of [1, 3]) {
  const got = meanOfBigOutbreaks(rho);
  assert.ok(Math.abs(got - finalSize(rho)) < 0.03, `rho=${rho}: ${got.toFixed(3)} vs ${finalSize(rho).toFixed(3)}`);
}

// forgetting alone ends the rumor when nobody can be told
{
  const world = new World({ people: 1, seed: 3, rho: 3, delta: 2, instant: true });
  world.life = { walk: false, churn: false, friends: false };
  world.seed(world.people[0]);
  for (let i = 0; i < 400; i++) world.step(0.05, 1);
  assert.deepEqual(world.counts(), [0, 0, 1]);
}

// the animated world: a whisper changes the listener only on arrival, and nobody is left busy afterwards
{
  const world = new World({ people: 2, seed: 5, rho: 50, instant: false });
  world.life = { walk: false, churn: false, friends: false };
  const [a, b] = world.people;
  world.link(a, b);
  world.seed(a);
  let sawWalking = false;
  for (let i = 0; i < 80 && b.state === IGNORANT; i++) { // the first call comes after a random wait
    world.step(0.05, 1);
    sawWalking ||= world.talks.length > 0 && b.state === IGNORANT;
  }
  assert.ok(sawWalking, "the teller walks over before the listener hears");
  assert.equal(b.state, SPREADER);
  for (let i = 0; i < 60; i++) world.step(0.05, 1);
  assert.ok(!a.busy && !b.busy || world.talks.length > 0);
}

// people who leave take their friendships along and never stay busy
{
  const world = new World({ people: 10, seed: 2, rho: 3, instant: false });
  world.life = { walk: false, churn: false, friends: false };
  const [gone] = world.people;
  world.send(gone, { instantly: true });
  assert.equal(gone.nbrs.size, 0);
  assert.ok(world.people.every((p) => !p.nbrs.has(gone)));
}

// everyone is always in exactly one state
{
  const world = new World({ people: 60, seed: 9, rho: 3, delta: 0.2 });
  world.seed(world.people[3]);
  for (let i = 0; i < 1200; i++) {
    world.step(1 / 30, 2);
    const [x, y, z] = world.counts();
    assert.equal(x + y + z, world.alive().length);
  }
  assert.ok(world.alive().length > 20, "the crowd stays alive");
  assert.ok(world.people.every((p) => [IGNORANT, SPREADER, STIFLER].includes(p.state)));
}

console.log("world.js: ok");
