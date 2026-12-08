// Small pictures for the answer cards. Each returns an SVG string (viewBox 120 x 80).
// Elements with class "anim" move only while their card is hovered or chosen (see style.css).
const BLUE = "#257de0";
const ORANGE = "#f47230";
const GREEN = "#00b894";
const INK = "#2b2620";

const svg = (body) => `<svg viewBox="0 0 120 80" aria-hidden="true">${body}</svg>`;

function person(x, y, color, scale = 1, delay = 0) {
  return `<g transform="translate(${x} ${y}) scale(${scale})"><g class="anim bob" style="animation-delay:${delay}s">
    <ellipse cy="8" rx="6" ry="2" fill="${INK}" opacity=".13"/><rect x="-5" y="-9" width="10" height="16" rx="5" fill="${color}"/><circle cy="-13" r="4.6" fill="${color}"/></g></g>`;
}

/** n people standing about: more dots, bigger crowd. */
export function crowd(count) {
  const layout = { 100: [6, 2, 0.95], 200: [8, 3, 0.7], 300: [10, 4, 0.55] }[count];
  const [cols, rows, scale] = layout;
  const out = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = 14 + ((c + (r % 2) * 0.5) * 92) / cols + 6;
      const y = 26 + (r * 40) / Math.max(rows - 1, 1) + (rows === 2 ? 4 : 0);
      const hot = r === Math.floor(rows / 2) && c === Math.floor(cols / 2);
      out.push(person(x, y, hot ? ORANGE : BLUE, scale, ((r * cols + c) % 7) * 0.12));
    }
  }
  return svg(out.join(""));
}

/** A speaker with 1 to 4 sound arcs reaching a listener: how eagerly the rumor is told. */
export function voice(level) {
  const arcs = Array.from({ length: level }, (_, i) => {
    const k = i + 1;
    return `<path class="anim arc" style="animation-delay:${i * 0.22}s" d="M${34 + k * 9} ${42 - k * 6} q 7 ${k * 6} 0 ${k * 12}" fill="none" stroke="${ORANGE}" stroke-width="3.2" stroke-linecap="round"/>`;
  });
  return svg(person(24, 46, ORANGE, 1.5) + arcs.join("") + person(98, 46, BLUE, 1.5, 0.3));
}

/** A speech bubble whose dots fade: 0 never, 1 sometimes, 2 quickly. */
export function forget(level) {
  const cls = ["", " slow", " fast"][level];
  const dots = [44, 60, 76].map((x, i) => `<circle class="anim${level ? " dim" + cls : ""}" style="animation-delay:${i * 0.25}s" cx="${x}" cy="34" r="4.5" fill="${ORANGE}"/>`);
  return svg(`
    <g class="anim${level ? " dim" + cls : ""}"><path d="M26 18 h68 a10 10 0 0 1 10 10 v14 a10 10 0 0 1 -10 10 h-40 l-12 12 v-12 h-16 a10 10 0 0 1 -10 -10 v-14 a10 10 0 0 1 10 -10z"
      fill="#fff" stroke="${ORANGE}" stroke-width="3"/></g>${dots.join("")}`);
}

/** Ten people, some already sure it is untrue (green) and so silent. */
export function belief(silent) {
  const quiet = { 0: [], 2: [3, 6], 5: [1, 3, 5, 7, 9] }[silent];
  const out = [];
  for (let i = 0; i < 10; i++) {
    const x = 22 + (i % 5) * 19;
    const y = i < 5 ? 28 : 62;
    out.push(person(x, y, quiet.includes(i) ? GREEN : BLUE, 1.15, (i % 5) * 0.15));
  }
  return svg(out.join(""));
}

const HUMP = "M8 66 C 34 66, 40 14, 62 14 S 92 66, 114 66";

/** The same rumor curve, cut by a refutation: never, early, or too late. */
export function refute(kind) {
  if (kind === "none") {
    return svg(`<path d="${HUMP}" fill="none" stroke="${ORANGE}" stroke-width="4.5" stroke-linecap="round"/>
      <line x1="8" y1="68" x2="114" y2="68" stroke="#d9d2c0" stroke-width="2"/>`);
  }
  const at = kind === "early" ? 34 : 76;
  const cut = kind === "early"
    ? "M8 66 C 22 66, 28 56, 34 46 C 44 52, 56 62, 76 66 L 114 66"
    : "M8 66 C 34 66, 40 14, 62 14 C 70 14, 74 26, 76 36 C 86 50, 98 64, 114 66";
  return svg(`<path d="${HUMP}" fill="none" stroke="#cfc7b4" stroke-width="3.5" stroke-dasharray="2 6" stroke-linecap="round"/>
    <path d="${cut}" fill="none" stroke="${ORANGE}" stroke-width="4.5" stroke-linecap="round"/>
    <line class="anim flag" x1="${at}" y1="10" x2="${at}" y2="68" stroke="${INK}" stroke-width="2.5" stroke-dasharray="4 4"/>
    <circle class="anim flag" cx="${at}" cy="10" r="6" fill="${INK}"/>
    <line x1="8" y1="68" x2="114" y2="68" stroke="#d9d2c0" stroke-width="2"/>`);
}

/** 3D: a cube on the ground; 2D: a flat scheme of dots and lines. */
export function dimension(is3d) {
  if (is3d) {
    return svg(`<g class="anim tilt"><path d="M60 14 L94 32 L60 50 L26 32z" fill="#cfe3fb"/><path d="M26 32 L60 50 V70 L26 52z" fill="${BLUE}"/>
      <path d="M94 32 L60 50 V70 L94 52z" fill="#1c5fb0"/></g>`);
  }
  return svg(`<g stroke="#cfc7b4" stroke-width="2"><line x1="26" y1="22" x2="62" y2="40"/><line x1="62" y1="40" x2="96" y2="20"/><line x1="62" y1="40" x2="80" y2="64"/><line x1="26" y1="22" x2="34" y2="60"/></g>
    <circle class="anim bob" cx="26" cy="22" r="7" fill="${BLUE}"/><circle class="anim bob" style="animation-delay:.2s" cx="62" cy="40" r="8" fill="${ORANGE}"/>
    <circle class="anim bob" style="animation-delay:.4s" cx="96" cy="20" r="7" fill="${BLUE}"/><circle class="anim bob" style="animation-delay:.1s" cx="80" cy="64" r="7" fill="${GREEN}"/>
    <circle class="anim bob" style="animation-delay:.3s" cx="34" cy="60" r="7" fill="${BLUE}"/>`);
}

/** Tools of the playground: tell, add, send away. */
export function tool(kind) {
  const mark = {
    rumor: `<g class="anim arc"><path d="M74 26 q 8 8 0 16" fill="none" stroke="${ORANGE}" stroke-width="4" stroke-linecap="round"/></g>`,
    add: `<path d="M84 24 v18 M75 33 h18" stroke="${GREEN}" stroke-width="5" stroke-linecap="round"/>`,
    remove: `<path d="M75 33 h18" stroke="#d9534f" stroke-width="5" stroke-linecap="round"/>`,
  }[kind];
  return svg(person(46, 44, kind === "rumor" ? ORANGE : BLUE, 1.9) + mark);
}

export function dice() {
  return `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3.5" y="3.5" width="17" height="17" rx="4"/><circle cx="8.5" cy="8.5" r="1" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1" fill="currentColor"/><circle cx="15.5" cy="8.5" r="1" fill="currentColor"/><circle cx="8.5" cy="15.5" r="1" fill="currentColor"/></svg>`;
}

// ---------- pictures for the ready scenarios (viewBox 220 x 160, like the doors of the home page) ----------
const ground = `<ellipse cx="110" cy="142" rx="98" ry="13" fill="#efe7d3"/>`;
const walker = (x, y, color, cls, scale = 1) =>
  `<g transform="translate(${x} ${y}) scale(${scale})"><g class="${cls}"><ellipse cy="12" rx="9" ry="3" fill="${INK}" opacity=".14"/>
    <rect x="-8" y="-14" width="16" height="26" rx="8" fill="${color}"/><circle cy="-21" r="7.5" fill="${color}"/></g></g>`;

/** kind: bank, fake, gossip or late. */
export function presetArt(kind) {
  const wrap = (body) => `<svg viewBox="0 0 220 160" aria-hidden="true">${body}</svg>`;
  if (kind === "bank") {
    return wrap(`${ground}
      <polygon points="110,18 176,50 44,50" fill="${INK}"/><rect x="48" y="52" width="124" height="8" rx="2" fill="#4a4238"/>
      ${[58, 86, 114, 142].map((x) => `<rect x="${x}" y="64" width="14" height="52" rx="3" fill="#fff" stroke="#d9d2c0" stroke-width="2"/>`).join("")}
      <rect x="42" y="118" width="136" height="10" rx="3" fill="${INK}"/>
      <circle cx="110" cy="38" r="8" fill="${ORANGE}"/><text x="110" y="42.5" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">$</text>
      <circle class="coin c1" cx="92" cy="30" r="6" fill="#f4b400"/><circle class="coin c2" cx="128" cy="30" r="6" fill="#f4b400"/>
      ${walker(22, 118, ORANGE, "dash-r")}${walker(198, 120, BLUE, "dash-l")}${walker(184, 130, BLUE, "dash-l d2", 0.9)}`);
  }
  if (kind === "fake") {
    const heart = (x, y, cls, d) => `<g transform="translate(${x} ${y})"><path class="${cls}" style="animation-delay:${d}s" d="M0 -4 C -7 -12 -16 -2 0 9 C 16 -2 7 -12 0 -4z" fill="${ORANGE}"/></g>`;
    return wrap(`${ground}
      <rect x="74" y="12" width="72" height="136" rx="15" fill="#fff" stroke="${INK}" stroke-width="3.5"/>
      <rect x="86" y="30" width="48" height="30" rx="6" fill="#dcebfc"/><circle cx="96" cy="40" r="4" fill="${BLUE}"/><path d="M86 60 l14 -12 l10 8 l8 -6 l16 10z" fill="${BLUE}" opacity=".5"/>
      <rect x="86" y="68" width="48" height="5" rx="2.5" fill="#d9d2c0"/><rect x="86" y="79" width="34" height="5" rx="2.5" fill="#d9d2c0"/>
      <rect x="86" y="96" width="48" height="16" rx="8" fill="${ORANGE}"/><circle cx="96" cy="104" r="3" fill="#fff"/><rect x="104" y="102" width="24" height="4" rx="2" fill="#fff"/>
      ${heart(56, 110, "float f1", 0)}${heart(164, 96, "float f2", 0.9)}${heart(52, 62, "float f3", 1.7)}${heart(170, 50, "float f4", 0.4)}`);
  }
  if (kind === "gossip") {
    const spots = Array.from({ length: 6 }, (_, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / 6;
      return [110 + 70 * Math.cos(a), 84 + 34 * Math.sin(a)];
    });
    const arcs = spots.map(([x, y], i) => {
      const [nx, ny] = spots[(i + 1) % 6];
      const cx = (x + nx) / 2 + (x + nx - 220) * 0.12;
      const cy = (y + ny) / 2 + (y + ny - 168) * 0.35 - 6;
      return `<path class="whisper" style="animation-delay:${i * 0.45}s" d="M${x} ${y - 10} Q ${cx} ${cy - 12} ${nx} ${ny - 10}" fill="none" stroke="${ORANGE}" stroke-width="3" stroke-linecap="round" stroke-dasharray="5 6"/>`;
    });
    const people = spots.map(([x, y], i) => walker(x, y + 6, i === 0 ? ORANGE : BLUE, `who w${(i % 3) + 1}`, i === 0 ? 1.1 : 1));
    return wrap(`${ground}<ellipse cx="110" cy="92" rx="70" ry="30" fill="none" stroke="#e0d6bd" stroke-width="1.5" stroke-dasharray="3 6"/>${arcs.join("")}${people.join("")}`);
  }
  // late: the same hump twice, a clock that keeps running, and a refutation after the peak
  return wrap(`${ground}
    <path d="M14 134 C 44 134, 56 62, 90 62 S 136 134, 168 134" fill="none" stroke="#cfc7b4" stroke-width="4" stroke-dasharray="2 7" stroke-linecap="round"/>
    <path class="curve c1" pathLength="1" d="M14 134 C 44 134, 56 62, 90 62 C 102 62, 108 82, 112 98 C 124 120, 144 130, 206 134" fill="none" stroke="${ORANGE}" stroke-width="5" stroke-linecap="round"/>
    <line class="flag" x1="112" y1="34" x2="112" y2="136" stroke="${INK}" stroke-width="3" stroke-dasharray="5 5"/><circle class="flag" cx="112" cy="34" r="7" fill="${INK}"/>
    <g transform="translate(172 44)"><circle r="28" fill="#fff" stroke="${INK}" stroke-width="4"/>
      <line x1="0" y1="-20" x2="0" y2="-24" stroke="${INK}" stroke-width="3"/><line x1="20" y1="0" x2="24" y2="0" stroke="${INK}" stroke-width="3"/>
      <line x1="0" y1="20" x2="0" y2="24" stroke="${INK}" stroke-width="3"/><line x1="-20" y1="0" x2="-24" y2="0" stroke="${INK}" stroke-width="3"/>
      <line class="hand" x1="0" y1="0" x2="0" y2="-17" stroke="${ORANGE}" stroke-width="4" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="10" y2="6" stroke="${INK}" stroke-width="4" stroke-linecap="round"/><circle r="3.5" fill="${INK}"/></g>`);
}
