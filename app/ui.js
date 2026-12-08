// Shared form controls: a one-of-many group (radio semantics, arrow keys) and an on/off switch.

/**
 * One answer out of several. `options`: [{ label, hint?, html?, value }].
 * Options with `art` (an SVG string, plus `tone` and `soft` colors) become picture cards.
 * variant: "art" (grid of picture cards), "cards" (plain radio cards), "list" (one column), "seg" (segmented bar).
 * Returns { sync } to repaint after the state changed elsewhere.
 */
export function radioGroup(host, options, { isOn, onPick, label, variant = "cards" }) {
  host.replaceChildren();
  host.className = `opts ${variant}`;
  host.style.setProperty("--n", options.length);
  host.setAttribute("role", "radiogroup");
  if (label) host.setAttribute("aria-label", label);
  const buttons = options.map((option) => {
    const el = document.createElement("button");
    el.type = "button";
    el.className = "opt";
    el.setAttribute("role", "radio");
    const text = `<b>${option.label}</b>${option.hint ? `<span>${option.hint}</span>` : ""}`;
    if (option.art) {
      // a card with a living picture on top, tinted like the doors of the home page
      el.classList.add("has-art");
      el.style.setProperty("--tone", option.tone ?? "#2b2620");
      el.style.setProperty("--soft", option.soft ?? "#f1ece0");
      el.innerHTML = `<span class="opt-art">${option.art}</span><span class="opt-text">${text}</span><i class="opt-check"></i>`;
    } else {
      el.innerHTML = option.html ?? text;
    }
    el.onclick = () => {
      onPick(option.value);
      sync();
    };
    host.append(el);
    return el;
  });
  function sync() {
    const on = options.findIndex((o) => isOn(o.value));
    buttons.forEach((el, i) => {
      el.setAttribute("aria-checked", String(i === on));
      el.tabIndex = i === on || (on < 0 && i === 0) ? 0 : -1; // one tab stop for the whole group
    });
  }
  host.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const at = buttons.indexOf(document.activeElement);
    const next = buttons[(at + step + buttons.length) % buttons.length];
    next.focus();
    next.click();
  };
  sync();
  return { sync };
}

/** A labelled on/off switch. `get`/`set` hold the state, `disabled` (optional) says when it cannot be changed. */
export function switchRow(host, { label, hint, get, set, disabled = () => false }) {
  const el = document.createElement("button");
  el.type = "button";
  el.className = "switch";
  el.setAttribute("role", "switch");
  el.innerHTML = `<span class="switch-text"><b>${label}</b>${hint ? `<span>${hint}</span>` : ""}</span><i class="switch-track"><i class="switch-knob"></i></i>`;
  el.onclick = () => {
    set(!get());
    sync();
  };
  function sync() {
    el.setAttribute("aria-checked", String(get()));
    el.disabled = disabled();
  }
  host.append(el);
  sync();
  return { sync };
}
