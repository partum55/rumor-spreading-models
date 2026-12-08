// Runs our Python package in Pyodide, off the main thread so animations never freeze.
// Protocol: main -> {id, jobs: [kwargs, ...]}; worker -> {type: "progress", text} |
// {type: "ready"} | {type: "fatal", error} | {id, ok: true, payloads} | {id, ok: false, error}.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const HOME = "/home/pyodide";

const progress = (text) => self.postMessage({ type: "progress", text });

async function init() {
  progress("Запускаю Python у браузері…");
  const pyodide = await loadPyodide({ indexURL: INDEX_URL });
  progress("Завантажую numpy, scipy і networkx…");
  // The distribution lists matplotlib (and its image libraries) as networkx dependencies,
  // but we never draw with it. Pyodide is pinned, so editing its package table is safe.
  const table = pyodide._api.lockfile_packages;
  if (table?.networkx) table.networkx.depends = [];
  await pyodide.loadPackage(["numpy", "scipy", "networkx"]);
  progress("Підключаю наш пакет…");
  const files = await (await fetch("py/files.json")).json();
  const dirs = new Set(files.map((f) => f.slice(0, f.lastIndexOf("/"))));
  for (const dir of [...dirs].sort()) {
    // mkdirTree is idempotent on existing paths
    pyodide.FS.mkdirTree(`${HOME}/${dir}`);
  }
  await Promise.all(
    files.map(async (file) => {
      const text = await (await fetch(`py/${file}`)).text();
      pyodide.FS.writeFile(`${HOME}/${file}`, text);
    }),
  );
  pyodide.runPython(`import sys; sys.path.insert(0, "${HOME}")`);
  return pyodide.pyimport("rumor_spreading_models.web");
}

const ready = init().then(
  (web) => {
    self.postMessage({ type: "ready" });
    return web;
  },
  (error) => {
    self.postMessage({ type: "fatal", error: String(error) });
    throw error;
  },
);

// a Python ValueError arrives as a long traceback; the last line is the message
const lastLine = (error) => String(error.message ?? error).trim().split("\n").pop();

self.onmessage = async ({ data: { id, jobs } }) => {
  let web;
  try {
    web = await ready;
  } catch {
    return; // the fatal message was already sent
  }
  try {
    const payloads = jobs.map((kwargs) => {
      // JS null reaches Python as JsNull, not None: leave optional arguments out instead
      const present = Object.fromEntries(Object.entries(kwargs).filter(([, v]) => v !== null));
      const result = web.run_scenario.callKwargs(present);
      const payload = result.toJs({ dict_converter: Object.fromEntries });
      result.destroy();
      return payload;
    });
    self.postMessage({ id, ok: true, payloads });
  } catch (error) {
    self.postMessage({ id, ok: false, error: lastLine(error) });
  }
};
