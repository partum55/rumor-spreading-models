// Runs our Python package in Pyodide, off the main thread so animations never freeze.
// Protocol: main -> {id, jobs: [kwargs, ...]}; worker -> {type: "progress", text, pct, next} |
// {type: "ready"} | {type: "fatal", error} | {id, ok: true, payloads} | {id, ok: false, error}.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const HOME = "/home/pyodide";

// pct: where the bar stands now; next: where this step ends, so the page can creep toward it
const progress = (text, pct, next) => self.postMessage({ type: "progress", text, pct, next });

// a proxy or tunnel can answer with an empty or error page: say which file and which status
async function fetchChecked(path) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  const body = await response.text();
  if (!body) throw new Error(`${path}: порожня відповідь (HTTP ${response.status})`);
  return body;
}

async function init() {
  progress("Завантажую Python для браузера…", 2, 38);
  const pyodide = await loadPyodide({ indexURL: INDEX_URL });
  progress("Завантажую numpy, scipy і networkx…", 40, 80);
  // The distribution lists matplotlib (and its image libraries) as networkx dependencies,
  // but we never draw with it. Pyodide is pinned, so editing its package table is safe.
  const table = pyodide._api.lockfile_packages;
  if (table?.networkx) table.networkx.depends = [];
  await pyodide.loadPackage(["numpy", "scipy", "networkx"]);
  progress("Підключаю нашу модель…", 82, 90);
  const files = JSON.parse(await fetchChecked("py/files.json"));
  const dirs = new Set(files.map((f) => f.slice(0, f.lastIndexOf("/"))));
  for (const dir of [...dirs].sort()) {
    // mkdirTree is idempotent on existing paths
    pyodide.FS.mkdirTree(`${HOME}/${dir}`);
  }
  let loaded = 0;
  await Promise.all(
    files.map(async (file) => {
      pyodide.FS.writeFile(`${HOME}/${file}`, await fetchChecked(`py/${file}`));
      loaded += 1;
      progress("Підключаю нашу модель…", 82 + (8 * loaded) / files.length, 90);
    }),
  );
  pyodide.runPython(`import sys; sys.path.insert(0, "${HOME}")`);
  progress("Готую обчислення…", 91, 99); // the first import of numpy and scipy is the slow part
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
