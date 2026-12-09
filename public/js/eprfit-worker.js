/*
 * eprfit-worker.js - runs torchspin (the PyTorch port of EasySpin, https://github.com/follmerlab/torchspin) and the page's
 * bridge module eprts.py through Pyodide in a web worker, so the page stays responsive while a fit runs and the fit can
 * be stopped. PyTorch does not exist for the browser: torchnp.py provides the part of its API torchspin uses, on NumPy,
 * and torchspin itself is installed unchanged from PyPI (without its torch dependency).
 *
 * Page -> worker:  { type: "init", pyodideUrl, base, version, torchspin }  load Python, numpy, scipy, torchspin, eprts.py
 *                  { type: "call", id, cmd, payload, files }              run one eprts command (payload: JSON string);
 *                                                                         files: [{ name, buffer }] are written first
 * Worker -> page:  { type: "status", text } | { type: "ready" } | { type: "error", text }
 *                  { type: "done", id, json }                             the command's JSON reply
 *                  { type: "progress", id, ... }                          progress while a fit runs
 */
"use strict";

let pyodide = null;
let eprts = null;
let currentId = null;
let ready = null;
const DATA_DIR = "/home/pyodide/eprdata";

function send(message) { self.postMessage(message); }

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not load " + url.replace(/\?.*$/, "") + " (" + response.status + ")");
  return response.text();
}

async function init(config) {
  send({ type: "status", text: "Loading Python…" });
  importScripts(config.pyodideUrl + "pyodide.js");
  pyodide = await loadPyodide({ indexURL: config.pyodideUrl });
  send({ type: "status", text: "Loading numpy and scipy (slow the first time only)…" });
  await pyodide.loadPackage(["numpy", "scipy", "micropip"]);
  send({ type: "status", text: "Installing torchspin " + config.torchspin + " from PyPI…" });
  // torchspin's own dependencies are numpy, scipy (loaded above), threadpoolctl (optional) and torch (replaced by torchnp)
  await pyodide.runPythonAsync("import micropip\nawait micropip.install('torchspin==" + config.torchspin + "', deps=False)");
  send({ type: "status", text: "Loading the fitting code…" });
  const root = "/home/pyodide/eprts";
  pyodide.FS.mkdirTree(root);
  pyodide.FS.mkdirTree(DATA_DIR);
  const v = config.version ? "?v=" + config.version : ""; // the version keeps browsers from using old copies
  const [shim, bridge] = await Promise.all([fetchText(config.base + "torchnp.py" + v), fetchText(config.base + "eprts.py" + v)]);
  pyodide.FS.writeFile(root + "/torchnp.py", shim);
  pyodide.FS.writeFile(root + "/eprts.py", bridge);
  self.__eprPost = obj => send(Object.assign({ id: currentId }, obj));
  pyodide.runPython([
    "import sys, js",
    "sys.path.insert(0, '" + root + "')",
    "from pyodide.ffi import to_js",
    "import eprts",
    "eprts.DATA_DIR = '" + DATA_DIR + "'",
    "eprts.POST = lambda d: js.__eprPost(to_js(eprts._jsonable(d), dict_converter=js.Object.fromEntries))"
  ].join("\n"));
  eprts = pyodide.pyimport("eprts");
  send({ type: "ready" });
}

function writeFiles(files) {
  // a fresh folder for every spectrum, so files from an earlier one are never picked up
  for (const name of pyodide.FS.readdir(DATA_DIR)) {
    if (name !== "." && name !== "..") pyodide.FS.unlink(DATA_DIR + "/" + name);
  }
  for (const f of files) {
    const safe = String(f.name).replace(/[\/\\]/g, "_");
    pyodide.FS.writeFile(DATA_DIR + "/" + safe, new Uint8Array(f.buffer));
  }
}

self.onmessage = async event => {
  const message = event.data;
  if (message.type === "init") {
    ready = init(message).catch(error => { send({ type: "error", text: String(error && error.message || error) }); throw error; });
    return;
  }
  if (message.type === "call") {
    try {
      await ready;
    } catch (error) {
      send({ type: "done", id: message.id, json: JSON.stringify({ ok: false, error: "Python did not load: " + (error && error.message || error) }) });
      return;
    }
    currentId = message.id;
    let json;
    try {
      if (message.files && message.files.length) writeFiles(message.files);
      json = eprts.handle(message.cmd, message.payload);
    } catch (error) {
      json = JSON.stringify({ ok: false, error: String(error && error.message || error) });
    }
    send({ type: "done", id: message.id, json });
  }
};
