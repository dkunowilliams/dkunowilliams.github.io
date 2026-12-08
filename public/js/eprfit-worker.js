/*
 * eprfit-worker.js - runs EasySpyn (easyspyn, EasySpin's EPR simulators in Python, from PyPI) and the page's bridge
 * module eprweb.py through Pyodide in a web worker, so the page stays responsive while a fit runs and the fit can be stopped.
 *
 * Page -> worker:  { type: "init", pyodideUrl, base, version, easyspyn }   load Python, numpy, scipy, easyspyn and eprweb.py
 *                  { type: "call", id, cmd, payload, files }              run one eprweb command (payload: JSON string);
 *                                                                         files: [{ name, buffer }] are written first
 * Worker -> page:  { type: "status", text } | { type: "ready" } | { type: "error", text }
 *                  { type: "done", id, json }                             the command's JSON reply
 *                  { type: "progress", id, ... }                          progress while a fit runs
 */
"use strict";

let pyodide = null;
let eprweb = null;
let currentId = null;
let ready = null;
const DATA_DIR = "/home/pyodide/eprdata";

function send(message) { self.postMessage(message); }

async function init(config) {
  send({ type: "status", text: "Loading Python..." });
  importScripts(config.pyodideUrl + "pyodide.js");
  pyodide = await loadPyodide({ indexURL: config.pyodideUrl });
  send({ type: "status", text: "Loading numpy and scipy (slow the first time only)..." });
  await pyodide.loadPackage(["numpy", "scipy", "micropip"]);
  send({ type: "status", text: "Installing EasySpyn " + config.easyspyn + " from PyPI..." });
  // numba is optional for easyspyn and does not exist for Pyodide: install without dependencies (numpy and scipy are loaded)
  await pyodide.runPythonAsync([
    "import os, micropip",
    "os.environ['EASYSPYN_NUMBA'] = '0'",
    "await micropip.install('easyspyn==" + config.easyspyn + "', deps=False)"
  ].join("\n"));
  send({ type: "status", text: "Loading the fitting code..." });
  const root = "/home/pyodide/eprweb";
  pyodide.FS.mkdirTree(root);
  pyodide.FS.mkdirTree(DATA_DIR);
  const response = await fetch(config.base + "eprweb.py" + (config.version ? "?v=" + config.version : "")); // the version keeps browsers from using old copies
  if (!response.ok) throw new Error("Could not load eprweb.py (" + response.status + ")");
  pyodide.FS.writeFile(root + "/eprweb.py", await response.text());
  self.__eprPost = obj => send(Object.assign({ id: currentId }, obj));
  pyodide.runPython([
    "import sys, js",
    "sys.path.insert(0, '" + root + "')",
    "from pyodide.ffi import to_js",
    "import eprweb",
    "eprweb.DATA_DIR = '" + DATA_DIR + "'",
    "eprweb.POST = lambda d: js.__eprPost(to_js(eprweb._jsonable(d), dict_converter=js.Object.fromEntries))"
  ].join("\n"));
  eprweb = pyodide.pyimport("eprweb");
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
      json = eprweb.handle(message.cmd, message.payload);
    } catch (error) {
      json = JSON.stringify({ ok: false, error: String(error && error.message || error) });
    }
    send({ type: "done", id: message.id, json });
  }
};
