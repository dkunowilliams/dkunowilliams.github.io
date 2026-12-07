/*
 * mossfit-worker.js - runs the mossfit Python package (numpy + scipy, through Pyodide) in a web worker,
 * so the page stays responsive while a fit runs and the fit can be stopped.
 *
 * Page -> worker:  { type: "init", pyodideUrl, base, files }      load Python and the package files
 *                  { type: "call", id, cmd, payload }              run one mossweb command (payload is a JSON string)
 * Worker -> page:  { type: "status", text } | { type: "ready" } | { type: "error", text }
 *                  { type: "done", id, json }                      the command's JSON reply
 *                  { type: "frame" | "progress", id, ... }         progress while a command runs
 */
"use strict";

let pyodide = null;
let mossweb = null;
let currentId = null;
let ready = null;

function send(message) { self.postMessage(message); }

async function init(config) {
  send({ type: "status", text: "Loading Python..." });
  importScripts(config.pyodideUrl + "pyodide.js");
  pyodide = await loadPyodide({ indexURL: config.pyodideUrl });
  send({ type: "status", text: "Loading numpy and scipy (slow the first time only)..." });
  await pyodide.loadPackage(["numpy", "scipy"]);
  send({ type: "status", text: "Loading the fitting code..." });
  const root = "/home/pyodide/mossweb";
  pyodide.FS.mkdirTree(root + "/mossfit");
  for (const [served, target] of config.files) { // [name on the website, name in Python]
    const response = await fetch(config.base + served + (config.version ? "?v=" + config.version : "")); // the version keeps browsers from using old copies
    if (!response.ok) throw new Error("Could not load " + served + " (" + response.status + ")");
    pyodide.FS.writeFile(root + "/" + target, await response.text());
  }
  self.__mossPost = obj => send(Object.assign({ id: currentId }, obj));
  pyodide.runPython([
    "import sys, js",
    "sys.path.insert(0, '" + root + "')",
    "from pyodide.ffi import to_js",
    "import mossweb",
    "mossweb.POST = lambda d: js.__mossPost(to_js(mossweb._jsonable(d), dict_converter=js.Object.fromEntries))"
  ].join("\n"));
  mossweb = pyodide.pyimport("mossweb");
  send({ type: "ready" });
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
      send({ type: "done", id: message.id, json: JSON.stringify({ ok: false, error: "The Python code did not load: " + (error && error.message || error) }) });
      return;
    }
    currentId = message.id;
    let json;
    try {
      json = mossweb.handle(message.cmd, message.payload);
    } catch (error) {
      json = JSON.stringify({ ok: false, error: String(error && error.message || error) });
    }
    send({ type: "done", id: message.id, json });
  }
};
