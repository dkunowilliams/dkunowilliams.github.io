/*
 * dftview-worker.js - runs dftweb.py (the DFT tool's Python: output readers, orbitals on a grid, spectra, input files and
 * the structure builder) through Pyodide in a web worker, so the page stays responsive.
 *
 * Page -> worker:  { type: "init", pyodideUrl, base, version }   load Python, numpy, dftweb.py and its fragment library
 *                  { type: "call", id, cmd, payload }            run one dftweb command (payload: JSON string)
 * Worker -> page:  { type: "status", text } | { type: "ready" } | { type: "error", text }
 *                  { type: "done", id, json }                    the command's JSON reply
 */
"use strict";

let pyodide = null;
let dftweb = null;
let ready = null;

function send(message) { self.postMessage(message); }

async function init(config) {
  send({ type: "status", text: "Loading Python..." });
  importScripts(config.pyodideUrl + "pyodide.js");
  pyodide = await loadPyodide({ indexURL: config.pyodideUrl });
  send({ type: "status", text: "Loading numpy..." });
  await pyodide.loadPackage(["numpy"]);
  const root = "/home/pyodide/dftweb";
  pyodide.FS.mkdirTree(root);
  const v = config.version ? "?v=" + config.version : ""; // the version keeps browsers from using old copies
  for (const name of ["dftweb.py", "dftfrag.json"]) {
    const response = await fetch(config.base + name + v);
    if (!response.ok) throw new Error("Could not load " + name + " (" + response.status + ")");
    pyodide.FS.writeFile(root + "/" + name, await response.text());
  }
  pyodide.runPython(["import sys", "sys.path.insert(0, '" + root + "')", "import dftweb"].join("\n"));
  dftweb = pyodide.pyimport("dftweb");
  send({ type: "ready" });
}

self.onmessage = async event => {
  const message = event.data;
  if (message.type === "init") {
    ready = init(message).catch(error => { send({ type: "error", text: String(error && error.message || error) }); throw error; });
    return;
  }
  if (message.type !== "call") return;
  try {
    await ready;
  } catch (error) {
    send({ type: "done", id: message.id, json: JSON.stringify({ ok: false, error: "Python did not load: " + (error && error.message || error) }) });
    return;
  }
  let json;
  try {
    json = dftweb.handle(message.cmd, message.payload);
  } catch (error) {
    json = JSON.stringify({ ok: false, error: String(error && error.message || error) });
  }
  send({ type: "done", id: message.id, json });
};
