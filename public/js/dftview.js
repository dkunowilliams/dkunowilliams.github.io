/*
 * dftview.js - the DFT input builder and output viewer: a 3D molecule builder (draw atoms and bonds, attach groups and
 * ligands, add hydrogens, clean up, set bond lengths, angles and dihedrals), Gaussian and ORCA input files, and the
 * results of a calculation (optimization steps, vibrations, IR/Raman/UV-Vis/ECD spectra, excited states, orbitals,
 * charges). The chemistry runs in Python (public/py/dftweb.py) in a web worker (dftview-worker.js); this file draws.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ELEMENTS, SYMBOLS, readCif, readRes, readXyz, readCube, isosurface, fragmentsOf, eigSym } from './molformats.js?v=5';

const $ = id => document.getElementById(id);
const root = $('dv');
const view = $('dv-view');
const tip = $('dv-tip');
const say = text => { $('dv-status').textContent = text; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const HARTREE_KCAL = 627.509474;

// ------------------------------------------------------------------ the Python worker
const client = (() => {
  let worker = null, nextId = 1;
  const pending = new Map();
  function failAll(error) { pending.forEach(p => p.reject(error)); pending.clear(); }
  function start() {
    if (worker) return;
    worker = new Worker(root.dataset.worker);
    worker.onmessage = event => {
      const m = event.data;
      if (m.type === 'status') { say(m.text); return; }
      if (m.type === 'ready') { say('Python is ready.'); return; }
      if (m.type === 'error') { failAll(new Error(m.text)); worker = null; return; }
      const p = pending.get(m.id);
      if (p && m.type === 'done') { pending.delete(m.id); p.resolve(m.json); }
    };
    worker.onerror = event => { failAll(new Error(event.message || 'The Python worker failed.')); };
    worker.postMessage({ type: 'init', pyodideUrl: root.dataset.pyodide, base: root.dataset.py, version: root.dataset.v || '' });
  }
  return {
    call(cmd, payload) {
      start();
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        worker.postMessage({ type: 'call', id, cmd, payload: JSON.stringify(payload || {}) });
      }).then(json => {
        const reply = JSON.parse(json);
        if (!reply.ok) throw new Error(reply.error);
        return reply.result;
      });
    },
  };
})();
const py = (cmd, payload) => client.call(cmd, payload);

// ------------------------------------------------------------------ three.js
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#ffffff');
const camera = new THREE.OrthographicCamera(-10, 10, 10, -10, -500, 500);
camera.position.set(0, 0, 50);
scene.add(camera);
scene.add(new THREE.AmbientLight(0xffffff, 1.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(-3, 4, 6);
camera.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xffffff, 0.5);
fillLight.position.set(4, -2, 3);
camera.add(fillLight);
const molGroup = new THREE.Group(), surfGroup = new THREE.Group(), labelGroup = new THREE.Group();
const selGroup = new THREE.Group(), arrowGroup = new THREE.Group(), tempGroup = new THREE.Group();
const lineGroup = new THREE.Group(); // hydrogen bonds and distance lines
scene.add(molGroup, surfGroup, labelGroup, selGroup, arrowGroup, tempGroup, lineGroup);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.zoomToCursor = true;
controls.enableRotate = false;
let frameHalf = 8;
let renderPending = false;
function requestRender() {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => { renderPending = false; draw(); });
}
function draw() { styleFrame(); renderer.render(scene, camera); }
controls.addEventListener('change', requestRender);
function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = w + 'px';
  renderer.domElement.style.height = h + 'px';
  const aspect = w / h;
  // frameHalf fits the shorter side of the viewer
  const hx = aspect >= 1 ? frameHalf * aspect : frameHalf, hy = aspect >= 1 ? frameHalf : frameHalf / aspect;
  camera.left = -hx; camera.right = hx;
  camera.top = hy; camera.bottom = -hy;
  camera.updateProjectionMatrix();
  requestRender();
}
new ResizeObserver(resize).observe(view);
const section = root.closest('details');
if (section) section.addEventListener('toggle', () => { if (section.open) resize(); });

// rotation: a trackball that follows the pointer (as in the structure viewer); Shift spins in the screen plane
const rotQ = new THREE.Quaternion(), rotAxis = new THREE.Vector3(), rotOffset = new THREE.Vector3();
// turns the view about the screen centre, or about pivot (a world point that then stays put on screen)
function rotateView(axisCam, angle, pivot) {
  if (!(Math.abs(angle) > 1e-6)) return;
  rotAxis.copy(axisCam).normalize().applyQuaternion(camera.quaternion);
  rotQ.setFromAxisAngle(rotAxis, -angle);
  if (pivot) controls.target.sub(pivot).applyQuaternion(rotQ).add(pivot);
  rotOffset.copy(camera.position).sub(pivot || controls.target).applyQuaternion(rotQ);
  camera.position.copy(pivot || controls.target).add(rotOffset);
  camera.up.applyQuaternion(rotQ);
  camera.lookAt(controls.target);
  requestRender();
}

// ------------------------------------------------------------------ the molecule
// atoms: [{ el, pos: [x, y, z] }], bonds: [[i, j, order]]
let mol = { atoms: [], bonds: [] };
let undoStack = [], redoStack = [];
let selection = [];
let mode = 'select', drawElement = 'C', drawOrder = 1;
let frozen = [];
let scanDef = null;
let fragHint = false;
let atomColors = null;      // per-atom color override (charges)
let atomLabels = null;      // per-atom text (charges)
let displaced = null;       // per-atom positions while a vibration plays
const snapshot = () => JSON.stringify(mol);
function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 100) undoStack.shift(); redoStack = []; }
function setMol(m, { undo = true, keepSel = false } = {}) {
  if (undo) pushUndo();
  mol = { atoms: m.atoms.map(a => ({ el: a.el, pos: a.pos.slice() })), bonds: m.bonds.map(b => [b[0], b[1], b[2] || 1]) };
  if (sizeResult) { sizeResult = null; drawSizeBox(); }
  if (!keepSel) selection = [];
  selection = selection.filter(i => i < mol.atoms.length);
  frozen = frozen.filter(i => i < mol.atoms.length);
  rebuild();
  inputChanged();
}
const packAtoms = () => mol.atoms.map(a => [a.el, a.pos[0], a.pos[1], a.pos[2]]);
const fromPy = r => ({ atoms: r.atoms.map(a => ({ el: a[0], pos: [a[1], a[2], a[3]] })), bonds: (r.bonds || []).map(b => [b[0], b[1], b[2] || 1]) });

// CYLview-like looks: 'cyl' (glossy grey carbons, dark bonds) and 'houk' (Houkmol: white matte atoms, black bonds,
// quadrant lines); both are drawn with outlines
const LOOKS = { cyl: { C: '#a3a3a3', H: '#f2f2f2', bond: '#3a3a3a', bondR: 0.095 }, houk: { C: '#eeeeee', H: '#ffffff', bond: '#141414', bondR: 0.075 } };
const styleName = () => $('dv-style').value;
const look = () => LOOKS[styleName()] || null;
function atomRadius(el) {
  const e = ELEMENTS[el] || ELEMENTS.X;
  const style = styleName();
  if (style === 'space') return e.vdw;
  if (style === 'stick') return 0.12;
  if (look()) return el === 'H' ? 0.17 : Math.min(0.38, 0.19 + 0.13 * e.cov);
  return el === 'H' ? 0.2 : Math.min(0.42, 0.14 + 0.2 * e.cov);
}
const SPHERE = new THREE.SphereGeometry(1, 32, 22);
const CYL = new THREE.CylinderGeometry(1, 1, 1, 16, 1, false);
const matCache = new Map();
function material(color) {
  const style = styleName();
  const key = (style === 'cyl' || style === 'houk' ? style : '') + color;
  if (!matCache.has(key)) {
    matCache.set(key, style === 'cyl' ? new THREE.MeshPhongMaterial({ color, shininess: 120, specular: 0x8a8a8a })
      : style === 'houk' ? new THREE.MeshPhongMaterial({ color, shininess: 20, specular: 0x161616 })
        : new THREE.MeshPhongMaterial({ color, shininess: 60, specular: 0x333333 }));
  }
  return matCache.get(key);
}
// colors: charges (while that tab is open), then one atom's own color, then the element's chosen color, then the style's
const elementColors = {};  // element -> color chosen with the Color control
const styleColor = el => (look() && look()[el]) || (ELEMENTS[el] || ELEMENTS.X).color;
const colorOf = i => (atomColors && atomColors[i]) || mol.atoms[i].color || elementColors[mol.atoms[i].el] || styleColor(mol.atoms[i].el);

// outlines (a black shell drawn from the inside) and quadrant lines (two tilted great circles facing the viewer);
// both are screen effects, sized in screen pixels each frame and left out of the GLB model
const OUTLINE_MAT = new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide });
const RING = new THREE.TorusGeometry(1, 0.04, 6, 72);
const RING_MAT = new THREE.MeshBasicMaterial({ color: 0x141414 });
const noPick = () => {};
let outlines = [], ringSets = [], surfOutlines = [];
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const TILT = 0.45;
const QA = new THREE.Quaternion().setFromUnitVectors(Z_AXIS, new THREE.Vector3(Math.cos(TILT), 0, Math.sin(TILT)));
const QB = new THREE.Quaternion().setFromUnitVectors(Z_AXIS, new THREE.Vector3(0, Math.cos(TILT), Math.sin(TILT)));
const qTmp = new THREE.Quaternion();
let molRadius = 5;
const pixelWorld = () => (camera.right - camera.left) / camera.zoom / Math.max(1, view.clientWidth);
function styleFrame() {
  const px = pixelWorld();
  // about 1.7 screen pixels, but never more than 7.5 % of the atom's radius (small atoms on a zoomed-out view)
  outlines.forEach(({ o, r }) => { const w = Math.max(0.8 * px, Math.min(1.7 * px, 0.075 * r)); o.scale.setScalar((r + w) / r); });
  surfOutlines.forEach(m => { m.material.uniforms.w.value = 1.8 * px * m.userData.sign; });
  if (ringSets.length) {
    qTmp.copy(camera.quaternion).multiply(QA);
    const qb = camera.quaternion.clone().multiply(QB);
    ringSets.forEach(g => { g.children[0].quaternion.copy(qTmp); g.children[1].quaternion.copy(qb); });
  }
  const f = parseFloat($('dv-fog').value) || 0;
  if (f > 0) {
    if (!scene.fog) scene.fog = new THREE.Fog(scene.background.getHex(), 1, 2);
    const dist = camera.position.distanceTo(controls.target);
    scene.fog.near = dist - molRadius * 0.15;
    scene.fog.far = dist + molRadius * (1.15 + 5 * (1 - f) * (1 - f));
  } else if (scene.fog) {
    scene.fog = null;
  }
}
let atomMeshes = [], bondMeshes = []; // bondMeshes: { meshes: [[m1, m2], ...], bond index }

function currentPos() { return displaced || mol.atoms.map(a => a.pos); }
function rebuild() {
  fillColorTargets();
  molGroup.clear(); labelGroup.clear();
  atomMeshes = []; bondMeshes = []; outlines = []; ringSets = [];
  const style = $('dv-style').value;
  const withOutline = $('dv-outline').checked, withRings = $('dv-quadrants').checked && style !== 'space';
  mol.atoms.forEach((a, i) => {
    const m = new THREE.Mesh(SPHERE, material(colorOf(i)));
    const r = atomRadius(a.el);
    m.scale.set(r, r, r);
    m.userData.atom = i;
    m.name = 'atom' + (i + 1);
    if (withOutline) {
      const o = new THREE.Mesh(SPHERE, OUTLINE_MAT);
      o.raycast = noPick; o.userData.screenOnly = true;
      m.add(o);
      outlines.push({ o, r });
    }
    if (withRings) {
      const g = new THREE.Group();
      g.userData.screenOnly = true;
      for (let q = 0; q < 2; q++) { const ring = new THREE.Mesh(RING, RING_MAT); ring.raycast = noPick; g.add(ring); }
      m.add(g);
      ringSets.push(g);
    }
    molGroup.add(m);
    atomMeshes.push(m);
  });
  if (mol.atoms.length) {
    const c = [0, 1, 2].map(k => mol.atoms.reduce((t, a) => t + a.pos[k], 0) / mol.atoms.length);
    molRadius = Math.max(1, ...mol.atoms.map(a => Math.hypot(a.pos[0] - c[0], a.pos[1] - c[1], a.pos[2] - c[2])));
  }
  const lk = look();
  if (style !== 'space') {
    mol.bonds.forEach((b, k) => {
      const n = b[2] >= 3 ? 3 : b[2] >= 1.5 ? 2 : 1;
      const parts = [];
      for (let s = 0; s < n; s++) {
        const half = [0, 1].map(h => {
          const m = new THREE.Mesh(CYL, material(lk && !atomColors ? lk.bond : colorOf(b[h])));
          m.userData.bond = k;
          m.name = `bond${k + 1}_${s + 1}${'ab'[h]}`;
          molGroup.add(m);
          return m;
        });
        parts.push(half);
      }
      bondMeshes.push({ parts, k, dashed: b[2] === 1.5 });
    });
  }
  placeAll();
  rebuildLabels();
  rebuildSelection();
  updateLegend();
}
function bondOffsetDir(b, P) {
  const [i, j] = b;
  const d = new THREE.Vector3().subVectors(new THREE.Vector3(...P[j]), new THREE.Vector3(...P[i])).normalize();
  // in the plane of a neighbouring atom when there is one, else facing the viewer
  let ref = null;
  for (const c of mol.bonds) {
    const o = c[0] === i && c[1] !== j ? c[1] : c[1] === i && c[0] !== j ? c[0] : c[0] === j && c[1] !== i ? c[1] : c[1] === j && c[0] !== i ? c[0] : -1;
    if (o >= 0) { ref = new THREE.Vector3(...P[o]).sub(new THREE.Vector3(...P[i])); break; }
  }
  if (!ref) ref = new THREE.Vector3(0, 0, 1).applyQuaternion(camera.quaternion).cross(d);
  const off = ref.sub(d.clone().multiplyScalar(ref.dot(d)));
  if (off.lengthSq() < 1e-8) off.set(1, 0, 0).cross(d);
  return off.normalize();
}
const UP = new THREE.Vector3(0, 1, 0);
function placeCyl(m, a, b, r) {
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  m.position.copy(a).addScaledVector(d, 0.5);
  m.quaternion.setFromUnitVectors(UP, d.normalize());
  m.scale.set(r, len, r);
}
function placeAll() {
  const P = currentPos();
  atomMeshes.forEach((m, i) => m.position.set(...P[i]));
  const style = $('dv-style').value;
  const R = style === 'stick' ? 0.12 : look() ? look().bondR : 0.075;
  bondMeshes.forEach(({ parts, k, dashed }) => {
    const b = mol.bonds[k];
    const pa = new THREE.Vector3(...P[b[0]]), pb = new THREE.Vector3(...P[b[1]]);
    const n = parts.length;
    const off = n > 1 ? bondOffsetDir(b, P) : null;
    const r = n === 1 ? R : R * 0.6;
    const gap = n === 1 ? 0 : 0.13;
    parts.forEach((half, s) => {
      const shift = n === 1 ? 0 : n === 2 ? (s === 0 ? -gap / 2 : gap / 2) * 1.6 : (s - 1) * gap * 1.4;
      const a = pa.clone(), c = pb.clone();
      if (off) { a.addScaledVector(off, shift); c.addScaledVector(off, shift); }
      const mid = a.clone().add(c).multiplyScalar(0.5);
      placeCyl(half[0], a, mid, s === 1 && dashed ? r * 0.55 : r);
      placeCyl(half[1], mid, c, s === 1 && dashed ? r * 0.55 : r);
    });
  });
  drawLines(P);
  labelGroup.children.forEach(sp => { const i = sp.userData.atom; if (i !== undefined && P[i]) sp.position.set(...P[i]); });
  selGroup.children.forEach(sp => { const i = sp.userData.atom; if (i !== undefined && P[i]) sp.position.set(...P[i]); });
  requestRender();
}

// labels (atom numbers, charges)
function labelTexture(text, color) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const font = 'bold 48px Helvetica, Arial, sans-serif';
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  c.width = w; c.height = 64;
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 8; ctx.strokeStyle = 'rgba(255,255,255,0.9)';
  ctx.strokeText(text, 8, 34);
  ctx.fillStyle = color; ctx.fillText(text, 8, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return { tex, aspect: w / 64 };
}
function labelSprite(text, color, height, pos, atom) {
  const { tex, aspect } = labelTexture(text, color);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, transparent: true, fog: false }));
  sp.scale.set(height * aspect, height, 1);
  sp.center.set(-0.15, 0.5);
  sp.position.set(...pos);
  sp.renderOrder = 10;
  sp.userData.atom = atom;
  return sp;
}
function rebuildLabels() {
  labelGroup.clear();
  const P = currentPos();
  const nums = $('dv-numbers').checked;
  mol.atoms.forEach((a, i) => {
    const parts = [];
    if (nums) parts.push(a.el + (i + 1));
    if (atomLabels && atomLabels[i] !== undefined) parts.push(atomLabels[i]);
    if (parts.length) labelGroup.add(labelSprite(parts.join(' '), '#111', 0.42, P[i], i));
  });
}
// hydrogen bonds (dotted) and distance lines (dashed or dotted, with the distance in the line's color)
let distLines = []; // { i, j, color, kind }
const LINE_MAT = new Map();
const lineMat = color => { if (!LINE_MAT.has(color)) LINE_MAT.set(color, new THREE.MeshBasicMaterial({ color })); return LINE_MAT.get(color); };
const labelCache = new Map();
function cachedLabel(text, color) {
  const key = color + '|' + text;
  if (!labelCache.has(key)) {
    if (labelCache.size > 400) { labelCache.forEach(v => { v.mat.map.dispose(); v.mat.dispose(); }); labelCache.clear(); }
    const { tex, aspect } = labelTexture(text, color);
    labelCache.set(key, { mat: new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, transparent: true, fog: false }), aspect });
  }
  return labelCache.get(key);
}
const vA = new THREE.Vector3(), vB = new THREE.Vector3(), vD = new THREE.Vector3();
function brokenLine(pa, pb, color, kind, radius) {
  vD.subVectors(pb, pa);
  const L = vD.length();
  if (L < 1e-6) return;
  vD.divideScalar(L);
  const dot = kind === 'dot';
  const dash = dot ? 0 : 0.14, gap = dot ? 0.13 : 0.09, period = dash + gap;
  const n = Math.max(1, Math.floor((L + gap) / period));
  const start = (L - (n * period - gap)) / 2;
  for (let k = 0; k < n; k++) {
    const t = start + k * period;
    if (dot) {
      const m = new THREE.Mesh(SPHERE, lineMat(color));
      m.scale.setScalar(radius * 1.25);
      m.position.copy(pa).addScaledVector(vD, t + radius);
      lineGroup.add(m);
    } else {
      const m = new THREE.Mesh(CYL, lineMat(color));
      vA.copy(pa).addScaledVector(vD, t); vB.copy(pa).addScaledVector(vD, t + dash);
      placeCyl(m, vA, vB, radius);
      lineGroup.add(m);
    }
  }
}
function hydrogenBonds(P) {
  const acc = new Set(['N', 'O', 'F']);
  const out = [];
  const nb = mol.atoms.map(() => []);
  mol.bonds.forEach(b => { nb[b[0]].push(b[1]); nb[b[1]].push(b[0]); });
  mol.atoms.forEach((h, i) => {
    if (h.el !== 'H' || nb[i].length !== 1 || !acc.has(mol.atoms[nb[i][0]].el)) return;
    const d = nb[i][0];
    mol.atoms.forEach((a, j) => {
      if (j === d || !acc.has(a.el) || nb[i].includes(j)) return;
      const r = Math.hypot(P[j][0] - P[i][0], P[j][1] - P[i][1], P[j][2] - P[i][2]);
      if (r < 1.5 || r > 2.6) return;
      const u = [0, 1, 2].map(k => P[d][k] - P[i][k]), v = [0, 1, 2].map(k => P[j][k] - P[i][k]);
      const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (Math.hypot(...u) * Math.hypot(...v));
      if (cos < Math.cos(120 * Math.PI / 180)) out.push([i, j]);
    });
  });
  return out;
}
function drawLines(P) {
  lineGroup.clear();
  const ends = (i, j) => {
    const pa = new THREE.Vector3(...P[i]), pb = new THREE.Vector3(...P[j]);
    const d = pb.clone().sub(pa).normalize();
    return [pa.clone().addScaledVector(d, atomRadius(mol.atoms[i].el) * 0.95), pb.clone().addScaledVector(d, -atomRadius(mol.atoms[j].el) * 0.95)];
  };
  if ($('dv-hbonds').checked && mol.atoms.length) hydrogenBonds(P).forEach(([i, j]) => { const [a, b] = ends(i, j); brokenLine(a, b, '#333333', 'dot', 0.03); });
  distLines = distLines.filter(l => l.i < mol.atoms.length && l.j < mol.atoms.length);
  distLines.forEach(l => {
    const [a, b] = ends(l.i, l.j);
    brokenLine(a, b, l.color, l.kind, 0.032);
    if (l.kind === 'dashonly') return;
    const r = Math.hypot(P[l.j][0] - P[l.i][0], P[l.j][1] - P[l.i][1], P[l.j][2] - P[l.i][2]);
    const { mat, aspect } = cachedLabel(r.toFixed(2), l.color);
    const sp = new THREE.Sprite(mat);
    sp.scale.set(0.42 * aspect, 0.42, 1);
    sp.center.set(-0.1, -0.1);
    sp.position.copy(a).add(b).multiplyScalar(0.5);
    sp.renderOrder = 10;
    lineGroup.add(sp);
  });
}

function rebuildSelection() {
  if ($('dv-color-target').value === 'sel') syncColorPick();
  selGroup.clear();
  const P = currentPos();
  const ring = new THREE.MeshBasicMaterial({ color: 0xffb000, transparent: true, opacity: 0.45, depthWrite: false });
  const fz = new THREE.MeshBasicMaterial({ color: 0x3399ff, transparent: true, opacity: 0.35, depthWrite: false });
  selection.forEach((i, k) => {
    const m = new THREE.Mesh(SPHERE, ring);
    const r = atomRadius(mol.atoms[i].el) + 0.12;
    m.scale.set(r, r, r);
    m.position.set(...P[i]);
    m.userData.atom = i;
    selGroup.add(m);
    if (selection.length > 4) return;
    const sp = labelSprite(String(k + 1), '#b36b00', 0.38, P[i], i);
    sp.center.set(1.3, -0.3);
    selGroup.add(sp);
  });
  frozen.forEach(i => {
    if (!mol.atoms[i]) return;
    const m = new THREE.Mesh(SPHERE, fz);
    const r = atomRadius(mol.atoms[i].el) + 0.06;
    m.scale.set(r, r, r);
    m.position.set(...P[i]);
    m.userData.atom = i;
    selGroup.add(m);
  });
  showMeasure();
  requestRender();
}
function updateLegend() {
  const n = mol.atoms.length;
  if (!n) { $('dv-legend').textContent = ''; return; }
  const count = {};
  mol.atoms.forEach(a => { count[a.el] = (count[a.el] || 0) + 1; });
  const keys = Object.keys(count).sort();
  const order = count.C ? ['C', 'H'].filter(k => count[k]).concat(keys.filter(k => k !== 'C' && k !== 'H')) : keys;
  $('dv-legend').innerHTML = order.map(k => k + (count[k] > 1 ? '<sub>' + count[k] + '</sub>' : '')).join('') + ` · ${n} atoms`;
}

function fitView(keepDirection) {
  const P = mol.atoms.map(a => a.pos);
  if (!P.length) { controls.target.set(0, 0, 0); frameHalf = 5; camera.zoom = 1; camera.updateProjectionMatrix(); resize(); return; }
  const c = [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length);
  let R = 0;
  P.forEach(p => { R = Math.max(R, Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])); });
  molRadius = Math.max(1, R);
  frameHalf = Math.max(R + 1.8, 4);
  const target = new THREE.Vector3(...c);
  let dir = camera.position.clone().sub(controls.target).normalize();
  let up = camera.up.clone();
  if (!keepDirection && P.length > 2) {
    const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    P.forEach(p => { const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i * 3 + j] += d[i] * d[j]; });
    const e = eigSym(cov);
    const order = [0, 1, 2].sort((x, y) => e.values[x] - e.values[y]);
    dir = new THREE.Vector3(...e.vectors[order[0]]).normalize();
    up = new THREE.Vector3(...e.vectors[order[1]]);
    up.addScaledVector(dir, -up.dot(dir)).normalize();
  }
  controls.target.copy(target);
  camera.position.copy(target).addScaledVector(dir, 50);
  camera.up.copy(up);
  camera.lookAt(target);
  camera.zoom = 1;
  camera.updateProjectionMatrix();
  resize();
}

// ------------------------------------------------------------------ picking and the mouse
const raycaster = new THREE.Raycaster();
function ndc(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  return new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
}
function pick(e) {
  raycaster.setFromCamera(ndc(e), camera);
  const hit = raycaster.intersectObjects(molGroup.children, false)[0];
  if (!hit) return null;
  if (hit.object.userData.atom !== undefined) return { atom: hit.object.userData.atom };
  if (hit.object.userData.bond !== undefined) return { bond: hit.object.userData.bond };
  return null;
}
function planePoint(e, through) {
  raycaster.setFromCamera(ndc(e), camera);
  const n = new THREE.Vector3(0, 0, 1).applyQuaternion(camera.quaternion);
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(n, through || controls.target);
  const p = new THREE.Vector3();
  raycaster.ray.intersectPlane(plane, p);
  return [p.x, p.y, p.z];
}

let gesture = null; // { x, y, kind: 'rotate' | 'bond' | 'move' | 'pan', from, roll }
const pointers = new Set();
renderer.domElement.addEventListener('pointerdown', e => {
  pointers.add(e.pointerId);
  if (e.button === 0 && (e.ctrlKey || e.metaKey) && e.pointerType !== 'touch' && pointers.size === 1) {
    // ⌘-drag (Ctrl-drag) pans the view, like the right button
    gesture = { x: e.clientX, y: e.clientY, kind: 'pan' };
    controls.enabled = false;
    return;
  }
  const plain = e.pointerType === 'touch' || (e.button === 0 && !e.ctrlKey && !e.metaKey);
  if (!plain || pointers.size > 1) { gesture = null; return; }
  const hit = mode === 'draw' || mode === 'move' ? pick(e) : null;
  if (mode === 'move' && hit && hit.atom !== undefined) {
    // drag an atom, the selection or the atom's molecule (Chemcraft's drag atoms / fragments / molecules)
    const what = $('dv-move-what').value;
    let set = [hit.atom];
    // a selected atom brings the other selected atoms along, apart from the rest of their molecule
    if (what !== 'atom' && selection.includes(hit.atom)) set = selection.slice();
    else if (what === 'molecule') set = moleculeOf(hit.atom);
    stopVibration();
    gesture = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, kind: 'move', set, atom: hit.atom, moved: false, undo: snapshot() };
    controls.enabled = false;
    return;
  }
  if (hit && hit.atom !== undefined && !e.shiftKey && mode === 'draw') {
    gesture = { x: e.clientX, y: e.clientY, kind: 'bond', from: hit.atom, moved: false };
    controls.enabled = false;
  } else {
    gesture = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, kind: 'rotate', roll: e.shiftKey };
  }
});
renderer.domElement.addEventListener('pointermove', e => {
  if (gesture && pointers.has(e.pointerId)) {
    const rect = renderer.domElement.getBoundingClientRect();
    if (gesture.kind === 'rotate') {
      const size = Math.min(rect.width, rect.height) || 1;
      const dx = e.clientX - gesture.x, dy = e.clientY - gesture.y;
      if (!dx && !dy) return;
      if (gesture.roll || e.shiftKey) {
        const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2;
        let a = Math.atan2(e.clientY - cy, e.clientX - cx) - Math.atan2(gesture.y - cy, gesture.x - cx);
        if (a > Math.PI) a -= 2 * Math.PI; else if (a < -Math.PI) a += 2 * Math.PI;
        rotateView(new THREE.Vector3(0, 0, 1), -a);
      } else rotateView(new THREE.Vector3(dy, dx, 0), Math.hypot(dx, dy) / size * Math.PI);
      gesture.x = e.clientX; gesture.y = e.clientY;
      return;
    }
    if (gesture.kind === 'move') { moveDrag(e); return; }
    if (gesture.kind === 'pan') {
      const k = pixelWorld(), dx = e.clientX - gesture.x, dy = e.clientY - gesture.y;
      const shift = new THREE.Vector3(-dx * k, dy * k, 0).applyQuaternion(camera.quaternion);
      camera.position.add(shift); controls.target.add(shift);
      camera.updateMatrixWorld(); controls.update();
      gesture.x = e.clientX; gesture.y = e.clientY;
      requestRender();
      return;
    }
    if (Math.hypot(e.clientX - gesture.x, e.clientY - gesture.y) > 5) gesture.moved = true;
    if (gesture.moved) { // rubber band from the atom
      tempGroup.clear();
      const a = new THREE.Vector3(...mol.atoms[gesture.from].pos);
      const target = pick(e);
      const b = target && target.atom !== undefined ? new THREE.Vector3(...mol.atoms[target.atom].pos) : new THREE.Vector3(...planePoint(e, a));
      const g = new THREE.BufferGeometry().setFromPoints([a, b]);
      const line = new THREE.Line(g, new THREE.LineDashedMaterial({ color: 0xc4520a, dashSize: 0.15, gapSize: 0.08, depthTest: false }));
      line.computeLineDistances();
      line.renderOrder = 11;
      tempGroup.add(line);
      requestRender();
    }
    return;
  }
  hover(e);
});
renderer.domElement.addEventListener('pointerup', e => {
  pointers.delete(e.pointerId);
  const g = gesture;
  gesture = null;
  controls.enabled = true;
  tempGroup.clear(); requestRender();
  if (!g) return;
  if (g.kind === 'move') {
    if (!g.moved) { const at = selection.indexOf(g.atom); if (at >= 0) selection.splice(at, 1); else { if (selection.length >= 4 && !e.shiftKey) selection = []; selection.push(g.atom); } rebuildSelection(); return; }
    undoStack.push(g.undo); if (undoStack.length > 100) undoStack.shift(); redoStack = [];
    rebondMoved(g.set);
    afterEdit(true);
    return;
  }
  if (g.kind === 'pan') return;
  if (g.kind === 'bond') {
    const hit = pick(e);
    if (!g.moved) { clickAtom(g.from, e); return; }
    if (hit && hit.atom !== undefined && hit.atom !== g.from) { makeBond(g.from, hit.atom); return; }
    if (!hit) { // a new atom where the pointer was let go, bonded to the first
      const p = planePoint(e, new THREE.Vector3(...mol.atoms[g.from].pos));
      const a = mol.atoms[g.from].pos;
      const d = Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2]) || 1;
      const L = ((ELEMENTS[mol.atoms[g.from].el] || ELEMENTS.X).cov + (ELEMENTS[drawElement] || ELEMENTS.X).cov) * (drawOrder === 2 ? 0.875 : drawOrder === 3 ? 0.785 : 1);
      const pos = [0, 1, 2].map(k => a[k] + (p[k] - a[k]) / d * L);
      pushUndo();
      mol.atoms.push({ el: drawElement, pos });
      mol.bonds.push([g.from, mol.atoms.length - 1, drawOrder]);
      afterEdit();
    }
    return;
  }
  if (Math.hypot(e.clientX - g.sx, e.clientY - g.sy) > 5) return; // a rotation, not a click
  const hit = pick(e);
  if (hit && hit.atom !== undefined) clickAtom(hit.atom, e);
  else if (hit && hit.bond !== undefined) clickBond(hit.bond, e);
  else clickEmpty(e);
});
renderer.domElement.addEventListener('pointercancel', e => { pointers.delete(e.pointerId); gesture = null; controls.enabled = true; });
renderer.domElement.addEventListener('contextmenu', e => e.preventDefault());
renderer.domElement.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
let hoverAt = 0;
function hover(e) {
  if (e.buttons) { tip.style.display = 'none'; return; }
  const now = performance.now();
  if (now - hoverAt < 40) return;
  hoverAt = now;
  const hit = pick(e);
  if (!hit) { tip.style.display = 'none'; return; }
  let text;
  if (hit.atom !== undefined) {
    const a = mol.atoms[hit.atom];
    text = `${a.el}${hit.atom + 1}`;
    if (atomLabels && atomLabels[hit.atom] !== undefined) text += ' · ' + atomLabels[hit.atom];
  } else {
    const b = mol.bonds[hit.bond];
    const p = mol.atoms[b[0]].pos, q = mol.atoms[b[1]].pos;
    text = `${mol.atoms[b[0]].el}${b[0] + 1}–${mol.atoms[b[1]].el}${b[1] + 1} ${Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]).toFixed(3)} Å · order ${b[2]}`;
  }
  const rect = view.getBoundingClientRect();
  tip.textContent = text;
  tip.style.left = (e.clientX - rect.left + 12) + 'px';
  tip.style.top = (e.clientY - rect.top + 12) + 'px';
  tip.style.display = 'block';
}

function moleculeOf(i) {
  const nb = mol.atoms.map(() => []);
  mol.bonds.forEach(b => { nb[b[0]].push(b[1]); nb[b[1]].push(b[0]); });
  const seen = new Set([i]), stack = [i];
  while (stack.length) { const a = stack.pop(); nb[a].forEach(b => { if (!seen.has(b)) { seen.add(b); stack.push(b); } }); }
  return [...seen];
}
const mvRight = new THREE.Vector3(), mvUp = new THREE.Vector3(), mvBack = new THREE.Vector3(), mvQ = new THREE.Quaternion();
function moveDrag(e) {
  const g = gesture;
  const dx = e.clientX - g.x, dy = e.clientY - g.y;
  if (!dx && !dy) return;
  if (Math.hypot(e.clientX - g.sx, e.clientY - g.sy) > 3) g.moved = true;
  const px = pixelWorld();
  mvRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
  mvUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
  mvBack.set(0, 0, 1).applyQuaternion(camera.quaternion);
  const P = g.set.map(i => mol.atoms[i].pos);
  if (e.shiftKey && g.set.length > 1) {
    // turn about the centre of the dragged atoms, like the view's trackball
    const c = [0, 1, 2].map(k => P.reduce((t, p) => t + p[k], 0) / P.length);
    const size = Math.min(view.clientWidth, view.clientHeight) || 1;
    const axis = new THREE.Vector3(dy, dx, 0).normalize().applyQuaternion(camera.quaternion);
    mvQ.setFromAxisAngle(axis, Math.hypot(dx, dy) / size * Math.PI);
    const v = new THREE.Vector3();
    g.set.forEach(i => { const p = mol.atoms[i].pos; v.set(p[0] - c[0], p[1] - c[1], p[2] - c[2]).applyQuaternion(mvQ); mol.atoms[i].pos = [c[0] + v.x, c[1] + v.y, c[2] + v.z]; });
  } else {
    // in the screen plane; with Alt (Option) up and down moves toward and away from the viewer
    const d = e.altKey ? mvBack.clone().multiplyScalar(-dy * px) : mvRight.clone().multiplyScalar(dx * px).addScaledVector(mvUp, -dy * px);
    g.set.forEach(i => { const p = mol.atoms[i].pos; mol.atoms[i].pos = [p[0] + d.x, p[1] + d.y, p[2] + d.z]; });
  }
  g.x = e.clientX; g.y = e.clientY;
  placeAll();
  rebuildSelection();
}
// after a drag: bonds from the moved atoms to the others break when stretched past 1.3 times the covalent
// distance, and form (single) when a moved atom comes within 1.15 times it of another atom
function rebondMoved(set) {
  const moved = new Set(set), cov = i => (ELEMENTS[mol.atoms[i].el] || ELEMENTS.X).cov;
  const dist = (i, j) => { const a = mol.atoms[i].pos, b = mol.atoms[j].pos; return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); };
  mol.bonds = mol.bonds.filter(([i, j]) => moved.has(i) === moved.has(j) || dist(i, j) <= 1.3 * (cov(i) + cov(j)));
  const has = new Set(mol.bonds.map(([i, j]) => Math.min(i, j) + ',' + Math.max(i, j)));
  set.forEach(i => mol.atoms.forEach((_, j) => {
    if (moved.has(j) || mol.atoms[i].el === 'H' && mol.atoms[j].el === 'H') return;
    if (!has.has(Math.min(i, j) + ',' + Math.max(i, j)) && dist(i, j) < 1.15 * (cov(i) + cov(j))) { mol.bonds.push([i, j, 1]); has.add(Math.min(i, j) + ',' + Math.max(i, j)); }
  }));
}
function afterEdit(keepSel) {
  if (!keepSel) selection = selection.filter(i => i < mol.atoms.length);
  if (sizeResult) { sizeResult = null; drawSizeBox(); }
  stopVibration();
  atomColors = null; atomLabels = null;
  rebuild();
  inputChanged();
}
async function busy(text, fn) {
  say(text);
  try { const r = await fn(); return r; } catch (err) { say('Error: ' + err.message); throw err; }
}
async function applyPy(cmd, payload, message) {
  const r = await busy(message || 'Working…', () => py(cmd, Object.assign({ atoms: packAtoms(), bonds: mol.bonds }, payload)));
  pushUndo();
  const m = fromPy(r);
  m.atoms.forEach((a, i) => { const o = mol.atoms[i]; if (o && o.color && o.el === a.el) a.color = o.color; }); // keep chosen colors
  mol = m;
  afterEdit();
  keepInView();
  return r;
}
// zoom out (keeping the direction) when atoms leave the view; zoom in when a small molecule is lost in it
function keepInView() {
  if (!mol.atoms.length) return;
  const w = renderer.domElement.clientWidth || 1, h = renderer.domElement.clientHeight || 1;
  let out = false, ext = 0;
  const c = controls.target;
  mol.atoms.forEach(a => {
    const v = new THREE.Vector3(...a.pos).project(camera);
    if (Math.abs(v.x) > 0.92 || Math.abs(v.y) > 0.92) out = true;
    ext = Math.max(ext, Math.hypot(a.pos[0] - c.x, a.pos[1] - c.y, a.pos[2] - c.z));
  });
  const half = frameHalf / camera.zoom * Math.min(1, w / h);
  if (out || (mol.atoms.length > 3 && ext < half * 0.25)) fitView(true);
}
function clickAtom(i, e) {
  if (mode === 'select') {
    const at = selection.indexOf(i);
    if (at >= 0) selection.splice(at, 1);
    else { if (selection.length >= 4 && !e.shiftKey) selection = []; selection.push(i); }
    rebuildSelection();
    return;
  }
  if (mode === 'delete') { deleteAtoms([i]); return; }
  if (mode === 'draw') {
    // an atom of another element becomes the chosen element (its hydrogens refilled); one of the same element,
    // or any atom with Shift or Alt, gets a new atom bonded to it
    if (mol.atoms[i].el !== drawElement && !e.shiftKey && !e.altKey) {
      const was = mol.atoms[i].el;
      applyPy('setel', { at: i, element: drawElement, fix_h: $('dv-fix-h').checked }, `Making ${was}${i + 1} ${drawElement}…`)
        .then(() => say(`${was}${i + 1} is now ${drawElement}${$('dv-fix-h').checked ? ', with its hydrogens refilled' : ''}. Shift-click an atom to bond a new ${drawElement} to it instead.`)).catch(() => {});
      return;
    }
    applyPy('attach', { at: i, element: drawElement, order: drawOrder }, 'Adding ' + drawElement + '…').then(() => say(`Added ${drawElement}${mol.atoms.length}.`)).catch(() => {});
    return;
  }
  if (mode === 'fragment') {
    const name = $('dv-fragment').value;
    applyPy('fragment', { at: i, name }, 'Attaching ' + name + '…').then(() => say(`Attached ${$('dv-fragment').selectedOptions[0].textContent}.`)).catch(() => {});
  }
}
function clickBond(k, e) {
  if (mode === 'delete') { pushUndo(); mol.bonds.splice(k, 1); afterEdit(); return; }
  if (mode === 'draw') {
    pushUndo();
    const b = mol.bonds[k];
    b[2] = b[2] >= 3 ? 1 : b[2] >= 2 ? 3 : b[2] === 1.5 ? 2 : 2;
    afterEdit(true);
    say(`Bond order ${b[2]}.`);
    return;
  }
  if (mode === 'select') { // select both atoms
    const b = mol.bonds[k];
    selection = [b[0], b[1]];
    rebuildSelection();
  }
}
function clickEmpty(e) {
  if (mode === 'draw') {
    pushUndo();
    mol.atoms.push({ el: drawElement, pos: planePoint(e) });
    afterEdit();
    if (mol.atoms.length === 1) say('Click the atom to add bonded atoms, or drag from it.');
    return;
  }
  if (mode === 'fragment') {
    const name = $('dv-fragment').value;
    applyPy('fragment', { at: null, name, pos: planePoint(e) }, 'Placing ' + name + '…').catch(() => {});
    return;
  }
  if (mode === 'select' && selection.length) { selection = []; rebuildSelection(); }
}
function makeBond(i, j) {
  pushUndo();
  const k = mol.bonds.findIndex(b => (b[0] === i && b[1] === j) || (b[0] === j && b[1] === i));
  if (k >= 0) mol.bonds[k][2] = drawOrder; else mol.bonds.push([i, j, drawOrder]);
  afterEdit(true);
}
function deleteAtoms(list) {
  if (!list.length) return;
  pushUndo();
  const gone = new Set(list);
  const map = [];
  let n = 0;
  mol.atoms.forEach((_, i) => { map[i] = gone.has(i) ? -1 : n++; });
  mol.atoms = mol.atoms.filter((_, i) => !gone.has(i));
  mol.bonds = mol.bonds.filter(b => !gone.has(b[0]) && !gone.has(b[1])).map(b => [map[b[0]], map[b[1]], b[2]]);
  selection = selection.filter(i => !gone.has(i)).map(i => map[i]);
  frozen = frozen.filter(i => !gone.has(i)).map(i => map[i]);
  afterEdit(true);
}

// ------------------------------------------------------------------ measurements
const vsub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vcross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vnorm = a => Math.hypot(a[0], a[1], a[2]);
function measure(sel, P = mol.atoms.map(a => a.pos)) {
  const p = sel.map(i => P[i]);
  if (sel.length === 2) return vnorm(vsub(p[1], p[0]));
  if (sel.length === 3) { const u = vsub(p[0], p[1]), v = vsub(p[2], p[1]); return Math.acos(Math.max(-1, Math.min(1, vdot(u, v) / vnorm(u) / vnorm(v)))) * 180 / Math.PI; }
  const b0 = vsub(p[0], p[1]), b1 = vsub(p[2], p[1]), b2 = vsub(p[3], p[2]);
  const n1 = vcross(b0, b1), n2 = vcross(b1, b2);
  const m1 = vcross(n1, b1.map(v => v / vnorm(b1)));
  return -Math.atan2(vdot(m1, n2), vdot(n1, n2)) * 180 / Math.PI;
}
const atomName = i => mol.atoms[i].el + (i + 1);
function showMeasure() {
  const out = $('dv-measure');
  out.replaceChildren();
  if (selection.length < 2) {
    out.textContent = selection.length === 1 ? `Selected ${atomName(selection[0])}. Select 2, 3 or 4 atoms to measure and set a bond length, angle or dihedral.` : '';
    return;
  }
  if (selection.length > 4) {
    out.textContent = `${selection.length} atoms selected (Move mode can drag them as a group; Delete removes them).`;
    return;
  }
  const kind = ['', '', 'Distance', 'Angle', 'Dihedral'][selection.length];
  const unit = selection.length === 2 ? 'Å' : '°';
  const v = measure(selection);
  out.append(`${kind} ${selection.map(atomName).join('–')}: ${v.toFixed(selection.length === 2 ? 3 : 1)} ${unit}  `);
  const input = document.createElement('input');
  input.type = 'number'; input.step = 'any'; input.value = v.toFixed(selection.length === 2 ? 3 : 1);
  input.style.width = '6rem';
  input.setAttribute('aria-label', 'New value');
  const btn = document.createElement('button');
  btn.type = 'button'; btn.textContent = 'Set';
  btn.title = 'Moves the part of the molecule on the side of the last selected atom';
  const go = () => {
    const val = parseFloat(input.value);
    if (!Number.isFinite(val)) return;
    const sel = selection.slice();
    applyPy('setgeom', { sel, value: val }, 'Setting ' + kind.toLowerCase() + '…').then(() => { selection = sel; rebuildSelection(); say(`${kind} set to ${val} ${unit}.`); }).catch(() => {});
  };
  btn.addEventListener('click', go);
  input.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
  out.append(input, ' ', btn);
}

// ------------------------------------------------------------------ atom colors
function fillColorTargets() {
  const sel = $('dv-color-target'), keep = sel.value;
  const els = [...new Set(mol.atoms.map(a => a.el))].sort((a, b) => (a === 'C' ? -1 : b === 'C' ? 1 : a.localeCompare(b)));
  const want = ['sel', ...els.map(e => 'el:' + e)].join('|');
  if (sel.dataset.list === want) return;
  sel.dataset.list = want;
  sel.innerHTML = '<option value="sel">selected atoms</option>' + els.map(e => `<option value="el:${e}">all ${e}</option>`).join('');
  sel.value = [...sel.options].some(o => o.value === keep) ? keep : 'sel';
}
function syncColorPick() {
  const t = $('dv-color-target').value;
  let c = null;
  if (t.startsWith('el:')) c = elementColors[t.slice(3)] || styleColor(t.slice(3));
  else if (selection.length) c = colorOf(selection[0]);
  if (c) $('dv-color-pick').value = '#' + new THREE.Color(c).getHexString();
}
$('dv-color-target').addEventListener('change', syncColorPick);
$('dv-color-pick').addEventListener('input', () => {
  const t = $('dv-color-target').value, c = $('dv-color-pick').value;
  if (t.startsWith('el:')) elementColors[t.slice(3)] = c;
  else if (selection.length) selection.forEach(i => { mol.atoms[i].color = c; });
  else { say('Select atoms first (Select mode, click them), or choose an element in the Color list.'); return; }
  rebuild();
});
$('dv-color-reset').addEventListener('click', () => {
  const t = $('dv-color-target').value;
  if (t.startsWith('el:')) delete elementColors[t.slice(3)];
  else if (selection.length) selection.forEach(i => { delete mol.atoms[i].color; });
  else { Object.keys(elementColors).forEach(k => delete elementColors[k]); mol.atoms.forEach(a => delete a.color); }
  syncColorPick();
  rebuild();
});

// ------------------------------------------------------------------ toolbar
const COMMON = ['H', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Br', 'I', 'B'];
COMMON.forEach(el => {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'dv-el'; b.textContent = el; b.dataset.el = el;
  b.style.setProperty('--el', (ELEMENTS[el] || ELEMENTS.X).color);
  b.addEventListener('click', () => setElement(el));
  $('dv-elements').appendChild(b);
});
SYMBOLS.forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = s; $('dv-element').appendChild(o); });
$('dv-element').addEventListener('change', () => setElement($('dv-element').value));
function setElement(el) {
  drawElement = el;
  $('dv-element').value = el;
  root.querySelectorAll('.dv-el').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.el === el)));
  if (mode !== 'draw') setMode('draw');
}
function setMode(m) {
  mode = m;
  root.querySelectorAll('.dv-mode').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  view.dataset.mode = m;
  const hints = {
    select: 'Select: click atoms to measure them (Shift-click to select more than four); drag to rotate.',
    draw: `Draw ${drawElement}: click empty space for a new atom, click an atom of another element to make it ${drawElement} (or one that is ${drawElement} to bond a new ${drawElement} to it; Shift-click always bonds a new one), drag from atom to atom for a bond, click a bond to change its order.`,
    fragment: 'Fragment: click an atom to attach the chosen group (a hydrogen is replaced), or empty space to place it alone.',
    delete: 'Delete: click an atom or a bond.',
    move: 'Move: drag an atom (or the selected atoms, or its whole molecule, as chosen beside the button); Shift-drag turns them, Alt-drag moves them toward or away from you; click to select.',
  };
  say(hints[m]);
}
root.querySelectorAll('.dv-mode').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
root.querySelectorAll('.dv-order').forEach(b => b.addEventListener('click', () => {
  drawOrder = +b.dataset.order;
  root.querySelectorAll('.dv-order').forEach(c => c.setAttribute('aria-pressed', String(c === b)));
  if (mode !== 'draw') setMode('draw');
}));
setElement('C'); setMode('select');
$('dv-fragment').addEventListener('change', () => { if (mode !== 'fragment') setMode('fragment'); });
$('dv-addh').addEventListener('click', () => {
  if (!mol.atoms.length) return;
  applyPy('addh', {}, 'Adding hydrogens…').then(r => say(`Added ${r.added} hydrogen${r.added === 1 ? '' : 's'}.`)).catch(() => {});
});
$('dv-clean').addEventListener('click', () => {
  if (mol.atoms.length < 2) return;
  const fixed = $('dv-fix-sel').checked ? selection.slice() : [];
  applyPy('clean', { fixed }, 'Cleaning up the geometry…').then(() => say('Geometry cleaned up (a quick force field: check it, then optimize with DFT).')).catch(() => {});
});
function undo() {
  if (!undoStack.length) return;
  redoStack.push(snapshot());
  mol = JSON.parse(undoStack.pop());
  afterEdit();
}
function redo() {
  if (!redoStack.length) return;
  undoStack.push(snapshot());
  mol = JSON.parse(redoStack.pop());
  afterEdit();
}
$('dv-undo').addEventListener('click', undo);
$('dv-redo').addEventListener('click', redo);
$('dv-clear').addEventListener('click', () => { setMol({ atoms: [], bonds: [] }); clearSurfaces(); fitView(); setMode('draw'); });
$('dv-fit').addEventListener('click', () => fitView(true));
$('dv-style').addEventListener('change', () => {
  // the CYLview looks come with their outlines (and Houkmol with quadrant lines); the plain styles without
  const st = styleName();
  $('dv-outline').checked = st === 'cyl' || st === 'houk';
  $('dv-quadrants').checked = st === 'houk';
  if (st === 'cyl' && !(parseFloat($('dv-fog').value) > 0)) $('dv-fog').value = 0.35;
  if (st !== 'cyl' && st !== 'houk') $('dv-fog').value = 0;
  rebuild(); drawSurfaces();
});
$('dv-outline').addEventListener('change', () => { rebuild(); drawSurfaces(); });
$('dv-quadrants').addEventListener('change', rebuild);
$('dv-fog').addEventListener('input', requestRender);
$('dv-hbonds').addEventListener('change', () => placeAll());
$('dv-line-add').addEventListener('click', () => {
  if (selection.length !== 2) { say('Select two atoms (Select mode) for a distance line.'); return; }
  const [i, j] = selection;
  distLines = distLines.filter(l => !((l.i === i && l.j === j) || (l.i === j && l.j === i)));
  distLines.push({ i, j, color: $('dv-line-color').value, kind: $('dv-line-kind').value });
  placeAll();
});
$('dv-line-clear').addEventListener('click', () => { distLines = []; placeAll(); });
$('dv-numbers').addEventListener('change', () => { rebuildLabels(); requestRender(); });
document.addEventListener('keydown', e => {
  if (!section || !section.open) return;
  const t = e.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
  const r = view.getBoundingClientRect();
  if (r.bottom < 0 || r.top > window.innerHeight) return; // the viewer is off screen
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if ((e.key === 'Delete' || e.key === 'Backspace') && selection.length) { e.preventDefault(); deleteAtoms(selection.slice()); return; }
  const m = { s: 'select', d: 'draw', f: 'fragment', x: 'delete', m: 'move' }[e.key.toLowerCase()];
  if (m) setMode(m);
});

// SMILES, structure viewer, xyz and PNG
$('dv-smiles-go').addEventListener('click', async () => {
  const smiles = $('dv-smiles').value.trim();
  if (!smiles) return;
  try {
    const r = await busy('Building from SMILES…', () => py('smiles', { smiles }));
    setMol(fromPy(r));
    $('dv-in-charge').value = r.charge; $('dv-in-mult').value = r.mult;
    clearSurfaces(); fitView();
    say(`Built ${smiles}: ${r.atoms.length} atoms (a quick force-field geometry${r.note ? '; ' + r.note : ''}).`);
  } catch (e) { /* said */ }
});
$('dv-smiles').addEventListener('keydown', e => { if (e.key === 'Enter') $('dv-smiles-go').click(); });
$('dv-from-viewer').addEventListener('click', () => {
  const s = window.__molview && window.__molview.structure;
  if (!s) { say('Open a structure in the crystal structure viewer first.'); return; }
  loadStructure(s, 'structure viewer');
});
$('dv-keep-frag').addEventListener('click', () => {
  const frags = fragmentsOf(mol.atoms.map(a => ({ el: a.el, pos: a.pos })), mol.bonds);
  if (frags.length < 2) return;
  const keep = new Set(frags[0].atoms);
  deleteAtoms(mol.atoms.map((_, i) => i).filter(i => !keep.has(i)));
  $('dv-keep-frag').style.display = 'none';
  fitView(true);
});
function download(blob, name) {
  if (window.FigureExport && window.FigureExport.download) { window.FigureExport.download(blob, name); return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const baseName = () => ($('dv-in-name').value || 'molecule').replace(/[^\w.-]+/g, '_');
function xyzText(atoms, title) {
  return `${atoms.length}\n${title || ''}\n` + atoms.map(a => `${a.el.padEnd(2)} ${a.pos.map(v => v.toFixed(8).padStart(14)).join(' ')}`).join('\n') + '\n';
}
$('dv-save-xyz').addEventListener('click', () => {
  if (!mol.atoms.length) return;
  download(new Blob([xyzText(mol.atoms, current ? current.name : 'built with the DFT tool')], { type: 'chemical/x-xyz' }), baseName() + '.xyz');
});
$('dv-save-png').addEventListener('click', () => {
  if (!mol.atoms.length) return;
  // three times the screen resolution (at most 6000 pixels wide); outlines keep their look as they scale with the view
  const ratio = renderer.getPixelRatio();
  const k = Math.min(3 * ratio, 6000 / Math.max(1, view.clientWidth));
  renderer.setPixelRatio(k);
  resize();
  draw();
  renderer.domElement.toBlob(b => download(b, baseName() + '.png'), 'image/png');
  renderer.setPixelRatio(ratio);
  resize();
});

// ------------------------------------------------------------------ mass spectrum (isotope patterns, fragments)
let msResult = null, msShow = null;
function msVisibility() {
  const m = $('dv-ms-mode').value;
  root.querySelectorAll('.dv-ms-frag').forEach(e => { e.style.display = m === 'fragments' ? '' : 'none'; });
  root.querySelectorAll('.dv-ms-peak').forEach(e => { e.style.display = m === 'molecular' ? 'none' : ''; });
  $('dv-ms-formula').style.display = $('dv-ms-source').value === 'formula' ? '' : 'none';
  if (m === 'fragments' && $('dv-ms-source').value === 'formula') $('dv-ms-source').value = 'mol';
}
['dv-ms-mode', 'dv-ms-source'].forEach(id => $(id).addEventListener('change', msVisibility));
msVisibility();
function msPayload(show) {
  const p = { adduct: $('dv-ms-adduct').value, z: parseInt($('dv-ms-z').value, 10) || 1, mode: $('dv-ms-mode').value,
    resolution_kind: $('dv-ms-res-kind').value, resolution: parseFloat($('dv-ms-res').value) || ($('dv-ms-res-kind').value === 'power' ? 20000 : 0.5),
    max_single: parseInt($('dv-ms-single').value, 10) || 2, max_multi: parseInt($('dv-ms-multi').value, 10) || 0 };
  const peak = parseFloat($('dv-ms-peak').value);
  if (Number.isFinite(peak)) { p.peak = peak; p.tol = parseFloat($('dv-ms-tol').value) || 0.01; }
  if ($('dv-ms-source').value === 'formula') p.formula = $('dv-ms-formula').value.trim();
  else { p.atoms = packAtoms(); p.bonds = mol.bonds; }
  if (show !== undefined && show !== null) p.show = show;
  return p;
}
$('dv-ms-res-kind').addEventListener('change', () => { $('dv-ms-res').value = $('dv-ms-res-kind').value === 'power' ? 20000 : 0.5; });
async function runMs(show) {
  const p = msPayload(show);
  if (p.mode === 'peak' && p.peak === undefined) { say('Type the m/z of the peak.'); return; }
  if (!p.formula && !mol.atoms.length) { say('Build or load a molecule, or choose "a formula".'); return; }
  try {
    const r = await busy(p.mode === 'fragments' ? 'Cutting bonds and adding up isotope patterns…' : 'Calculating isotope patterns…', () => py('massspec', p));
    msResult = r; msShow = show ?? null;
    drawMs(); fillMsTable();
    const n = r.ions.length;
    say(`${r.formula}: ${p.mode === 'molecular' ? `monoisotopic m/z ${n ? r.ions[0].mono.toFixed(4) : '–'}` : `${n} ion${n === 1 ? '' : 's'}`}${r.warnings.length ? ' · ' + r.warnings.join(' ') : ''}`);
  } catch (e) { /* said */ }
}
function drawMs() {
  const plot = $('dv-ms-plot');
  if (!msResult || !msResult.spectrum || !window.Plotly || currentTab !== 'ms') return;
  plot.querySelector(':scope > p.note')?.remove();
  const sp = msResult.spectrum;
  const sx = [], sy = [];
  sp.sticks.x.forEach((x, i) => { sx.push(x, x, null); sy.push(0, sp.sticks.y[i], null); });
  // labels on the tallest peaks, at most eight, not crowded
  const order = sp.sticks.y.map((y, i) => i).sort((a, b) => sp.sticks.y[b] - sp.sticks.y[a]);
  const span = Math.max(...sp.x) - Math.min(...sp.x);
  const labelled = [];
  order.forEach(i => { if (labelled.length < 8 && sp.sticks.y[i] >= 5 && labelled.every(j => Math.abs(sp.sticks.x[j] - sp.sticks.x[i]) > span / 25)) labelled.push(i); });
  const digits = sp.fwhm < 0.05 ? 4 : sp.fwhm < 0.3 ? 3 : 2;
  Plotly.react(plot, [
    { x: sp.x, y: sp.y, mode: 'lines', line: { color: '#1f5fa8', width: 1.6 }, name: 'profile', hoverinfo: 'skip' },
    { x: sx, y: sy, mode: 'lines', line: { color: '#d62728', width: 1.2 }, name: 'centroids', hoverinfo: 'skip' },
    { x: sp.sticks.x, y: sp.sticks.y, mode: 'markers', marker: { size: 5, color: '#d62728' }, showlegend: false, hovertemplate: 'm/z %{x:.4f}<br>%{y:.2f} %<extra></extra>' },
  ], {
    margin: { l: 60, r: 20, t: 10, b: 45 }, height: 320, showlegend: false,
    xaxis: { title: 'm/z', zeroline: false }, yaxis: { title: 'relative intensity (%)', range: [0, 112] },
    annotations: labelled.map(i => ({ x: sp.sticks.x[i], y: sp.sticks.y[i], text: sp.sticks.x[i].toFixed(digits), showarrow: false, yshift: 10, font: { size: 11 } })),
  }, { responsive: true, displaylogo: false });
}
function fillMsTable() {
  const box = $('dv-ms-table');
  if (!msResult) { box.replaceChildren(); return; }
  const frag = msResult.ions.some(r => r.atoms);
  const peakMode = msResult.ions.length && $('dv-ms-mode').value === 'peak';
  const target = parseFloat($('dv-ms-peak').value);
  box.innerHTML = `<table class="dv-table dv-click"><tr><th>ion</th><th>monoisotopic m/z</th><th>most abundant</th><th>average</th>${peakMode ? '<th>Δ (mu)</th>' : ''}${frag ? '<th>cuts</th>' : ''}</tr>` +
    msResult.ions.map((r, i) => `<tr data-i="${i}" class="${msShow === i ? 'dv-sel' : ''}"><td>${esc(r.ion)}</td><td>${r.mono.toFixed(4)}</td><td>${r.most.toFixed(4)}</td><td>${r.avg.toFixed(3)}</td>${peakMode ? `<td>${((r.mono - target) * 1000).toFixed(1)}</td>` : ''}${frag ? `<td>${r.atoms ? r.ways : '–'}</td>` : ''}</tr>`).join('') + '</table>' +
    (msResult.ions.length === 1 && msResult.ions[0].peaks ? `<details><summary>Peak list</summary><pre class="dv-pre">${msResult.ions[0].peaks.map(([x, y]) => `${x.toFixed(5).padStart(12)}  ${y.toFixed(2).padStart(7)}`).join('\n')}</pre></details>` : '');
  box.querySelectorAll('tr[data-i]').forEach(tr => tr.addEventListener('click', () => {
    const i = +tr.dataset.i;
    const r = msResult.ions[i];
    if (r.atoms && $('dv-ms-source').value === 'mol') { selection = r.atoms.filter(a => a < mol.atoms.length); rebuildSelection(); }
    runMs(i);
  }));
}
$('dv-ms-go').addEventListener('click', () => runMs());
$('dv-ms-formula').addEventListener('keydown', e => { if (e.key === 'Enter') runMs(); });
$('dv-ms-csv').addEventListener('click', () => {
  if (!msResult) return;
  const lines = ['ion,formula,charge,monoisotopic m/z,most abundant m/z,average m/z,cuts'];
  msResult.ions.forEach(r => lines.push([r.ion, r.ion_formula, r.charge, r.mono, r.most, r.avg, r.atoms ? r.ways : ''].join(',')));
  if (msResult.spectrum) {
    lines.push('', '# peaks (centroids at this resolution)', 'm/z,relative intensity');
    msResult.spectrum.sticks.x.forEach((x, i) => lines.push(`${x},${msResult.spectrum.sticks.y[i]}`));
    lines.push('', '# profile', 'm/z,relative intensity');
    msResult.spectrum.x.forEach((x, i) => lines.push(`${x},${msResult.spectrum.y[i]}`));
  }
  download(new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' }), (msResult.formula || 'ion') + '_mass_spectrum.csv');
});

// ------------------------------------------------------------------ size: collision diameter (Chemcraft, Sharipov)
// Alvarez (2013) van der Waals radii for the common main-group elements; others take the Bondi values in ELEMENTS
const ALVAREZ = { H: 1.20, B: 1.91, C: 1.77, N: 1.66, O: 1.50, F: 1.46, Si: 2.19, P: 1.90, S: 1.89, Cl: 1.82, Br: 1.86, I: 2.04 };
const sizeGroup = new THREE.Group();
scene.add(sizeGroup);
let sizeResult = null;
function radiusFor(el) { return ($('dv-size-radii').value === 'alvarez' && ALVAREZ[el]) || (ELEMENTS[el] || ELEMENTS.X).vdw; }
function drawSizeBox() {
  sizeGroup.children.forEach(o => o.geometry && o.geometry.dispose());
  sizeGroup.clear();
  if (sizeResult && $('dv-size-box').checked && sizeResult.n === mol.atoms.length) {
    const [A, B, C] = sizeResult.edges;
    const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(A, B, C));
    const box = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x1f5fa8 }));
    const ax = sizeResult.axes.map(a => new THREE.Vector3(...a));
    box.matrixAutoUpdate = false;
    box.matrix.makeBasis(ax[0], ax[1], ax[2]).setPosition(...sizeResult.center);
    box.userData.screenOnly = true;
    sizeGroup.add(box);
  }
  requestRender();
}
$('dv-size-box').addEventListener('change', drawSizeBox);
$('dv-size-go').addEventListener('click', async () => {
  if (!mol.atoms.length) { say('Build or load a molecule first.'); return; }
  try {
    const r = await busy('Finding the smallest box…', () => py('colldiam', { atoms: packAtoms(), radii: mol.atoms.map(a => radiusFor(a.el)), selection }));
    sizeResult = Object.assign(r, { n: mol.atoms.length });
    const [A, B, C] = r.edges;
    const rows = [
      ['Collision diameter σ = (A·B·C)<sup>1/3</sup>', `<b>${r.sigma.toFixed(4)} Å</b>`],
      ['Box edges A, B, C', `${A.toFixed(3)}, ${B.toFixed(3)}, ${C.toFixed(3)} Å`],
      ['Box volume', `${r.volume.toFixed(2)} Å³`],
      ['Box faces A·B, A·C, B·C', r.faces.map(v => v.toFixed(2)).join(', ') + ' Å²'],
      ['Area covered seen along C, B, A', [r.areas_along_axes[2], r.areas_along_axes[1], r.areas_along_axes[0]].map(v => v.toFixed(2)).join(', ') + ' Å²'],
    ];
    if (r.plane_area !== undefined) rows.push([`Area covered seen perpendicular to the plane of the ${r.plane_atoms} selected atoms`, `${r.plane_area.toFixed(2)} Å²`]);
    if (r.axis_area !== undefined) rows.push(['Area covered seen along the axis of the 2 selected atoms', `${r.axis_area.toFixed(2)} Å²`]);
    $('dv-size-out').innerHTML = `<table class="dv-table">${rows.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join('')}</table>`;
    drawSizeBox();
    say(`Collision diameter ${r.sigma.toFixed(3)} Å.`);
  } catch (e) { /* said */ }
});

// ------------------------------------------------------------------ force-field optimization
$('dv-optimize').addEventListener('click', async () => {
  if (mol.atoms.length < 2) { say('Build or load a molecule first.'); return; }
  const fixed = $('dv-fix-sel').checked ? selection.slice() : [];
  try {
    const d = await busy('Optimizing with the force field…', () => py('optimize', { atoms: packAtoms(), bonds: mol.bonds, name: baseName(), fixed }));
    files = files.filter(x => x.name !== d.name);
    const file = { name: d.name, data: d, bonds: mol.bonds.map(b => b.slice()) };
    files.push(file);
    renderFileList();
    showFile(file);
    selectTab('opt');
    say(`${d.opt.converged ? 'Converged' : 'Stopped'} after ${d.steps.length - 1} recorded steps: the geometry is in the builder and the input file. A force-field geometry, to start a DFT optimization from.`);
  } catch (e) { /* said */ }
});

// ------------------------------------------------------------------ animations: GLB and GIF
// The animation shown: the playing vibration (one period), else the optimization or trajectory when the Optimization
// tab is open, else none. Frames are lists of atom positions.
function animationFrames(n = 30) {
  if (vib) {
    const amp = parseFloat($('dv-amp').value);
    const fr = current && current.data.freq ? current.data.freq.freqs[vib.mode] : 0;
    return { frames: Array.from({ length: n }, (_, k) => { const s = Math.sin(2 * Math.PI * k / n) * amp; return vib.base.map((p, a) => [p[0] + s * vib.D[a][0], p[1] + s * vib.D[a][1], p[2] + s * vib.D[a][2]]); }),
      seconds: 1.6 / (parseFloat($('dv-speed').value) || 1), label: `mode${vib.mode + 1}`, what: `mode ${vib.mode + 1} (${fr < 0 ? (-fr).toFixed(1) + 'i' : fr.toFixed(1)} cm⁻¹)`, loop: true };
  }
  if (current && currentTab === 'opt' && current.data.steps.length > 1) {
    const steps = current.data.steps.filter(st => st.xyz.length === mol.atoms.length);
    if (steps.length > 1) return { frames: steps.map(st => st.xyz), seconds: Math.min(12, steps.length * 0.25), label: 'steps', what: `${steps.length} steps`, loop: false };
  }
  return null;
}
let exporting = false;
function stopStepPlay() { if (playTimer) { clearInterval(playTimer); playTimer = null; $('dv-step-play').textContent = 'Play'; } }
$('dv-save-glb').addEventListener('click', async () => {
  if (!mol.atoms.length || exporting) return;
  exporting = true;
  stopStepPlay();
  const anim = animationFrames(40);
  const held = displaced;
  try {
    const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
    const tracks = [];
    const spin = $('dv-anim-spin').checked;
    // one turn takes the spin period; a looping vibration plays a whole number of times in it, an optimization once
    const P = spinPeriod();
    let cycles = 1;
    if (spin && anim) {
      if (anim.loop) { cycles = Math.max(1, Math.round(P / anim.seconds)); anim.seconds = P / cycles; } else anim.seconds = P;
    }
    const duration = anim ? anim.seconds * cycles : P;
    if (anim) {
      // sample every mesh of the molecule at each frame: atoms move, bonds move, turn and stretch
      const times = anim.frames.map((_, k) => k * anim.seconds / (anim.loop ? anim.frames.length : anim.frames.length - 1));
      const rec = new Map();
      anim.frames.forEach(P => {
        displaced = P; placeAll();
        molGroup.children.forEach(m => {
          if (!rec.has(m.name)) rec.set(m.name, { p: [], q: [], s: [] });
          const r = rec.get(m.name);
          r.p.push(...m.position.toArray()); r.q.push(...m.quaternion.toArray()); r.s.push(...m.scale.toArray());
        });
      });
      if (anim.loop) { times.push(anim.seconds); rec.forEach(r => { r.p.push(...r.p.slice(0, 3)); r.q.push(...r.q.slice(0, 4)); r.s.push(...r.s.slice(0, 3)); }); }
      if (cycles > 1) { // repeat the period (dropping each repeat's duplicate first key)
        const one = times.slice(1);
        for (let c = 1; c < cycles; c++) one.forEach(t => times.push(t + c * anim.seconds));
        rec.forEach(r => ['p', 'q', 's'].forEach(k => { const w = k === 'q' ? 4 : 3; const body = r[k].slice(w); for (let c = 1; c < cycles; c++) r[k].push(...body); }));
      }
      rec.forEach((r, name) => {
        tracks.push(new THREE.VectorKeyframeTrack(name + '.position', times, r.p));
        if (name.startsWith('bond')) { tracks.push(new THREE.QuaternionKeyframeTrack(name + '.quaternion', times, r.q)); tracks.push(new THREE.VectorKeyframeTrack(name + '.scale', times, r.s)); }
      });
      displaced = anim.loop ? anim.frames[0] : anim.frames[anim.frames.length - 1]; placeAll();
    }
    // the model faces the viewer as on screen (up is +Y, toward the viewer +Z), centred on the view's centre;
    // the outer group turns about Y when spinning
    const model = new THREE.Group();
    model.name = 'turntable'; // a plain name: animation tracks address nodes by name
    const view0 = new THREE.Group();
    view0.name = 'view';
    view0.quaternion.copy(camera.quaternion).invert();
    view0.position.copy(controls.target).negate().applyQuaternion(view0.quaternion);
    model.add(view0);
    view0.add(molGroup.clone());
    if (!anim) view0.add(surfGroup.clone(), lineGroup.clone());
    if (spin) {
      const ts = [], qs = [], q = new THREE.Quaternion(), Y = new THREE.Vector3(0, 1, 0);
      for (let k = 0; k <= 8; k++) { ts.push(duration * k / 8); q.setFromAxisAngle(Y, 2 * Math.PI * k / 8); qs.push(...q.toArray()); }
      tracks.push(new THREE.QuaternionKeyframeTrack(model.name + '.quaternion', ts, qs));
    }
    const drop = [];
    model.traverse(o => { if (o.userData.screenOnly || o.isSprite) drop.push(o); }); // outlines, quadrant lines and labels are screen effects
    drop.forEach(o => o.parent.remove(o));
    model.updateMatrixWorld(true);
    const label = (anim ? anim.label : '') + (spin ? (anim ? '_' : '') + 'spin' : '');
    const clip = tracks.length ? [new THREE.AnimationClip(label, duration, tracks)] : [];
    const result = await new Promise((resolve, reject) => new GLTFExporter().parse(model, resolve, reject, { binary: true, animations: clip }));
    download(new Blob([result], { type: 'model/gltf-binary' }), baseName() + (label ? '_' + label : '') + '.glb');
    say(anim || spin ? `Saved the 3D model with ${[anim ? anim.what : '', spin ? 'a full turn' : ''].filter(Boolean).join(' and ')} as its animation (GLB).` : 'Saved the 3D model (GLB).');
  } catch (err) {
    say('Could not save the 3D model: ' + err.message);
  } finally {
    displaced = held; placeAll(); exporting = false;
  }
});

// spinning: in the viewer while "spin" is ticked, and in saved animations; the speed slider sets the turn's period
const spinSpeed = () => parseFloat($('dv-spin-speed').value) || 45; // degrees per second
const spinPeriod = () => 360 / spinSpeed();
function updateSpinLabel() { const p = spinPeriod(); $('dv-spin-label').textContent = `${p < 10 ? p.toFixed(1) : Math.round(p)} s per turn`; }
updateSpinLabel();
let spinRaf = null, spinLast = 0;
const SPIN_AXIS = new THREE.Vector3(0, 1, 0);
// spins turn in place about the molecule's centre, even after the view was panned
function molCentre() {
  const c = new THREE.Vector3();
  mol.atoms.forEach(a => { c.x += a.pos[0]; c.y += a.pos[1]; c.z += a.pos[2]; });
  return c.divideScalar(Math.max(1, mol.atoms.length));
}
function spinTick(now) {
  if (!$('dv-anim-spin').checked) { spinRaf = null; return; }
  const dt = Math.min(0.1, (now - spinLast) / 1000);
  spinLast = now;
  // paused while saving, while the mouse turns the view, or when the section is closed
  if (!exporting && !gesture && (!section || section.open) && mol.atoms.length) rotateView(SPIN_AXIS, spinSpeed() * Math.PI / 180 * dt, molCentre());
  spinRaf = requestAnimationFrame(spinTick);
}
$('dv-anim-spin').addEventListener('change', () => { if ($('dv-anim-spin').checked && !spinRaf) { spinLast = performance.now(); spinRaf = requestAnimationFrame(spinTick); } });
$('dv-spin-speed').addEventListener('input', updateSpinLabel);

// The GIF: the structure is framed tightly (with room for the whole turn or vibration) and drawn at the chosen
// size at 1200 dpi, supersampled and scaled down for smooth edges. Each frame gets its own 256 colors, picked by
// median cut from the frame's full 24-bit colors (finer than gifenc's own 16-bit quantizer, so shaded spheres do
// not band), and is encoded at once, so long animations do not hold every frame in memory. 50 frames a second, the
// fastest GIF timing browsers play as written (a 20 ms delay; shorter ones are slowed to 100 ms); optimization
// steps are blended in between so the motion is smooth too.
const GIF_LIB = 'https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js';
// lets the page update between frames; a message, unlike setTimeout, is not slowed to once a second in a background tab
const yieldNow = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });
function medianCutPalette(px, size = 256) {
  // a histogram of the frame's colors (sampled for big frames), white kept apart as the background
  const step = Math.max(1, Math.floor(px.length / 4 / 400000));
  const hist = new Map();
  for (let i = 0; i < px.length; i += 4 * step) {
    const key = (px[i] << 16) | (px[i + 1] << 8) | px[i + 2];
    if (key !== 0xffffff) hist.set(key, (hist.get(key) || 0) + 1);
  }
  const keys = Int32Array.from(hist.keys()), counts = Float64Array.from(hist.values());
  const ch = (k, c) => (k >> (16 - 8 * c)) & 255;
  const palette = [[255, 255, 255]];
  if (!keys.length) return palette;
  const boxes = [{ idx: Array.from(keys.keys()) }];
  const measure = box => {
    let lo = [255, 255, 255], hi = [0, 0, 0], n = 0;
    for (const i of box.idx) { const k = keys[i]; n += counts[i]; for (let c = 0; c < 3; c++) { const v = ch(k, c); if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } }
    const r = [0, 1, 2].map(c => hi[c] - lo[c]);
    box.axis = r.indexOf(Math.max(...r)); box.range = r[box.axis]; box.n = n;
    box.score = box.idx.length > 1 ? box.range * Math.sqrt(n) : -1;
  };
  measure(boxes[0]);
  while (boxes.length < size - 1) {
    let best = 0;
    for (let b = 1; b < boxes.length; b++) if (boxes[b].score > boxes[best].score) best = b;
    const box = boxes[best];
    if (box.score <= 0) break;
    const c = box.axis;
    box.idx.sort((i, j) => ch(keys[i], c) - ch(keys[j], c));
    let acc = 0, cut = 1;
    for (let t = 0; t < box.idx.length - 1; t++) { acc += counts[box.idx[t]]; if (acc >= box.n / 2) { cut = t + 1; break; } }
    const right = { idx: box.idx.slice(cut) };
    box.idx = box.idx.slice(0, cut);
    measure(box); measure(right);
    boxes.push(right);
  }
  for (const box of boxes) {
    let r = 0, g = 0, b = 0, n = 0;
    for (const i of box.idx) { const k = keys[i], w = counts[i]; r += ch(k, 0) * w; g += ch(k, 1) * w; b += ch(k, 2) * w; n += w; }
    palette.push([Math.round(r / n), Math.round(g / n), Math.round(b / n)]);
  }
  return palette;
}
function indexFrame(px, palette, cache) {
  // nearest palette color for every pixel, remembered per 21-bit color (7 bits a channel)
  cache.fill(-1);
  const out = new Uint8Array(px.length / 4), P = palette.length;
  for (let i = 0, j = 0; i < px.length; i += 4, j++) {
    const r = px[i], g = px[i + 1], b = px[i + 2];
    const key = ((r >> 1) << 14) | ((g >> 1) << 7) | (b >> 1);
    let best = cache[key];
    if (best < 0) {
      let d = Infinity;
      for (let k = 0; k < P; k++) {
        const q = palette[k], dr = r - q[0], dg = g - q[1], db = b - q[2];
        const e = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
        if (e < d) { d = e; best = k; }
      }
      cache[key] = best;
    }
    out[j] = best;
  }
  return out;
}
// camera-space bounds of the structure in every frame, and for a turn about the view's vertical axis through pivot
function gifBounds(frames, doSpin, pivot) {
  camera.updateMatrixWorld();
  const inv = camera.matrixWorldInverse, v = new THREE.Vector3();
  const pc = pivot.clone().applyMatrix4(inv);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, R = 0;
  frames.forEach(P => P.forEach((p, i) => {
    const r = atomRadius(mol.atoms[i].el);
    v.set(p[0], p[1], p[2]).applyMatrix4(inv);
    if (doSpin) R = Math.max(R, Math.hypot(v.x - pc.x, v.z - pc.z) + r);
    else { x0 = Math.min(x0, v.x - r); x1 = Math.max(x1, v.x + r); }
    y0 = Math.min(y0, v.y - r); y1 = Math.max(y1, v.y + r);
  }));
  if (doSpin) { x0 = pc.x - R; x1 = pc.x + R; }
  const pad = 0.06 * Math.max(x1 - x0, y1 - y0);
  return [x0 - pad, x1 + pad, y0 - pad, y1 + pad];
}
$('dv-save-gif').addEventListener('click', async () => {
  if (!mol.atoms.length || exporting) return;
  exporting = true;
  stopStepPlay();
  const held = displaced;
  const spin = $('dv-anim-spin').checked;
  const P = spinPeriod();
  const probe = animationFrames(2);
  const turnAlone = !probe;               // no vibration or optimization: a turn of the molecule
  const doSpin = spin || turnAlone;
  const FPS = 50, MAXN = 900;
  const frames = t => Math.round(Math.min(MAXN, Math.max(48, t * FPS)));
  let n, cycles = 1, anim = null, seconds;
  if (!probe) { n = frames(P); seconds = P; } // one turn at the slider's speed
  else if (probe.loop) {
    cycles = doSpin ? Math.max(1, Math.round(P / probe.seconds)) : 1;
    seconds = doSpin ? P : probe.seconds;
    n = frames(seconds);
    anim = animationFrames(Math.max(24, Math.round(n / cycles)));
  } else {
    anim = probe;
    seconds = doSpin ? Math.max(P, anim.seconds) : anim.seconds;
    n = Math.max(anim.frames.length, frames(seconds));
  }
  const L = anim ? anim.frames.length : 0;
  const frameAt = k => {
    if (anim.loop) return anim.frames[Math.floor(k * L * cycles / n) % L];
    // optimization steps, blended linearly from one to the next
    const t = n > 1 ? k * (L - 1) / (n - 1) : 0, a = Math.min(L - 1, Math.floor(t)), b = Math.min(L - 1, a + 1), f = t - a;
    return anim.frames[a].map((p, i) => { const q = anim.frames[b][i]; return [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f]; });
  };
  const pivot = molCentre();
  // the frame: tight around the structure; its longer side is the chosen size (inches at 1200 dpi)
  const [x0, x1, y0, y1] = gifBounds(anim ? anim.frames : [mol.atoms.map(a => a.pos)], doSpin, pivot);
  const long = parseInt($('dv-gif-width').value, 10) || 2400;
  const bw = x1 - x0, bh = y1 - y0;
  const w = Math.max(2, Math.round(bw >= bh ? long : long * bw / bh)), h = Math.max(2, Math.round(bw >= bh ? long * bh / bw : long));
  const gl = renderer.getContext(), vp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  const maxDraw = Math.min(8192, vp[0], vp[1], gl.getParameter(gl.MAX_RENDERBUFFER_SIZE));
  const ss = Math.min(2, maxDraw / Math.max(w, h));       // supersampling, within what this graphics card draws
  const ratio = renderer.getPixelRatio();
  const saved = { left: camera.left, right: camera.right, top: camera.top, bottom: camera.bottom, zoom: camera.zoom };
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  try {
    say('Making the GIF: loading the encoder…');
    const { GIFEncoder } = await import(GIF_LIB);
    camera.left = x0; camera.right = x1; camera.bottom = y0; camera.top = y1; camera.zoom = 1;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(1);
    renderer.setSize(Math.round(w * ss), Math.round(h * ss), false);
    const delay = Math.max(20, Math.round(seconds * 1000 / n / 10) * 10);
    const gif = GIFEncoder();
    const cache = new Int16Array(1 << 21);
    for (let k = 0; k < n; k++) {
      if (doSpin && k) rotateView(SPIN_AXIS, 2 * Math.PI / n, pivot);
      if (anim) { displaced = frameAt(k); placeAll(); }
      draw();
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, h);
      ctx.drawImage(renderer.domElement, 0, 0, w, h);
      const px = ctx.getImageData(0, 0, w, h).data;
      const palette = medianCutPalette(px);
      const last = anim && !anim.loop && !doSpin && k === n - 1;
      gif.writeFrame(indexFrame(px, palette, cache), w, h, k === 0 ? { palette, delay, repeat: 0 } : { palette, delay: last ? 1500 : delay });
      if (k % 2 === 0) { say(`Making the GIF: frame ${k + 1} of ${n}…`); await yieldNow(); }
    }
    if (doSpin) rotateView(SPIN_AXIS, 2 * Math.PI / n, pivot); // a full turn: back where it started
    gif.finish();
    const name = baseName() + (anim ? '_' + anim.label : '') + (doSpin ? '_turn' : '') + '.gif';
    const bytes = gif.bytes();
    download(new Blob([bytes], { type: 'image/gif' }), name);
    say(`Saved ${[anim ? anim.what : '', doSpin ? 'a turn of the molecule' : ''].filter(Boolean).join(' with ')} as a GIF (${n} frames, ${w} × ${h} pixels, ${(w / 1200).toFixed(1)} × ${(h / 1200).toFixed(1)} in at 1200 dpi, ${Math.round(n / seconds)} frames a second, ${(bytes.length / 1048576).toFixed(1)} MB).`);
  } catch (err) {
    say('Could not make the GIF: ' + err.message);
  } finally {
    Object.assign(camera, saved);
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(ratio);
    resize();
    camera.zoom = saved.zoom; camera.updateProjectionMatrix();
    displaced = held; placeAll(); exporting = false;
  }
});

// ------------------------------------------------------------------ files
let files = [];       // { name, data (from Python) }
let current = null;
let cubes = [];       // { name, cube }
let firstUse = true;
function stem(name) { return name.replace(/\.(log|out|fchk|fch|molden|molden\.input|gjf|com|inp|xyz|trj)$/i, '').toLowerCase(); }

$('dv-files').addEventListener('change', async e => {
  const list = Array.from(e.target.files || []);
  e.target.value = '';
  if (list.length) await loadFiles(list);
});
async function loadFiles(list) {
  // structures and outputs first, fchk/molden next, cubes last (they go on top of the geometry)
  const rank = f => /\.(cube?|cub)$/i.test(f.name) ? 2 : /\.(fchk|fch|molden)$/i.test(f.name) ? 1 : 0;
  list.sort((a, b) => rank(a) - rank(b));
  let shown = null;
  for (const f of list) {
    try {
      const text = await f.text();
      const low = f.name.toLowerCase();
      if (/\.(cube?|cub)$/.test(low)) { addCube(f.name, readCube(text)); continue; }
      if (/\.(cif)$/.test(low) || /\.(res|ins)$/.test(low)) {
        const s = /\.cif$/.test(low) ? readCif(text, { grow: true }) : readRes(text, { grow: true });
        loadStructure(s, f.name);
        continue;
      }
      if (/\.xyz$/.test(low) && (text.match(/^\s*\d+\s*$/gm) || []).length < 2) {
        loadStructure(readXyz(text), f.name);
        continue;
      }
      const d = await busy(`Reading ${f.name}…`, () => py('read', { name: f.name, text }));
      files = files.filter(x => x.name !== f.name);
      const file = { name: f.name, data: d };
      files.push(file);
      if (!shown || (shown.data.orbitals && !d.orbitals)) shown = file; // the first output loaded
    } catch (err) {
      say(`${f.name}: ${err.message}`);
    }
  }
  renderFileList();
  if (shown) showFile(shown);
}
function loadStructure(s, name) {
  const atoms = s.atoms.map(a => ({ el: a.el, pos: a.pos.slice() }));
  setMol({ atoms, bonds: s.bonds.map(b => [b[0], b[1], 1]) });
  clearSurfaces();
  fitView();
  const frags = fragmentsOf(s.atoms.map(a => ({ el: a.el, pos: a.pos })), s.bonds);
  $('dv-keep-frag').style.display = frags.length > 1 ? '' : 'none';
  say(`${name}: ${atoms.length} atoms${frags.length > 1 ? `, ${frags.length} molecules or ions (keep only the largest with the button below)` : ''}. Bond orders are single: set double bonds in Draw mode before adding hydrogens.`);
  // bond orders from the lengths, in the background
  py('bonds', { atoms: packAtoms() }).then(r => {
    if (mol.atoms.length !== atoms.length) return;
    mol.bonds = r.bonds.map(b => [b[0], b[1], b[2]]);
    rebuild();
    say(`${name}: ${atoms.length} atoms; bond orders estimated from the bond lengths (click a bond in Draw mode to change one).`);
  }).catch(() => {});
}
function addCube(name, cube) {
  cubes = cubes.filter(c => c.name !== name);
  cubes.push({ name, cube });
  if (!mol.atoms.length && cube.atoms.length) {
    setMol({ atoms: cube.atoms.map(a => ({ el: a.el, pos: a.pos })), bonds: [] });
    py('bonds', { atoms: packAtoms() }).then(r => { mol.bonds = r.bonds; rebuild(); }).catch(() => {});
    fitView();
  }
  const dens = cube.min >= -1e-6;
  shownCube = { cube, name, density: dens };
  if (dens && parseFloat($('dv-iso').value) > 0.02) $('dv-iso').value = 0.002;
  drawSurfaces();
  renderFileList();
  say(`${name}: ${cube.n.join(' × ')} grid${dens ? ' (positive everywhere: shown as a density)' : ''}.`);
}
function renderFileList() {
  const box = $('dv-filelist');
  box.replaceChildren();
  files.forEach(f => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'dv-file';
    b.setAttribute('aria-pressed', String(f === current));
    const d = f.data;
    const tags = [];
    if (d.opt) tags.push('opt');
    if (d.freq) tags.push('freq' + (d.freq.nimag ? ` (${d.freq.nimag} imag.)` : ''));
    if (d.td) tags.push('TD');
    if (d.orbitals) tags.push('orbitals');
    b.innerHTML = `<b>${esc(f.name)}</b> <span>${esc(d.program)}${tags.length ? ' · ' + tags.join(', ') : ''}</span>`;
    b.addEventListener('click', () => showFile(f));
    const x = document.createElement('button');
    x.type = 'button'; x.className = 'dv-file-x'; x.textContent = '×'; x.title = 'Remove ' + f.name; x.setAttribute('aria-label', 'Remove ' + f.name);
    x.addEventListener('click', () => {
      files = files.filter(g => g !== f);
      py('forget', { names: [f.name] }).catch(() => {});
      if (current === f) { current = null; if (files.length) showFile(files[files.length - 1]); else showFile(null); }
      renderFileList();
    });
    const wrap = document.createElement('span');
    wrap.className = 'dv-file-wrap';
    wrap.append(b, x);
    box.appendChild(wrap);
  });
  cubes.forEach(c => {
    const s = document.createElement('span');
    s.className = 'dv-file-wrap';
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'dv-file';
    b.innerHTML = `<b>${esc(c.name)}</b> <span>cube</span>`;
    b.addEventListener('click', () => { shownCube = { cube: c.cube, name: c.name, density: c.cube.min >= -1e-6 }; drawSurfaces(); });
    s.append(b);
    box.appendChild(s);
  });
}

// ------------------------------------------------------------------ showing a file
function showFile(f) {
  stopVibration();
  current = f;
  renderFileList();
  atomColors = null; atomLabels = null;
  if (!f) { renderAll(); return; }
  const d = f.data;
  const last = d.steps.length - 1;
  stepTo(last, false);
  fitView();
  if (d.charge !== null && d.charge !== undefined) $('dv-in-charge').value = d.charge;
  if (d.mult) $('dv-in-mult').value = d.mult;
  if (d.program === 'ORCA' || d.program === 'ORCA input') $('dv-in-program').value = 'orca';
  else if (/Gaussian/.test(d.program)) $('dv-in-program').value = 'gaussian';
  $('dv-in-name').value = f.name.replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_') + '_new';
  clearSurfaces();
  renderAll();
  // open the most useful panel on first use
  if (firstUse) {
    firstUse = false;
    selectTab(d.td ? 'td' : d.freq ? 'vib' : d.steps.length > 1 ? 'opt' : 'summary');
  } else if (!panelHasData(currentTab)) selectTab('summary');
  say(`${f.name}: ${d.program} ${d.version || ''}${d.warnings.length ? ' · ' + d.warnings.join(' ') : ''}`);
}
function panelHasData(tab) {
  const d = current && current.data;
  if (!d) return tab === 'input' || tab === 'summary' || tab === 'ms' || tab === 'size';
  return { summary: true, opt: d.steps.length > 1, vib: !!d.freq, spec: !!(d.freq || d.td), td: !!d.td, mo: !!(d.mos || orbitalSources().length), charges: Object.keys(d.charges || {}).length > 0, input: true, ms: true, size: true }[tab];
}
function stepTo(k, undo = true) {
  const d = current.data;
  const st = d.steps[k];
  const atoms = st.elements.map((el, i) => ({ el, pos: st.xyz[i] }));
  let bonds = current.bonds || (d.steps[d.steps.length - 1].bonds || []).map(b => [b[0], b[1], 1]);
  if (!bonds.length || bonds.some(b => b[0] >= atoms.length || b[1] >= atoms.length)) bonds = [];
  const same = mol.atoms.length === atoms.length && mol.atoms.every((a, i) => a.el === atoms[i].el);
  setMol({ atoms, bonds }, { undo, keepSel: same });
  if (!current.bonds && atoms.length) { // bond orders from the bond lengths of the last geometry, once per file
    const f = current, last = d.steps[d.steps.length - 1];
    py('bonds', { atoms: last.elements.map((el, i) => [el, ...last.xyz[i]]) }).then(r => {
      f.bonds = r.bonds;
      if (current === f && mol.atoms.length === last.elements.length) { mol.bonds = r.bonds.map(b => b.slice()); rebuild(); }
    }).catch(() => {});
  }
  $('dv-step').value = k;
  $('dv-step-label').textContent = `${k + 1} of ${d.steps.length}` + (st.energy !== null && st.energy !== undefined ? ` · E = ${st.energy.toFixed(6)} Eh` : '');
  renderConv(st);
}
function renderAll() {
  renderSummary(); renderOpt(); renderVib(); renderSpectrum(); renderTd(); renderMo(); renderCharges();
  root.querySelectorAll('.dv-tabs [role=tab]').forEach(t => t.classList.toggle('dv-empty', !panelHasData(t.dataset.tab)));
}

// tabs
let currentTab = 'summary';
function selectTab(tab) {
  currentTab = tab;
  root.querySelectorAll('.dv-tabs [role=tab]').forEach(t => t.setAttribute('aria-selected', String(t.dataset.tab === tab)));
  root.querySelectorAll('.dv-panel').forEach(p => { p.hidden = p.dataset.panel !== tab; });
  if (tab !== 'vib') stopVibration();
  if (tab === 'charges') applyCharges(); else if (atomColors || atomLabels) { atomColors = null; atomLabels = null; rebuild(); }
  if (tab === 'input') inputChanged(true);
  if (tab === 'spec') renderSpectrum();
  if (tab === 'opt') renderOpt();
  if (tab === 'mo') renderMo();
  if (tab === 'ms') drawMs();
  window.dispatchEvent(new Event('resize')); // Plotly sizes plots that were hidden
}
root.querySelectorAll('.dv-tabs [role=tab]').forEach(t => t.addEventListener('click', () => selectTab(t.dataset.tab)));

// summary
function renderSummary() {
  const box = $('dv-summary');
  if (!current) { box.innerHTML = '<p class="note">Load an output file to see its summary here.</p>'; return; }
  const d = current.data;
  const rows = [];
  const add = (k, v) => { if (v !== null && v !== undefined && v !== '') rows.push(`<tr><th>${k}</th><td>${v}</td></tr>`); };
  add('Program', esc(`${d.program} ${d.version || ''}`));
  add('Route / keywords', d.route ? `<code>${esc(d.route)}</code>` : '');
  add('Charge, multiplicity', d.charge !== null ? `${d.charge}, ${d.mult}` : '');
  add('Atoms', d.elements.length);
  const E = d.energies.length ? d.energies[d.energies.length - 1] : null;
  add('Final energy', E !== null ? (d.energy_unit === 'ff' ? `${E.toExponential(3)} (force field, arbitrary units)` : `${E.toFixed(8)} Eh`) : '');
  if (d.opt) add('Optimization', d.opt.converged ? `converged in ${d.steps.length} step${d.steps.length > 1 ? 's' : ''}` : '<span class="dv-bad">not converged</span>');
  if (d.freq) add('Frequencies', `${d.freq.freqs.length} modes, ${d.freq.nimag ? `<span class="dv-bad">${d.freq.nimag} imaginary</span>` : 'no imaginary frequencies'} (lowest ${d.freq.freqs[0].toFixed(1)} cm⁻¹)`);
  const th = d.thermo;
  if (th) {
    if (th.T) add('Temperature', `${th.T} K`);
    if (th.zpe !== undefined) add('Zero-point energy', `${th.zpe.toFixed(6)} Eh (${(th.zpe * HARTREE_KCAL).toFixed(2)} kcal/mol)`);
    if (th.H !== undefined) add('Enthalpy H', `${th.H.toFixed(6)} Eh`);
    if (th.G !== undefined) add('Gibbs free energy G', `${th.G.toFixed(6)} Eh`);
  }
  if (d.mos) {
    const m = d.mos;
    const ho = m.alpha[m.nocc_a - 1], lu = m.alpha[m.nocc_a];
    add('HOMO, LUMO (α)', `${ho !== undefined ? ho.toFixed(3) : '?'} eV, ${lu !== undefined ? lu.toFixed(3) : '?'} eV${m.gap ? ` · gap ${m.gap.toFixed(3)} eV` : ''}`);
    if (m.beta) add('HOMO, LUMO (β)', `${(m.beta[m.nocc_b - 1] ?? NaN).toFixed(3)} eV, ${(m.beta[m.nocc_b] ?? NaN).toFixed(3)} eV`);
  }
  if (d.s2) add('⟨S²⟩', `${d.s2.value.toFixed(4)} (${d.s2.ideal.toFixed(4)} for a pure spin state)`);
  if (d.dipole) add('Dipole moment', `${d.dipole.total.toFixed(3)} D (${d.dipole.vector.map(v => v.toFixed(3)).join(', ')})`);
  if (d.td) add('Excited states', `${d.td.states.length}`);
  add('Charges', Object.keys(d.charges).join(', '));
  add('Finished normally', d.terminated ? 'yes' : '<span class="dv-bad">no</span>');
  box.innerHTML = `<table class="dv-table dv-summary">${rows.join('')}</table>` +
    (d.warnings.length ? `<ul class="dv-warn">${d.warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul>` : '') +
    (d.input ? `<details><summary>Input of the job</summary><pre class="dv-pre">${esc(d.input)}</pre></details>` : '');
}

// ------------------------------------------------------------------ optimization
let playTimer = null;
function renderOpt() {
  const plot = $('dv-opt-plot');
  if (!current || current.data.steps.length < 2) {
    if (window.Plotly) Plotly.purge(plot);
    plot.innerHTML = '<p class="note">This file has a single geometry.</p>';
    $('dv-step').max = current ? current.data.steps.length - 1 : 0;
    $('dv-conv').replaceChildren();
    return;
  }
  plot.querySelector(':scope > p.note')?.remove(); // not innerHTML = '': Plotly.react would then update a plot whose SVG is gone
  const d = current.data;
  $('dv-step').max = d.steps.length - 1;
  const xs = [], ys = [];
  d.steps.forEach((s, k) => { if (s.energy !== null && s.energy !== undefined) { xs.push(k + 1); ys.push(s.energy); } });
  const ref = Math.min(...ys);
  if (!window.Plotly || currentTab !== 'opt') return;
  // force-field energies are drawn as they are, on a log axis (they fall by orders of magnitude)
  const ff = d.energy_unit === 'ff', unit = ff ? 'arb.' : 'kcal/mol';
  const yOf = v => ff ? Math.max(v, 1e-12) : (v - ref) * HARTREE_KCAL;
  Plotly.react(plot, [{ x: xs, y: ys.map(yOf), mode: 'lines+markers', line: { color: '#1f5fa8' }, marker: { size: 7 }, hovertemplate: `step %{x}<br>%{y:.4g} ${unit}<extra></extra>` },
    { x: [+$('dv-step').value + 1], y: [yOf(d.steps[+$('dv-step').value].energy ?? ref)], mode: 'markers', marker: { size: 13, color: 'rgba(0,0,0,0)', line: { color: '#d62728', width: 2.5 } }, hoverinfo: 'skip' }],
  { margin: { l: 60, r: 20, t: 10, b: 45 }, height: 280, showlegend: false, xaxis: { title: 'step' }, yaxis: ff ? { title: 'force-field energy (arb.)', type: 'log', exponentformat: 'power' } : { title: 'E − E<sub>min</sub> (kcal/mol)' } },
  { responsive: true, displaylogo: false });
  plot.removeAllListeners && plot.removeAllListeners('plotly_click');
  plot.on('plotly_click', ev => { const p = ev.points[0]; if (p) { stepTo(p.x - 1); renderOpt(); } });
}
function renderConv(st) {
  const box = $('dv-conv');
  if (!st || !st.conv || !st.conv.length) { box.replaceChildren(); return; }
  box.innerHTML = `<table class="dv-table"><tr><th>criterion</th><th>value</th><th>threshold</th><th></th></tr>${st.conv.map(c => `<tr><td>${esc(c.item)}</td><td>${c.value.toExponential(3)}</td><td>${c.threshold.toExponential(3)}</td><td>${c.ok ? '✓' : '<span class="dv-bad">✗</span>'}</td></tr>`).join('')}</table>`;
}
$('dv-step').addEventListener('input', () => { if (current) { stepTo(+$('dv-step').value); renderOpt(); } });
$('dv-step-play').addEventListener('click', () => {
  if (playTimer) { clearInterval(playTimer); playTimer = null; $('dv-step-play').textContent = 'Play'; return; }
  if (!current || current.data.steps.length < 2) return;
  $('dv-step-play').textContent = 'Pause';
  let k = 0;
  playTimer = setInterval(() => {
    if (!current) return;
    stepTo(k, false); renderOpt();
    k = (k + 1) % current.data.steps.length;
  }, 350);
});
$('dv-step-edit').addEventListener('click', () => { selectTab('input'); say('This geometry is in the builder and the input file.'); });

// ------------------------------------------------------------------ vibrations
let vib = null; // { mode, t, raf }
function renderVib() {
  const box = $('dv-vib-table');
  if (!current || !current.data.freq) { box.innerHTML = '<p class="note">No frequencies in this file.</p>'; return; }
  const f = current.data.freq;
  const raman = f.raman;
  box.innerHTML = `<table class="dv-table dv-click"><tr><th>#</th><th>cm⁻¹</th><th>sym.</th><th>IR (km/mol)</th>${raman ? '<th>Raman (Å⁴/amu)</th>' : ''}${f.redmass && f.redmass[0] ? '<th>red. mass</th>' : ''}</tr>` +
    f.freqs.map((v, i) => `<tr data-mode="${i}"><td>${i + 1}</td><td class="${v < 0 ? 'dv-bad' : ''}">${v < 0 ? (-v).toFixed(2) + 'i' : v.toFixed(2)}</td><td>${esc(f.syms[i] || '')}</td><td>${(f.ir[i] || 0).toFixed(3)}</td>${raman ? `<td>${(raman[i] || 0).toFixed(3)}</td>` : ''}${f.redmass && f.redmass[0] ? `<td>${(f.redmass[i] || 0).toFixed(3)}</td>` : ''}</tr>`).join('') + '</table>';
  box.querySelectorAll('tr[data-mode]').forEach(tr => tr.addEventListener('click', () => playMode(+tr.dataset.mode)));
}
function playMode(i) {
  if (!current || !current.data.freq) return;
  stopVibration();
  const d = current.data;
  const last = d.steps[d.steps.length - 1];
  if (mol.atoms.length !== last.elements.length) stepTo(d.steps.length - 1);
  const D = d.freq.modes[i];
  const mx = Math.max(...D.map(v => Math.hypot(v[0], v[1], v[2]))) || 1;
  vib = { mode: i, D: D.map(v => v.map(x => x / mx)), base: mol.atoms.map(a => a.pos.slice()), t: 0, last: performance.now() };
  $('dv-vib-table').querySelectorAll('tr[data-mode]').forEach(tr => tr.classList.toggle('dv-sel', +tr.dataset.mode === i));
  const fr = d.freq.freqs[i];
  say(`Mode ${i + 1}: ${fr < 0 ? (-fr).toFixed(1) + 'i' : fr.toFixed(1)} cm⁻¹, IR ${(d.freq.ir[i] || 0).toFixed(2)} km/mol${d.freq.raman ? `, Raman ${(d.freq.raman[i] || 0).toFixed(2)}` : ''}.`);
  drawArrows();
  const tick = now => {
    if (!vib) return;
    if (exporting) { vib.last = now; vib.raf = requestAnimationFrame(tick); return; }
    const dt = Math.min(0.1, (now - vib.last) / 1000);
    vib.last = now;
    if ($('dv-animate').checked) vib.t += dt * 2 * Math.PI * 0.9 * parseFloat($('dv-speed').value);
    const s = Math.sin(vib.t) * parseFloat($('dv-amp').value) * ($('dv-animate').checked ? 1 : 0);
    displaced = vib.base.map((p, k) => [p[0] + s * vib.D[k][0], p[1] + s * vib.D[k][1], p[2] + s * vib.D[k][2]]);
    placeAll();
    vib.raf = requestAnimationFrame(tick);
  };
  vib.raf = requestAnimationFrame(tick);
}
function drawArrows() {
  arrowGroup.clear();
  if (!vib || !$('dv-arrows').checked) { requestRender(); return; }
  const scale = 1.2 * parseFloat($('dv-amp').value) / 0.35;
  vib.base.forEach((p, k) => {
    const v = vib.D[k];
    const len = Math.hypot(v[0], v[1], v[2]);
    if (len < 0.05) return;
    const dir = new THREE.Vector3(...v).normalize();
    const L = len * scale + 0.25;
    const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(...p), L, 0x1a9a3a, Math.min(0.3, L * 0.35), Math.min(0.16, L * 0.2));
    arrow.line.material.linewidth = 2;
    arrowGroup.add(arrow);
  });
  requestRender();
}
function stopVibration() {
  if (vib && vib.raf) cancelAnimationFrame(vib.raf);
  vib = null;
  arrowGroup.clear();
  if (displaced) { displaced = null; placeAll(); }
  const t = $('dv-vib-table');
  if (t) t.querySelectorAll('tr.dv-sel').forEach(tr => tr.classList.remove('dv-sel'));
}
$('dv-vib-stop').addEventListener('click', stopVibration);
$('dv-arrows').addEventListener('change', drawArrows);
$('dv-amp').addEventListener('input', drawArrows);
async function displace(sign) {
  if (!current || !current.data.freq) return;
  const i = vib ? vib.mode : current.data.freq.freqs.findIndex(v => v < 0);
  if (i < 0) { say('Click a mode first.'); return; }
  stopVibration();
  const r = await busy('Displacing…', () => py('displace', { file: current.name, mode: i, sign, amount: parseFloat($('dv-disp-amount').value) || 0.15 }));
  setMol(fromPy(r), { keepSel: true });
  say(`Geometry displaced along mode ${i + 1} (${sign > 0 ? '+' : '−'}). It is in the builder and the input file: optimize it again.`);
}
$('dv-disp-plus').addEventListener('click', () => displace(1).catch(() => {}));
$('dv-disp-minus').addEventListener('click', () => displace(-1).catch(() => {}));

// ------------------------------------------------------------------ spectra
let lastSpectrum = null;
let expData = null;
const SPEC_DEFAULT_FWHM = { ir: 10, raman: 10, uvvis: 0.4, ecd: 0.4 };
let fwhmKind = null;
function specOptions(kind) {
  const o = { kind };
  const shape = $('dv-spec-shape').value;
  if (shape !== 'auto') o.shape = shape;
  if (fwhmKind !== kind) { $('dv-spec-fwhm').value = SPEC_DEFAULT_FWHM[kind]; fwhmKind = kind; }
  o.fwhm = parseFloat($('dv-spec-fwhm').value) || SPEC_DEFAULT_FWHM[kind];
  const lo = parseFloat($('dv-spec-min').value), hi = parseFloat($('dv-spec-max').value);
  if (Number.isFinite(lo)) o.xmin = lo;
  if (Number.isFinite(hi)) o.xmax = hi;
  if (kind === 'ir' || kind === 'raman') {
    o.scale = parseFloat($('dv-spec-scale').value) || 1;
    if (kind === 'raman') { o.raman_mode = $('dv-raman-mode').value; o.laser = parseFloat($('dv-laser').value) || 532; }
  } else {
    o.shift = parseFloat($('dv-spec-shift').value) || 0;
    o.unit = $('dv-spec-unit').value;
  }
  return o;
}
function specVisibility(kind) {
  const vibk = kind === 'ir' || kind === 'raman';
  root.querySelectorAll('.dv-vibonly').forEach(e => { e.style.display = vibk ? '' : 'none'; });
  root.querySelectorAll('.dv-elonly').forEach(e => { e.style.display = vibk ? 'none' : ''; });
  root.querySelectorAll('.dv-ramanonly').forEach(e => { e.style.display = kind === 'raman' ? '' : 'none'; });
  root.querySelectorAll('.dv-ironly').forEach(e => { e.style.display = kind === 'ir' ? '' : 'none'; });
  $('dv-spec-fwhm-unit').textContent = vibk ? 'cm⁻¹' : 'eV';
}
const PALETTE = ['#1f5fa8', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b'];
async function renderSpectrum() {
  const plot = $('dv-spec-plot');
  let kind = $('dv-spec-kind').value;
  if (current && currentTab === 'spec') {
    const d = current.data;
    // pick a kind the file has
    const has = { ir: !!d.freq, raman: !!(d.freq && d.freq.raman), uvvis: !!d.td, ecd: !!(d.td && d.td.states.some(s => s.R)) };
    if (!has[kind]) { const k2 = ['ir', 'uvvis', 'raman', 'ecd'].find(k => has[k]); if (k2) { kind = k2; $('dv-spec-kind').value = k2; } }
  }
  specVisibility(kind);
  if (currentTab !== 'spec' || !window.Plotly) return;
  const targets = $('dv-spec-all').checked ? files : (current ? [current] : []);
  const usable = targets.filter(f => (kind === 'ir' || kind === 'raman') ? f.data.freq && (kind === 'ir' || f.data.freq.raman) : f.data.td);
  if (!usable.length) { Plotly.purge(plot); plot.innerHTML = '<p class="note">No data for this spectrum in the file' + (targets.length > 1 ? 's' : '') + '.</p>'; return; }
  plot.querySelector(':scope > p.note')?.remove(); // not innerHTML = '': Plotly.react would then update a plot whose SVG is gone
  const opts = specOptions(kind);
  let results;
  try {
    results = await Promise.all(usable.map(f => py('spectrum', Object.assign({ file: f.name }, opts)).then(r => ({ f, r }))));
  } catch (err) { say('Spectrum: ' + err.message); return; }
  lastSpectrum = { kind, results };
  const traces = [];
  const sticks = $('dv-spec-sticks').checked;
  // transmittance: T = 100 · 10^(−ε/ε_max), the strongest band of all shown spectra at 10 %; sticks hang from the top
  const trans = kind === 'ir' && $('dv-spec-trans').checked;
  const broaden = $('dv-spec-broaden').checked;
  const epsMax = trans ? Math.max(...results.map(({ r }) => Math.max(...r.y))) || 1 : 1;
  const toT = y => 100 * Math.pow(10, -y / epsMax);
  lastSpectrum.toT = trans ? toT : null;
  results.forEach(({ f, r }, n) => {
    const color = PALETTE[n % PALETTE.length];
    if (broaden) traces.push({ x: r.x, y: trans ? r.y.map(toT) : r.y, mode: 'lines', name: f.name, line: { color, width: 2 }, hoverinfo: 'skip' });
    if (sticks || !broaden) {
      const sx = [], sy = [], text = [];
      r.sticks.x.forEach((x, i) => { sx.push(x, x, null); sy.push(0, r.sticks.y[i], null); text.push('', '', ''); });
      traces.push({ x: sx, y: sy, mode: 'lines', yaxis: 'y2', name: f.name + ' (sticks)', showlegend: false, line: { color, width: 1.3 }, hoverinfo: 'skip' });
      traces.push({ x: r.sticks.x, y: r.sticks.y, mode: 'markers', yaxis: 'y2', showlegend: false, marker: { size: 6, color, opacity: 0.6 },
        customdata: r.sticks.x.map((_, i) => [n, i]), hovertemplate: (kind === 'ir' || kind === 'raman') ? 'mode %{customdata[1]}<br>%{x:.1f} cm⁻¹<br>%{y:.3g}<extra></extra>' : 'state<br>%{x:.3g}<br>%{y:.4g}<extra></extra>' });
    }
  });
  if (expData) {
    const ymax = Math.max(...results.map(({ r }) => Math.max(...r.y.map(Math.abs))));
    const emax = Math.max(...expData.y.map(Math.abs)) || 1;
    let ey = expData.y.map(v => v / emax * ymax), name = 'experiment (scaled)';
    if (trans) {
      // an experimental spectrum already in transmittance (mostly high values, at most 100) is shown as it is
      const sorted = expData.y.slice().sort((a, b) => a - b), med = sorted[Math.floor(sorted.length / 2)];
      if (sorted[0] >= -1 && emax <= 100.5 && med > 0.5 * emax) { ey = expData.y.map(v => emax <= 1.01 ? v * 100 : v); name = 'experiment'; }
      else ey = ey.map(toT);
    }
    traces.push({ x: expData.x, y: ey, mode: 'lines', name, line: { color: '#222', width: 1.5, dash: 'dot' }, hoverinfo: 'skip' });
  }
  const vibk = kind === 'ir' || kind === 'raman';
  const stickMax = Math.max(1e-9, ...results.map(({ r }) => Math.max(0, ...r.sticks.y)));
  const xt = vibk ? 'wavenumber (cm⁻¹)' : { nm: 'wavelength (nm)', eV: 'energy (eV)', 'cm-1': 'wavenumber (cm⁻¹)' }[opts.unit];
  const yt = trans ? 'transmittance (%)' : { ir: 'ε (L mol⁻¹ cm⁻¹)', raman: opts.raman_mode === 'intensity' ? 'Raman intensity (arb.)' : 'Raman activity (broadened)', uvvis: 'ε (L mol⁻¹ cm⁻¹)', ecd: 'Δε (L mol⁻¹ cm⁻¹)' }[kind];
  const y2t = { ir: 'IR intensity (km/mol)', raman: 'activity (Å⁴/amu)', uvvis: 'oscillator strength f', ecd: 'R (10⁻⁴⁰ cgs)' }[kind];
  Plotly.react(plot, traces, {
    margin: { l: 70, r: 70, t: 10, b: 50 }, height: 380, showlegend: results.length > 1 || !!expData, legend: { orientation: 'h', y: -0.25 },
    xaxis: { title: xt, autorange: kind === 'ir' ? 'reversed' : true, zeroline: false },
    yaxis: !broaden ? { visible: false, overlaying: undefined } : trans ? { title: yt, range: [0, 105], zeroline: false } : { title: yt, zeroline: kind === 'ecd', rangemode: kind === 'ecd' ? 'normal' : 'tozero' },
    // sticks hang from 100 % and the strongest ends at 10 %, like its band: I = 0 at T = 100, I_max at T = 10
    // without broadening the lines alone are drawn, on this axis moved to the left
    yaxis2: trans ? { title: y2t, overlaying: 'y', side: broaden ? 'right' : 'left', showgrid: !broaden, zeroline: false, range: [stickMax * 100 / 90, -stickMax * 5 / 90] }
      : { title: y2t, overlaying: 'y', side: broaden ? 'right' : 'left', showgrid: !broaden, zeroline: kind === 'ecd' && !broaden, rangemode: kind === 'ecd' ? 'normal' : 'tozero' },
  }, { responsive: true, displaylogo: false });
  plot.removeAllListeners && plot.removeAllListeners('plotly_click');
  plot.on('plotly_click', ev => {
    const p = ev.points.find(q => q.customdata);
    if (!p) return;
    const [n, i] = p.customdata;
    const f = results[n].f;
    if (f !== current) showFile(f);
    if (vibk) { selectTab('vib'); playMode(i); }
    else { selectTab('td'); highlightState(results[n].r.sticks.state[i], results[n].r.sticks.mult[i]); }
  });
}
['dv-spec-kind', 'dv-spec-shape', 'dv-spec-unit', 'dv-raman-mode', 'dv-spec-sticks', 'dv-spec-all', 'dv-spec-trans', 'dv-spec-broaden'].forEach(id => $(id).addEventListener('change', renderSpectrum));
['dv-spec-fwhm', 'dv-spec-scale', 'dv-spec-shift', 'dv-laser', 'dv-spec-min', 'dv-spec-max'].forEach(id => $(id).addEventListener('change', renderSpectrum));
$('dv-spec-kind').addEventListener('change', () => { $('dv-spec-min').value = ''; $('dv-spec-max').value = ''; });
$('dv-spec-unit').addEventListener('change', () => { $('dv-spec-min').value = ''; $('dv-spec-max').value = ''; });
$('dv-spec-exp').addEventListener('change', async e => {
  const f = e.target.files && e.target.files[0];
  if (!f) { expData = null; renderSpectrum(); return; }
  const x = [], y = [];
  (await f.text()).split(/\r?\n/).forEach(line => {
    const t = line.trim().split(/[\s,;]+/).map(Number);
    if (t.length >= 2 && Number.isFinite(t[0]) && Number.isFinite(t[1])) { x.push(t[0]); y.push(t[1]); }
  });
  expData = x.length ? { x, y } : null;
  say(expData ? `${f.name}: ${x.length} points, scaled to the calculated maximum.` : `${f.name}: no two-column data found.`);
  renderSpectrum();
});
$('dv-spec-csv').addEventListener('click', () => {
  if (!lastSpectrum) return;
  const lines = [];
  lastSpectrum.results.forEach(({ f, r }) => {
    lines.push(`# ${f.name} ${lastSpectrum.kind} (${r.xunit})`);
    const T = lastSpectrum.toT;
    lines.push(T ? 'x,y,transmittance (%)' : 'x,y');
    r.x.forEach((x, i) => lines.push(T ? `${x},${r.y[i]},${T(r.y[i])}` : `${x},${r.y[i]}`));
    lines.push('# sticks', 'x,y');
    r.sticks.x.forEach((x, i) => lines.push(`${x},${r.sticks.y[i]}`));
  });
  download(new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' }), baseName() + '_' + lastSpectrum.kind + '.csv');
});

// ------------------------------------------------------------------ excited states
function orbLabel(n, nocc) {
  if (!nocc) return String(n);
  if (n <= nocc) return n === nocc ? 'HOMO' : `HOMO−${nocc - n}`;
  return n === nocc + 1 ? 'LUMO' : `LUMO+${n - nocc - 1}`;
}
function renderTd() {
  const box = $('dv-td-table');
  if (!current || !current.data.td) { box.innerHTML = '<p class="note">No excited states in this file.</p>'; return; }
  const d = current.data;
  const na = d.mos ? d.mos.nocc_a : null, nb = d.mos ? d.mos.nocc_b : null;
  const hasR = d.td.states.some(s => s.R !== null && s.R !== undefined);
  const canShow = !!pairedSource();
  box.innerHTML = `<table class="dv-table"><tr><th>state</th><th>mult.</th><th>sym.</th><th>E (eV)</th><th>λ (nm)</th><th>f</th>${hasR ? '<th>R (10⁻⁴⁰)</th>' : ''}<th>main transitions</th></tr>` +
    d.td.states.map((s, k) => {
      const tr = s.transitions.slice(0, 4).filter(t => t.weight >= 0.04 || t === s.transitions[0]).map(t => {
        const no = t.spin === 'b' ? nb : na;
        const label = `${orbLabel(t.from, no)} → ${orbLabel(t.to, no)}${t.spin === 'b' ? ' (β)' : d.mos && d.mos.beta ? ' (α)' : ''}`;
        const btn = canShow ? ` <button type="button" class="dv-small" data-pair="${t.from},${t.to},${t.spin}" title="Show the two orbitals one after the other">show</button>` : '';
        return `${esc(label)} ${(t.weight * 100).toFixed(0)}%${btn}`;
      }).join('<br>');
      return `<tr data-state="${s.n}" data-mult="${s.mult}"><td>${s.n}</td><td>${s.mult ?? ''}</td><td>${esc(s.sym || '')}</td><td>${s.eV.toFixed(3)}</td><td>${s.nm ? s.nm.toFixed(1) : ''}</td><td>${(s.f ?? 0).toFixed(4)}</td>${hasR ? `<td>${s.R !== null && s.R !== undefined ? s.R.toFixed(3) : ''}</td>` : ''}<td>${tr}</td></tr>`;
    }).join('') + '</table>' +
    '<p class="note">Weights are the squared coefficients (×2 for closed shells in Gaussian\'s normalization). "show" draws the donor and then the acceptor orbital from the paired .fchk or Molden file.</p>';
  box.querySelectorAll('button[data-pair]').forEach(b => b.addEventListener('click', async () => {
    const [from, to, spin] = b.dataset.pair.split(',');
    selectTab('mo');
    $('dv-mo-source').value = pairedSource().name;
    $('dv-mo-spin').value = spin === 'b' ? 'beta' : 'alpha';
    fillMoList();
    await showOrbital(+from - 1);
    say(`Donor orbital ${from}; showing the acceptor ${to} in 2 s.`);
    setTimeout(() => { $('dv-mo-list').value = String(+to - 1); showOrbital(+to - 1); }, 2000);
  }));
}
function highlightState(n, mult) {
  const tr = $('dv-td-table').querySelector(`tr[data-state="${n}"][data-mult="${mult}"]`) || $('dv-td-table').querySelector(`tr[data-state="${n}"]`);
  if (!tr) return;
  $('dv-td-table').querySelectorAll('tr.dv-sel').forEach(r => r.classList.remove('dv-sel'));
  tr.classList.add('dv-sel');
  tr.scrollIntoView({ block: 'nearest' });
}

// ------------------------------------------------------------------ orbitals
let shownCube = null;      // { cube, name, density }
const cubeCache = new Map();
function orbitalSources() { return files.filter(f => f.data.orbitals); }
// the orbital file that belongs to the shown output: itself, or a .fchk / .molden with the same name
function pairedSource() {
  if (!current) return null;
  if (current.data.orbitals) return current;
  return orbitalSources().find(f => stem(f.name) === stem(current.name)) || null;
}
function bestSource() {
  const p = pairedSource();
  if (p) return p;
  if (current && current.data.mos) return null; // its own orbital energies
  return orbitalSources()[0] || null;
}
function renderMo() {
  const sel = $('dv-mo-source');
  const src = orbitalSources();
  const prev = sel.value;
  const opts = src.map(f => { const o = document.createElement('option'); o.value = f.name; o.textContent = f.name; return o; });
  if (current && current.data.mos && !current.data.orbitals) {
    const o = document.createElement('option'); o.value = ''; o.textContent = current.name + ' (energies only)'; opts.unshift(o);
  }
  sel.replaceChildren(...opts);
  const best = bestSource();
  sel.value = best ? best.name : '';
  fillMoList();
  drawLevels();
}
function moData() {
  const name = $('dv-mo-source').value;
  const f = (name && files.find(x => x.name === name)) || (current && current.data.mos ? current : null);
  return f ? { f, mos: f.data.mos } : null;
}
function fillMoList() {
  const list = $('dv-mo-list');
  const md = moData();
  list.replaceChildren();
  if (!md || !md.mos) return;
  const spin = $('dv-mo-spin').value === 'beta' && md.mos.beta ? 'beta' : 'alpha';
  const E = md.mos[spin];
  const nocc = spin === 'beta' ? md.mos.nocc_b : md.mos.nocc_a;
  E.forEach((e, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = `${i + 1} ${orbLabel(i + 1, nocc)} · ${e.toFixed(3)} eV`;
    list.appendChild(o);
  });
  list.value = String(Math.max(0, nocc - 1));
}
// The orbital energy diagram (after CYLview's orbital picker): a line per orbital at its energy, eV on the left and
// hartree on the right, one column (restricted) or α and β side by side; occupied levels carry their electrons,
// near-degenerate levels sit side by side as shorter lines; hover, click to show, wheel to zoom, drag to pan.
const HARTREE_EV = 27.211386245988;
let lvRange = null;   // [lo, hi] in eV once zoomed or panned
let lvKey = '';       // the source the range belongs to
let lastOrb = null;   // { file, spin, index } of the orbital on screen
function levelColumns(md) {
  const m = md.mos;
  const cols = m.beta ? [['alpha', 'α'], ['beta', 'β']] : [['alpha', 'MO']];
  return cols.map(([spin, title]) => {
    const E = m[spin], nocc = spin === 'beta' ? m.nocc_b : m.nocc_a;
    const occ = i => {
      if (spin === 'alpha' && m.occ && m.occ[i] !== undefined && m.occ[i] !== null) return m.occ[i];
      if (m.beta) return i < nocc ? 1 : 0;
      const nb = m.nocc_b ?? nocc; // restricted open shell: doubly, then singly occupied
      return i < Math.min(nocc, nb) ? 2 : i < Math.max(nocc, nb) ? 1 : 0;
    };
    return { spin, title, E, nocc, occ };
  });
}
function levelRange(cols, mode) {
  let lo = Infinity, hi = -Infinity;
  cols.forEach(c => {
    let a, b;
    if (mode === 'all') { a = 0; b = c.E.length - 1; }
    else if (mode === 'occupied') { a = 0; b = Math.max(0, c.nocc - 1); }
    else { const w = mode === 'wide' ? 10 : 4; a = Math.max(0, c.nocc - 1 - w); b = Math.min(c.E.length - 1, c.nocc + w); }
    // keep deep core levels from squashing the frontier window
    const floor = mode === 'frontier' || mode === 'wide' ? (c.E[c.nocc - 1] ?? 0) - (mode === 'wide' ? 40 : 20) : -Infinity;
    for (let i = a; i <= b; i++) { if (c.E[i] < floor) continue; lo = Math.min(lo, c.E[i]); hi = Math.max(hi, c.E[i]); }
  });
  if (!Number.isFinite(lo)) { lo = -10; hi = 5; }
  const pad = Math.max(0.4, (hi - lo) * 0.07);
  return [lo - pad, hi + pad];
}
function niceStep(span, n = 6) {
  const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}
function arrowPath(x, yMid, up, len) {
  const y0 = up ? yMid + len / 2 : yMid - len / 2, y1 = up ? yMid - len / 2 : yMid + len / 2, h = up ? 4 : -4;
  return `M${x} ${y0}L${x} ${y1}M${x - 3} ${y1 + h}L${x} ${y1}L${x + 3} ${y1 + h}`;
}
function levelsSvg(md, W, H, range, opts = {}) {
  const cols = levelColumns(md);
  const [lo, hi] = range;
  const ml = 54, mr = 58, mt = 30, mb = 14;
  const pw = W - ml - mr, ph = H - mt - mb;
  const yOf = e => mt + (hi - e) / (hi - lo) * ph;
  const font = 'Helvetica, Arial, sans-serif';
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="${font}">`,
    `<defs><clipPath id="lvclip"><rect x="${ml}" y="${mt}" width="${pw}" height="${ph}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`];
  // grid and axes: eV on the left, the same lines in hartree on the right
  const step = niceStep(hi - lo);
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    const y = yOf(v).toFixed(1), lab = Math.abs(v) < step / 1e3 ? '0' : v.toFixed(step < 1 ? 1 : 0);
    out.push(`<line x1="${ml}" x2="${W - mr}" y1="${y}" y2="${y}" stroke="#e4e4e4" stroke-width="1"/>`,
      `<text x="${ml - 7}" y="${y}" dy="0.35em" text-anchor="end" font-size="11" fill="#666">${lab}</text>`,
      `<text x="${W - mr + 7}" y="${y}" dy="0.35em" font-size="11" fill="#666">${(v / HARTREE_EV).toFixed(2)}</text>`);
  }
  out.push(`<text x="${ml - 7}" y="${mt - 12}" text-anchor="end" font-size="11" fill="#444">eV</text>`,
    `<text x="${W - mr + 7}" y="${mt - 12}" font-size="11" fill="#444">Ha</text>`,
    `<line x1="${ml}" x2="${ml}" y1="${mt}" y2="${mt + ph}" stroke="#999"/><line x1="${W - mr}" x2="${W - mr}" y1="${mt}" y2="${mt + ph}" stroke="#999"/>`);
  const colW = pw / cols.length;
  const L = Math.min(120, colW * 0.55);
  const hits = [];
  cols.forEach((c, ci) => {
    const cx = ml + colW * (ci + 0.5);
    out.push(`<text x="${cx}" y="${mt - 12}" text-anchor="middle" font-size="12" font-weight="bold" fill="#333">${c.title}</text>`);
    out.push('<g clip-path="url(#lvclip)">');
    // groups of (nearly) degenerate levels, side by side
    // arrows shrink where levels crowd together
    const room = i => Math.min(i > 0 ? Math.abs(yOf(c.E[i - 1]) - yOf(c.E[i])) : 99, i < c.E.length - 1 ? Math.abs(yOf(c.E[i + 1]) - yOf(c.E[i])) : 99);
    const groups = [];
    c.E.forEach((e, i) => { const g = groups[groups.length - 1]; if (g && Math.abs(e - c.E[g[g.length - 1]]) < 0.02) g.push(i); else groups.push([i]); });
    for (const g of groups) {
      const e0 = c.E[g[0]];
      if (e0 < lo - 0.5 || e0 > hi + 0.5) continue;
      const k = g.length, gap = 6, len = (L - (k - 1) * gap) / k;
      g.forEach((i, j) => {
        const e = c.E[i], y = yOf(e), x0 = cx - L / 2 + j * (len + gap), x1 = x0 + len;
        const o = c.occ(i);
        const shown = lastOrb && lastOrb.file === md.f.name && lastOrb.spin === c.spin && lastOrb.index === i;
        const color = shown ? '#e8740c' : o > 0.05 ? '#222222' : '#a6acb3';
        out.push(`<line x1="${x0.toFixed(1)}" x2="${x1.toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="${shown ? 3 : 2}" stroke-linecap="round"/>`);
        // electrons: ↑↓ for a doubly occupied level, a blue ↑ (α) or a red ↓ (β) for a singly occupied one
        const r0 = room(i), al = Math.max(5, Math.min(13, (r0 < 0.5 ? 99 : r0) * 0.8));
        const xm = (x0 + x1) / 2;
        if (o > 1.5) out.push(`<path d="${arrowPath(xm - 4, y, true, al)} ${arrowPath(xm + 4, y, false, al)}" stroke="#2b62c8" stroke-width="1.5" fill="none"/>`);
        else if (o > 0.5) out.push(`<path d="${arrowPath(xm, y, c.spin !== 'beta', al)}" stroke="${c.spin === 'beta' ? '#d23a2f' : '#2b62c8'}" stroke-width="1.5" fill="none"/>`);
        if (shown) out.push(`<text x="${x0 - 5}" y="${y}" dy="0.35em" text-anchor="end" font-size="11" fill="#e8740c">${i + 1}</text>`);
        hits.push({ spin: c.spin, i, x0, x1, y, e, o, nocc: c.nocc, title: c.title });
      });
      // HOMO / LUMO beside their group
      const hl = g.includes(c.nocc - 1) ? 'HOMO' : g.includes(c.nocc) ? 'LUMO' : '';
      if (hl) out.push(`<text x="${cx + L / 2 + 8}" y="${yOf(e0)}" dy="0.35em" font-size="11" fill="#555">${hl}</text>`);
    }
    out.push('</g>');
  });
  if (opts.title) out.push(`<text x="${W / 2}" y="${H - 2}" text-anchor="middle" font-size="10" fill="#888">${esc(opts.title)}</text>`);
  out.push('</svg>');
  return { svg: out.join(''), hits, yOf, mt, ph };
}
function drawLevels() {
  const box = $('dv-mo-levels');
  const md = moData();
  if (currentTab !== 'mo') return;
  if (!md || !md.mos) { box.innerHTML = '<p class="note">No orbital energies in this file.</p>'; return; }
  const key = md.f.name + '|' + !!md.mos.beta;
  if (key !== lvKey) { lvKey = key; lvRange = null; if ($('dv-mo-view').value === 'custom') $('dv-mo-view').value = 'frontier'; }
  const range = lvRange || levelRange(levelColumns(md), $('dv-mo-view').value);
  const W = box.clientWidth || 600, H = box.clientHeight || 520;
  const r = levelsSvg(md, W, H, range);
  box.innerHTML = r.svg + '<div class="dv-levels-tip"></div>';
  box._lv = { md, range, hits: r.hits, W, H, ph: r.ph };
}
function levelAt(box, e) {
  const lv = box._lv;
  if (!lv) return null;
  const rect = box.getBoundingClientRect();
  const x = (e.clientX - rect.left) * lv.W / rect.width, y = (e.clientY - rect.top) * lv.H / rect.height;
  let best = null, bd = 10;   // generous: the nearest level within 10 units, a little past its ends
  for (const h of lv.hits) {
    if (x < h.x0 - 8 || x > h.x1 + 8) continue;
    const d = Math.abs(y - h.y);
    if (d < bd) { bd = d; best = h; }
  }
  return best;
}
(() => {
  const box = $('dv-mo-levels');
  let drag = null;
  box.addEventListener('pointermove', e => {
    const tipEl = box.querySelector('.dv-levels-tip');
    if (drag) {
      const lv = box._lv;
      if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) return; // a click, not yet a drag
      drag.moved = true;
      const de = (e.clientY - drag.y) / box.getBoundingClientRect().height * lv.H / lv.ph * (drag.range[1] - drag.range[0]);
      lvRange = [drag.range[0] + de, drag.range[1] + de];
      $('dv-mo-view').value = 'custom';
      drawLevels();
      return;
    }
    const h = levelAt(box, e);
    box.style.cursor = h ? 'pointer' : '';
    if (!tipEl) return;
    if (!h) { tipEl.style.display = 'none'; return; }
    tipEl.textContent = `${h.title === 'MO' ? '' : h.title + ' '}#${h.i + 1} ${orbLabel(h.i + 1, h.nocc)} · ${h.e.toFixed(3)} eV · ${(h.e / HARTREE_EV).toFixed(4)} Ha · occupation ${(+h.o).toFixed(h.o % 1 ? 3 : 0)}`;
    const rect = box.getBoundingClientRect();
    tipEl.style.left = Math.min(e.clientX - rect.left + 12, rect.width - 260) + 'px';
    tipEl.style.top = (e.clientY - rect.top + 12) + 'px';
    tipEl.style.display = 'block';
  });
  box.addEventListener('pointerleave', () => { const t = box.querySelector('.dv-levels-tip'); if (t) t.style.display = 'none'; });
  box.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !box._lv) return;
    drag = { x: e.clientX, y: e.clientY, range: box._lv.range.slice(), moved: false, h: levelAt(box, e) };
    box.setPointerCapture(e.pointerId);
    box.classList.add('dv-dragging');
  });
  box.addEventListener('pointerup', e => {
    const d = drag;
    drag = null;
    box.classList.remove('dv-dragging');
    if (!d || d.moved || !d.h) return;
    $('dv-mo-spin').value = d.h.spin; fillMoList();
    $('dv-mo-list').value = String(d.h.i);
    showOrbital(d.h.i);
  });
  box.addEventListener('wheel', e => {
    if (!box._lv || !(e.ctrlKey || e.metaKey)) return; // plain wheel scrolls the page; pinch arrives as ctrl+wheel
    e.preventDefault();
    const lv = box._lv, rect = box.getBoundingClientRect();
    const y = (e.clientY - rect.top) * lv.H / rect.height;
    const [lo, hi] = lv.range;
    const at = hi - (y - 30) / lv.ph * (hi - lo);
    const k = Math.pow(1.0015, e.deltaY);
    lvRange = [at - (at - lo) * k, at + (hi - at) * k];
    $('dv-mo-view').value = 'custom';
    drawLevels();
  }, { passive: false });
  box.addEventListener('dblclick', () => { lvRange = null; $('dv-mo-view').value = 'frontier'; drawLevels(); });
  $('dv-mo-view').addEventListener('change', () => { lvRange = null; drawLevels(); });
  new ResizeObserver(() => { if (currentTab === 'mo') drawLevels(); }).observe(box);
  $('dv-mo-svg').addEventListener('click', () => {
    const md = moData();
    if (!md || !md.mos) return;
    const range = lvRange || levelRange(levelColumns(md), $('dv-mo-view').value);
    const r = levelsSvg(md, md.mos.beta ? 560 : 400, 640, range);
    download(new Blob([r.svg], { type: 'image/svg+xml' }), stem(md.f.name) + '_orbital_levels.svg');
  });
})();
async function showOrbital(index, kind = 'mo') {
  const md = moData();
  if (!md || !md.f.data.orbitals) { say('Load the job\'s .fchk or Molden file for orbitals, or an ORCA output run with ! PrintBasis PrintMOs (other logs list only the energies).'); return; }
  const spin = $('dv-mo-spin').value;
  const spacing = parseFloat($('dv-grid').value);
  const key = `${md.f.name}|${kind}|${spin}|${index}|${spacing}`;
  let cube = cubeCache.get(key);
  if (!cube) {
    const t0 = performance.now();
    try {
      const r = await busy(kind === 'mo' ? `Computing orbital ${index + 1} on a grid…` : `Computing the ${kind === 'spin' ? 'spin ' : ''}density on a grid…`, () => py('orbital', { file: md.f.name, kind, spin, index, spacing }));
      const bin = atob(r.data);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      cube = { origin: r.origin, axes: r.axes, n: r.n, data: new Float32Array(bytes.buffer), atoms: [], min: kind === 'density' ? 0 : -r.max, max: r.max, norm: r.norm };
      cubeCache.set(key, cube);
      if (cubeCache.size > 12) cubeCache.delete(cubeCache.keys().next().value);
      say(`${kind === 'mo' ? `Orbital ${index + 1}` : kind === 'spin' ? 'Spin density' : 'Electron density'}: ${r.n.join(' × ')} points in ${((performance.now() - t0) / 1000).toFixed(1)} s` + (kind === 'mo' ? ` (∫|ψ|² = ${r.norm.toFixed(3)} on the grid)` : ` (${r.norm.toFixed(2)} electrons on the grid)`) + '.');
    } catch (e) { return; }
  }
  // geometry check: the orbital file's atoms should sit on the shown atoms
  const src = md.f.data.steps[md.f.data.steps.length - 1];
  const P = mol.atoms.map(a => a.pos);
  const off = src.xyz.length === P.length ? Math.max(...src.xyz.map((q, i) => Math.hypot(q[0] - P[i][0], q[1] - P[i][1], q[2] - P[i][2]))) : Infinity;
  if (off > 0.05) {
    setMol({ atoms: src.elements.map((el, i) => ({ el, pos: src.xyz[i] })), bonds: (src.bonds || []).map(b => [b[0], b[1], 1]) }, { undo: true });
    if (!src.bonds) py('bonds', { atoms: packAtoms() }).then(r => { mol.bonds = r.bonds; rebuild(); }).catch(() => {});
  }
  if (kind === 'density' && parseFloat($('dv-iso').value) > 0.02) $('dv-iso').value = 0.02;
  if (kind === 'spin' && parseFloat($('dv-iso').value) > 0.01) $('dv-iso').value = 0.004;
  if (kind === 'mo' && parseFloat($('dv-iso').value) < 0.01) $('dv-iso').value = 0.03;
  shownCube = { cube, name: key, density: kind === 'density', label: kind === 'mo' ? `MO ${index + 1}` : kind };
  lastOrb = kind === 'mo' ? { file: md.f.name, spin, index } : null;
  drawSurfaces();
  drawLevels();
}
function clearSurfaces() {
  surfGroup.children.forEach(m => { m.geometry.dispose(); m.material.dispose(); });
  surfGroup.clear();
  surfOutlines = [];
  shownCube = null;
  if (lastOrb) { lastOrb = null; drawLevels(); }
  requestRender();
}
// a lobe's outline: the surface pushed out along its normals by a few pixels, drawn from the inside in black
const OUTLINE_VS = 'uniform float w; void main() { vec3 p = position + normalize(normal) * w; gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0); }';
const OUTLINE_FS = 'void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); }';
function outwardSign(pos, nor) {
  // whether the normals point away from the lobes: compare them with the direction from the mesh's center
  let cx = 0, cy = 0, cz = 0;
  const n = pos.length / 3;
  for (let i = 0; i < pos.length; i += 3) { cx += pos[i]; cy += pos[i + 1]; cz += pos[i + 2]; }
  cx /= n; cy /= n; cz /= n;
  let dot = 0;
  for (let i = 0; i < pos.length; i += 3) dot += (pos[i] - cx) * nor[i] + (pos[i + 1] - cy) * nor[i + 1] + (pos[i + 2] - cz) * nor[i + 2];
  return dot >= 0 ? 1 : -1;
}
// isosurfaces are cached per cube, isovalue and sign, so a new style, color or opacity redraws at once
function isoCached(cube, iso, sign) {
  if (!cube._iso) cube._iso = new Map();
  const key = iso + '|' + sign;
  let s = cube._iso.get(key);
  if (!s) {
    s = isosurface(cube, iso, sign);
    cube._iso.set(key, s);
    if (cube._iso.size > 6) cube._iso.delete(cube._iso.keys().next().value);
  }
  return s;
}
function surfaceMeshes(g, color, style, op, outline) {
  const out = [];
  const solid = (opts, order) => { const m = new THREE.Mesh(g, opts); m.renderOrder = order; out.push(m); return m; };
  if (style === 'mesh' || style === 'meshsolid') {
    if (style === 'meshsolid') solid(new THREE.MeshPhongMaterial({ color, transparent: true, opacity: Math.min(op, 0.3), side: THREE.DoubleSide, shininess: 30, depthWrite: false }), 2);
    const w = new THREE.LineSegments(new THREE.WireframeGeometry(g), new THREE.LineBasicMaterial({ color, transparent: true, opacity: Math.max(0.35, Math.min(1, op + 0.1)) }));
    w.userData.ownGeo = true; w.renderOrder = 3;
    out.push(w);
    return out;
  }
  if (style === 'glass') {
    // back faces first, then front faces: soft see-through lobes that still read as solids
    const mat = side => new THREE.MeshPhongMaterial({ color, transparent: true, opacity: Math.min(op, 0.55), side, shininess: 80, specular: 0x444444, depthWrite: false });
    solid(mat(THREE.BackSide), 2);
    solid(mat(THREE.FrontSide), 3);
    return out;
  }
  const mat = style === 'matte'
    ? new THREE.MeshLambertMaterial({ color, transparent: op < 1, opacity: op, side: THREE.DoubleSide, depthWrite: op >= 1 })
    : new THREE.MeshPhongMaterial({ color, transparent: op < 1, opacity: op, side: THREE.DoubleSide, shininess: 90, specular: 0x5a5a5a, depthWrite: op >= 1 });
  solid(mat, 2);
  return out;
}
function drawSurfaces() {
  surfGroup.children.forEach(m => { m.geometry.dispose(); m.material.dispose(); });
  surfGroup.clear();
  surfOutlines = [];
  if (!shownCube) { requestRender(); return; }
  const iso = Math.abs(parseFloat($('dv-iso').value)) || 0.03;
  const op = parseFloat($('dv-opacity').value);
  const style = $('dv-surf-style').value;
  const lobes = shownCube.density ? [[1, $('dv-col-pos').value]] : [[1, $('dv-col-pos').value], [-1, $('dv-col-neg').value]];
  for (const [sign, color] of lobes) {
    const s = isoCached(shownCube.cube, iso, sign);
    if (!s.positions.length) continue;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(s.positions, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(s.normals, 3));
    surfaceMeshes(g, color, style, op).forEach(m => surfGroup.add(m));
    if ($('dv-outline').checked && style !== 'mesh' && style !== 'meshsolid') {
      const o = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: { w: { value: 0.03 } }, vertexShader: OUTLINE_VS, fragmentShader: OUTLINE_FS, side: THREE.BackSide }));
      o.userData = { screenOnly: true, sign: outwardSign(s.positions, s.normals) };
      o.renderOrder = 1;
      surfGroup.add(o);
      surfOutlines.push(o);
    }
  }
  requestRender();
}
$('dv-col-preset').addEventListener('change', () => {
  const v = $('dv-col-preset').value;
  if (v === 'custom') return;
  const [pos, neg] = v.split(',');
  $('dv-col-pos').value = pos; $('dv-col-neg').value = neg;
  drawSurfaces();
});
['dv-col-pos', 'dv-col-neg'].forEach(id => $(id).addEventListener('input', () => { $('dv-col-preset').value = 'custom'; }));
$('dv-surf-style').addEventListener('change', () => {
  const st = $('dv-surf-style').value, op = $('dv-opacity');
  if (st === 'glass' && parseFloat(op.value) > 0.55) op.value = 0.45;
  if ((st === 'glossy' || st === 'matte') && parseFloat(op.value) < 0.6) op.value = 0.8;
  drawSurfaces();
});
$('dv-mo-source').addEventListener('change', () => { fillMoList(); drawLevels(); });
$('dv-mo-spin').addEventListener('change', () => { fillMoList(); });
$('dv-mo-show').addEventListener('click', () => showOrbital(+$('dv-mo-list').value));
$('dv-mo-list').addEventListener('change', () => showOrbital(+$('dv-mo-list').value));
$('dv-mo-dens').addEventListener('click', () => showOrbital(0, 'density'));
$('dv-mo-spind').addEventListener('click', () => showOrbital(0, 'spin'));
$('dv-mo-hide').addEventListener('click', clearSurfaces);
['dv-iso', 'dv-col-pos', 'dv-col-neg', 'dv-opacity'].forEach(id => $(id).addEventListener(id === 'dv-opacity' ? 'input' : 'change', drawSurfaces));
$('dv-cube-save').addEventListener('click', () => {
  if (!shownCube) { say('Show an orbital or density first.'); return; }
  const c = shownCube.cube;
  const B = 0.529177210903;
  const atoms = mol.atoms;
  const lines = ['Cube file written by the DFT tool', shownCube.label || shownCube.name,
    `${String(atoms.length).padStart(5)} ${c.origin.map(v => (v / B).toFixed(6).padStart(12)).join('')}`];
  for (let k = 0; k < 3; k++) lines.push(`${String(c.n[k]).padStart(5)} ${c.axes[k].map(v => (v / B).toFixed(6).padStart(12)).join('')}`);
  atoms.forEach(a => lines.push(`${String((ELEMENTS[a.el] || { z: 0 }).z).padStart(5)} ${'0.000000'.padStart(12)}${a.pos.map(v => (v / B).toFixed(6).padStart(12)).join('')}`));
  const out = [lines.join('\n')];
  const d = c.data;
  let row = [];
  for (let i = 0; i < d.length; i++) {
    row.push(d[i].toExponential(5).padStart(13));
    if (row.length === 6 || (i + 1) % c.n[2] === 0) { out.push(row.join('')); row = []; }
  }
  download(new Blob([out.join('\n') + '\n'], { type: 'chemical/x-cube' }), baseName() + '.cube');
});

// ------------------------------------------------------------------ charges
function renderCharges() {
  const sel = $('dv-charge-kind');
  const prev = sel.value;
  sel.replaceChildren();
  const ch = current ? current.data.charges : {};
  Object.keys(ch).forEach(k => { const o = document.createElement('option'); o.value = k; o.textContent = k; sel.appendChild(o); });
  if (Object.keys(ch).includes(prev)) sel.value = prev;
  const box = $('dv-charge-table');
  if (!Object.keys(ch).length) { box.innerHTML = '<p class="note">No atomic charges in this file.</p>'; return; }
  const keys = Object.keys(ch);
  box.innerHTML = `<table class="dv-table"><tr><th>atom</th>${keys.map(k => `<th>${esc(k)}</th>`).join('')}</tr>` +
    current.data.elements.map((el, i) => `<tr><td>${el}${i + 1}</td>${keys.map(k => `<td>${ch[k][i] !== undefined ? ch[k][i].toFixed(4) : ''}</td>`).join('')}</tr>`).join('') +
    `<tr><th>sum</th>${keys.map(k => `<th>${ch[k].reduce((s, v) => s + v, 0).toFixed(4)}</th>`).join('')}</tr></table>`;
  if (currentTab === 'charges') applyCharges();
}
function applyCharges() {
  atomColors = null; atomLabels = null;
  const ch = current && current.data.charges;
  const key = $('dv-charge-kind').value;
  if (ch && ch[key] && ch[key].length === mol.atoms.length) {
    const q = ch[key];
    const range = parseFloat($('dv-charge-range').value) || Math.max(...q.map(Math.abs)) || 1;
    if ($('dv-charge-color').checked) {
      atomColors = q.map(v => {
        const t = Math.max(-1, Math.min(1, v / range));
        const c = new THREE.Color(1, 1, 1);
        if (t > 0) c.lerp(new THREE.Color('#d62728'), t); else c.lerp(new THREE.Color('#1f5fa8'), -t);
        return '#' + c.getHexString();
      });
    }
    if ($('dv-charge-labels').checked) atomLabels = q.map(v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2));
  }
  rebuild();
}
['dv-charge-kind', 'dv-charge-color', 'dv-charge-labels', 'dv-charge-range'].forEach(id => $(id).addEventListener('change', applyCharges));

// ------------------------------------------------------------------ input file
let inputTimer = 0;
let inputEdited = false;
function inputOptions() {
  const v = id => $(id).value;
  const unr = v('dv-in-unr');
  return {
    program: v('dv-in-program'), job: v('dv-in-job'), functional: v('dv-in-func'), basis: v('dv-in-basis'), dispersion: v('dv-in-disp'),
    solvation: v('dv-in-solv'), solvent: v('dv-in-solvent'), charge: parseInt(v('dv-in-charge'), 10) || 0, mult: parseInt(v('dv-in-mult'), 10) || 1,
    unrestricted: unr === 'auto' ? 'auto' : unr === 'yes', nprocs: parseInt(v('dv-in-nprocs'), 10) || 1, mem: parseFloat(v('dv-in-mem')) || 4,
    name: v('dv-in-name') || 'job', title: v('dv-in-title'), extra: v('dv-in-extra'), raman: $('dv-in-raman').checked,
    td: { on: $('dv-in-td-on').checked, nstates: parseInt(v('dv-in-nstates'), 10) || 10, root: parseInt(v('dv-in-root'), 10) || 1, spin: v('dv-in-tdspin'), tda: $('dv-in-tda').checked },
    frozen: frozen.slice(), scan: scanDef,
  };
}
function inputChanged(now) {
  clearTimeout(inputTimer);
  if (currentTab !== 'input') return;
  inputTimer = setTimeout(writeInput, now ? 0 : 250);
}
async function writeInput() {
  if (!mol.atoms.length) { $('dv-in-text').value = ''; $('dv-in-warn').textContent = 'Build or load a structure first.'; return; }
  try {
    const o = inputOptions();
    if (o.scan) o.scan.start = measure(o.scan.atoms);
    const r = await py('input', { atoms: packAtoms(), options: o });
    $('dv-in-text').value = r.text;
    inputEdited = false;
    $('dv-in-warn').textContent = r.warnings.join(' ');
    $('dv-in-electrons').textContent = `${r.electrons} electrons`;
    $('dv-in-save').dataset.filename = r.filename;
  } catch (e) {
    $('dv-in-warn').textContent = e.message;
  }
}
root.querySelectorAll('[data-panel="input"] input, [data-panel="input"] select').forEach(el => el.addEventListener(el.type === 'text' || el.type === 'number' ? 'input' : 'change', () => inputChanged()));
$('dv-in-text').addEventListener('input', () => { inputEdited = true; });
$('dv-in-save').addEventListener('click', () => {
  const name = $('dv-in-save').dataset.filename || (baseName() + ($('dv-in-program').value === 'orca' ? '.inp' : '.gjf'));
  download(new Blob([$('dv-in-text').value.replace(/\n/g, '\r\n').replace(/\r\r\n/g, '\r\n')], { type: 'text/plain' }), name);
});
$('dv-in-copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('dv-in-text').value); say('Input copied.'); } catch (e) { $('dv-in-text').select(); say('Press Ctrl+C (⌘C) to copy.'); }
});
$('dv-in-freeze').addEventListener('click', () => {
  if (!selection.length) { say('Select the atoms to freeze in the viewer (Select mode) first.'); return; }
  frozen = Array.from(new Set(frozen.concat(selection))).sort((a, b) => a - b);
  $('dv-in-frozen').textContent = frozen.map(atomName).join(', ');
  rebuildSelection(); inputChanged();
});
$('dv-in-unfreeze').addEventListener('click', () => { frozen = []; $('dv-in-frozen').textContent = 'none frozen'; rebuildSelection(); inputChanged(); });
$('dv-in-scan').addEventListener('click', () => {
  if (selection.length < 2) { say('Select 2, 3 or 4 atoms in the viewer (Select mode) first.'); return; }
  scanDef = { atoms: selection.slice(), steps: parseInt($('dv-in-scan-n').value, 10) || 10, step: parseFloat($('dv-in-scan-step').value) || 0.1 };
  if ($('dv-in-job').value !== 'scan' && $('dv-in-job').value !== 'opt') $('dv-in-job').value = 'scan';
  $('dv-in-scan-info').textContent = `${['', '', 'bond', 'angle', 'dihedral'][selection.length]} ${selection.map(atomName).join('–')}, from ${measure(selection).toFixed(selection.length === 2 ? 3 : 1)}`;
  inputChanged();
});
['dv-in-scan-n', 'dv-in-scan-step'].forEach(id => $(id).addEventListener('input', () => {
  if (!scanDef) return;
  scanDef.steps = parseInt($('dv-in-scan-n').value, 10) || 10; scanDef.step = parseFloat($('dv-in-scan-step').value) || 0.1; inputChanged();
}));
$('dv-in-scan-clear').addEventListener('click', () => { scanDef = null; $('dv-in-scan-info').textContent = ''; inputChanged(); });

// ------------------------------------------------------------------ fragments (the library comes from Python)
let fragmentsLoaded = false;
async function loadFragments() {
  if (fragmentsLoaded) return;
  fragmentsLoaded = true;
  try {
    const list = await py('fragments', {});
    const sel = $('dv-fragment');
    sel.replaceChildren();
    const groups = {};
    list.forEach(f => { (groups[f.group] = groups[f.group] || []).push(f); });
    Object.entries(groups).forEach(([g, items]) => {
      const og = document.createElement('optgroup'); og.label = g;
      items.forEach(f => { const o = document.createElement('option'); o.value = f.name; o.textContent = f.label; og.appendChild(o); });
      sel.appendChild(og);
    });
    sel.value = 'Me';
    if (currentTab !== 'input') say('Ready. Choose files, or build a molecule: pick Draw and click in the viewer.');
  } catch (e) { fragmentsLoaded = false; }
}
$('dv-fragment').addEventListener('focus', loadFragments);
root.querySelectorAll('.dv-mode').forEach(b => b.addEventListener('click', () => { if (b.dataset.mode !== 'select') loadFragments(); }));

// ------------------------------------------------------------------ reset
root.addEventListener('tool-reset', () => {
  stopVibration();
  if (playTimer) { clearInterval(playTimer); playTimer = null; $('dv-step-play').textContent = 'Play'; }
  py('forget', { names: files.map(f => f.name) }).catch(() => {});
  files = []; current = null; cubes = []; cubeCache.clear(); expData = null; lastSpectrum = null;
  undoStack = []; redoStack = []; frozen = []; scanDef = null; selection = [];
  mol = { atoms: [], bonds: [] };
  firstUse = true;
  clearSurfaces();
  rebuild(); renderFileList(); renderAll(); fitView();
  $('dv-in-text').value = ''; $('dv-in-warn').textContent = ''; $('dv-in-frozen').textContent = 'none frozen'; $('dv-in-scan-info').textContent = '';
  setElement('C'); setMode('select'); selectTab('summary');
  say('Ready. Choose files, or build a molecule below.');
});

// start
resize();
fitView();
renderAll();
specVisibility($('dv-spec-kind').value);
window.__dftview = {
  get mol() { return mol; }, get files() { return files; }, py, setMol, fitView, showFile, selectTab,
  screenOf(i) { // page coordinates of atom i (for tests)
    const v = new THREE.Vector3(...currentPos()[i]).project(camera);
    const r = renderer.domElement.getBoundingClientRect();
    return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height];
  },
};
