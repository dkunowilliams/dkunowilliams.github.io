/*
 * molview.js - 3D viewer for crystal structures (.cif, SHELX .res/.ins) and coordinates (.xyz), with isosurfaces from cube files,
 * ORTEP-style ellipsoids, measurements and PNG / TIFF / SVG / GLB export. File readers are in molformats.js.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import {
  ELEMENTS, M3, eigSym, readCif, readRes, readXyz, readCube, finishStructure, cubeMatchesStructure,
  isosurface, distance, angle, torsion, packStructure, fragmentsOf, hydrogenBonds, closeContacts, fitPlane, planeAngle,
  coordination, growStructure,
} from './molformats.js?v=5';
import { SPIN_AXIS, gifFrames, gifDelay, gifSizeText, boundsOf, sceneSpheres, frameSize, encodeGif, encodeMp4, spinner, periodLabel } from './gifspin.js?v=4';

const $ = id => document.getElementById(id);
const toolRoot = $('mv');
const view = $('mv-view');
const tip = $('mv-tip');
const status = $('mv-status');
const say = text => { status.textContent = text; };

// ---------- state
let structure = null;        // see molformats.js
let structureFile = null;    // { name, text, kind } to re-read when the symmetry/tolerance options change
let selection = [];          // atom indices in the order clicked
let kept = [];               // kept measurements: { type, atoms: [i...], value }
const cubes = [];            // { name, cube, iso, pos, neg, opacity, visible, meshes, el }
let colors = {};             // element -> color (user overrides)
let bondEdits = [];          // { a, b (atom keys), op: 'add' | 'remove' | 'dashed' | 'solid' }, re-applied after re-reading
let planes = [];             // least-squares planes: { atoms: [i...], color }
let lastGeometry = null;     // the coordination geometry shown, for the CSV
const overlay = { cell: [], hb: [], contacts: [], planes: [] }; // what the 3D extras are, for the SVG
const PLANE_COLORS = ['#e69f00', '#56b4e9', '#009e73', '#cc79a7', '#0072b2', '#d55e00'];
const figSettings = () => (window.FigureExport ? window.FigureExport.settings() : { widthIn: 6, heightIn: null, dpi: 600, font: 'Arial', fontPt: 7 });
const fontStack = () => `"${figSettings().font}", Helvetica, Arial, sans-serif`;
let lastOctantKey = '';

const opt = () => ({
  style: $('mv-style').value,
  prob: parseFloat($('mv-prob').value),
  atomScale: parseFloat($('mv-atom-scale').value),
  bondR: Math.max(0.005, parseFloat($('mv-bond-r').value) || 0.08),
  hR: Math.max(0.02, parseFloat($('mv-h-r').value) || 0.13),
  bondMode: $('mv-bond-mode').value,
  bondColor: $('mv-bond-color').value,
  labels: $('mv-labels').value,
  labelSize: Math.max(0.05, parseFloat($('mv-label-size').value) || 0.45),
  labelColor: $('mv-label-color').value,
  labelSym: $('mv-label-sym').checked,
  showH: $('mv-show-h').checked,
  bg: $('mv-bg').value,
  showMeasures: $('mv-show-meas').checked,
  cell: $('mv-cell').checked,
  hbonds: $('mv-hbonds').checked,
});
const shine = () => { const v = parseFloat($('mv-shine').value); return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0.6; };
const isOrtep = s => s === 'ortep' || s === 'classic' || s === 'shiny';
// ORTEP styles drawn with one bond color under 'Automatic'; the shiny style colors each half bond by its atom
const oneBondColor = s => s === 'ortep' || s === 'classic';

// ---------- three.js setup
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
} catch (e) {
  say('This browser cannot show 3D graphics (WebGL is not available).');
  throw e;
}
renderer.setPixelRatio(window.devicePixelRatio || 1);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#ffffff');
const camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 1000);
camera.position.set(0, 0, 50);
scene.add(camera);
scene.add(new THREE.AmbientLight(0xffffff, 1.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(-3, 4, 6); // upper left, toward the viewer (follows the camera)
camera.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xffffff, 0.5);
fillLight.position.set(4, -2, 3);
camera.add(fillLight);

const molGroup = new THREE.Group();     // atoms, bonds, ellipsoid decorations (exported)
const surfGroup = new THREE.Group();    // isosurfaces (exported)
const labelGroup = new THREE.Group();   // atom labels
const measureGroup = new THREE.Group(); // kept measurements
const selGroup = new THREE.Group();     // selection highlights (never exported)
const extraGroup = new THREE.Group();   // unit cell and hydrogen bonds
const planeGroup = new THREE.Group();   // least-squares planes
const contactGroup = new THREE.Group(); // close contacts of the selected atoms
scene.add(molGroup, surfGroup, labelGroup, measureGroup, selGroup, extraGroup, planeGroup, contactGroup);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.zoomToCursor = true;
controls.enableRotate = false; // rotation is the trackball below: OrbitControls keeps zoom and panning

let frameHalf = 10; // half height of the view at zoom 1

let renderPending = false;
function requestRender() {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => { renderPending = false; updateOctants(); renderer.render(scene, camera); });
}
controls.addEventListener('change', requestRender);

// ---------- rotation: a trackball without poles or momentum. The molecule turns about the axis
// perpendicular to the drag, in proportion to the distance dragged (across the whole viewer = 180°),
// so it follows the pointer and stops when the pointer stops. Shift-drag spins it in the plane of the screen.
const ROTATE_PER_VIEW = Math.PI;
const pointers = new Map();
let spin = null; // { x, y, roll }
let spinPivot = null, exportingGif = false; // the spin's centre (found again after each rebuild); a GIF being made
const rotQ = new THREE.Quaternion(), rotAxis = new THREE.Vector3(), rotOffset = new THREE.Vector3();
// turns the view about the screen centre, or about pivot (a world point that then stays put on screen)
function rotateView(axisCam, angle, pivot) {
  if (!(Math.abs(angle) > 1e-6)) return;
  rotAxis.copy(axisCam).normalize().applyQuaternion(camera.quaternion);
  rotQ.setFromAxisAngle(rotAxis, -angle); // turning the camera one way turns the molecule the other way
  if (pivot) controls.target.sub(pivot).applyQuaternion(rotQ).add(pivot);
  rotOffset.copy(camera.position).sub(pivot || controls.target).applyQuaternion(rotQ);
  camera.position.copy(pivot || controls.target).add(rotOffset);
  camera.up.applyQuaternion(rotQ);
  camera.lookAt(controls.target);
  requestRender();
}
renderer.domElement.addEventListener('pointerdown', e => {
  pointers.set(e.pointerId, true);
  const plain = e.pointerType === 'touch' || (e.button === 0 && !e.ctrlKey && !e.metaKey);
  spin = pointers.size === 1 && plain ? { x: e.clientX, y: e.clientY, roll: e.shiftKey } : null;
});
renderer.domElement.addEventListener('pointermove', e => {
  if (!spin || !pointers.has(e.pointerId)) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const size = Math.min(rect.width, rect.height) || 1;
  const dx = e.clientX - spin.x, dy = e.clientY - spin.y;
  if (!dx && !dy) return;
  if (spin.roll || e.shiftKey) { // spin about the line of sight, following the pointer around the centre
    const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2;
    let a = Math.atan2(e.clientY - cy, e.clientX - cx) - Math.atan2(spin.y - cy, spin.x - cx);
    if (a > Math.PI) a -= 2 * Math.PI; else if (a < -Math.PI) a += 2 * Math.PI;
    rotateView(new THREE.Vector3(0, 0, 1), -a);
  } else {
    rotateView(new THREE.Vector3(dy, dx, 0), Math.hypot(dx, dy) / size * ROTATE_PER_VIEW);
  }
  spin.x = e.clientX; spin.y = e.clientY;
});
const endPointer = e => { pointers.delete(e.pointerId); if (!pointers.size || spin) spin = null; };
renderer.domElement.addEventListener('pointerup', endPointer);
renderer.domElement.addEventListener('pointercancel', endPointer);
renderer.domElement.addEventListener('lostpointercapture', endPointer);
renderer.domElement.addEventListener('contextmenu', e => e.preventDefault());

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = w + 'px';
  renderer.domElement.style.height = h + 'px';
  const aspect = w / h;
  camera.left = -frameHalf * aspect; camera.right = frameHalf * aspect;
  camera.top = frameHalf; camera.bottom = -frameHalf;
  camera.updateProjectionMatrix();
  requestRender();
}
new ResizeObserver(resize).observe(view);
// the tool starts inside a closed section; size it once it opens
const section = toolRoot.closest('details');
if (section) section.addEventListener('toggle', () => { if (section.open) resize(); });

// ---------- shared geometry and materials
const SPHERE = new THREE.SphereGeometry(1, 40, 28);
const SPHERE_LOW = new THREE.SphereGeometry(1, 20, 14);
const CYL = new THREE.CylinderGeometry(1, 1, 1, 20, 1, false);
const TORUS = [0, 1, 2].map(k => { // principal ellipses: rings in the xy, yz and xz planes of the unit sphere
  const g = new THREE.TorusGeometry(1, 0.022, 8, 96);
  if (k === 1) g.rotateY(Math.PI / 2);
  if (k === 2) g.rotateX(Math.PI / 2);
  return g;
});
const OCTANT = new THREE.SphereGeometry(1, 16, 12, 0, Math.PI / 2, 0, Math.PI / 2); // octant (-x, +y, +z)
OCTANT.scale(-1, 1, 1); // -> (+x, +y, +z)

let matCache = new Map();
function material(kind, color, extra) {
  const key = kind + color + (extra ? JSON.stringify(extra) : '');
  if (matCache.has(key)) return matCache.get(key);
  let m;
  if (kind === 'phong') m = new THREE.MeshPhongMaterial({ color, shininess: 70, specular: 0x555555 });
  else if (kind === 'shiny') { // the Shininess slider: 0 matte to 1 glossy
    const k = shine();
    m = new THREE.MeshPhongMaterial({ color, shininess: 8 + 92 * k, specular: new THREE.Color(1.1 * k, 1.1 * k, 1.1 * k) });
  }
  else if (kind === 'lambert') m = new THREE.MeshLambertMaterial({ color });
  else if (kind === 'basic') m = new THREE.MeshBasicMaterial(Object.assign({ color }, extra || {}));
  matCache.set(key, m);
  return m;
}
function clearGroup(g) {
  for (const child of [...g.children]) {
    child.traverse(o => {
      if (o.isSprite && o.material) { o.material.dispose(); }
      if (o.isLine && o.geometry) o.geometry.dispose();
    });
    g.remove(child);
  }
}

// ---------- colors
const elementColor = el => colors[el] || (ELEMENTS[el] || ELEMENTS.X).color;
const atomColor = a => a.color || elementColor(a.el);
function darker(hex, f) {
  const c = new THREE.Color(hex);
  return '#' + c.multiplyScalar(f).getHexString();
}

// ---------- atom shapes: matrix columns are the semi-axis vectors; r is the largest semi-axis
function shapeOf(a, o) {
  const s = o.style;
  const sphere = r => ({ axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], semi: [r, r, r], r, ellipsoid: false });
  if (s === 'space') return sphere((ELEMENTS[a.el] || ELEMENTS.X).vdw * o.atomScale);
  if (s === 'stick') return sphere(o.bondR);
  if (s === 'ball') return sphere(Math.max(0.17, (ELEMENTS[a.el] || ELEMENTS.X).cov * 0.38) * o.atomScale);
  // ORTEP
  if (a.el === 'H') return sphere(o.hR);
  if (a.U) {
    const e = eigSym(a.U);
    if (e.values.every(v => v > 1e-6)) {
      const semi = e.values.map(v => o.prob * Math.sqrt(v));
      const axes = e.vectors.map(v => v.slice());
      const c = [axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1], axes[0][2] * axes[1][0] - axes[0][0] * axes[1][2], axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0]];
      if (c[0] * axes[2][0] + c[1] * axes[2][1] + c[2] * axes[2][2] < 0) axes[2] = axes[2].map(v => -v); // right-handed
      return { axes, semi, r: Math.max(...semi), ellipsoid: true };
    }
    return Object.assign(sphere(o.prob * Math.sqrt(Math.max(1e-4, (a.U[0] + a.U[4] + a.U[8]) / 3))), { npd: true });
  }
  if (a.uiso > 0) return sphere(o.prob * Math.sqrt(a.uiso));
  return sphere(0.2);
}
function shapeMatrix(a, shape, grow = 0, signs = [1, 1, 1]) {
  const m = new THREE.Matrix4();
  const [e1, e2, e3] = shape.axes;
  const [s1, s2, s3] = shape.semi.map((s, k) => (s + grow) * signs[k]);
  m.set(
    e1[0] * s1, e2[0] * s2, e3[0] * s3, a.pos[0],
    e1[1] * s1, e2[1] * s2, e3[1] * s3, a.pos[1],
    e1[2] * s1, e2[2] * s2, e3[2] * s3, a.pos[2],
    0, 0, 0, 1,
  );
  return m;
}
function fixedMesh(geometry, mat, matrix) {
  const mesh = new THREE.Mesh(geometry, mat);
  mesh.matrixAutoUpdate = false;
  mesh.matrix.copy(matrix);
  return mesh;
}

// ---------- visibility
function visible(a) { return !a.hidden && (a.el !== 'H' || $('mv-show-h').checked); }

// ---------- labels (sprites drawn on top)
const labelTextures = new Map();
function labelTexture(text, color, halo, weight = 'bold') {
  const family = fontStack();
  const key = text + color + halo + weight + family;
  if (labelTextures.has(key)) return labelTextures.get(key);
  const px = 96;
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = `${weight} ${px}px ${family}`;
  const pad = Math.round(px * 0.14);
  const w = Math.ceil(ctx.measureText(text).width) + 2 * pad;
  c.width = w; c.height = Math.ceil(px * 1.25);
  ctx.font = `${weight} ${px}px ${family}`;
  ctx.textBaseline = 'middle';
  if (halo) { // outline in the background color keeps labels readable over bonds
    ctx.strokeStyle = halo; ctx.lineWidth = px * 0.2; ctx.lineJoin = 'round';
    ctx.strokeText(text, pad, c.height / 2);
  }
  ctx.fillStyle = color;
  ctx.fillText(text, pad, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const entry = { tex, aspect: c.width / c.height };
  labelTextures.set(key, entry);
  return entry;
}
function labelSprite(text, color, height, position, offsetWorld = 0, align = 'right', halo = $('mv-bg').value) {
  const { tex, aspect } = labelTexture(text, color, halo);
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, transparent: true });
  const sp = new THREE.Sprite(mat);
  const w = height * aspect;
  sp.scale.set(w, height, 1);
  sp.position.set(position[0], position[1], position[2]);
  if (align === 'right') sp.center.set(-offsetWorld / w, 0.5);       // just right of the atom on screen
  else if (align === 'left') sp.center.set(1 + offsetWorld / w, 0.5);
  else sp.center.set(0.5, -offsetWorld / height);                     // centered above
  sp.renderOrder = 10;
  return sp;
}
function wantsLabel(a, o) {
  if (a.sym && !o.labelSym) return false;
  if (o.labels === 'none') return false;
  if (o.labels === 'all') return true;
  if (a.el === 'H') return false;
  if (o.labels === 'hetero') return a.el !== 'C';
  return true;
}
const displayLabel = a => a.label + (a.sym ? '′' : '');

// ---------- ORTEP octants: the cut-away octant faces the viewer
const octants = []; // { mesh, atom, shape }
function updateOctants() {
  if (!octants.length) return;
  const toCam = new THREE.Vector3(0, 0, 1).applyQuaternion(camera.quaternion);
  const key = toCam.toArray().map(v => v.toFixed(2)).join();
  if (key === lastOctantKey) return;
  lastOctantKey = key;
  for (const o of octants) {
    const signs = o.shape.axes.map(e => (e[0] * toCam.x + e[1] * toCam.y + e[2] * toCam.z >= 0 ? 1 : -1));
    o.mesh.matrix.copy(shapeMatrix(o.atom, o.shape, 0.004, signs));
    o.mesh.matrixWorldNeedsUpdate = true;
  }
}

// ---------- cylinders, solid and dashed (bonds, hydrogen bonds, contacts, cell edges)
const UP = new THREE.Vector3(0, 1, 0);
function cylinder(group, p, q, r, mat) {
  const a = new THREE.Vector3(...p), b = new THREE.Vector3(...q);
  const dir = b.clone().sub(a);
  const len = dir.length();
  if (len < 1e-6) return;
  const mesh = new THREE.Mesh(CYL, mat);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(UP, dir.normalize());
  mesh.scale.set(r, len, r);
  group.add(mesh);
}
function dashedCylinder(group, p, q, r, mat, dash = 0.17, gap = 0.12) {
  const len = distance(p, q);
  const n = Math.max(1, Math.round((len + gap) / (dash + gap)));
  const step = len / n, on = step * dash / (dash + gap);
  for (let k = 0; k < n; k++) {
    const t0 = (k * step + (step - on) / 2) / len, t1 = t0 + on / len;
    cylinder(group, [0, 1, 2].map(c => p[c] + (q[c] - p[c]) * t0), [0, 1, 2].map(c => p[c] + (q[c] - p[c]) * t1), r, mat);
  }
}
const bondKey = (i, j) => (i < j ? i + '-' + j : j + '-' + i);
const isDashed = (i, j) => Boolean(structure && structure.dashed && structure.dashed.has(bondKey(i, j)));

// ---------- build the scene
function rebuild() {
  spinPivot = null;
  clearGroup(molGroup); clearGroup(labelGroup); clearGroup(extraGroup);
  overlay.cell = []; overlay.hb = [];
  matCache.forEach(m => m.dispose()); matCache = new Map();
  octants.length = 0; lastOctantKey = '';
  scene.background = new THREE.Color(opt().bg);
  if (!structure) { rebuildSelection(); rebuildMeasures(); requestRender(); return; }
  const o = opt();
  const atoms = structure.atoms;
  const shapes = atoms.map(a => (visible(a) ? shapeOf(a, o) : null));
  atoms.forEach((a, i) => { a._shape = shapes[i]; });
  const classic = o.style === 'classic', shaded = o.style === 'ortep' || o.style === 'shiny';
  const surface = o.style === 'shiny' ? 'shiny' : 'phong';

  atoms.forEach((a, i) => {
    const shape = shapes[i];
    if (!shape) return;
    const color = atomColor(a);
    const geo = atoms.length > 1500 ? SPHERE_LOW : SPHERE;
    let body;
    if (classic) {
      body = fixedMesh(geo, material('lambert', '#ffffff'), shapeMatrix(a, shape));
      const outline = fixedMesh(geo, material('basic', '#000000', { side: THREE.BackSide }), shapeMatrix(a, shape, Math.max(0.018, shape.r * 0.07)));
      outline.userData.outline = true; // screen-only effect, left out of the GLB
      molGroup.add(outline);
    } else {
      body = fixedMesh(geo, material(surface, color), shapeMatrix(a, shape));
    }
    body.userData.atom = i;
    molGroup.add(body);
    if (shape.ellipsoid && (classic || shaded)) {
      const ringColor = classic ? darker(color, 0.7) : '#1a1a1a';
      for (const g of TORUS) molGroup.add(fixedMesh(g, material('basic', ringColor), shapeMatrix(a, shape, 0.002)));
      if (classic) {
        const oct = fixedMesh(OCTANT, material('lambert', darker(color, 0.85), { side: THREE.DoubleSide }), shapeMatrix(a, shape, 0.004));
        oct.material.side = THREE.DoubleSide;
        molGroup.add(oct);
        octants.push({ mesh: oct, atom: a, shape });
      }
    }
  });

  if (o.style !== 'space') {
    const single = o.bondMode === 'single' || (o.bondMode === 'auto' && oneBondColor(o.style));
    const bondColor = o.bondMode === 'auto' && classic ? '#111111' : o.bondColor;
    let dashedNow = false;
    const addCyl = (p, q, color) => {
      const mat = single && classic ? material('lambert', color) : material(surface, color);
      if (dashedNow) dashedCylinder(molGroup, p, q, o.bondR * 0.8, mat, 0.13, 0.1);
      else cylinder(molGroup, p, q, o.bondR, mat);
    };
    for (const [i, j] of structure.bonds) {
      if (!shapes[i] || !shapes[j]) continue;
      const a = atoms[i], b = atoms[j];
      dashedNow = isDashed(i, j);
      if (single) addCyl(a.pos, b.pos, bondColor);
      else {
        const mid = [(a.pos[0] + b.pos[0]) / 2, (a.pos[1] + b.pos[1]) / 2, (a.pos[2] + b.pos[2]) / 2];
        addCyl(a.pos, mid, atomColor(a));
        addCyl(mid, b.pos, atomColor(b));
      }
    }
  }

  atoms.forEach((a, i) => {
    if (!shapes[i] || !wantsLabel(a, o)) return;
    labelGroup.add(labelSprite(displayLabel(a), o.labelColor, o.labelSize, a.pos, shapes[i].r + 0.06));
  });

  // unit cell: a red, b green, c blue from the origin
  if (o.cell && structure.cell) {
    const A = structure.cell.A;
    const r = Math.max(0.012, o.bondR * 0.3);
    const P = f => M3.vec(A, f);
    const corners = [];
    for (let x = 0; x < 2; x++) for (let y = 0; y < 2; y++) for (let z = 0; z < 2; z++) corners.push([x, y, z]);
    const axisColor = ['#d62728', '#2ca02c', '#1f77b4'];
    corners.forEach(c => [0, 1, 2].forEach(k => {
      if (c[k]) return;
      const d = c.slice(); d[k] = 1;
      const isAxis = c.every(v => v === 0);
      const color = isAxis ? axisColor[k] : '#555555';
      cylinder(extraGroup, P(c), P(d), isAxis ? r * 1.6 : r, material('basic', color));
      overlay.cell.push({ p: P(c), q: P(d), color, r: isAxis ? r * 1.6 : r });
    }));
    ['a', 'b', 'c'].forEach((t, k) => {
      const f = [0, 0, 0]; f[k] = 1.04;
      extraGroup.add(labelSprite(t, axisColor[k], o.labelSize * 1.1, P(f), 0, 'centre'));
      overlay.cell.push({ text: t, at: P(f), color: axisColor[k] });
    });
    extraGroup.add(labelSprite('O', '#333333', o.labelSize * 1.1, P([-0.03, -0.03, -0.03]), 0, 'centre'));
    overlay.cell.push({ text: 'O', at: P([-0.03, -0.03, -0.03]), color: '#333333' });
  }

  // hydrogen bonds H...A
  if (o.hbonds) {
    const hb = hydrogenBonds(structure, 120, i => Boolean(shapes[i]));
    const mat = material('basic', '#2b7bba');
    hb.forEach(h => {
      dashedCylinder(extraGroup, atoms[h.h].pos, atoms[h.a].pos, Math.max(0.02, o.bondR * 0.45), mat);
      overlay.hb.push(h);
    });
    structure._hb = hb;
  }

  rebuildSelection();
  rebuildMeasures();
  molGroup.updateMatrixWorld(true);
  requestRender();
}

// ---------- selection and measurements
function rebuildSelection() {
  clearGroup(selGroup);
  selection = selection.filter(i => structure && structure.atoms[i] && visible(structure.atoms[i]));
  rebuildContacts();
  if (structure) {
    selection.forEach((i, n) => {
      const a = structure.atoms[i];
      const r = (a._shape ? a._shape.r : 0.3) * 1.18 + 0.07;
      const halo = new THREE.Mesh(SPHERE_LOW, new THREE.MeshBasicMaterial({ color: 0xffb000, transparent: true, opacity: 0.38, depthWrite: false }));
      halo.position.set(...a.pos);
      halo.scale.setScalar(r);
      selGroup.add(halo);
      selGroup.add(labelSprite(String(n + 1), '#c4520a', 0.42, a.pos, r, 'left'));
    });
  }
  updateMeasurePanel();
  requestRender();
}

function rebuildContacts() {
  clearGroup(contactGroup);
  overlay.contacts = [];
  const info = $('mv-contact-info');
  if (!$('mv-contacts').checked || !structure) { info.textContent = ''; return; }
  if (!selection.length) { info.textContent = 'Select atoms to see their close contacts.'; return; }
  const o = opt();
  const extra = parseFloat($('mv-contact-extra').value) || 0;
  const atoms = structure.atoms;
  const list = closeContacts(structure, selection, extra, i => Boolean(atoms[i]._shape) && visible(atoms[i]));
  const mat = new THREE.MeshBasicMaterial({ color: 0xd62728 });
  list.forEach(c => {
    dashedCylinder(contactGroup, atoms[c.i].pos, atoms[c.j].pos, Math.max(0.018, o.bondR * 0.4), mat, 0.12, 0.1);
    const mid = [0, 1, 2].map(k => (atoms[c.i].pos[k] + atoms[c.j].pos[k]) / 2);
    contactGroup.add(labelSprite(c.dist.toFixed(2), '#d62728', o.labelSize * 0.75, mid, 0.06, 'above'));
    overlay.contacts.push(c);
  });
  const names = c => `${displayLabel(atoms[c.i])}···${displayLabel(atoms[c.j])} ${c.dist.toFixed(3)} Å`;
  info.textContent = list.length
    ? `${list.length} close contact${list.length === 1 ? '' : 's'} (shortest first, van der Waals sum in brackets): ` + list.slice(0, 12).map(c => `${names(c)} (${c.sum.toFixed(2)})`).join('; ') + (list.length > 12 ? '; …' : '') + '.'
    : 'No contacts shorter than the van der Waals sum' + (extra ? ` plus ${extra} Å` : '') + '. Contacts to neighbouring molecules need Packing.';
}

function measureOf(list) {
  const p = list.map(i => structure.atoms[i].pos);
  if (list.length === 2) return { type: 'Distance', value: distance(p[0], p[1]), unit: 'Å', digits: 4 };
  if (list.length === 3) return { type: 'Angle', value: angle(p[0], p[1], p[2]), unit: '°', digits: 2 };
  if (list.length === 4) return { type: 'Torsion', value: torsion(p[0], p[1], p[2], p[3]), unit: '°', digits: 2 };
  return null;
}
const atomNames = list => list.map(i => displayLabel(structure.atoms[i])).join('–');
const fmt = m => m.value.toFixed(m.digits) + (m.unit === 'Å' ? ' Å' : m.unit);

function updateMeasurePanel() {
  const info = $('mv-sel-info');
  const out = $('mv-measure');
  if (!structure || !selection.length) {
    info.textContent = 'No atoms selected.';
    out.textContent = 'Select 2 atoms for a distance, 3 for an angle, 4 for a torsion angle (in the order clicked).';
    $('mv-keep').disabled = true;
    return;
  }
  info.textContent = 'Selected: ' + selection.map(i => displayLabel(structure.atoms[i])).join(', ');
  const m = measureOf(selection);
  out.textContent = m ? `${m.type} ${atomNames(selection)}: ${fmt(m)}` : (selection.length === 1 ? 'Select one or more further atoms to measure.' : 'Select 2, 3 or 4 atoms to measure (clear the selection to start again).');
  $('mv-keep').disabled = !m;
}

function rebuildPlanes() {
  clearGroup(planeGroup);
  overlay.planes = [];
  const body = $('mv-plane-table').querySelector('tbody'), pairs = $('mv-plane-pairs').querySelector('tbody');
  body.replaceChildren(); pairs.replaceChildren();
  $('mv-plane-table').hidden = !planes.length;
  $('mv-plane-pairs').hidden = planes.length < 2;
  if (!structure) return;
  const fits = planes.map(pl => fitPlane(pl.atoms.map(i => structure.atoms[i].pos)));
  planes.forEach((pl, k) => {
    const f = fits[k];
    const tr = document.createElement('tr');
    const sw = `<span class="mv-swatch" style="background:${pl.color}"></span>`;
    tr.innerHTML = `<td>${sw}${k + 1}</td><td></td><td>${f.rms.toFixed(4)} Å</td><td>${f.max.toFixed(4)} Å</td><td></td>`;
    tr.children[1].textContent = pl.atoms.map(i => displayLabel(structure.atoms[i])).join(', ');
    const del = document.createElement('button');
    del.type = 'button'; del.textContent = 'Remove'; del.className = 'mv-small';
    del.addEventListener('click', () => { planes.splice(k, 1); rebuildPlanes(); requestRender(); });
    tr.children[4].append(del);
    body.append(tr);
    // a disc through the atoms, a little larger than they are
    const n = new THREE.Vector3(...f.normal).normalize();
    const c = new THREE.Vector3(...f.centroid);
    let rad = 0;
    pl.atoms.forEach(i => { const d = new THREE.Vector3(...structure.atoms[i].pos).sub(c); d.addScaledVector(n, -d.dot(n)); rad = Math.max(rad, d.length()); });
    rad += 0.6;
    const disc = new THREE.Mesh(new THREE.CircleGeometry(rad, 64), new THREE.MeshBasicMaterial({ color: pl.color, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
    disc.position.copy(c);
    disc.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
    disc.renderOrder = 4;
    planeGroup.add(disc);
    overlay.planes.push({ centroid: f.centroid, normal: f.normal, radius: rad, color: pl.color });
  });
  for (let x = 0; x < planes.length; x++) for (let y = x + 1; y < planes.length; y++) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${x + 1} / ${y + 1}</td><td>${planeAngle(fits[x], fits[y]).toFixed(2)}°</td><td>${distance(fits[x].centroid, fits[y].centroid).toFixed(3)} Å</td>`;
    pairs.append(tr);
  }
}

function rebuildMeasures() {
  rebuildPlanes();
  clearGroup(measureGroup);
  const body = $('mv-meas-table').querySelector('tbody');
  body.replaceChildren();
  $('mv-meas-table').hidden = !kept.length;
  if (!structure) return;
  const o = opt();
  kept.forEach((m, k) => {
    const tr = document.createElement('tr');
    [m.type, atomNames(m.atoms), fmt(m)].forEach(t => { const td = document.createElement('td'); td.textContent = t; tr.append(td); });
    const td = document.createElement('td');
    const del = document.createElement('button');
    del.type = 'button'; del.textContent = 'Remove'; del.className = 'mv-small';
    del.addEventListener('click', () => { kept.splice(k, 1); rebuildMeasures(); requestRender(); });
    td.append(del); tr.append(td); body.append(tr);
    if (!o.showMeasures || !m.atoms.every(i => visible(structure.atoms[i]))) return;
    const pts = m.atoms.map(i => new THREE.Vector3(...structure.atoms[i].pos));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: 0xc4520a, dashSize: 0.12, gapSize: 0.08, depthTest: false }));
    line.computeLineDistances();
    line.renderOrder = 9;
    measureGroup.add(line);
    const at = m.type === 'Angle' ? pts[1] : m.type === 'Torsion' ? pts[1].clone().add(pts[2]).multiplyScalar(0.5) : pts[0].clone().add(pts[1]).multiplyScalar(0.5);
    measureGroup.add(labelSprite(fmt(m), '#c4520a', o.labelSize * 0.9, at.toArray(), 0.12, 'above'));
  });
}

// ---------- picking
const raycaster = new THREE.Raycaster();
function pick(event) {
  if (!structure) return -1;
  const rect = renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(p, camera);
  const bodies = molGroup.children.filter(c => c.userData.atom !== undefined);
  const hit = raycaster.intersectObjects(bodies, false)[0];
  return hit ? hit.object.userData.atom : -1;
}
let down = null;
renderer.domElement.addEventListener('pointerdown', e => { down = { x: e.clientX, y: e.clientY }; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) { down = null; return; }
  down = null;
  const i = pick(e);
  if (i < 0) return;
  const at = selection.indexOf(i);
  if (at >= 0) selection.splice(at, 1); else selection.push(i);
  rebuildSelection();
});
let hoverTimer = 0;
renderer.domElement.addEventListener('pointermove', e => {
  if (e.buttons) { tip.style.display = 'none'; return; }
  const now = performance.now();
  if (now - hoverTimer < 40) return;
  hoverTimer = now;
  const i = pick(e);
  if (i < 0) { tip.style.display = 'none'; return; }
  const a = structure.atoms[i];
  const rect = view.getBoundingClientRect();
  tip.textContent = displayLabel(a) + (a.label.startsWith(a.el) ? '' : ' (' + a.el + ')') + (structure.frags.length > 1 ? ` · fragment ${a.frag + 1} (${structure.frags[a.frag].formula})` : '') + (a.sym ? ' · symmetry copy' : '') + (a._shape && a._shape.npd ? ' · non-positive-definite' : '');
  tip.style.left = (e.clientX - rect.left + 12) + 'px';
  tip.style.top = (e.clientY - rect.top + 12) + 'px';
  tip.style.display = 'block';
});
renderer.domElement.addEventListener('pointerleave', () => { tip.style.display = 'none'; });

// ---------- camera
function fitView(dir, upHint) {
  if (!structure) { requestRender(); return; }
  const pts = structure.atoms.filter(visible).map(a => a.pos);
  const all = pts.length ? pts : structure.atoms.map(a => a.pos);
  const c = [0, 1, 2].map(k => all.reduce((s, p) => s + p[k], 0) / all.length);
  // with the unit cell shown, frame its corners as well
  const corners = [];
  if ($('mv-cell').checked && structure.cell) {
    for (let x = 0; x < 2; x++) for (let y = 0; y < 2; y++) for (let z = 0; z < 2; z++) corners.push(M3.vec(structure.cell.A, [x, y, z]));
  }
  let R = 0;
  all.concat(corners).forEach(p => { R = Math.max(R, Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])); });
  R = Math.max(R + 1.6, 3);
  let viewDir, up;
  if (dir) { viewDir = new THREE.Vector3(...dir).normalize(); up = new THREE.Vector3(...(upHint || [0, 1, 0])); }
  else { // look along the direction in which the molecule is thinnest; its longest extent runs left to right
    const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    all.forEach(p => { const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i * 3 + j] += d[i] * d[j]; });
    const e = eigSym(cov);
    const order = [0, 1, 2].sort((x, y) => e.values[x] - e.values[y]);
    viewDir = new THREE.Vector3(...e.vectors[order[0]]);
    up = new THREE.Vector3(...e.vectors[order[1]]);
  }
  if (Math.abs(up.clone().normalize().dot(viewDir)) > 0.99) up = new THREE.Vector3(1, 0, 0);
  // fit the projected extent (plus the atom radii) to the viewer
  up.addScaledVector(viewDir, -up.dot(viewDir)).normalize();
  const right = up.clone().cross(viewDir).normalize();
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  const vis = structure.atoms.filter(visible);
  (vis.length ? vis : structure.atoms).forEach(a => {
    const r = a._shape ? a._shape.r : 0.5;
    const d = new THREE.Vector3(a.pos[0] - c[0], a.pos[1] - c[1], a.pos[2] - c[2]);
    const x = d.dot(right), y = d.dot(up);
    x0 = Math.min(x0, x - r); x1 = Math.max(x1, x + r); y0 = Math.min(y0, y - r); y1 = Math.max(y1, y + r);
  });
  corners.forEach(p => {
    const d = new THREE.Vector3(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
    const x = d.dot(right), y = d.dot(up);
    x0 = Math.min(x0, x - 0.3); x1 = Math.max(x1, x + 0.3); y0 = Math.min(y0, y - 0.3); y1 = Math.max(y1, y + 0.3);
  });
  const aspect = (view.clientWidth || 4) / (view.clientHeight || 3);
  const margin = 0.6 + (labelGroup.children.length ? opt().labelSize * 2.5 : 0);
  frameHalf = Math.max((y1 - y0) / 2, (x1 - x0) / 2 / aspect) + margin;
  const center = new THREE.Vector3(...c).addScaledVector(right, (x0 + x1) / 2).addScaledVector(up, (y0 + y1) / 2);
  camera.up.copy(up);
  camera.position.copy(center).addScaledVector(viewDir, R * 6);
  camera.near = 0.1; camera.far = R * 12 + 100;
  camera.zoom = 1;
  camera.lookAt(center);
  controls.target.copy(center);
  resize();
  controls.update();
  requestRender();
}

// ---------- loading
function readFileText(file) { return file.text(); }

function loadStructureText(name, text, kind) {
  const tol = parseFloat($('mv-tol').value);
  const options = { grow: $('mv-grow').checked, tol: Number.isFinite(tol) ? tol : 0.45 };
  structure = kind === 'cif' ? readCif(text, options) : kind === 'res' ? readRes(text, options) : readXyz(text, options);
  structureFile = { name, text, kind };
  const n = parseInt($('mv-pack').value, 10);
  if (n > 0) {
    const packed = packStructure(structure, n);
    if (packed) structure = packed;
  }
  applyBondEdits(structure);
}

// ---------- bond editing (kept by atom label and position, so that the edits survive re-reading the file)
const atomKey = a => a.label + '@' + a.pos.map(v => v.toFixed(2)).join(',');
function applyOne(s, i, j, op) {
  if (i === undefined || j === undefined || i === j) return;
  const k = bondKey(i, j);
  const at = s.bonds.findIndex(([x, y]) => bondKey(x, y) === k);
  if (op === 'add' || op === 'dashed') {
    if (at < 0) s.bonds.push([i, j]);
    if (op === 'dashed') s.dashed.add(k);
  } else if (op === 'remove') {
    if (at >= 0) s.bonds.splice(at, 1);
    s.dashed.delete(k);
  } else if (op === 'solid') s.dashed.delete(k);
}
function applyBondEdits(s) {
  s.dashed = new Set();
  if (!bondEdits.length) return;
  const index = new Map(s.atoms.map((a, i) => [atomKey(a), i]));
  bondEdits.forEach(e => applyOne(s, index.get(e.a), index.get(e.b), e.op));
  s.frags = fragmentsOf(s.atoms, s.bonds);
}
function editBonds(op) {
  if (!structure || selection.length < 2) { say('Select two atoms first (or more, to change the bonds among them).'); return; }
  let pairs;
  if (op === 'add') {
    if (selection.length !== 2) { say('Select exactly two atoms to add a bond between them.'); return; }
    pairs = [[selection[0], selection[1]]];
  } else {
    const sel = new Set(selection);
    pairs = structure.bonds.filter(([i, j]) => sel.has(i) && sel.has(j)).map(b => b.slice());
    if (!pairs.length && op === 'dashed' && selection.length === 2) pairs = [[selection[0], selection[1]]];
    if (!pairs.length) { say('There is no bond between the selected atoms.'); return; }
  }
  if (!structure.dashed) structure.dashed = new Set();
  pairs.forEach(([i, j]) => {
    bondEdits.push({ a: atomKey(structure.atoms[i]), b: atomKey(structure.atoms[j]), op });
    applyOne(structure, i, j, op);
  });
  structure.frags = fragmentsOf(structure.atoms, structure.bonds);
  renderFragments();
  rebuild();
  const what = { add: 'Added', remove: 'Removed', dashed: 'Dashed', solid: 'Made solid' }[op];
  say(`${what}: ${pairs.map(([i, j]) => displayLabel(structure.atoms[i]) + '–' + displayLabel(structure.atoms[j])).join(', ')}. ${structure.frags.length} fragment${structure.frags.length === 1 ? '' : 's'}.`);
}

function afterStructure(keepView) {
  selection = [];
  kept = [];
  planes = [];
  lastGeometry = null;
  $('mv-geom-out').replaceChildren();
  if (!keepView) colors = {};
  structure.atoms.forEach(a => { a.hidden = false; a.color = null; });
  renderElementList();
  renderFragments();
  $('mv-axes').hidden = !structure.cell;
  cubes.forEach(c => refreshCubeNote(c));
  rebuild();
  if (!keepView) fitView();
  const sym = structure.atoms.filter(a => a.sym).length;
  const aniso = structure.atoms.filter(a => a.U).length;
  const parts = [`${structure.atoms.length} atoms`, `${structure.frags.length} fragment${structure.frags.length === 1 ? '' : 's'}`];
  if (sym) parts.push(`${sym} generated by symmetry`);
  if (structure.packed) parts.push(structure.packed === 1 ? 'packed in the unit cell' : 'packed in 2 × 2 × 2 cells');
  if (structure.truncated) parts.push('packing stopped at 6000 atoms');
  if (structure.cell) parts.push(aniso ? `${aniso} with anisotropic displacement parameters` : 'no anisotropic displacement parameters (ORTEP styles draw isotropic spheres)');
  else parts.push('no displacement parameters, so ORTEP styles draw spheres');
  const npd = structure.atoms.filter(a => a.U && eigSym(a.U).values.some(v => v <= 1e-6)).map(a => a.label);
  if (npd.length) parts.push('non-positive-definite (drawn as spheres): ' + [...new Set(npd)].join(', '));
  say(`${structureFile ? structureFile.name : 'Structure'}: ${parts.join('; ')}.`);
}

async function handleFiles(files) {
  const list = Array.from(files);
  const struct = list.find(f => /\.(cif|res|ins|xyz)$/i.test(f.name));
  const cubeFiles = list.filter(f => /\.(cube|cub)$/i.test(f.name));
  const others = list.filter(f => f !== struct && !cubeFiles.includes(f));
  try {
    if (struct) {
      say('Reading ' + struct.name + '…');
      bondEdits = [];
      loadStructureText(struct.name, await readFileText(struct), /\.cif$/i.test(struct.name) ? 'cif' : /\.(res|ins)$/i.test(struct.name) ? 'res' : 'xyz');
      afterStructure(false);
    }
    for (const f of cubeFiles) {
      say('Reading ' + f.name + '…');
      await new Promise(r => setTimeout(r, 20));
      const cube = readCube(await readFileText(f));
      if (!structure) { // a cube on its own: show its atoms
        structure = finishStructure(cube.atoms.map(a => Object.assign({}, a)), { kind: 'cube', title: cube.title, cell: null, tol: 0.45 });
        structureFile = { name: f.name, text: null, kind: 'cube' };
        afterStructure(false);
      }
      addCube(f.name, cube);
    }
    if (others.length) say('Not opened (use .cif, .res, .ins, .xyz or .cube): ' + others.map(f => f.name).join(', ') + '. ' + status.textContent);
  } catch (err) {
    console.error(err);
    say('Could not read the file: ' + err.message + '.');
  }
}
const fileInput = $('mv-files');
fileInput.addEventListener('change', () => { if (fileInput.files.length) handleFiles(fileInput.files); fileInput.value = ''; });

// re-read the structure when symmetry completion or bond tolerance change
function reread() {
  if (!structureFile || !structureFile.text) {
    if (structure && structure.kind === 'cube') { // bonds only
      const tol = parseFloat($('mv-tol').value) || 0.45;
      structure = finishStructure(structure.atoms, Object.assign({}, structure, { tol }));
      afterStructure(true);
    }
    return;
  }
  const keepColors = colors;
  loadStructureText(structureFile.name, structureFile.text, structureFile.kind);
  colors = keepColors;
  afterStructure(true);
}

// ---------- element colors and fragments
function renderElementList() {
  const box = $('mv-elements');
  box.replaceChildren();
  if (!structure) return;
  const els = [...new Set(structure.atoms.map(a => a.el))].sort((x, y) => (x === 'C' ? -1 : y === 'C' ? 1 : x === 'H' ? -1 : y === 'H' ? 1 : x.localeCompare(y)));
  els.forEach(el => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'color'; input.value = elementColor(el);
    input.addEventListener('input', () => { colors[el] = input.value; rebuild(); });
    label.append(input, ' ' + el);
    box.append(label);
  });
}
function renderFragments() {
  const box = $('mv-frags');
  box.replaceChildren();
  if (!structure) return;
  structure.frags.forEach((f, k) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = f.atoms.some(i => !structure.atoms[i].hidden);
    input.addEventListener('change', () => { f.atoms.forEach(i => { structure.atoms[i].hidden = !input.checked; }); rebuild(); });
    const sub = f.formula.replace(/(\d+)/g, '<sub>$1</sub>');
    const text = document.createElement('span');
    text.innerHTML = ` ${k + 1}: ${sub} <span class="note">(${f.atoms.length} atoms)</span>`;
    label.append(input, text);
    box.append(label);
  });
}
const refreshFragmentChecks = () => {
  if (!structure) return;
  $('mv-frags').querySelectorAll('input').forEach((input, k) => { input.checked = structure.frags[k].atoms.some(i => !structure.atoms[i].hidden); });
};

// ---------- cubes
function addCube(name, cube) {
  const big = Math.max(Math.abs(cube.min), Math.abs(cube.max));
  const entry = { name, cube, iso: suggestIso(cube, name), pos: '#2f6fc6', neg: '#d1495b', opacity: 0.85, visible: true, meshes: [] };
  if (big < entry.iso) entry.iso = big / 4;
  cubes.push(entry);
  renderCubeItem(entry);
  buildCubeSurface(entry);
}
function suggestIso(cube, name) { // usual isovalues: orbitals 0.05, spin densities 0.005, density differences 0.002
  const t = (cube.title + ' ' + name).toLowerCase();
  const big = Math.max(Math.abs(cube.min), Math.abs(cube.max));
  if (/nocv|deform|diff/.test(t)) return 0.002;
  if (/spin/.test(t)) return 0.005;
  if (cube.min >= -1e-6) return 0.02; // a density
  if (big < 0.1) return 0.002;
  return 0.05;
}
function buildCubeSurface(entry) {
  entry.meshes.forEach(m => { surfGroup.remove(m); m.geometry.dispose(); m.material.dispose(); });
  entry.meshes = [];
  if (!entry.visible || !(entry.iso > 0)) { requestRender(); return; }
  say(`Computing the ${entry.name} surface at ±${entry.iso}…`);
  setTimeout(() => {
    let tris = 0;
    [[1, entry.pos], [-1, entry.neg]].forEach(([sign, color]) => {
      const s = isosurface(entry.cube, entry.iso, sign);
      if (!s.positions.length) return;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(s.positions, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(s.normals, 3));
      const opaque = entry.opacity >= 0.999;
      const m = new THREE.Mesh(g, new THREE.MeshPhongMaterial({ color, shininess: 50, specular: 0x333333, side: THREE.DoubleSide, transparent: !opaque, opacity: entry.opacity, depthWrite: opaque }));
      m.renderOrder = opaque ? 0 : 5;
      m.userData.sign = sign;
      surfGroup.add(m);
      entry.meshes.push(m);
      tris += s.positions.length / 9;
    });
    say(`${entry.name}: surface at ±${entry.iso} (${tris.toLocaleString()} triangles; values from ${entry.cube.min.toPrecision(3)} to ${entry.cube.max.toPrecision(3)}).`);
    requestRender();
  }, 20);
}
function refreshCubeNote(entry) {
  if (!entry.el) return;
  const note = entry.el.querySelector('.mv-cube-note');
  const match = structure && (structure.kind === 'cube' || cubeMatchesStructure(entry.cube, structure));
  note.hidden = Boolean(match);
}
function renderCubeItem(entry) {
  const box = document.createElement('div');
  box.className = 'mv-cube';
  box.innerHTML = `
    <p><strong></strong> <span class="note mv-cube-range"></span></p>
    <p><label><input type="checkbox" class="mv-cube-show" checked> Show</label>
       <label>Isovalue ± <input type="number" class="mv-cube-iso" step="any" min="0" style="width:7rem"></label>
       <label>Positive <input type="color" class="mv-cube-pos"></label>
       <label>Negative <input type="color" class="mv-cube-neg"></label>
       <label>Opacity <input type="range" class="mv-cube-op" min="0.15" max="1" step="0.05"></label>
       <button type="button" class="mv-cube-remove">Remove</button></p>
    <p class="note mv-cube-note" hidden>The atoms in this cube file are not at the structure's positions, so the surface may not line up (a CIF is in a different frame from the calculation).
       <button type="button" class="mv-cube-use">Use the cube's atoms as the structure</button></p>`;
  box.querySelector('strong').textContent = entry.name;
  box.querySelector('.mv-cube-range').textContent = `(${entry.cube.n.join(' × ')} points; values ${entry.cube.min.toPrecision(3)} to ${entry.cube.max.toPrecision(3)})`;
  const iso = box.querySelector('.mv-cube-iso'); iso.value = entry.iso;
  const pos = box.querySelector('.mv-cube-pos'); pos.value = entry.pos;
  const neg = box.querySelector('.mv-cube-neg'); neg.value = entry.neg;
  const op = box.querySelector('.mv-cube-op'); op.value = entry.opacity;
  let timer = 0;
  iso.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(() => { const v = Math.abs(parseFloat(iso.value)); if (v > 0) { entry.iso = v; buildCubeSurface(entry); } }, 350);
  });
  box.querySelector('.mv-cube-show').addEventListener('change', e => { entry.visible = e.target.checked; buildCubeSurface(entry); });
  pos.addEventListener('input', () => { entry.pos = pos.value; entry.meshes.forEach(m => { if (m.userData.sign > 0) m.material.color.set(pos.value); }); requestRender(); });
  neg.addEventListener('input', () => { entry.neg = neg.value; entry.meshes.forEach(m => { if (m.userData.sign < 0) m.material.color.set(neg.value); }); requestRender(); });
  op.addEventListener('input', () => {
    entry.opacity = parseFloat(op.value);
    const opaque = entry.opacity >= 0.999;
    entry.meshes.forEach(m => { m.material.opacity = entry.opacity; m.material.transparent = !opaque; m.material.depthWrite = opaque; m.renderOrder = opaque ? 0 : 5; m.material.needsUpdate = true; });
    requestRender();
  });
  box.querySelector('.mv-cube-remove').addEventListener('click', () => {
    entry.visible = false; buildCubeSurface(entry);
    cubes.splice(cubes.indexOf(entry), 1);
    box.remove();
  });
  box.querySelector('.mv-cube-use').addEventListener('click', () => {
    structure = finishStructure(entry.cube.atoms.map(a => Object.assign({}, a)), { kind: 'cube', title: entry.cube.title, cell: null, tol: parseFloat($('mv-tol').value) || 0.45 });
    structureFile = { name: entry.name, text: null, kind: 'cube' };
    afterStructure(false);
  });
  entry.el = box;
  $('mv-cubes').append(box);
  refreshCubeNote(entry);
}

// ---------- controls
['mv-style', 'mv-prob', 'mv-atom-scale', 'mv-bond-r', 'mv-h-r', 'mv-bond-mode', 'mv-bond-color', 'mv-labels', 'mv-label-size', 'mv-label-color', 'mv-label-sym', 'mv-bg', 'mv-show-meas', 'mv-shine']
  .forEach(id => $(id).addEventListener('input', rebuild));
$('mv-show-h').addEventListener('change', () => { rebuild(); });
$('mv-cell').addEventListener('change', () => { rebuild(); fitView(); });
$('mv-hbonds').addEventListener('change', () => {
  rebuild();
  if ($('mv-hbonds').checked && structure) {
    const n = (structure._hb || []).length;
    say(n ? `${n} hydrogen bond${n === 1 ? '' : 's'} (H···A shorter than the sum of van der Waals radii, D–H···A at least 120°; donors N, O, F).`
      : 'No hydrogen bonds found (donors N–H, O–H, F–H; H···A shorter than the sum of van der Waals radii). Between molecules they need Packing.');
  }
});
$('mv-pack').addEventListener('change', () => { if (structureFile && structureFile.text) { reread(); fitView(); } });
$('mv-contacts').addEventListener('change', () => { rebuildContacts(); requestRender(); });
$('mv-contact-extra').addEventListener('input', () => { rebuildContacts(); requestRender(); });
$('mv-bond-add').addEventListener('click', () => editBonds('add'));
$('mv-bond-del').addEventListener('click', () => editBonds('remove'));
$('mv-bond-dash').addEventListener('click', () => editBonds('dashed'));
$('mv-bond-solid').addEventListener('click', () => editBonds('solid'));
$('mv-bond-reset').addEventListener('click', () => {
  if (!bondEdits.length) { say('No bonds have been changed.'); return; }
  bondEdits = [];
  if (structureFile && structureFile.text) reread();
  else if (structure) { structure = finishStructure(structure.atoms, Object.assign({}, structure)); structure.dashed = new Set(); afterStructure(true); }
  say('Bonds are back to the automatic ones.');
});
$('mv-plane').addEventListener('click', () => {
  if (!structure || selection.length < 3) { say('Select 3 or more atoms for a plane.'); return; }
  planes.push({ atoms: selection.slice(), color: PLANE_COLORS[planes.length % PLANE_COLORS.length] });
  rebuildPlanes();
  requestRender();
});
$('mv-geom').addEventListener('click', showGeometry);
$('mv-geom-csv').addEventListener('click', () => {
  if (!lastGeometry) { say('Select an atom and press "Geometry around the selected atom" first.'); return; }
  download(new Blob(['\uFEFF' + lastGeometry.rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\r\n')], { type: 'text/csv' }), baseName() + '_' + lastGeometry.label + '_geometry.csv');
});
function showGeometry() {
  const out = $('mv-geom-out');
  if (!structure || !selection.length) { say('Select the central atom first.'); return; }
  const i = selection[0];
  const g = coordination(structure, i);
  const atoms = structure.atoms, name = j => displayLabel(atoms[j]), c = displayLabel(atoms[i]);
  const rows = [['type', 'atoms', 'value', 'unit']];
  g.bonds.forEach(b => rows.push(['bond', c + '–' + name(b.j), b.dist.toFixed(4), 'angstrom']));
  g.angles.forEach(a => rows.push(['angle', name(a.j) + '–' + c + '–' + name(a.k), a.angle.toFixed(2), 'degree']));
  const shape = [];
  if (g.tau4 !== undefined) {
    shape.push(`τ<sub>4</sub> = ${g.tau4.toFixed(2)}`, `τ<sub>4</sub>′ = ${g.tau4p.toFixed(2)}`);
    rows.push(['tau4', c, g.tau4.toFixed(3), ''], ["tau4'", c, g.tau4p.toFixed(3), '']);
  }
  if (g.tau5 !== undefined) { shape.push(`τ<sub>5</sub> = ${g.tau5.toFixed(2)}`); rows.push(['tau5', c, g.tau5.toFixed(3), '']); }
  lastGeometry = { rows, label: atoms[i].label };
  const head = document.createElement('p');
  head.innerHTML = `<strong></strong>: ${g.cn}-coordinate${shape.length ? '; ' + shape.join(', ') : ''}` +
    (g.tau4 !== undefined ? ' <span class="note">(τ<sub>4</sub>, τ<sub>4</sub>′: 0 square planar, 1 tetrahedral)</span>' : '') +
    (g.tau5 !== undefined ? ' <span class="note">(τ<sub>5</sub>: 0 square pyramidal, 1 trigonal bipyramidal)</span>' : '');
  head.querySelector('strong').textContent = c;
  const table = document.createElement('table');
  table.className = 'mv-table';
  table.innerHTML = '<thead><tr><th>Bond</th><th>Length</th><th>Angle</th><th>Value</th></tr></thead><tbody></tbody>';
  const tb = table.querySelector('tbody');
  const n = Math.max(g.bonds.length, g.angles.length);
  for (let k = 0; k < n; k++) {
    const tr = document.createElement('tr');
    const b = g.bonds[k], a = g.angles[k];
    [b ? c + '–' + name(b.j) : '', b ? b.dist.toFixed(4) + ' Å' : '', a ? name(a.j) + '–' + c + '–' + name(a.k) : '', a ? a.angle.toFixed(2) + '°' : '']
      .forEach(t => { const td = document.createElement('td'); td.textContent = t; tr.append(td); });
    tb.append(tr);
  }
  out.replaceChildren(head, table);
  if (!g.cn) say(`${c} has no bonds. Use "Add bond" or the bond tolerance to bond it.`);
}
$('mv-grow').addEventListener('change', reread);
function growNow(fromSelection) {
  if (!structure) { say('Open a structure first.'); return; }
  if (fromSelection && !selection.length) { say('Select the atoms to grow from first.'); return; }
  const r = growStructure(structure, fromSelection ? selection.slice() : null);
  if (!r) { say('Growing needs a CIF or RES file with a unit cell and symmetry operations.'); return; }
  if (!r.added) { say(fromSelection ? 'Nothing to grow: no symmetry copy is bonded to the selected atoms.' : 'Nothing more to grow: every fragment is complete.'); return; }
  // new atoms are appended, so selection, measurements and planes keep their atom numbers
  structure = r.structure;
  applyBondEdits(structure);
  renderElementList();
  renderFragments();
  rebuild();
  fitView();
  say(`Added ${r.added} symmetry-generated atom${r.added === 1 ? '' : 's'}: ${structure.atoms.length} atoms, ${structure.frags.length} fragment${structure.frags.length === 1 ? '' : 's'} (${structure.frags.slice(0, 4).map(f => f.formula).join('; ')}${structure.frags.length > 4 ? '; …' : ''}).`);
}
$('mv-grow-now').addEventListener('click', () => growNow(false));
$('mv-grow-sel').addEventListener('click', () => growNow(true));
let tolTimer = 0;
$('mv-tol').addEventListener('input', () => { clearTimeout(tolTimer); tolTimer = setTimeout(reread, 400); });
$('mv-style').addEventListener('change', () => {
  // ORTEP pictures usually leave out hydrogen atoms; label size follows the style
  if (isOrtep($('mv-style').value) && structure && !structure.cell) say('This file has no displacement parameters, so the ORTEP styles draw atoms as small spheres.');
});
$('mv-fit').addEventListener('click', () => fitView());
$('mv-axes').querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
  if (!structure || !structure.cell) return;
  const A = structure.cell.A, k = +b.dataset.axis;
  const axis = [A[k], A[3 + k], A[6 + k]];
  const next = [A[(k + 1) % 3], A[3 + (k + 1) % 3], A[6 + (k + 1) % 3]];
  fitView(axis, next);
}));
$('mv-hide-sel').addEventListener('click', () => { if (!structure) return; selection.forEach(i => { structure.atoms[i].hidden = true; }); selection = []; refreshFragmentChecks(); rebuild(); });
$('mv-only-sel').addEventListener('click', () => {
  if (!structure || !selection.length) return;
  const keep = new Set(selection);
  structure.atoms.forEach((a, i) => { a.hidden = !keep.has(i); });
  refreshFragmentChecks(); rebuild();
});
// hide, or show only, the whole fragments (molecules, ions) that the selected atoms belong to
function selectedFragments() {
  if (!structure || !selection.length) { say('Select an atom of each fragment first (click it in the structure).'); return null; }
  return new Set(selection.map(i => structure.atoms[i].frag));
}
$('mv-hide-frag').addEventListener('click', () => {
  const frags = selectedFragments();
  if (!frags) return;
  structure.atoms.forEach(a => { if (frags.has(a.frag)) a.hidden = true; });
  selection = []; refreshFragmentChecks(); rebuild();
});
$('mv-only-frag').addEventListener('click', () => {
  const frags = selectedFragments();
  if (!frags) return;
  structure.atoms.forEach(a => { a.hidden = !frags.has(a.frag); });
  refreshFragmentChecks(); rebuild();
});
$('mv-show-all').addEventListener('click', () => { if (!structure) return; structure.atoms.forEach(a => { a.hidden = false; }); refreshFragmentChecks(); rebuild(); });
$('mv-clear-sel').addEventListener('click', () => { selection = []; rebuildSelection(); });
$('mv-color-sel').addEventListener('click', () => { if (!structure) return; selection.forEach(i => { structure.atoms[i].color = $('mv-sel-color').value; }); rebuild(); });
$('mv-reset-colors').addEventListener('click', () => { colors = {}; if (structure) structure.atoms.forEach(a => { a.color = null; }); renderElementList(); rebuild(); });
$('mv-keep').addEventListener('click', () => {
  const m = structure && measureOf(selection);
  if (!m) return;
  kept.push(Object.assign({ atoms: selection.slice() }, m));
  rebuildMeasures(); requestRender();
});
$('mv-meas-csv').addEventListener('click', () => {
  if (!kept.length) { say('No kept measurements yet: select atoms and press "Keep this measurement".'); return; }
  const rows = [['type', 'atoms', 'value', 'unit']].concat(kept.map(m => [m.type, atomNames(m.atoms), m.value.toFixed(m.digits), m.unit === 'Å' ? 'angstrom' : 'degree']));
  download(new Blob(['﻿' + rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\r\n')], { type: 'text/csv' }), baseName() + '_measurements.csv');
});

toolRoot.addEventListener('tool-reset', () => {
  structure = null; structureFile = null; selection = []; kept = []; colors = {};
  bondEdits = []; planes = []; lastGeometry = null;
  $('mv-geom-out').replaceChildren();
  $('mv-contact-info').textContent = '';
  cubes.slice().forEach(c => { c.visible = false; buildCubeSurface(c); });
  cubes.length = 0;
  $('mv-cubes').replaceChildren();
  renderElementList(); renderFragments();
  $('mv-axes').hidden = true;
  rebuild();
  say('Ready. Choose a file.');
});

// ---------- saving
function baseName() { return ((structureFile && structureFile.name) || 'structure').replace(/\.[^.]+$/, ''); }
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
/** Image size from the shared figure settings: [W, H, dpi] in pixels (scaled down to what the graphics card allows). */
function exportSize() {
  const fs = figSettings();
  const w = view.clientWidth, h = view.clientHeight;
  const max = Math.min(renderer.capabilities.maxTextureSize || 8192, 8192);
  let W = Math.round(fs.widthIn * fs.dpi);
  let H = Math.round(fs.heightIn ? fs.heightIn * fs.dpi : W * h / w);
  const k = Math.min(1, max / W, max / H);
  W = Math.max(100, Math.round(W * k)); H = Math.max(100, Math.round(H * k));
  return [W, H, fs.dpi * k];
}
function updateSizeNote() {
  const fs = figSettings();
  const [W, H, dpi] = exportSize();
  $('mv-size-note').textContent = `Images: ${W} × ${H} pixels at ${Math.round(dpi)} dpi (${(W / dpi).toFixed(2)} × ${(H / dpi).toFixed(2)} in), labels in ${fs.font}.`;
}
/** Widen the camera's view to the image's proportions (nothing is cropped); returns a function that restores it. */
function fitCameraTo(aspect) {
  const saved = [camera.left, camera.right, camera.top, camera.bottom];
  const viewAspect = (camera.right - camera.left) / (camera.top - camera.bottom);
  if (Math.abs(aspect - viewAspect) > 1e-3) {
    const halfW = (camera.right - camera.left) / 2, halfH = (camera.top - camera.bottom) / 2;
    const cx = (camera.right + camera.left) / 2, cy = (camera.top + camera.bottom) / 2;
    const nw = aspect >= viewAspect ? halfH * aspect : halfW, nh = aspect >= viewAspect ? halfH : halfW / aspect;
    camera.left = cx - nw; camera.right = cx + nw; camera.top = cy + nh; camera.bottom = cy - nh;
    camera.updateProjectionMatrix();
  }
  return () => { [camera.left, camera.right, camera.top, camera.bottom] = saved; camera.updateProjectionMatrix(); };
}
/** Render the current view at W x H and return a 2D canvas with the pixels (selection highlights hidden). */
function renderToCanvas(W, H, transparent) {
  const size = renderer.getSize(new THREE.Vector2());
  const ratio = renderer.getPixelRatio();
  const bg = scene.background;
  selGroup.visible = false;
  if (transparent) scene.background = null;
  renderer.setClearColor(0x000000, transparent ? 0 : 1);
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  const restore = fitCameraTo(W / H);
  updateOctants();
  renderer.render(scene, camera);
  restore();
  const out = document.createElement('canvas');
  out.width = W; out.height = H;
  out.getContext('2d').drawImage(renderer.domElement, 0, 0);
  selGroup.visible = true;
  scene.background = bg;
  renderer.setPixelRatio(ratio);
  renderer.setSize(size.x, size.y, false);
  renderer.render(scene, camera);
  return out;
}
const CRC_TABLE = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(bytes) { let c = 0xffffffff; for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
async function pngWithDpi(blob, dpi) {
  const png = new Uint8Array(await blob.arrayBuffer());
  const ppm = Math.round(dpi / 0.0254);
  const chunk = new Uint8Array(21);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, 9);
  chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
  dv.setUint32(8, ppm); dv.setUint32(12, ppm); chunk[16] = 1;
  dv.setUint32(17, crc32(chunk.subarray(4, 17)));
  const out = new Uint8Array(png.length + 21);
  out.set(png.subarray(0, 33), 0); out.set(chunk, 33); out.set(png.subarray(33), 54);
  return new Blob([out], { type: 'image/png' });
}
function encodeTiff(img, dpi) {
  const { width: w, height: h, data } = img;
  const tags = 14, ifd = 8, ifdSize = 2 + tags * 12 + 4;
  const bps = ifd + ifdSize, xres = bps + 8, yres = xres + 8, start = yres + 8;
  const buf = new ArrayBuffer(start + data.length);
  const dv = new DataView(buf);
  dv.setUint8(0, 0x49); dv.setUint8(1, 0x49); dv.setUint16(2, 42, true); dv.setUint32(4, ifd, true);
  let p = ifd;
  dv.setUint16(p, tags, true); p += 2;
  const tag = (id, type, count, value) => {
    dv.setUint16(p, id, true); dv.setUint16(p + 2, type, true); dv.setUint32(p + 4, count, true);
    if (type === 3 && count === 1) dv.setUint16(p + 8, value, true); else dv.setUint32(p + 8, value, true);
    p += 12;
  };
  tag(256, 4, 1, w); tag(257, 4, 1, h); tag(258, 3, 4, bps); tag(259, 3, 1, 1); tag(262, 3, 1, 2);
  tag(273, 4, 1, start); tag(277, 3, 1, 4); tag(278, 4, 1, h); tag(279, 4, 1, data.length);
  tag(282, 5, 1, xres); tag(283, 5, 1, yres); tag(284, 3, 1, 1); tag(296, 3, 1, 2); tag(338, 3, 1, 2);
  dv.setUint32(p, 0, true);
  for (let k = 0; k < 4; k++) dv.setUint16(bps + 2 * k, 8, true);
  dv.setUint32(xres, Math.round(dpi), true); dv.setUint32(xres + 4, 1, true);
  dv.setUint32(yres, Math.round(dpi), true); dv.setUint32(yres + 4, 1, true);
  new Uint8Array(buf, start).set(data);
  return new Blob([buf], { type: 'image/tiff' });
}
function needStructure() { if (!structure) { say('Open a structure first.'); return false; } return true; }
$('mv-png').closest('fieldset').addEventListener('pointerenter', updateSizeNote);
$('mv-png').addEventListener('click', () => {
  if (!needStructure()) return;
  const [W, H, dpi] = exportSize();
  const canvas = renderToCanvas(W, H, $('mv-transparent').checked);
  canvas.toBlob(async blob => download(await pngWithDpi(blob, dpi), baseName() + '.png'), 'image/png');
  say(`Saved ${W} × ${H} PNG.`);
});
$('mv-tiff').addEventListener('click', () => {
  if (!needStructure()) return;
  const [W, H, dpi] = exportSize();
  const canvas = renderToCanvas(W, H, $('mv-transparent').checked);
  download(encodeTiff(canvas.getContext('2d').getImageData(0, 0, W, H), dpi), baseName() + '.tif');
  say(`Saved ${W} × ${H} TIFF.`);
});
// ---------- spinning and GIF (gifspin.js, shared with the DFT tool)
const exportGroups = () => [molGroup, surfGroup, extraGroup, measureGroup, planeGroup];
// the centre of what is drawn: spins turn in place about it, even after the view was panned
function structureCentre() {
  if (spinPivot) return spinPivot;
  const sp = sceneSpheres([molGroup]);
  const c = new THREE.Vector3();
  sp.forEach(q => c.add(q.c));
  spinPivot = sp.length ? c.divideScalar(sp.length) : controls.target.clone();
  return spinPivot;
}
const spinSpeed = () => parseFloat($('mv-spin-speed').value) || 45;
function updateSpinLabel() { $('mv-spin-label').textContent = periodLabel(spinSpeed()); }
updateSpinLabel();
const liveSpin = spinner({ enabled: () => $('mv-spin').checked, speed: spinSpeed,
  paused: () => exportingGif || !!spin || pointers.size > 0 || (section && !section.open) || !structure,
  turn: a => rotateView(SPIN_AXIS, a, structureCentre()) });
$('mv-spin').addEventListener('change', () => liveSpin.start());
$('mv-spin-speed').addEventListener('input', updateSpinLabel);
$('mv-gif').addEventListener('click', () => saveTurn('gif'));
$('mv-mp4').addEventListener('click', () => saveTurn('mp4'));
async function saveTurn(format) {
  if (!needStructure() || exportingGif) return;
  exportingGif = true;
  const seconds = 360 / spinSpeed(), n = gifFrames(seconds, parseInt($('mv-gif-fps').value, 10) || 50);
  const pivot = structureCentre();
  const bounds = boundsOf(sceneSpheres(exportGroups()), camera, true, pivot);
  const { w, h, ss } = frameSize(renderer, bounds, parseInt($('mv-gif-size').value, 10) || 800);
  const zoom = camera.zoom;
  selGroup.visible = false; contactGroup.visible = false;
  try {
    const what = format === 'mp4' ? 'video' : 'GIF';
    say(`Making the ${what}: loading the encoder…`);
    const common = { renderer, camera, bounds, w, h, ss, n,
      frame: k => { if (k) rotateView(SPIN_AXIS, 2 * Math.PI / n, pivot); updateOctants(); renderer.render(scene, camera); },
      progress: k => say(`Making the ${what}: frame ${k + 1} of ${n}…`) };
    let bytes, W = w, H = h;
    if (format === 'mp4') ({ bytes, width: W, height: H } = await encodeMp4({ ...common, fps: n / seconds }));
    else bytes = await encodeGif({ ...common, delay: gifDelay(seconds, n), colors: parseInt($('mv-gif-colors').value, 10) || 256 });
    rotateView(SPIN_AXIS, 2 * Math.PI / n, pivot); // a full turn: back where it started
    download(new Blob([bytes], { type: format === 'mp4' ? 'video/mp4' : 'image/gif' }), baseName() + '_turn.' + format);
    say(`Saved a turn of the structure as ${format === 'mp4' ? 'an MP4 video' : 'a GIF'} (${gifSizeText(W, H, bytes, n, seconds)}).`);
  } catch (err) {
    say(`Could not make the ${format === 'mp4' ? 'video' : 'GIF'}: ` + err.message);
  } finally {
    selGroup.visible = true; contactGroup.visible = true;
    resize();
    camera.zoom = zoom; camera.updateProjectionMatrix();
    requestRender();
    exportingGif = false;
  }
}
$('mv-glb').addEventListener('click', () => {
  if (!needStructure()) return;
  const exporter = new GLTFExporter();
  const model = new THREE.Group();
  model.add(molGroup.clone(), surfGroup.clone(), extraGroup.clone(), planeGroup.clone(), contactGroup.clone());
  const outlines = [];
  model.traverse(o => { if (o.userData.outline || o.isSprite) outlines.push(o); }); // screen-only outlines; labels are not 3D
  outlines.forEach(o => o.parent.remove(o));
  model.updateMatrixWorld(true);
  exporter.parse(model, result => {
    download(new Blob([result], { type: 'model/gltf-binary' }), baseName() + '.glb');
    say('Saved the 3D model (GLB).');
  }, err => { console.error(err); say('Could not save the 3D model: ' + err.message); }, { binary: true });
});

// ---------- SVG: a vector drawing of the current view (painter's algorithm, back to front)
$('mv-svg').addEventListener('click', () => {
  if (!needStructure()) return;
  const svg = buildSvg();
  download(new Blob([svg], { type: 'image/svg+xml' }), baseName() + '.svg');
});
function buildSvg() {
  const o = opt();
  const fsx = figSettings();
  const W = view.clientWidth;
  const aspect = fsx.heightIn ? fsx.widthIn / fsx.heightIn : view.clientWidth / view.clientHeight;
  const H = W / aspect;
  const restoreCamera = fitCameraTo(aspect);
  camera.updateMatrixWorld();
  try { return svgDrawing(o, fsx, W, H); } finally { restoreCamera(); }
}
function svgDrawing(o, fsx, W, H) {
  const family = fontStack().replace(/"/g, "'");
  const v3 = new THREE.Vector3();
  const proj = p => { v3.set(p[0], p[1], p[2]).project(camera); return [(v3.x + 1) / 2 * W, (1 - v3.y) / 2 * H, v3.z]; };
  const o0 = proj([0, 0, 0]), ex = proj([1, 0, 0]), ey = proj([0, 1, 0]), ez = proj([0, 0, 1]);
  const J = [[ex[0] - o0[0], ey[0] - o0[0], ez[0] - o0[0]], [ex[1] - o0[1], ey[1] - o0[1], ez[1] - o0[1]]];
  const pxPerA = Math.hypot(J[0][0], J[0][1], J[0][2]) || 1; // pixels per Å (orthographic: the same in every direction)
  const toCam = new THREE.Vector3(0, 0, 1).applyQuaternion(camera.quaternion);
  const light = new THREE.Vector3(-0.45, 0.55, 0.7).normalize().applyQuaternion(camera.quaternion);
  const f2 = x => (Math.round(x * 100) / 100).toString();
  const items = []; // { z, s }
  const defs = new Map();
  const grad = color => {
    if (!defs.has(color)) {
      const id = 'g' + defs.size;
      defs.set(color, { id, s: `<radialGradient id="${id}" cx="0.36" cy="0.33" r="0.72"><stop offset="0" stop-color="${mix(color, '#ffffff', o.style === 'shiny' ? 0.2 + 0.75 * shine() : 0.75)}"/><stop offset="0.35" stop-color="${color}"/><stop offset="1" stop-color="${darker(color, 0.45)}"/></radialGradient>` });
    }
    return defs.get(color).id;
  };
  const ellipse = (a, shape) => { // projected outline of the ellipsoid: 2D covariance J C J^T
    const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    shape.axes.forEach((e, k) => { const s2 = shape.semi[k] * shape.semi[k]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i * 3 + j] += s2 * e[i] * e[j]; });
    const JC = [0, 1].map(r => [0, 1, 2].map(c => J[r][0] * C[c] + J[r][1] * C[3 + c] + J[r][2] * C[6 + c]));
    const a11 = JC[0][0] * J[0][0] + JC[0][1] * J[0][1] + JC[0][2] * J[0][2];
    const a12 = JC[0][0] * J[1][0] + JC[0][1] * J[1][1] + JC[0][2] * J[1][2];
    const a22 = JC[1][0] * J[1][0] + JC[1][1] * J[1][1] + JC[1][2] * J[1][2];
    const tr = (a11 + a22) / 2, dd = Math.sqrt(Math.max(0, ((a11 - a22) / 2) ** 2 + a12 * a12));
    const l1 = tr + dd, l2 = Math.max(0, tr - dd);
    const ang = Math.atan2(l1 - a11, a12 || 1e-12) * 180 / Math.PI;
    const c = proj(a.pos);
    return { cx: c[0], cy: c[1], z: c[2], rx: Math.sqrt(l1), ry: Math.sqrt(l2), ang: Math.abs(a12) < 1e-12 ? (a11 >= a22 ? 0 : 90) : ang, a11, a12, a22 };
  };
  const classic = o.style === 'classic', shaded = o.style === 'ortep' || o.style === 'shiny', shiny = o.style === 'shiny';
  const atoms = structure.atoms;
  const outlines = new Map();
  const onEllipsoid = (a, shape, k, cs, sn, p, q) => { // point on the principal ellipse of axes p, q
    const off = [0, 1, 2].map(j => shape.axes[p][j] * shape.semi[p] * cs + shape.axes[q][j] * shape.semi[q] * sn);
    return [proj([a.pos[0] + off[0], a.pos[1] + off[1], a.pos[2] + off[2]]), off];
  };
  atoms.forEach((a, i) => {
    const shape = a._shape;
    if (!shape || !visible(a)) return;
    const e = ellipse(a, shape);
    outlines.set(i, e);
    const color = atomColor(a);
    let s = `<ellipse cx="${f2(e.cx)}" cy="${f2(e.cy)}" rx="${f2(e.rx)}" ry="${f2(e.ry)}" transform="rotate(${f2(e.ang)} ${f2(e.cx)} ${f2(e.cy)})" `;
    s += classic ? 'fill="#ffffff" stroke="#000000" stroke-width="1.2"/>' : `fill="url(#${grad(color)})" stroke="${shaded && !shiny ? '#000000' : darker(color, 0.4)}" stroke-width="${shaded && !shiny ? 0.9 : 0.5}"/>`;
    if (shape.ellipsoid && classic) { // the octant facing the viewer, bounded by three quarter ellipses
      const sg = shape.axes.map(ax => (ax[0] * toCam.x + ax[1] * toCam.y + ax[2] * toCam.z >= 0 ? 1 : -1));
      let d = '';
      for (const [p, q] of [[0, 1], [1, 2], [2, 0]]) {
        for (let t = 0; t <= 16; t++) {
          const th = t / 16 * Math.PI / 2;
          const [sp] = onEllipsoid(a, shape, 0, sg[p] * Math.cos(th), sg[q] * Math.sin(th), p, q);
          d += (d ? 'L' : 'M') + f2(sp[0]) + ' ' + f2(sp[1]);
        }
      }
      s += `<path d="${d}Z" fill="${darker(color, 0.85)}" stroke="#000000" stroke-width="0.6"/>`;
    }
    if (shape.ellipsoid && (classic || shaded)) { // front halves of the three principal ellipses
      const ring = classic ? darker(color, 0.7) : '#1a1a1a';
      for (const [p, q] of [[0, 1], [1, 2], [0, 2]]) {
        let d = '', pen = false;
        for (let t = 0; t <= 96; t++) {
          const th = t / 96 * 2 * Math.PI;
          const off = [0, 1, 2].map(k => shape.axes[p][k] * shape.semi[p] * Math.cos(th) + shape.axes[q][k] * shape.semi[q] * Math.sin(th));
          const front = off[0] * toCam.x + off[1] * toCam.y + off[2] * toCam.z >= 0;
          if (!front) { pen = false; continue; }
          const sp = proj([a.pos[0] + off[0], a.pos[1] + off[1], a.pos[2] + off[2]]);
          d += (pen ? 'L' : 'M') + f2(sp[0]) + ' ' + f2(sp[1]);
          pen = true;
        }
        if (d) s += `<path d="${d}" fill="none" stroke="${ring}" stroke-width="${classic ? 1 : 0.8}"/>`;
      }
    }
    // sort atoms by their nearest point, so that surface pieces inside an atom stay hidden behind it
    const near = proj([a.pos[0] + toCam.x * shape.r, a.pos[1] + toCam.y * shape.r, a.pos[2] + toCam.z * shape.r]);
    items.push({ z: near[2], s });
  });
  // a segment between two atoms, starting and ending at their projected outlines so that it never covers them
  const reach = (e, ux, uy) => { // distance from the centre to the projected outline along (ux, uy)
    if (!e) return 0;
    const det = e.a11 * e.a22 - e.a12 * e.a12;
    if (!(det > 1e-12)) return 0;
    const v = (e.a22 * ux * ux - 2 * e.a12 * ux * uy + e.a11 * uy * uy) / det;
    return v > 0 ? 1 / Math.sqrt(v) : 0;
  };
  const segment = (i, j) => {
    const p0 = proj(atoms[i].pos), q0 = proj(atoms[j].pos);
    const dx = q0[0] - p0[0], dy = q0[1] - p0[1], L = Math.hypot(dx, dy);
    if (L < 1e-6) return { p: p0, q: q0, m: p0 };
    const ux = dx / L, uy = dy / L;
    const ta = Math.min(0.45, reach(outlines.get(i), ux, uy) * 0.97 / L), tb = Math.min(0.45, reach(outlines.get(j), ux, uy) * 0.97 / L);
    return { p: [p0[0] + dx * ta, p0[1] + dy * ta, p0[2]], q: [q0[0] - dx * tb, q0[1] - dy * tb, q0[2]], m: [(p0[0] + q0[0]) / 2, (p0[1] + q0[1]) / 2] };
  };
  const line = (x1, y1, x2, y2, color, w, dash) => `<line x1="${f2(x1)}" y1="${f2(y1)}" x2="${f2(x2)}" y2="${f2(y2)}" stroke="${color}" stroke-width="${f2(w)}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`;
  if (o.style !== 'space') {
    const single = o.bondMode === 'single' || (o.bondMode === 'auto' && oneBondColor(o.style));
    const bondColor = o.bondMode === 'auto' && classic ? '#111111' : o.bondColor;
    const wpx = 2 * o.bondR * pxPerA;
    for (const [i, j] of structure.bonds) {
      const a = atoms[i], b = atoms[j];
      if (!a._shape || !b._shape || !visible(a) || !visible(b)) continue;
      const { p, q, m } = segment(i, j);
      let s;
      if (isDashed(i, j)) { // dashed bond: no outline
        const dash = `${f2(0.13 * pxPerA)} ${f2(0.1 * pxPerA)}`;
        s = single ? line(p[0], p[1], q[0], q[1], bondColor, wpx * 0.8, dash)
          : line(p[0], p[1], m[0], m[1], atomColor(a), wpx * 0.8, dash) + line(m[0], m[1], q[0], q[1], atomColor(b), wpx * 0.8, dash);
      } else {
        s = line(p[0], p[1], q[0], q[1], '#000000', wpx + 1.2);
        if (single) s += line(p[0], p[1], q[0], q[1], bondColor, wpx);
        else s += line(p[0], p[1], m[0], m[1], atomColor(a), wpx) + line(m[0], m[1], q[0], q[1], atomColor(b), wpx);
      }
      items.push({ z: (p[2] + q[2]) / 2 + 1e-6, s });
    }
  }
  // hydrogen bonds, close contacts, unit cell and planes
  const dashed = (i, j, color, rA) => {
    const { p, q } = segment(i, j);
    items.push({ z: (p[2] + q[2]) / 2, s: line(p[0], p[1], q[0], q[1], color, Math.max(0.8, 2 * rA * pxPerA), `${f2(0.17 * pxPerA)} ${f2(0.12 * pxPerA)}`) });
  };
  overlay.hb.forEach(h => { if (outlines.has(h.h) && outlines.has(h.a)) dashed(h.h, h.a, '#2b7bba', Math.max(0.02, o.bondR * 0.45)); });
  overlay.contacts.forEach(c => { if (outlines.has(c.i) && outlines.has(c.j)) dashed(c.i, c.j, '#d62728', Math.max(0.018, o.bondR * 0.4)); });
  overlay.cell.forEach(e => {
    if (e.text) return;
    const p = proj(e.p), q = proj(e.q);
    items.push({ z: (p[2] + q[2]) / 2, s: line(p[0], p[1], q[0], q[1], e.color, Math.max(0.6, 2 * e.r * pxPerA)) });
  });
  overlay.planes.forEach(pl => {
    const n = new THREE.Vector3(...pl.normal).normalize();
    const u = new THREE.Vector3(1, 0, 0);
    if (Math.abs(n.dot(u)) > 0.9) u.set(0, 1, 0);
    u.addScaledVector(n, -u.dot(n)).normalize();
    const v = n.clone().cross(u);
    const pts = [];
    for (let k = 0; k < 64; k++) {
      const t = k / 64 * 2 * Math.PI;
      pts.push(proj([0, 1, 2].map(c => pl.centroid[c] + pl.radius * (Math.cos(t) * u.getComponent(c) + Math.sin(t) * v.getComponent(c)))));
    }
    const c = proj(pl.centroid);
    items.push({ z: c[2], s: `<polygon points="${pts.map(q => f2(q[0]) + ',' + f2(q[1])).join(' ')}" fill="${pl.color}" fill-opacity="0.35" stroke="${pl.color}" stroke-width="0.8"/>` });
  });
  let triangles = 0;
  surfGroup.children.forEach(mesh => {
    const pos = mesh.geometry.getAttribute('position'), nrm = mesh.geometry.getAttribute('normal');
    const col = mesh.material.color;
    for (let t = 0; t < pos.count; t += 3) {
      const pts = [0, 1, 2].map(k => proj([pos.getX(t + k), pos.getY(t + k), pos.getZ(t + k)]));
      const n = new THREE.Vector3(nrm.getX(t) + nrm.getX(t + 1) + nrm.getX(t + 2), nrm.getY(t) + nrm.getY(t + 1) + nrm.getY(t + 2), nrm.getZ(t) + nrm.getZ(t + 1) + nrm.getZ(t + 2)).normalize();
      if (n.dot(toCam) < 0) n.negate();
      const shade = Math.min(1, 0.6 + 0.5 * Math.max(0, n.dot(light)));
      const rgb = `rgb(${Math.round(col.r * 255 * shade)},${Math.round(col.g * 255 * shade)},${Math.round(col.b * 255 * shade)})`;
      const d = `M${f2(pts[0][0])} ${f2(pts[0][1])}L${f2(pts[1][0])} ${f2(pts[1][1])}L${f2(pts[2][0])} ${f2(pts[2][1])}Z`;
      // opaque: overlapping see-through triangles would show their seams
      items.push({ z: (pts[0][2] + pts[1][2] + pts[2][2]) / 3, s: `<path d="${d}" fill="${rgb}" stroke="${rgb}" stroke-width="0.4"/>` });
      triangles++;
    }
  });
  items.sort((x, y) => y.z - x.z);
  const esc = t => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const top = [];
  const fs = o.labelSize * pxPerA;
  atoms.forEach(a => {
    if (!a._shape || !visible(a) || !wantsLabel(a, o)) return;
    const c = proj(a.pos);
    top.push(`<text x="${f2(c[0] + (a._shape.r + 0.06) * pxPerA)}" y="${f2(c[1])}" dominant-baseline="central" font-family="${family}" font-weight="bold" font-size="${f2(fs)}" fill="${o.labelColor}" stroke="${o.bg}" stroke-width="${f2(fs * 0.16)}" stroke-linejoin="round" paint-order="stroke">${esc(displayLabel(a))}</text>`);
  });
  if (o.showMeasures) kept.forEach(m => {
    if (!m.atoms.every(i => visible(atoms[i]))) return;
    const pts = m.atoms.map(i => proj(atoms[i].pos));
    top.push(`<polyline points="${pts.map(p => f2(p[0]) + ',' + f2(p[1])).join(' ')}" fill="none" stroke="#c4520a" stroke-width="1.2" stroke-dasharray="4 3"/>`);
    const at = m.type === 'Angle' ? pts[1] : m.type === 'Torsion' ? [(pts[1][0] + pts[2][0]) / 2, (pts[1][1] + pts[2][1]) / 2] : [(pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2];
    top.push(`<text x="${f2(at[0])}" y="${f2(at[1] - 0.15 * pxPerA)}" text-anchor="middle" font-family="${family}" font-size="${f2(fs * 0.9)}" fill="#c4520a">${esc(fmt(m))}</text>`);
  });
  overlay.contacts.forEach(cn => {
    if (!outlines.has(cn.i) || !outlines.has(cn.j)) return;
    const a = proj(atoms[cn.i].pos), b = proj(atoms[cn.j].pos);
    top.push(`<text x="${f2((a[0] + b[0]) / 2)}" y="${f2((a[1] + b[1]) / 2 - 0.1 * pxPerA)}" text-anchor="middle" font-family="${family}" font-size="${f2(fs * 0.75)}" fill="#d62728">${cn.dist.toFixed(2)}</text>`);
  });
  overlay.cell.forEach(e => {
    if (!e.text) return;
    const c = proj(e.at);
    top.push(`<text x="${f2(c[0])}" y="${f2(c[1])}" text-anchor="middle" dominant-baseline="central" font-family="${family}" font-weight="bold" font-size="${f2(fs * 1.1)}" fill="${e.color}">${e.text}</text>`);
  });
  const bg = $('mv-transparent').checked ? '' : `<rect width="${f2(W)}" height="${f2(H)}" fill="${o.bg}"/>`;
  if (triangles > 60000) say(`Saved SVG with ${triangles.toLocaleString()} surface triangles; the file is large. A lower-resolution cube or PNG/TIFF may suit better.`);
  else say('Saved SVG.');
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${fsx.widthIn.toFixed(3)}in" height="${(fsx.widthIn * H / W).toFixed(3)}in" viewBox="0 0 ${f2(W)} ${f2(H)}">\n<defs>${[...defs.values()].map(d => d.s).join('')}</defs>\n${bg}\n${items.map(i => i.s).join('\n')}\n${top.join('\n')}\n</svg>\n`;
}
function mix(a, b, t) { const c = new THREE.Color(a).lerp(new THREE.Color(b), t); return '#' + c.getHexString(); }

// for debugging in the browser console
window.__molview = { get structure() { return structure; }, cubes, camera, scene, rebuild, fitView, buildSvg, get selection() { return selection; }, set selection(v) { selection = v; rebuildSelection(); } };

resize();
rebuild();
updateSizeNote();
