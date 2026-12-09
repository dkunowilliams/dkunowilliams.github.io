/*
 * gifspin.js - the turning molecule and the GIF export shared by the DFT tool and the structure viewer.
 *
 * GIFs: the structure is framed tightly (with room for the whole turn or animation) and drawn at the chosen size
 * (inches at 1200 dpi), supersampled and scaled down for smooth edges. Each frame gets its own 256 colors, picked by
 * median cut from the frame's full 24-bit colors (finer than gifenc's own 16-bit quantizer, so shaded spheres do not
 * band), and is encoded at once, so long animations do not hold every frame in memory. 50 frames a second is the
 * fastest GIF timing browsers play as written (a 20 ms delay; shorter ones are slowed to 100 ms).
 */
import * as THREE from 'three';

export const GIF_LIB = 'https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js';
export const GIF_FPS = 50, GIF_MAX_FRAMES = 900;
export const SPIN_AXIS = new THREE.Vector3(0, 1, 0); // the view's vertical axis
export const gifFrames = seconds => Math.round(Math.min(GIF_MAX_FRAMES, Math.max(48, seconds * GIF_FPS)));

// lets the page update between frames; a message, unlike setTimeout, is not slowed to once a second in a background tab
export const yieldNow = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });

export function medianCutPalette(px, size = 256) {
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
    const lo = [255, 255, 255], hi = [0, 0, 0];
    let n = 0;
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

export function indexFrame(px, palette, cache) {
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

/** Camera-space frame [x0, x1, y0, y1] around spheres [{ c: Vector3 (world), r }], padded 6 %; for a turn about the
 *  view's vertical axis through pivot, wide enough for every angle. */
export function boundsOf(spheres, camera, doSpin, pivot) {
  camera.updateMatrixWorld();
  const inv = camera.matrixWorldInverse, v = new THREE.Vector3();
  const pc = (pivot || new THREE.Vector3()).clone().applyMatrix4(inv);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, R = 0;
  for (const { c, r } of spheres) {
    v.copy(c).applyMatrix4(inv);
    if (doSpin) R = Math.max(R, Math.hypot(v.x - pc.x, v.z - pc.z) + r);
    else { x0 = Math.min(x0, v.x - r); x1 = Math.max(x1, v.x + r); }
    y0 = Math.min(y0, v.y - r); y1 = Math.max(y1, v.y + r);
  }
  if (!Number.isFinite(y0)) return [-1, 1, -1, 1];
  if (doSpin) { x0 = pc.x - R; x1 = pc.x + R; }
  const pad = 0.06 * Math.max(x1 - x0, y1 - y0, 1e-6);
  return [x0 - pad, x1 + pad, y0 - pad, y1 + pad];
}

/** Spheres that hold the visible meshes and lines of some groups: a sphere's own center and radius for spheres and
 *  ellipsoids, the corners of the local bounding box for anything else (bonds, cell edges, surfaces). */
export function sceneSpheres(groups) {
  const out = [], box = new THREE.Box3(), p = new THREE.Vector3(), s = new THREE.Vector3();
  for (const g of groups) {
    if (!g.visible) continue;
    g.updateMatrixWorld(true);
    g.traverseVisible(o => {
      if (!(o.isMesh || o.isLine || o.isPoints) || !o.geometry || o.userData.screenOnly) return;
      const geo = o.geometry;
      if (geo.type === 'SphereGeometry') {
        if (!geo.boundingSphere) geo.computeBoundingSphere();
        o.matrixWorld.decompose(p, new THREE.Quaternion(), s);
        out.push({ c: geo.boundingSphere.center.clone().applyMatrix4(o.matrixWorld), r: geo.boundingSphere.radius * Math.max(s.x, s.y, s.z) });
        return;
      }
      if (!geo.boundingBox) geo.computeBoundingBox();
      box.copy(geo.boundingBox);
      if (box.isEmpty()) return;
      for (let k = 0; k < 8; k++) {
        p.set(k & 1 ? box.max.x : box.min.x, k & 2 ? box.max.y : box.min.y, k & 4 ? box.max.z : box.min.z).applyMatrix4(o.matrixWorld);
        out.push({ c: p.clone(), r: 0 });
      }
    });
  }
  return out;
}

/** Pixel size of a frame whose longer side is `long` pixels, and the supersampling the graphics card allows. */
export function frameSize(renderer, bounds, long) {
  const [x0, x1, y0, y1] = bounds, bw = x1 - x0, bh = y1 - y0;
  const w = Math.max(2, Math.round(bw >= bh ? long : long * bw / bh)), h = Math.max(2, Math.round(bw >= bh ? long * bh / bw : long));
  const gl = renderer.getContext(), vp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  const maxDraw = Math.min(8192, vp[0], vp[1], gl.getParameter(gl.MAX_RENDERBUFFER_SIZE));
  return { w, h, ss: Math.min(2, maxDraw / Math.max(w, h)) };
}

/**
 * Encode n frames as a looping GIF. The camera is framed on bounds and the renderer drawn at w x h (times ss) while
 * it runs; both are put back afterwards (call the viewer's own resize then). frame(k) gets each frame ready (turn the
 * view, move the atoms) and draws it into renderer.domElement. progress(k) is called every other frame.
 * Returns the GIF's bytes.
 */
export async function encodeGif({ renderer, camera, bounds, w, h, ss, n, delay, frame, progress, holdLast = false }) {
  const { GIFEncoder } = await import(GIF_LIB);
  const saved = { left: camera.left, right: camera.right, top: camera.top, bottom: camera.bottom, zoom: camera.zoom };
  const ratio = renderer.getPixelRatio(), size = renderer.getSize(new THREE.Vector2());
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  try {
    [camera.left, camera.right, camera.bottom, camera.top] = bounds; camera.zoom = 1;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(1);
    renderer.setSize(Math.round(w * ss), Math.round(h * ss), false);
    const gif = GIFEncoder();
    const cache = new Int16Array(1 << 21);
    for (let k = 0; k < n; k++) {
      frame(k);
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, h);
      ctx.drawImage(renderer.domElement, 0, 0, w, h);
      const px = ctx.getImageData(0, 0, w, h).data;
      const palette = medianCutPalette(px);
      gif.writeFrame(indexFrame(px, palette, cache), w, h, k === 0 ? { palette, delay, repeat: 0 } : { palette, delay: holdLast && k === n - 1 ? 1500 : delay });
      if (k % 2 === 0) { if (progress) progress(k); await yieldNow(); }
    }
    gif.finish();
    return gif.bytes();
  } finally {
    Object.assign(camera, saved);
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(ratio);
    renderer.setSize(size.x, size.y, false);
  }
}

/**
 * The live turn: while enabled() is true, calls turn(radians) every animation frame at speed() degrees a second,
 * except while paused() (a drag, an export, a closed section). start() is safe to call again.
 */
export function spinner({ enabled, speed, paused, turn }) {
  let raf = null, last = 0;
  const tick = now => {
    if (!enabled()) { raf = null; return; }
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!paused()) turn(speed() * Math.PI / 180 * dt);
    raf = requestAnimationFrame(tick);
  };
  return { start() { if (!raf && enabled()) { last = performance.now(); raf = requestAnimationFrame(tick); } } };
}

export const periodLabel = degPerSecond => { const p = 360 / degPerSecond; return `${p < 10 ? p.toFixed(1) : Math.round(p)} s per turn`; };
