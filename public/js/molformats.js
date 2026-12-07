/*
 * molformats.js - readers for the structure viewer (molview.js): CIF, XYZ and Gaussian/ORCA cube files,
 * plus element data, symmetry completion of CIF structures, bonds and fragments.
 * No 3D code here, so it can be tested on its own.
 *
 * A structure is { atoms, bonds, frags, cell, title, kind } where each atom is
 * { el, label, pos: [x, y, z] in Å (Cartesian), U: 3x3 Cartesian displacement tensor (row-major, Å²) or null,
 *   uiso, sym (true for symmetry-generated copies), dg (disorder group) }.
 */

// ---- Elements: symbol, covalent radius (Cordero 2008), van der Waals radius (Bondi/Alvarez), Jmol color
const ELEMENT_DATA = `H .31 1.20 FFFFFF|He .28 1.40 D9FFFF|Li 1.28 1.82 CC80FF|Be .96 1.53 C2FF00|B .84 1.92 FFB5B5|C .76 1.70 909090|N .71 1.55 3050F8|O .66 1.52 FF0D0D|F .57 1.47 90E050|Ne .58 1.54 B3E3F5|Na 1.66 2.27 AB5CF2|Mg 1.41 1.73 8AFF00|Al 1.21 1.84 BFA6A6|Si 1.11 2.10 F0C8A0|P 1.07 1.80 FF8000|S 1.05 1.80 FFFF30|Cl 1.02 1.75 1FF01F|Ar 1.06 1.88 80D1E3|K 2.03 2.75 8F40D4|Ca 1.76 2.31 3DFF00|Sc 1.70 2.11 E6E6E6|Ti 1.60 2.00 BFC2C7|V 1.53 2.00 A6A6AB|Cr 1.39 2.00 8A99C7|Mn 1.50 2.00 9C7AC7|Fe 1.42 2.00 E06633|Co 1.38 2.00 F090A0|Ni 1.24 1.63 50D050|Cu 1.32 1.40 C88033|Zn 1.22 1.39 7D80B0|Ga 1.22 1.87 C28F8F|Ge 1.20 2.11 668F8F|As 1.19 1.85 BD80E3|Se 1.20 1.90 FFA100|Br 1.20 1.85 A62929|Kr 1.16 2.02 5CB8D1|Rb 2.20 3.03 702EB0|Sr 1.95 2.49 00FF00|Y 1.90 2.00 94FFFF|Zr 1.75 2.00 94E0E0|Nb 1.64 2.00 73C2C9|Mo 1.54 2.00 54B5B5|Tc 1.47 2.00 3B9E9E|Ru 1.46 2.00 248F8F|Rh 1.42 2.00 0A7D8C|Pd 1.39 1.63 006985|Ag 1.45 1.72 C0C0C0|Cd 1.44 1.58 FFD98F|In 1.42 1.93 A67573|Sn 1.39 2.17 668080|Sb 1.39 2.06 9E63B5|Te 1.38 2.06 D47A00|I 1.39 1.98 940094|Xe 1.40 2.16 429EB0|Cs 2.44 3.43 57178F|Ba 2.15 2.68 00C900|La 2.07 2.00 70D4FF|Ce 2.04 2.00 FFFFC7|Pr 2.03 2.00 D9FFC7|Nd 2.01 2.00 C7FFC7|Pm 1.99 2.00 A3FFC7|Sm 1.98 2.00 8FFFC7|Eu 1.98 2.00 61FFC7|Gd 1.96 2.00 45FFC7|Tb 1.94 2.00 30FFC7|Dy 1.92 2.00 1FFFC7|Ho 1.92 2.00 00FF9C|Er 1.89 2.00 00E675|Tm 1.90 2.00 00D452|Yb 1.87 2.00 00BF38|Lu 1.87 2.00 00AB24|Hf 1.75 2.00 4DC2FF|Ta 1.70 2.00 4DA6FF|W 1.62 2.00 2194D6|Re 1.51 2.00 267DAB|Os 1.44 2.00 266696|Ir 1.41 2.00 175487|Pt 1.36 1.75 D0D0E0|Au 1.36 1.66 FFD123|Hg 1.32 1.55 B8B8D0|Tl 1.45 1.96 A6544D|Pb 1.46 2.02 575961|Bi 1.48 2.07 9E4FB5|Po 1.40 1.97 AB5C00|At 1.50 2.02 754F45|Rn 1.50 2.20 428296|Fr 2.60 3.48 420066|Ra 2.21 2.83 007D00|Ac 2.15 2.00 70ABFA|Th 2.06 2.00 00BAFF|Pa 2.00 2.00 00A1FF|U 1.96 1.86 008FFF`;

export const ELEMENTS = {};
export const SYMBOLS = [];
ELEMENT_DATA.split('|').forEach((entry, i) => {
  const [s, cov, vdw, col] = entry.trim().split(/\s+/);
  SYMBOLS.push(s);
  ELEMENTS[s] = { z: i + 1, cov: +cov, vdw: +vdw, color: '#' + col.toLowerCase() };
});
ELEMENTS.X = { z: 0, cov: 0.7, vdw: 1.5, color: '#ff1493' }; // unknown (e.g. Q peaks)

export const BOHR = 0.529177210903;

/** Element symbol from a CIF type symbol or label ("Fe1", "O2-", "CL"), an atomic number, or "D" (deuterium). */
export function elementOf(raw) {
  if (raw === undefined || raw === null) return 'X';
  const s = String(raw).trim();
  if (/^\d+$/.test(s)) return SYMBOLS[+s - 1] || 'X';
  const m = s.match(/^([A-Za-z])([A-Za-z]?)/);
  if (!m) return 'X';
  const one = m[1].toUpperCase();
  const two = one + (m[2] || '').toLowerCase();
  if (m[2] && m[2] === m[2].toLowerCase() && ELEMENTS[two]) return two; // "Fe", "Cl"
  if (one === 'D') return 'H';
  if (ELEMENTS[one]) return one;
  return ELEMENTS[two] ? two : 'X';
}

// ---- Small 3x3 matrix helpers (row-major arrays of 9)
export const M3 = {
  mul(a, b) {
    const r = new Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    return r;
  },
  vec(a, v) { return [a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2]]; },
  T(a) { return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]; },
  det(a) { return a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]); },
  inv(a) {
    const d = M3.det(a);
    return [
      (a[4] * a[8] - a[5] * a[7]) / d, (a[2] * a[7] - a[1] * a[8]) / d, (a[1] * a[5] - a[2] * a[4]) / d,
      (a[5] * a[6] - a[3] * a[8]) / d, (a[0] * a[8] - a[2] * a[6]) / d, (a[2] * a[3] - a[0] * a[5]) / d,
      (a[3] * a[7] - a[4] * a[6]) / d, (a[1] * a[6] - a[0] * a[7]) / d, (a[0] * a[4] - a[1] * a[3]) / d,
    ];
  },
};

/** Eigenvalues and eigenvectors of a symmetric 3x3 matrix (Jacobi rotations). vectors[i] belongs to values[i]. */
export function eigSym(S) {
  const a = [[S[0], S[1], S[2]], [S[3], S[4], S[5]], [S[6], S[7], S[8]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    if (Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]) < 1e-15) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-20) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { const kp = a[k][p], kq = a[k][q]; a[k][p] = c * kp - s * kq; a[k][q] = s * kp + c * kq; }
      for (let k = 0; k < 3; k++) { const pk = a[p][k], qk = a[q][k]; a[p][k] = c * pk - s * qk; a[q][k] = s * pk + c * qk; }
      for (let k = 0; k < 3; k++) { const kp = v[k][p], kq = v[k][q]; v[k][p] = c * kp - s * kq; v[k][q] = s * kp + c * kq; }
    }
  }
  return {
    values: [a[0][0], a[1][1], a[2][2]],
    vectors: [0, 1, 2].map(j => [v[0][j], v[1][j], v[2][j]]),
  };
}

// ---- CIF
/** Parse CIF text into data blocks: [{ name, items: { "_tag": [values...] } }] (loop columns become arrays). */
export function parseCifBlocks(text) {
  const lines = text.replace(/^﻿/, '').split(/\r\n|\r|\n/);
  const tokens = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith(';')) { // multi-line text field
      const buf = [line.slice(1)];
      i++;
      while (i < lines.length && !lines[i].startsWith(';')) { buf.push(lines[i]); i++; }
      tokens.push({ v: buf.join('\n'), q: true });
      continue;
    }
    let j = 0;
    const n = line.length;
    while (j < n) {
      const ch = line[j];
      if (ch === ' ' || ch === '\t') { j++; continue; }
      if (ch === '#') break;
      if (ch === "'" || ch === '"') {
        let k = j + 1;
        while (k < n && !(line[k] === ch && (k + 1 === n || line[k + 1] === ' ' || line[k + 1] === '\t'))) k++;
        tokens.push({ v: line.slice(j + 1, k), q: true });
        j = k + 1;
        continue;
      }
      let k = j;
      while (k < n && line[k] !== ' ' && line[k] !== '\t') k++;
      tokens.push({ v: line.slice(j, k), q: false });
      j = k;
    }
  }
  const blocks = [];
  let cur = null;
  const isKeyword = tk => {
    if (tk.q) return false;
    const l = tk.v.toLowerCase();
    return tk.v.startsWith('_') || l === 'loop_' || l.startsWith('data_') || l.startsWith('save_') || l === 'global_' || l === 'stop_';
  };
  let t = 0;
  while (t < tokens.length) {
    const tok = tokens[t];
    const low = tok.q ? '' : tok.v.toLowerCase();
    if (low.startsWith('data_')) { cur = { name: tok.v.slice(5), items: {} }; blocks.push(cur); t++; continue; }
    if (!cur) { cur = { name: '', items: {} }; blocks.push(cur); }
    if (low === 'loop_') {
      t++;
      const names = [];
      while (t < tokens.length && !tokens[t].q && tokens[t].v.startsWith('_')) { names.push(tokens[t].v.toLowerCase()); t++; }
      if (!names.length) continue;
      const cols = names.map(() => []);
      let c = 0;
      while (t < tokens.length && !isKeyword(tokens[t])) { cols[c].push(tokens[t].v); c = (c + 1) % names.length; t++; }
      names.forEach((name, k) => { cur.items[name] = cols[k]; });
      continue;
    }
    if (!tok.q && tok.v.startsWith('_')) {
      const val = tokens[t + 1];
      if (val && !isKeyword(val)) { cur.items[low] = [val.v]; t += 2; } else { cur.items[low] = ['?']; t++; }
      continue;
    }
    t++;
  }
  return blocks;
}

/** CIF number: "1.234(5)" -> 1.234; "." and "?" -> NaN. */
export function cifNumber(s) {
  if (s === undefined || s === null) return NaN;
  const t = String(s).trim();
  if (t === '' || t === '.' || t === '?') return NaN;
  return parseFloat(t.replace(/\([0-9]+\)$/, ''));
}

function fraction(s) {
  if (s.includes('/')) { const [a, b] = s.split('/'); return parseFloat(a) / parseFloat(b); }
  return parseFloat(s);
}

/** Symmetry operation "-x+1/2, y, -z" -> { W: 3x3 (row-major), w: [3] } in fractional coordinates. */
export function parseSymop(text) {
  const parts = String(text).replace(/\s+/g, '').toLowerCase().split(',');
  if (parts.length !== 3) return null;
  const W = [], w = [];
  for (const part of parts) {
    const row = [0, 0, 0];
    let shift = 0;
    for (const term of part.match(/[+-]?[^+-]+/g) || []) {
      let sign = 1, body = term;
      if (body[0] === '+' || body[0] === '-') { if (body[0] === '-') sign = -1; body = body.slice(1); }
      const axis = body.match(/[xyz]/);
      if (axis) {
        const coef = body.replace(/[xyz*]/g, '');
        row['xyz'.indexOf(axis[0])] += sign * (coef ? fraction(coef) : 1);
      } else if (body) {
        shift += sign * fraction(body);
      }
    }
    W.push(...row);
    w.push(shift);
  }
  return { W, w };
}

/** Cell parameters -> orthogonalization matrix A (columns are the a, b, c vectors) and reciprocal lengths. */
export function cellMatrix(a, b, c, alpha, beta, gamma) {
  const r = Math.PI / 180;
  const ca = Math.cos(alpha * r), cb = Math.cos(beta * r), cg = Math.cos(gamma * r), sg = Math.sin(gamma * r);
  const vfac = Math.sqrt(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg);
  const A = [
    a, b * cg, c * cb,
    0, b * sg, c * (ca - cb * cg) / sg,
    0, 0, c * vfac / sg,
  ];
  const V = a * b * c * vfac;
  const sa = Math.sin(alpha * r), sb = Math.sin(beta * r);
  return { A, Ainv: M3.inv(A), recip: [b * c * sa / V, a * c * sb / V, a * b * sg / V], volume: V };
}

/** Anisotropic U in the crystal frame (U11 U22 U33 U23 U13 U12) -> Cartesian 3x3: U_cart = A N U* N A^T. */
export function uCartesian(cell, u11, u22, u33, u23, u13, u12) {
  const U = [u11, u12, u13, u12, u22, u23, u13, u23, u33];
  const N = [cell.recip[0], 0, 0, 0, cell.recip[1], 0, 0, 0, cell.recip[2]];
  const AN = M3.mul(cell.A, N);
  return M3.mul(M3.mul(AN, U), M3.T(AN));
}

// SHELX instructions: any other line that starts with a name and an SFAC number is an atom
const SHELX_COMMANDS = new Set(('TITL CELL ZERR LATT SYMM SFAC DISP UNIT LAUE REM MORE TIME END HKLF OMIT SHEL BASF TWIN EXTI SWAT ' +
  'HOPE MERG SPEC RESI MOVE ANIS AFIX HFIX FRAG FEND EXYZ EADP EQIV CONN PART BIND FREE DFIX DANG BUMP SAME SADI CHIV FLAT DELU ' +
  'SIMU DEFS ISOR NCSY SUMP L.S. CGLS BLOC DAMP STIR WGHT FVAR BOND CONF MPLA RTAB HTAB LIST ACTA SIZE TEMP WPDB FMAP GRID PLAN ' +
  'MOLE ABIN ANSC ANSR NEUT RIGU XNPD WIGL BEDE LONE ABIN SHEL STIR').split(' '));
// LATT: lattice centring translations
const CENTRING = {
  1: [[0, 0, 0]],
  2: [[0, 0, 0], [0.5, 0.5, 0.5]],
  3: [[0, 0, 0], [2 / 3, 1 / 3, 1 / 3], [1 / 3, 2 / 3, 2 / 3]],
  4: [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
  5: [[0, 0, 0], [0, 0.5, 0.5]],
  6: [[0, 0, 0], [0.5, 0, 0.5]],
  7: [[0, 0, 0], [0.5, 0.5, 0]],
};

/**
 * Read a SHELX .res or .ins file: cell, symmetry (LATT and SYMM), SFAC elements, atoms with free variables,
 * PART numbers and riding Uiso (negative values). Q peaks and anything after HKLF / END are left out.
 */
export function readRes(text, options = {}) {
  // join continuation lines (ending in " =")
  const raw = text.replace(/\r\n?/g, '\n').split('\n');
  const lines = [];
  for (let i = 0; i < raw.length; i++) {
    let line = raw[i];
    if (/^\s*(REM|TITL)\b/i.test(line)) { lines.push(line); continue; }
    line = line.replace(/!.*$/, '');
    while (/\s=\s*$/.test(line) && i + 1 < raw.length) line = line.replace(/\s=\s*$/, ' ') + raw[++i].replace(/!.*$/, '');
    lines.push(line);
  }
  let title = '', cellP = null, cell = null, latt = 1;
  const sfac = [], symm = ['x,y,z'], fvar = [1];
  const atoms = [];
  let part = '', lastUeq = null;
  const decode = (v, fallback) => { // SHELX "10 m + p" codes for fixed values and free variables
    if (!Number.isFinite(v)) return fallback;
    if (Math.abs(v) <= 5) return v;
    const m = Math.trunc((v + (v > 0 ? 5 : -5)) / 10);
    const p = v - 10 * m;
    if (m === 1 || m === -1) return p;
    if (m > 1) return p * (fvar[m] ?? 1); // fvar[1] is the scale factor, fvar[2] the first free variable
    return p * ((fvar[-m] ?? 1) - 1);
  };
  for (const line of lines) {
    const tok = line.trim().split(/\s+/);
    if (!tok[0]) continue;
    const key = tok[0].toUpperCase();
    const cmd = key.replace(/_.*$/, '');
    if (cmd === 'HKLF' || cmd === 'END') break;
    if (cmd === 'TITL') { title = line.trim().slice(4).trim(); continue; }
    if (cmd === 'CELL') {
      cellP = tok.slice(2, 8).map(Number);
      if (cellP.length === 6 && cellP.every(Number.isFinite)) cell = cellMatrix(...cellP);
      continue;
    }
    if (cmd === 'LATT') { latt = parseInt(tok[1], 10) || 1; continue; }
    if (cmd === 'SYMM') { symm.push(line.trim().slice(4).trim()); continue; }
    if (cmd === 'SFAC') { tok.slice(1).forEach(t => { if (/^[A-Za-z]{1,2}$/.test(t)) sfac.push(elementOf(t)); }); continue; }
    if (cmd === 'FVAR') { tok.slice(1).forEach(t => fvar.push(Number(t))); continue; }
    if (cmd === 'PART') { const n = parseInt(tok[1], 10) || 0; part = n ? String(n) : ''; continue; }
    if (SHELX_COMMANDS.has(cmd)) continue;
    // atom: name sfac x y z [sof [U11 U22 U33 U23 U13 U12 | Uiso]]
    if (tok.length < 5 || !/^\d+$/.test(tok[1]) || /^Q\d+$/i.test(tok[0])) continue;
    const nums = tok.slice(2).map(Number);
    if (!nums.slice(0, 3).every(Number.isFinite) || !cell) continue;
    const el = sfac[parseInt(tok[1], 10) - 1] || elementOf(tok[0]);
    const atom = { el, label: tok[0], frac: nums.slice(0, 3).map(v => decode(v, 0)), part, U: null, uiso: null };
    const ua = nums.slice(4);
    if (ua.length >= 6 && ua.slice(0, 6).every(Number.isFinite)) {
      atom.U = uCartesian(cell, ...ua.slice(0, 6).map(v => decode(v, 0)));
    } else if (Number.isFinite(ua[0])) {
      const v = ua[0]; // -1.2 or -1.5: riding on the Ueq of the last atom that was not a hydrogen
      atom.uiso = v < -0.5 && v > -5 ? (lastUeq ?? 0.05) * -v : decode(v, 0.05);
    }
    if (el !== 'H') lastUeq = atom.U ? (atom.U[0] + atom.U[4] + atom.U[8]) / 3 : atom.uiso ?? lastUeq;
    atoms.push(atom);
  }
  if (!cell) throw new Error('no CELL line found');
  if (!atoms.length) throw new Error('no atoms found');
  cell.params = cellP;

  // all symmetry operations: SYMM x centring x (inversion when LATT is positive)
  const base = symm.map(parseSymop).filter(Boolean);
  const ops = [];
  for (const op of base) for (const t of CENTRING[Math.abs(latt)] || CENTRING[1]) {
    const w = op.w.map((v, k) => v + t[k]);
    ops.push({ W: op.W, w });
    if (latt > 0) ops.push({ W: op.W.map(v => -v), w: w.map(v => -v) });
  }

  const asu = atoms.map(a => ({
    el: a.el, label: a.label, frac: a.frac, pos: M3.vec(cell.A, a.frac), U: a.U, uiso: a.uiso, sym: false, dg: a.part,
  }));
  const out = options.grow !== false ? completeBySymmetry(asu, ops, cell, options.tol ?? 0.45) : asu;
  return finishStructure(out, { kind: 'res', title, cell, ops, tol: options.tol ?? 0.45, asuCount: asu.length, asu });
}

/** Read a CIF: the first data block with atom positions. Returns a structure (see top of file). */
export function readCif(text, options = {}) {
  const blocks = parseCifBlocks(text);
  const block = blocks.find(b => b.items['_atom_site_fract_x']) || blocks.find(b => b.items['_atom_site_cartn_x']);
  if (!block) throw new Error('no atom positions (_atom_site_fract_x) found');
  const it = block.items;
  const one = name => cifNumber((it[name] || [])[0]);
  const [a, b, c, al, be, ga] = ['_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'].map(one);
  const fractional = Boolean(it['_atom_site_fract_x']);
  let cell = null;
  if (fractional) {
    if (![a, b, c].every(Number.isFinite)) throw new Error('the cell lengths are missing');
    cell = cellMatrix(a, b, c, Number.isFinite(al) ? al : 90, Number.isFinite(be) ? be : 90, Number.isFinite(ga) ? ga : 90);
    cell.params = [a, b, c, al, be, ga];
  }

  const labels = it['_atom_site_label'] || [];
  const types = it['_atom_site_type_symbol'];
  const xs = it[fractional ? '_atom_site_fract_x' : '_atom_site_cartn_x'];
  const ys = it[fractional ? '_atom_site_fract_y' : '_atom_site_cartn_y'];
  const zs = it[fractional ? '_atom_site_fract_z' : '_atom_site_cartn_z'];
  const uiso = it['_atom_site_u_iso_or_equiv'], biso = it['_atom_site_b_iso_or_equiv'];
  const dgs = it['_atom_site_disorder_group'];

  // anisotropic displacement parameters, by label
  const aniso = {};
  const al_ = it['_atom_site_aniso_label'];
  if (al_ && cell) {
    const isB = !it['_atom_site_aniso_u_11'] && it['_atom_site_aniso_b_11'];
    const col = k => it[(isB ? '_atom_site_aniso_b_' : '_atom_site_aniso_u_') + k] || [];
    const [u11, u22, u33, u23, u13, u12] = ['11', '22', '33', '23', '13', '12'].map(col);
    const scale = isB ? 1 / (8 * Math.PI * Math.PI) : 1;
    al_.forEach((label, i) => {
      const u = [u11[i], u22[i], u33[i], u23[i], u13[i], u12[i]].map(s => cifNumber(s) * scale);
      if (!u.every(Number.isFinite)) return;
      aniso[label] = uCartesian(cell, ...u);
    });
  }

  const asu = [];
  for (let i = 0; i < xs.length; i++) {
    const f = [cifNumber(xs[i]), cifNumber(ys[i]), cifNumber(zs[i])];
    if (!f.every(Number.isFinite)) continue;
    const label = labels[i] || ('X' + (i + 1));
    const el = elementOf(types ? types[i] : label);
    let u = uiso ? cifNumber(uiso[i]) : NaN;
    if (!Number.isFinite(u) && biso) u = cifNumber(biso[i]) / (8 * Math.PI * Math.PI);
    const dg = dgs ? String(dgs[i]).replace(/^[.?]$/, '') : '';
    asu.push({
      el, label, frac: fractional ? f : null,
      pos: fractional ? M3.vec(cell.A, f) : f,
      U: aniso[label] || null, uiso: Number.isFinite(u) ? u : null, sym: false, dg: dg === '0' ? '' : dg,
    });
  }
  if (!asu.length) throw new Error('no atoms with coordinates found');

  const opText = it['_space_group_symop_operation_xyz'] || it['_symmetry_equiv_pos_as_xyz'] || ['x,y,z'];
  const ops = opText.map(parseSymop).filter(Boolean);
  const atoms = fractional && options.grow !== false ? completeBySymmetry(asu, ops, cell, options.tol ?? 0.45) : asu;
  const name = block.name || '';
  return finishStructure(atoms, { kind: 'cif', title: name, cell, ops: fractional ? ops : null, tol: options.tol ?? 0.45, asuCount: asu.length, asu: fractional ? asu : null });
}

// ---- Bonds
export function bondCutoff(a, b, tol) {
  const ra = (ELEMENTS[a.el] || ELEMENTS.X).cov, rb = (ELEMENTS[b.el] || ELEMENTS.X).cov;
  return ra + rb + tol;
}
export function canBond(a, b, d, tol) {
  if (d < 0.4) return false;
  if (a.el === 'H' && b.el === 'H') return false;
  if (a.dg && b.dg && a.dg !== b.dg) return false; // different disorder parts
  return d <= bondCutoff(a, b, tol);
}

/** Spatial hash for neighbor searches. */
function grid(points, size) {
  const map = new Map();
  const key = (x, y, z) => x + ',' + y + ',' + z;
  points.forEach((p, i) => {
    const k = key(Math.floor(p[0] / size), Math.floor(p[1] / size), Math.floor(p[2] / size));
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(i);
  });
  return {
    near(p, fn) {
      const cx = Math.floor(p[0] / size), cy = Math.floor(p[1] / size), cz = Math.floor(p[2] / size);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        const list = map.get(key(cx + dx, cy + dy, cz + dz));
        if (list) for (const i of list) fn(i);
      }
    },
    add(p, i) {
      const k = key(Math.floor(p[0] / size), Math.floor(p[1] / size), Math.floor(p[2] / size));
      if (!map.has(k)) map.set(k, []);
      map.get(k).push(i);
    },
  };
}
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
function maxCutoff(atoms, tol) {
  let m = 0;
  for (const a of atoms) m = Math.max(m, (ELEMENTS[a.el] || ELEMENTS.X).cov);
  return 2 * m + tol;
}

/**
 * Complete molecules by symmetry: starting from the asymmetric unit, add symmetry copies (all operations,
 * cell translations -1..1) that are bonded to atoms already shown, until nothing more is bonded.
 * Molecules on special positions (e.g. on an inversion center) are completed this way.
 */
export function completeBySymmetry(asu, ops, cell, tol, maxAtoms = 4000) {
  const out = asu.map(a => Object.assign({}, a));
  const candidates = [];
  const T = [-1, 0, 1];
  // each image is first moved by whole cells next to the asymmetric unit (operations such as x, -y-1/2, z put it
  // two or more cells away), then tried in the neighbouring cells as well
  const centre = [0, 1, 2].map(k => asu.reduce((t, a) => t + a.frac[k], 0) / asu.length);
  ops.forEach(op => {
    const isIdentity = op.W.join() === '1,0,0,0,1,0,0,0,1' && op.w.every(v => Math.abs(v) < 1e-9);
    const Rc = M3.mul(M3.mul(cell.A, op.W), cell.Ainv);
    asu.forEach(src => {
      const f0 = M3.vec(op.W, src.frac).map((v, k) => v + op.w[k]);
      const sh = f0.map((v, k) => -Math.round(v - centre[k]));
      f0.forEach((v, k) => { f0[k] = v + sh[k]; });
      const U = src.U ? M3.mul(M3.mul(Rc, src.U), M3.T(Rc)) : null;
      for (const tx of T) for (const ty of T) for (const tz of T) {
        if (isIdentity && tx + sh[0] === 0 && ty + sh[1] === 0 && tz + sh[2] === 0) continue;
        const f = [f0[0] + tx, f0[1] + ty, f0[2] + tz];
        candidates.push({ src, f, pos: M3.vec(cell.A, f), U });
      }
    });
  });
  const cut = maxCutoff(asu, tol);
  const candGrid = grid(candidates.map(c => c.pos), cut);
  const outGrid = grid(out.map(a => a.pos), 1);
  const used = new Uint8Array(candidates.length);
  const isDuplicate = p => {
    let dup = false;
    outGrid.near(p, i => { if (!dup && dist(out[i].pos, p) < 0.35) dup = true; });
    return dup;
  };
  // a candidate that sits on an ASU atom (special positions) is a duplicate from the start
  candidates.forEach((cnd, i) => { if (isDuplicate(cnd.pos)) used[i] = 1; });
  const queue = out.map((_, i) => i);
  while (queue.length && out.length < maxAtoms) {
    const q = out[queue.shift()];
    candGrid.near(q.pos, ci => {
      if (used[ci] || out.length >= maxAtoms) return;
      const cnd = candidates[ci];
      const d = dist(q.pos, cnd.pos);
      if (!canBond(q, cnd.src, d, tol)) return;
      used[ci] = 1;
      if (isDuplicate(cnd.pos)) return;
      const atom = Object.assign({}, cnd.src, { pos: cnd.pos, frac: cnd.f, U: cnd.U, sym: true });
      out.push(atom);
      outGrid.add(atom.pos, out.length - 1);
      queue.push(out.length - 1);
    });
  }
  return out;
}

/**
 * Grow one step, like the grow command of Olex2: for every symmetry copy of an asymmetric-unit fragment that is
 * bonded to one of the seed atoms (indices into s.atoms; all atoms when omitted), add the whole copy.
 * Repeating it completes a molecule on a special position and extends a polymer by one unit each time.
 * Returns { structure, added } (the same structure and 0 when nothing is bonded), or null without a cell.
 */
export function growStructure(s, seeds = null, maxAtoms = 6000) {
  if (!s.cell || !s.ops || !s.ops.length || !s.asu || !s.asu.length) return null;
  const tol = s.tol ?? 0.45;
  const { A, Ainv } = s.cell;
  const asu = s.asu;
  const asuFrags = finishStructure(asu.map(a => Object.assign({}, a)), { tol }).frags;
  const fragOf = new Map();
  asuFrags.forEach((f, k) => f.atoms.forEach(i => fragOf.set(i, k)));
  const atoms = s.atoms.map(a => Object.assign({}, a));
  const seedList = (seeds || atoms.map((_, i) => i)).filter(i => atoms[i] && atoms[i].frac);
  const reach = maxCutoff(atoms.concat(asu), tol);
  const allGrid = grid(atoms.map(a => a.pos), 1);
  const isDuplicate = p => {
    let dup = false;
    allGrid.near(p, i => { if (!dup && dist(atoms[i].pos, p) < 0.35) dup = true; });
    return dup;
  };
  const done = new Set();
  let added = 0;
  for (let o = 0; o < s.ops.length; o++) {
    const op = s.ops[o];
    const Rc = M3.mul(M3.mul(A, op.W), Ainv);
    const img = asu.map(a => M3.vec(op.W, a.frac).map((v, k) => v + op.w[k]));
    for (const si of seedList) {
      const sf = atoms[si].frac;
      asu.forEach((src, k) => {
        const base = img[k].map((v, c) => Math.round(sf[c] - v));
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
          const t = [base[0] + dx, base[1] + dy, base[2] + dz];
          const key = o + ':' + fragOf.get(k) + ':' + t.join(',');
          if (done.has(key)) continue;
          const f = [img[k][0] + t[0], img[k][1] + t[1], img[k][2] + t[2]];
          const p = M3.vec(A, f);
          if (dist(p, atoms[si].pos) > reach) continue;
          if (!canBond(atoms[si], src, dist(p, atoms[si].pos), tol) || isDuplicate(p)) continue;
          done.add(key);
          // the whole copy of this fragment
          for (const j of asuFrags[fragOf.get(k)].atoms) {
            if (atoms.length >= maxAtoms) break;
            const fj = [img[j][0] + t[0], img[j][1] + t[1], img[j][2] + t[2]];
            const pj = M3.vec(A, fj);
            if (isDuplicate(pj)) continue;
            const a = asu[j];
            atoms.push(Object.assign({}, a, { frac: fj, pos: pj, sym: true, U: a.U ? M3.mul(M3.mul(Rc, a.U), M3.T(Rc)) : null }));
            allGrid.add(pj, atoms.length - 1);
            added++;
          }
        }
      });
    }
  }
  if (!added) return { structure: s, added: 0 };
  const meta = Object.assign({}, s);
  delete meta.atoms; delete meta.bonds; delete meta.frags;
  return { structure: finishStructure(atoms, meta), added };
}

/** Bonds, fragments (connected pieces) and their formulas. */
export function finishStructure(atoms, meta) {
  const tol = meta.tol ?? 0.45;
  const bonds = [];
  const g = grid(atoms.map(a => a.pos), Math.max(maxCutoff(atoms, tol), 1));
  atoms.forEach((a, i) => {
    g.near(a.pos, j => {
      if (j <= i) return;
      const d = dist(a.pos, atoms[j].pos);
      if (canBond(a, atoms[j], d, tol)) bonds.push([i, j]);
    });
  });
  return Object.assign({ atoms, bonds, frags: fragmentsOf(atoms, bonds) }, meta);
}

/** Connected pieces (molecules, ions) of the bond graph, largest first; sets atom.frag. */
export function fragmentsOf(atoms, bonds) {
  const parent = atoms.map((_, i) => i);
  const find = i => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
  bonds.forEach(([i, j]) => { const a = find(i), b = find(j); if (a !== b) parent[a] = b; });
  const groups = new Map();
  atoms.forEach((_, i) => { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(i); });
  const frags = [...groups.values()].sort((x, y) => y.length - x.length).map(list => ({ atoms: list, formula: formula(list.map(i => atoms[i].el)) }));
  frags.forEach((f, k) => f.atoms.forEach(i => { atoms[i].frag = k; }));
  return frags;
}

/**
 * Crystal packing: every molecule of the structure under every symmetry operation, moved by whole cells so that
 * its centre lies in the unit cell (n = 1) or in a block of n x n x n cells. Returns a new structure, or null for
 * a structure without cell and symmetry. Stops at maxAtoms (structure.truncated is then true).
 */
export function packStructure(s, n = 1, maxAtoms = 6000) {
  if (!s.cell || !s.ops || !s.ops.length) return null;
  const { A, Ainv } = s.cell;
  const mols = s.frags.map(f => f.atoms.map(i => s.atoms[i]).filter(a => a.frac));
  const out = [], centres = [];
  let truncated = false;
  for (const op of s.ops) {
    const isIdentity = op.W.join() === '1,0,0,0,1,0,0,0,1' && op.w.every(v => Math.abs(v) < 1e-9);
    const Rc = M3.mul(M3.mul(A, op.W), Ainv);
    for (const mol of mols) {
      if (!mol.length) continue;
      const fr = mol.map(a => M3.vec(op.W, a.frac).map((v, k) => v + op.w[k]));
      const c = [0, 1, 2].map(k => fr.reduce((t, f) => t + f[k], 0) / fr.length);
      const base = c.map(v => -Math.floor(v + 1e-6));
      for (let tx = 0; tx < n; tx++) for (let ty = 0; ty < n; ty++) for (let tz = 0; tz < n; tz++) {
        const sh = [base[0] + tx, base[1] + ty, base[2] + tz];
        const centre = M3.vec(A, [c[0] + sh[0], c[1] + sh[1], c[2] + sh[2]]);
        if (centres.some(q => q.n === mol.length && dist(q.p, centre) < 0.3)) continue;
        if (out.length + mol.length > maxAtoms) { truncated = true; continue; }
        centres.push({ p: centre, n: mol.length });
        const same = isIdentity && sh.every(v => v === 0);
        mol.forEach((a, k) => {
          const f = [fr[k][0] + sh[0], fr[k][1] + sh[1], fr[k][2] + sh[2]];
          out.push(Object.assign({}, a, {
            frac: f, pos: M3.vec(A, f), sym: same ? a.sym : true,
            U: a.U ? M3.mul(M3.mul(Rc, a.U), M3.T(Rc)) : null,
          }));
        });
      }
    }
  }
  const meta = Object.assign({}, s, { packed: n, truncated });
  delete meta.atoms; delete meta.bonds; delete meta.frags;
  return finishStructure(out, meta);
}

const DONORS = new Set(['N', 'O', 'F']);
const ACCEPTORS = new Set(['N', 'O', 'F', 'Cl', 'Br', 'I', 'S']);
const vdwOf = el => (ELEMENTS[el] || ELEMENTS.X).vdw;
function neighbourLists(s) {
  const nb = s.atoms.map(() => []);
  s.bonds.forEach(([i, j]) => { nb[i].push(j); nb[j].push(i); });
  return nb;
}

/**
 * Hydrogen bonds D-H...A: H bonded to N, O or F; acceptor N, O, F, S or a halogen; H...A shorter than the sum of
 * the van der Waals radii and D-H...A at least minAngle degrees. Returns [{ d, h, a, dist, angle }] (atom indices).
 */
export function hydrogenBonds(s, minAngle = 120, visibleOnly = null) {
  const nb = neighbourLists(s);
  const g = grid(s.atoms.map(a => a.pos), vdwOf('H') + Math.max(...[...ACCEPTORS].map(vdwOf)));
  const out = [];
  s.atoms.forEach((h, hi) => {
    if (h.el !== 'H' || (visibleOnly && !visibleOnly(hi))) return;
    const di = nb[hi].find(j => DONORS.has(s.atoms[j].el));
    if (di === undefined) return;
    g.near(h.pos, ai => {
      const a = s.atoms[ai];
      if (ai === di || !ACCEPTORS.has(a.el) || nb[hi].includes(ai) || (visibleOnly && !visibleOnly(ai))) return;
      if (a.dg && h.dg && a.dg !== h.dg) return; // different disorder parts
      const d = dist(h.pos, a.pos);
      if (d > vdwOf('H') + vdwOf(a.el) || d < 1.2) return;
      const ang = angle(s.atoms[di].pos, h.pos, a.pos);
      if (ang < minAngle) return;
      out.push({ d: di, h: hi, a: ai, dist: d, angle: ang, da: dist(s.atoms[di].pos, a.pos) });
    });
  });
  return out;
}

/** Contacts of the given atoms shorter than the sum of the van der Waals radii plus extra, excluding atoms bonded to them or to a common neighbour. */
export function closeContacts(s, indices, extra = 0, visibleOnly = null) {
  const nb = neighbourLists(s);
  const reach = 2 * Math.max(...s.atoms.map(a => vdwOf(a.el))) + Math.max(0, extra);
  const g = grid(s.atoms.map(a => a.pos), reach);
  const out = [], seen = new Set();
  for (const i of indices) {
    const a = s.atoms[i];
    const near13 = new Set([i, ...nb[i], ...nb[i].flatMap(j => nb[j])]);
    g.near(a.pos, j => {
      if (near13.has(j) || (visibleOnly && !visibleOnly(j))) return;
      const b = s.atoms[j];
      const d = dist(a.pos, b.pos);
      if (d > vdwOf(a.el) + vdwOf(b.el) + extra || d < 0.5) return;
      const key = i < j ? i + '-' + j : j + '-' + i;
      if (seen.has(key)) return;
      seen.add(key);
      out.push({ i, j, dist: d, sum: vdwOf(a.el) + vdwOf(b.el) });
    });
  }
  return out.sort((x, y) => (x.dist - x.sum) - (y.dist - y.sum));
}

/** Least-squares plane through points: { centroid, normal, rms, max } (deviations in Å). */
export function fitPlane(points) {
  const n = points.length;
  const c = [0, 1, 2].map(k => points.reduce((t, p) => t + p[k], 0) / n);
  const S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  points.forEach(p => { const d = sub(p, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i * 3 + j] += d[i] * d[j]; });
  const e = eigSym(S);
  const k = [0, 1, 2].reduce((m, x) => (e.values[x] < e.values[m] ? x : m), 0);
  const normal = e.vectors[k];
  const devs = points.map(p => dot(sub(p, c), normal));
  return { centroid: c, normal, rms: Math.sqrt(devs.reduce((t, d) => t + d * d, 0) / n), max: Math.max(...devs.map(Math.abs)), devs };
}
/** Angle between two planes (0-90 degrees). */
export function planeAngle(p, q) { return Math.acos(Math.min(1, Math.abs(dot(p.normal, q.normal)))) * 180 / Math.PI; }

/**
 * Coordination geometry of atom i from the bond list: neighbours with distances, every L-M-L angle and the
 * shape indices tau4 and tau4' (four-coordinate: 0 square planar, 1 tetrahedral) or tau5 (five-coordinate:
 * 0 square pyramidal, 1 trigonal bipyramidal).
 */
export function coordination(s, i) {
  const nb = neighbourLists(s)[i].slice().sort((x, y) => dist(s.atoms[i].pos, s.atoms[x].pos) - dist(s.atoms[i].pos, s.atoms[y].pos));
  const p = s.atoms[i].pos;
  const bonds = nb.map(j => ({ j, dist: dist(p, s.atoms[j].pos) }));
  const angles = [];
  for (let x = 0; x < nb.length; x++) for (let y = x + 1; y < nb.length; y++) angles.push({ j: nb[x], k: nb[y], angle: angle(s.atoms[nb[x]].pos, p, s.atoms[nb[y]].pos) });
  const big = angles.map(a => a.angle).sort((x, y) => y - x);
  const out = { atom: i, bonds, angles, cn: nb.length };
  if (nb.length === 4) {
    const [b, a] = big; // the two largest angles, b >= a
    const t = Math.acos(-1 / 3) * 180 / Math.PI; // tetrahedral angle, 109.47
    out.tau4 = (360 - (a + b)) / (360 - 2 * t);
    out.tau4p = (b - a) / (360 - t) + (180 - b) / (180 - t);
  } else if (nb.length === 5) {
    out.tau5 = (big[0] - big[1]) / 60;
  }
  return out;
}


/** Hill formula: C, then H, then the rest alphabetically (alphabetical throughout if there is no carbon). */
export function formula(els) {
  const count = {};
  els.forEach(e => { count[e] = (count[e] || 0) + 1; });
  const keys = Object.keys(count).sort();
  const order = count.C ? ['C', 'H'].filter(k => count[k]).concat(keys.filter(k => k !== 'C' && k !== 'H')) : keys;
  return order.map(k => k + (count[k] > 1 ? count[k] : '')).join('');
}

// ---- XYZ (first frame)
export function readXyz(text, options = {}) {
  const lines = text.replace(/^﻿/, '').split(/\r\n|\r|\n/);
  const n = parseInt(lines[0], 10);
  const atoms = [];
  const counts = {};
  const start = Number.isFinite(n) ? 2 : 0;
  const end = Number.isFinite(n) ? Math.min(lines.length, 2 + n) : lines.length;
  for (let i = start; i < end; i++) {
    const t = lines[i].trim().split(/\s+/);
    if (t.length < 4) continue;
    const pos = [parseFloat(t[1]), parseFloat(t[2]), parseFloat(t[3])];
    if (!pos.every(Number.isFinite)) continue;
    const el = elementOf(t[0]);
    counts[el] = (counts[el] || 0) + 1;
    atoms.push({ el, label: el + counts[el], pos, U: null, uiso: null, sym: false, dg: '' });
  }
  if (!atoms.length) throw new Error('no atoms found (expected lines of: element x y z)');
  return finishStructure(atoms, { kind: 'xyz', title: Number.isFinite(n) ? (lines[1] || '').trim() : '', cell: null, tol: options.tol ?? 0.45 });
}

// ---- Gaussian / ORCA cube
/** Returns { title, origin, axes: [v1, v2, v3] (Å per step), n: [n1, n2, n3], data: Float32Array (k fastest), atoms, min, max }. */
export function readCube(text) {
  let pos = 0;
  const nextLine = () => {
    const e = text.indexOf('\n', pos);
    const line = e < 0 ? text.slice(pos) : text.slice(pos, e);
    pos = e < 0 ? text.length : e + 1;
    return line;
  };
  const title = [nextLine().trim(), nextLine().trim()].filter(Boolean).join(' · ');
  const h = nextLine().trim().split(/\s+/).map(Number);
  let natoms = h[0];
  const withIds = natoms < 0;
  natoms = Math.abs(natoms);
  let nval = h.length > 4 && Number.isFinite(h[4]) ? h[4] : 1;
  const axes = [], n = [];
  let bohr = true;
  for (let k = 0; k < 3; k++) {
    const t = nextLine().trim().split(/\s+/).map(Number);
    if (t[0] < 0) bohr = false;
    n.push(Math.abs(t[0]));
    axes.push([t[1], t[2], t[3]]);
  }
  if (!n.every(v => Number.isFinite(v) && v > 1)) throw new Error('this does not look like a cube file');
  const f = bohr ? BOHR : 1;
  const origin = [h[1] * f, h[2] * f, h[3] * f];
  axes.forEach(v => { v[0] *= f; v[1] *= f; v[2] *= f; });
  const atoms = [];
  const counts = {};
  for (let i = 0; i < natoms; i++) {
    const t = nextLine().trim().split(/\s+/).map(Number);
    const el = SYMBOLS[Math.round(t[0]) - 1] || 'X';
    counts[el] = (counts[el] || 0) + 1;
    atoms.push({ el, label: el + counts[el], pos: [t[2] * f, t[3] * f, t[4] * f], U: null, uiso: null, sym: false, dg: '' });
  }
  if (withIds) { // a line with the number of orbitals and their numbers
    const t = nextLine().trim().split(/\s+/).map(Number);
    nval = t[0] || 1;
  }
  const total = n[0] * n[1] * n[2];
  const data = new Float32Array(total);
  let count = 0, raw = 0, min = Infinity, max = -Infinity;
  const re = /[-+0-9.eEdD]+/g;
  const rest = text.slice(pos);
  let m;
  while ((m = re.exec(rest)) && count < total) {
    if (raw++ % nval !== 0) continue; // several orbitals: keep the first
    const v = parseFloat(m[0].replace(/[dD]/, 'e'));
    data[count++] = v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (count < total) throw new Error('the cube file is incomplete (' + count + ' of ' + total + ' values)');
  return { title, origin, axes, n, data, atoms, min, max };
}

/** Do the cube's atoms sit on the structure's atoms (same frame)? */
export function cubeMatchesStructure(cube, structure) {
  if (!structure || !cube.atoms.length) return false;
  const pts = structure.atoms.filter(a => !a.sym).map(a => a.pos);
  let matched = 0;
  for (const a of cube.atoms) if (pts.some(p => dist(p, a.pos) < 0.1)) matched++;
  return matched >= Math.min(cube.atoms.length, pts.length) * 0.9;
}

// ---- Geometry measurements
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]);
export function distance(p, q) { return dist(p, q); }
export function angle(p, q, r) { // at q
  const u = sub(p, q), v = sub(r, q);
  return Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (norm(u) * norm(v))))) * 180 / Math.PI;
}
export function torsion(p, q, r, s) {
  const b1 = sub(q, p), b2 = sub(r, q), b3 = sub(s, r);
  const n1 = cross(b1, b2), n2 = cross(b2, b3);
  return Math.atan2(norm(b2) * dot(b1, n2), dot(n1, n2)) * 180 / Math.PI;
}

/**
 * Isosurface by marching tetrahedra: triangles where the value (times sign) equals level,
 * with normals pointing away from the inside (value > level). Returns { positions, normals } (Float32Array).
 */
export function isosurface(cube, level, sign = 1) {
  const [n1, n2, n3] = cube.n;
  const d = cube.data;
  const [v1, v2, v3] = cube.axes;
  const o = cube.origin;
  const V = [v1[0], v2[0], v3[0], v1[1], v2[1], v3[1], v1[2], v2[2], v3[2]];
  const VinvT = M3.T(M3.inv(V));
  const at = (i, j, k) => sign * d[(i * n2 + j) * n3 + k];
  const grad = (i, j, k) => {
    const i0 = Math.max(i - 1, 0), i1 = Math.min(i + 1, n1 - 1);
    const j0 = Math.max(j - 1, 0), j1 = Math.min(j + 1, n2 - 1);
    const k0 = Math.max(k - 1, 0), k1 = Math.min(k + 1, n3 - 1);
    const g = [(at(i1, j, k) - at(i0, j, k)) / (i1 - i0), (at(i, j1, k) - at(i, j0, k)) / (j1 - j0), (at(i, j, k1) - at(i, j, k0)) / (k1 - k0)];
    return M3.vec(VinvT, g);
  };
  const C = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  const TETS = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]];
  const pos = [], nrm = [];
  const cv = new Float64Array(8);
  const ci = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const vert = (a, b) => {
    const va = cv[a], vb = cv[b];
    const t = va === vb ? 0.5 : (level - va) / (vb - va);
    const pa = ci[a], pb = ci[b];
    const ix = pa[0] + t * (pb[0] - pa[0]), iy = pa[1] + t * (pb[1] - pa[1]), iz = pa[2] + t * (pb[2] - pa[2]);
    const ga = grad(pa[0], pa[1], pa[2]), gb = grad(pb[0], pb[1], pb[2]);
    const g = [ga[0] + t * (gb[0] - ga[0]), ga[1] + t * (gb[1] - ga[1]), ga[2] + t * (gb[2] - ga[2])];
    const gl = Math.hypot(g[0], g[1], g[2]) || 1;
    return {
      p: [o[0] + ix * v1[0] + iy * v2[0] + iz * v3[0], o[1] + ix * v1[1] + iy * v2[1] + iz * v3[1], o[2] + ix * v1[2] + iy * v2[2] + iz * v3[2]],
      n: [-g[0] / gl, -g[1] / gl, -g[2] / gl], // outward = toward lower values
    };
  };
  const tri = (a, b, c) => {
    const e1 = sub(b.p, a.p), e2 = sub(c.p, a.p);
    const f = cross(e1, e2);
    const sum = [a.n[0] + b.n[0] + c.n[0], a.n[1] + b.n[1] + c.n[1], a.n[2] + b.n[2] + c.n[2]];
    if (dot(f, sum) < 0) { const tmp = b; b = c; c = tmp; } // consistent winding: front faces outward
    for (const v of [a, b, c]) { pos.push(v.p[0], v.p[1], v.p[2]); nrm.push(v.n[0], v.n[1], v.n[2]); }
  };
  for (let i = 0; i < n1 - 1; i++) for (let j = 0; j < n2 - 1; j++) for (let k = 0; k < n3 - 1; k++) {
    let above = 0;
    for (let c = 0; c < 8; c++) {
      const ii = i + C[c][0], jj = j + C[c][1], kk = k + C[c][2];
      cv[c] = at(ii, jj, kk);
      ci[c][0] = ii; ci[c][1] = jj; ci[c][2] = kk;
      if (cv[c] > level) above++;
    }
    if (above === 0 || above === 8) continue;
    for (const tet of TETS) {
      const inside = [], outside = [];
      for (const c of tet) (cv[c] > level ? inside : outside).push(c);
      if (inside.length === 0 || inside.length === 4) continue;
      if (inside.length === 1 || inside.length === 3) {
        const lone = inside.length === 1 ? inside[0] : outside[0];
        const others = inside.length === 1 ? outside : inside;
        tri(vert(lone, others[0]), vert(lone, others[1]), vert(lone, others[2]));
      } else {
        const [a, b] = inside, [c, e] = outside;
        const p0 = vert(a, c), p1 = vert(a, e), p2 = vert(b, e), p3 = vert(b, c);
        tri(p0, p1, p2);
        tri(p0, p2, p3);
      }
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm) };
}
