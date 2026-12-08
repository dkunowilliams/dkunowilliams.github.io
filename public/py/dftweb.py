"""dftweb - the Python side of the DFT input builder and output viewer (public/js/dftview.js).

It runs inside Pyodide in a web worker (public/js/dftview-worker.js). The page sends one JSON string per command and
gets one JSON string back. Everything chemical happens here:

  read      {name, text}                          read a Gaussian or ORCA output, a formatted checkpoint (.fchk) or a
                                                  Molden file: geometries, energies, optimization steps, frequencies,
                                                  IR and Raman intensities, normal modes, thermochemistry, excited
                                                  states, orbital energies, charges, dipole moment
  orbital   {file, spin, index, spacing}          one molecular orbital (or the density) on a grid, as a cube
  spectrum  {file, kind, ...}                     broadened IR, Raman, UV-Vis or ECD spectrum, with the sticks
  input     {atoms, options}                      a Gaussian (.gjf) or ORCA (.inp) input file
  attach    {atoms, bonds, at, element}           builder: a new atom bonded to atom `at` (or placed free)
  fragment  {atoms, bonds, at, name}              builder: a ligand or group from the library, bonded to atom `at`
  addh      {atoms, bonds}                        builder: hydrogens on atoms with open valences
  clean     {atoms, bonds, fixed}                 builder: a quick force-field clean-up of the geometry
  setgeom   {atoms, bonds, sel, value}            builder: set a bond length, angle or dihedral (moves one side)
  smiles    {smiles}                              builder: a 3D structure from SMILES (own parser and force field)
  bonds     {atoms}                               bonds from covalent radii
  displace  {file, mode, step, amount}            the geometry pushed along a normal mode (past an imaginary one)

Atoms travel as [[element, x, y, z], ...] in Angstrom; bonds as [[i, j], ...] (0-based).
"""
import base64
import json
import math
import re

import numpy as np

# ---------------------------------------------------------------- elements
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
           "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt "
           "Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()
# covalent radii in Angstrom (Cordero et al. 2008; C sp3)
COV = [0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03,
       1.76, 1.70, 1.60, 1.53, 1.39, 1.50, 1.42, 1.38, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95,
       1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07,
       2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44,
       1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96]
# atomic masses (most abundant isotope's element average), for the displacement amplitudes
MASS = [1.008, 4.003, 6.94, 9.012, 10.81, 12.011, 14.007, 15.999, 18.998, 20.18, 22.99, 24.305, 26.982, 28.085, 30.974,
        32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546,
        65.38, 69.723, 72.63, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 98.0, 101.07,
        102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.6, 126.9, 131.29, 132.91, 137.33, 138.91, 140.12,
        140.91, 144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.5, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49,
        180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 209.0, 210.0, 222.0,
        223.0, 226.0, 227.0, 232.04, 231.04, 238.03]
BOHR = 0.529177210903            # Angstrom
HARTREE_EV = 27.211386245988
EV_CM = 8065.543937
EV_NM = 1239.84198
METALS = set(SYMBOLS[2:4] + SYMBOLS[10:13] + SYMBOLS[18:31] + SYMBOLS[36:50] + SYMBOLS[54:84] + SYMBOLS[86:])
# usual valence of main-group elements (number of bonds when neutral), for adding hydrogens
VALENCE = {"H": 1, "B": 3, "C": 4, "N": 3, "O": 2, "F": 1, "Si": 4, "P": 3, "S": 2, "Cl": 1, "Ge": 4, "As": 3, "Se": 2,
           "Br": 1, "Sn": 4, "Sb": 3, "Te": 2, "I": 1}


def _z(sym):
    s = str(sym).strip()
    if s.isdigit():
        return int(s)
    s = s[:1].upper() + s[1:2].lower()
    if s in SYMBOLS:
        return SYMBOLS.index(s) + 1
    if s[:1] in SYMBOLS:
        return SYMBOLS.index(s[:1]) + 1
    raise ValueError(f"unknown element {sym!r}")


def _sym(z):
    return SYMBOLS[int(z) - 1] if 1 <= int(z) <= len(SYMBOLS) else "X"


def _cov(el):
    z = _z(el)
    return COV[z - 1] if z <= len(COV) else 1.5


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def handle(cmd, payload):
    try:
        p = json.loads(payload) if payload else {}
        fn = COMMANDS.get(cmd)
        if fn is None:
            raise ValueError("unknown command " + str(cmd))
        return json.dumps(_jsonable({"ok": True, "result": fn(p)}))
    except Exception as error:  # the page shows the message
        text = str(error) or error.__class__.__name__
        return json.dumps({"ok": False, "error": text})


def _floats(text):
    return [float(v) for v in re.findall(r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?|[-+]?\d+(?:[EeDd][-+]?\d+)?", text.replace("D", "E"))]


def bonds_of(els, xyz, tol=0.45):
    """Bonds where two atoms are closer than the sum of their covalent radii plus tol (H-H only below 1.0 A)."""
    xyz = np.asarray(xyz, float)
    n = len(els)
    if n < 2:
        return []
    r = np.array([_cov(e) for e in els])
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    lim = r[:, None] + r[None, :] + tol
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] < lim[i, j] and d[i, j] > 0.4:
                if els[i] == "H" and els[j] == "H" and d[i, j] > 1.0:
                    continue
                out.append([i, j])
    return out


# ---------------------------------------------------------------- reading outputs
_FILES = {}    # name -> parsed result (with the orbital data kept here, not sent to the page)


def _empty(program, name):
    return {"name": name, "program": program, "version": "", "title": "", "route": "", "charge": None, "mult": None,
            "elements": [], "steps": [], "energies": [], "opt": None, "freq": None, "thermo": None, "td": None,
            "mos": None, "charges": {}, "dipole": None, "warnings": [], "terminated": None, "orbitals": False,
            "input": ""}


def _gaussian(text, name):
    out = _empty("Gaussian", name)
    lines = text.splitlines()
    m = re.search(r"Gaussian (\d+):\s+(\S+)", text)
    if m:
        out["version"] = f"{m.group(1)} {m.group(2).rstrip(',')}"
    # route: the lines after ' #' up to the dashes
    for i, line in enumerate(lines):
        if line.startswith(" #"):
            route = []
            for l2 in lines[i:i + 8]:
                if l2.startswith(" ---"):
                    break
                route.append(l2.strip())
            out["route"] = " ".join(route)
            break
    m = re.search(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", text)
    if m:
        out["charge"], out["mult"] = int(m.group(1)), int(m.group(2))
    # geometries: the standard orientation when there is one, else the input orientation; each with the next energy
    std = "Standard orientation:" in text
    head = "Standard orientation:" if std else "Input orientation:"
    geoms, energies, convs = [], [], []
    i = 0
    n = len(lines)
    cur_conv = None
    while i < n:
        line = lines[i]
        if head in line:
            j = i + 5
            els, xyz = [], []
            while j < n and not lines[j].startswith(" ---"):
                f = lines[j].split()
                if len(f) >= 6:
                    els.append(_sym(int(f[1])) if int(f[1]) > 0 else "X")
                    xyz.append([float(f[3]), float(f[4]), float(f[5])])
                j += 1
            if any(e == "X" for e in els):   # dummy atoms
                keep = [k for k, e in enumerate(els) if e != "X"]
                els, xyz = [els[k] for k in keep], [xyz[k] for k in keep]
            geoms.append({"elements": els, "xyz": xyz, "energy": None, "conv": None})
            i = j
            continue
        if line.startswith(" SCF Done:"):
            mm = re.search(r"=\s*(-?\d+\.\d+)", line)
            if mm and geoms:
                geoms[-1]["energy"] = float(mm.group(1))
        elif "Item               Value     Threshold  Converged?" in line:
            conv = []
            for l2 in lines[i + 1:i + 5]:
                mm = re.match(r"\s*(Maximum Force|RMS\s+Force|Maximum Displacement|RMS\s+Displacement)\s+(\S+)\s+(\S+)\s+(\S+)", l2)
                if mm:
                    try:
                        conv.append({"item": re.sub(r"\s+", " ", mm.group(1)), "value": float(mm.group(2)),
                                     "threshold": float(mm.group(3)), "ok": mm.group(4) == "YES"})
                    except ValueError:
                        pass
            if geoms:
                geoms[-1]["conv"] = conv
        i += 1
    # the geometry printed again after convergence (no SCF of its own) repeats the last step
    while len(geoms) > 1 and geoms[-1]["energy"] is None and np.allclose(geoms[-1]["xyz"], geoms[-2]["xyz"], atol=1e-5):
        geoms.pop()
    out["steps"] = geoms
    if geoms:
        out["elements"] = geoms[-1]["elements"]
    if "Optimization completed" in text or "Stationary point found" in text:
        out["opt"] = {"converged": True}
    elif re.search(r"\bopt\b", out["route"], re.I):
        out["opt"] = {"converged": False}
        out["warnings"].append("The optimization did not converge (no 'Stationary point found').")
    out["terminated"] = "Normal termination" in text[-3000:] if text else None
    if not out["terminated"]:
        out["warnings"].append("No 'Normal termination' at the end of the file: the job stopped early or is still running.")
    # frequencies (standard format; the last set in the file)
    blocks = [k for k, l in enumerate(lines) if l.startswith(" Frequencies --")]
    if blocks:
        # the last freq job's blocks: those after the last 'Harmonic frequencies' header
        hdr = max((k for k, l in enumerate(lines) if "Harmonic frequencies (cm**-1)" in l), default=0)
        blocks = [k for k in blocks if k > hdr]
        freqs, irs, ramans, syms, modes, rmass = [], [], [], [], [], []
        natom = len(out["elements"])
        for k in blocks:
            fs = _floats(lines[k].split("--")[1])
            nf = len(fs)
            freqs += fs
            sy = lines[k - 1].split()
            syms += sy if len(sy) == nf else [""] * nf
            j = k + 1
            ir = ra = rm = None
            while j < n and not lines[j].lstrip().startswith("Atom"):
                l2 = lines[j]
                if l2.startswith(" IR Inten"):
                    ir = _floats(l2.split("--")[1])
                elif l2.startswith(" Raman Activ"):
                    ra = _floats(l2.split("--")[1])
                elif l2.startswith(" Red. masses"):
                    rm = _floats(l2.split("--")[1])
                j += 1
            irs += ir or [0.0] * nf
            ramans += ra or [None] * nf
            rmass += rm or [None] * nf
            disp = np.zeros((nf, natom, 3))
            for a in range(natom):
                f = lines[j + 1 + a].split()
                vals = [float(v) for v in f[2:2 + 3 * nf]]
                for q in range(nf):
                    disp[q, a] = vals[3 * q:3 * q + 3]
            modes += disp.tolist()
        # high-precision modes (Freq=HPModes) when printed: 5 decimals instead of 2
        hp = [k for k, l in enumerate(lines) if l.startswith("       Frequencies ---")]
        if hp and natom:
            hpm = []
            for k in hp:
                nf = len(_floats(lines[k].split("---")[1]))
                j = k
                while j < n and "Coord Atom Element:" not in lines[j]:
                    j += 1
                blk = np.zeros((nf, natom, 3))
                for r in range(3 * natom):
                    f = lines[j + 1 + r].split()
                    c, a = int(f[0]) - 1, int(f[1]) - 1
                    blk[:, a, c] = [float(v) for v in f[3:3 + nf]]
                hpm += blk.tolist()
            if len(hpm) == len(modes):
                modes = hpm
        out["freq"] = {"freqs": freqs, "ir": irs, "raman": ramans if any(r is not None for r in ramans) else None,
                       "syms": syms, "modes": modes, "redmass": rmass}
    # thermochemistry
    th = {}
    for key, pat in (("zpe", r"Zero-point correction=\s+(-?\d+\.\d+)"),
                     ("H", r"Sum of electronic and thermal Enthalpies=\s+(-?\d+\.\d+)"),
                     ("G", r"Sum of electronic and thermal Free Energies=\s+(-?\d+\.\d+)"),
                     ("E0zpe", r"Sum of electronic and zero-point Energies=\s+(-?\d+\.\d+)"),
                     ("T", r"Temperature\s+(\d+\.\d+)\s+Kelvin")):
        mm = re.findall(pat, text)
        if mm:
            th[key] = float(mm[-1])
    out["thermo"] = th or None
    # excited states
    states = []
    for k, line in enumerate(lines):
        mm = re.match(r"\s*Excited State\s+(\d+):\s+(\S+)\s+(-?\d+\.\d+) eV\s+(-?\d+\.\d+) nm\s+f=(-?\d+\.\d+)(?:\s+<S\*\*2>=(-?\d+\.\d+))?", line)
        if not mm:
            continue
        label = mm.group(2)
        mult = {"Singlet": 1, "Doublet": 2, "Triplet": 3, "Quartet": 4, "Quintet": 5}.get(label.split("-")[0], None)
        st = {"n": int(mm.group(1)), "eV": float(mm.group(3)), "nm": float(mm.group(4)), "f": float(mm.group(5)),
              "s2": float(mm.group(6)) if mm.group(6) else None, "sym": label.split("-", 1)[1] if "-" in label else label,
              "mult": mult, "R": None, "transitions": []}
        j = k + 1
        while j < n:
            m2 = re.match(r"\s*(\d+)([AB]?)\s*(->|<-)\s*(\d+)([AB]?)\s+(-?\d+\.\d+)", lines[j])
            if not m2:
                break
            if m2.group(3) == "->":
                spin = "b" if m2.group(2) == "B" else "a"
                st["transitions"].append({"from": int(m2.group(1)), "to": int(m2.group(4)), "spin": spin,
                                          "coef": float(m2.group(6)),
                                          "weight": 2 * float(m2.group(6)) ** 2 if not m2.group(2) else float(m2.group(6)) ** 2})
            j += 1
        st["transitions"].sort(key=lambda t: -t["weight"])
        states.append(st)
    if states:
        # keep the last TD block (an Opt+TD job prints one per step)
        last = max(k for k, s in enumerate(states) if s["n"] == 1)
        states = states[last:]
        # rotatory strengths: R(length), else R(velocity)
        for tag in ("R(length)", "R(velocity)"):
            idx = [k for k, l in enumerate(lines) if "Rotatory Strengths" in l and tag in lines[k + 1]]
            if idx:
                k = idx[-1] + 2
                col = 4
                while k < n:
                    f = lines[k].split()
                    if not f or not f[0].isdigit():
                        break
                    s = int(f[0])
                    if s - 1 < len(states):
                        states[s - 1]["R"] = float(f[col])
                    k += 1
                break
        out["td"] = {"states": states}
    # orbital energies (the last population analysis)
    occ_a, vir_a, occ_b, vir_b = [], [], [], []
    starts = [k for k, l in enumerate(lines) if "Population analysis using the SCF" in l]
    if starts:
        for line in lines[starts[-1]:]:
            if line.startswith(" Alpha  occ. eigenvalues"):
                occ_a += _floats(line.split("--")[1])
            elif line.startswith(" Alpha virt. eigenvalues"):
                vir_a += _floats(line.split("--")[1])
            elif line.startswith(" Beta  occ. eigenvalues"):
                occ_b += _floats(line.split("--")[1])
            elif line.startswith(" Beta virt. eigenvalues"):
                vir_b += _floats(line.split("--")[1])
            elif occ_a and not line.startswith(" Alpha") and not line.startswith(" Beta") and "eigenvalues" not in line:
                if vir_a or occ_b:
                    if not line.startswith(" Beta") and (vir_b or not occ_b):
                        break
    if occ_a:
        out["mos"] = {"alpha": [e * HARTREE_EV for e in occ_a + vir_a], "nocc_a": len(occ_a),
                      "beta": [e * HARTREE_EV for e in occ_b + vir_b] if occ_b else None, "nocc_b": len(occ_b) if occ_b else None}
    # charges and spin densities (the last of each)
    natom = len(out["elements"])
    for key, pat in (("Mulliken", r" Mulliken charges(?: and spin densities)?:"),
                     ("Hirshfeld", r" Hirshfeld charges, spin densities, dipoles, and CM5 charges"),
                     ("APT", r" APT charges:")):
        idx = [k for k, l in enumerate(lines) if re.match(pat, l)]
        if not idx or not natom:
            continue
        k = idx[-1] + 2
        ch, sp = [], []
        for l2 in lines[k:k + natom]:
            f = l2.split()
            if len(f) < 3:
                break
            ch.append(float(f[2]))
            if key in ("Mulliken", "Hirshfeld") and len(f) >= 4:
                sp.append(float(f[3]))
        if len(ch) == natom:
            out["charges"][key] = ch
            if key == "Mulliken" and len(sp) == natom and "spin densities" in lines[idx[-1]]:
                out["charges"]["Mulliken spin"] = sp
            if key == "Hirshfeld" and len(sp) == natom:
                out["charges"]["Hirshfeld spin"] = sp
    idx = [k for k, l in enumerate(lines) if "Summary of Natural Population Analysis" in l]
    if idx and natom:
        ch = []
        for l2 in lines[idx[-1] + 6:idx[-1] + 6 + natom]:
            f = l2.split()
            if len(f) >= 3:
                ch.append(float(f[2]))
        if len(ch) == natom:
            out["charges"]["NBO (natural)"] = ch
    mm = re.findall(r"Dipole moment \(field-independent basis, Debye\):\s*\n\s*X=\s*(-?\d+\.\d+)\s+Y=\s*(-?\d+\.\d+)\s+Z=\s*(-?\d+\.\d+)\s+Tot=\s*(-?\d+\.\d+)", text)
    if mm:
        x, y, z, t = (float(v) for v in mm[-1])
        out["dipole"] = {"vector": [x, y, z], "total": t}
    out["energies"] = [s["energy"] for s in geoms if s["energy"] is not None]
    if out["mult"] and out["mult"] > 1:
        s2 = re.findall(r"<S\*\*2>=\s*(\d+\.\d+)", text.split("Excited State")[0]) if "Excited State" in text else re.findall(r"S\*\*2\s*=\s*(\d+\.\d+)", text)
        if s2:
            s = (out["mult"] - 1) / 2
            out["s2"] = {"value": float(s2[-1]), "ideal": s * (s + 1)}
            if float(s2[-1]) - s * (s + 1) > 0.1:
                out["warnings"].append(f"Spin contamination: <S**2> = {float(s2[-1]):.3f}, {s * (s + 1):.3f} expected.")
    return out


def _orca(text, name):
    out = _empty("ORCA", name)
    lines = text.splitlines()
    n = len(lines)
    m = re.search(r"Program Version\s+(\S+)", text)
    if m:
        out["version"] = m.group(1)
    inp = [re.sub(r"^\|\s*\d+>\s?", "", l) for l in lines if re.match(r"^\|\s*\d+>", l)]
    out["input"] = "\n".join(inp)
    out["route"] = " ".join(l.strip() for l in inp if l.strip().startswith("!"))
    m = re.search(r"Total Charge\s+Charge\s+\.\.\.\.\s+(-?\d+)", text)
    if m:
        out["charge"] = int(m.group(1))
    m = re.search(r"Multiplicity\s+Mult\s+\.\.\.\.\s+(\d+)", text)
    if m:
        out["mult"] = int(m.group(1))
    geoms = []
    k = 0
    while k < n:
        line = lines[k]
        if line.startswith("CARTESIAN COORDINATES (ANGSTROEM)"):
            j = k + 2
            els, xyz = [], []
            while j < n and lines[j].strip():
                f = lines[j].split()
                if len(f) == 4:
                    el = re.sub(r"[^A-Za-z]", "", f[0])
                    if el.upper() == "DA" or el == "-":
                        j += 1
                        continue
                    els.append(el[:1].upper() + el[1:].lower())
                    xyz.append([float(f[1]), float(f[2]), float(f[3])])
                j += 1
            # the same geometry printed again (e.g. before properties) is not a new step
            if not geoms or geoms[-1]["energy"] is not None or geoms[-1]["xyz"] != xyz:
                if geoms and geoms[-1]["xyz"] == xyz:
                    pass
                else:
                    geoms.append({"elements": els, "xyz": xyz, "energy": None, "conv": None})
            k = j
            continue
        if line.startswith("FINAL SINGLE POINT ENERGY"):
            v = _floats(line)
            if v and geoms:
                geoms[-1]["energy"] = v[-1]
        elif "|Geometry convergence|" in line:
            conv = []
            for l2 in lines[k + 3:k + 9]:
                mm = re.match(r"\s*(Energy change|RMS gradient|MAX gradient|RMS step|MAX step)\s+(\S+)\s+(\S+)\s+(YES|NO)", l2)
                if mm:
                    conv.append({"item": mm.group(1), "value": abs(float(mm.group(2))), "threshold": float(mm.group(3)),
                                 "ok": mm.group(4) == "YES"})
            if geoms:
                geoms[-1]["conv"] = conv
        k += 1
    # a final geometry printed after convergence repeats the last step: drop steps without energy at the end
    while len(geoms) > 1 and geoms[-1]["energy"] is None and geoms[-1]["xyz"] == geoms[-2]["xyz"]:
        geoms.pop()
    out["steps"] = geoms
    if geoms:
        out["elements"] = geoms[-1]["elements"]
    natom = len(out["elements"])
    if "THE OPTIMIZATION HAS CONVERGED" in text:
        out["opt"] = {"converged": True}
    elif "GEOMETRY OPTIMIZATION CYCLE" in text:
        out["opt"] = {"converged": False}
        out["warnings"].append("The optimization did not converge.")
    out["terminated"] = "ORCA TERMINATED NORMALLY" in text
    if not out["terminated"]:
        out["warnings"].append("No 'ORCA TERMINATED NORMALLY' at the end of the file: the job stopped early or is still running.")
    # frequencies
    idx = [k for k, l in enumerate(lines) if l.startswith("VIBRATIONAL FREQUENCIES")]
    if idx and natom:
        k = idx[-1]
        freqs = []
        j = k + 1
        while j < n and len(freqs) < 3 * natom:
            mm = re.match(r"\s*(\d+):\s+(-?\d+\.\d+) cm\*\*-1", lines[j])
            if mm:
                freqs.append(float(mm.group(2)))
            j += 1
        nm_idx = [q for q in range(k, n) if lines[q].startswith("NORMAL MODES")]
        modes = np.zeros((3 * natom, 3 * natom))
        if nm_idx:
            q = nm_idx[0] + 1
            # blocks of up to 6 columns: a header line of mode numbers, then 3N rows
            while q < n:
                hdr = lines[q].split()
                if hdr and all(h.isdigit() for h in hdr) and len(lines[q]) > 10 and q + 1 < n and re.match(r"\s*0\s", lines[q + 1]):
                    cols = [int(h) for h in hdr]
                    for r in range(3 * natom):
                        f = lines[q + 1 + r].split()
                        vals = [float(v) for v in f[1:1 + len(cols)]]
                        for c, v in zip(cols, vals):
                            modes[r, c] = v
                    q += 1 + 3 * natom
                    if max(cols) >= 3 * natom - 1:
                        break
                    continue
                if lines[q].startswith("IR SPECTRUM") or lines[q].startswith("-----------\nTHERMO"):
                    break
                q += 1
        ir = [0.0] * len(freqs)
        ir_idx = [q for q in range(k, n) if lines[q].startswith("IR SPECTRUM")]
        if ir_idx:
            q = ir_idx[0] + 1
            while q < n and q < ir_idx[0] + 6 + 3 * natom:
                mm = re.match(r"\s*(\d+):\s+(-?\d+\.\d+)\s+(\S+)\s+(\S+)", lines[q])
                if mm:
                    ir[int(mm.group(1))] = float(mm.group(4))
                q += 1
        raman = None
        ra_idx = [q for q in range(k, n) if lines[q].startswith("RAMAN SPECTRUM")]
        if ra_idx:
            raman = [0.0] * len(freqs)
            q = ra_idx[0] + 1
            while q < n and q < ra_idx[0] + 6 + 3 * natom:
                mm = re.match(r"\s*(\d+):\s+(-?\d+\.\d+)\s+(\S+)\s+(\S+)", lines[q])
                if mm:
                    raman[int(mm.group(1))] = float(mm.group(3))
                q += 1
        # leave out the zero translations and rotations (6, or 5 for linear molecules)
        keep = [i for i, f in enumerate(freqs) if abs(f) > 1e-3]
        out["freq"] = {"freqs": [freqs[i] for i in keep], "ir": [ir[i] for i in keep],
                       "raman": [raman[i] for i in keep] if raman else None, "syms": [""] * len(keep),
                       "modes": [modes[:, i].reshape(natom, 3).tolist() for i in keep], "redmass": None}
    th = {}
    for key, pat in (("zpe", r"Zero point energy\s+\.\.\.\s+(-?\d+\.\d+) Eh"),
                     ("H", r"Total Enthalpy\s+\.\.\.\s+(-?\d+\.\d+) Eh"),
                     ("G", r"Final Gibbs free energy\s+\.\.\.\s+(-?\d+\.\d+) Eh"),
                     ("T", r"Temperature\s+\.\.\.\s+(\d+\.\d+) K")):
        mm = re.findall(pat, text)
        if mm:
            th[key] = float(mm[-1])
    out["thermo"] = th or None
    # excited states: the STATE blocks, then oscillator and rotatory strengths matched by energy
    states = []
    mult_now = None
    for k, line in enumerate(lines):
        if "EXCITED STATES" in line and ("TD-DFT" in line or "CIS" in line or "TDA" in line):
            mult_now = 3 if "TRIPLETS" in line else (1 if "SINGLETS" in line else None)
            if mult_now == 1 and states and any(s["mult"] == 1 for s in states):
                states = []        # a new TD block (e.g. a later optimization step)
            continue
        mm = re.match(r"STATE\s+(\d+):\s+E=\s+(-?\d+\.\d+) au\s+(-?\d+\.\d+) eV\s+(-?\d+\.\d+) cm\*\*-1(?:\s+<S\*\*2>\s+=\s+(-?\d+\.\d+))?(?:\s+Sym:\s+(\S+))?(?:\s+Mult\s+(\d+))?", line)
        if not mm:
            continue
        ev = float(mm.group(3))
        mult = int(mm.group(7)) if mm.group(7) else mult_now
        st = {"n": int(mm.group(1)), "eV": ev, "nm": EV_NM / ev if ev > 0 else None, "f": 0.0, "R": None,
              "s2": float(mm.group(5)) if mm.group(5) else None, "sym": mm.group(6) or "", "mult": mult,
              "cm": float(mm.group(4)), "transitions": []}
        j = k + 1
        while j < n:
            m2 = re.match(r"\s*(\d+)([ab])\s*->\s*(\d+)([ab])\s*:\s*(-?\d+\.\d+)(?:\s*\(c=\s*(-?\d+\.\d+)\))?", lines[j])
            if not m2:
                break
            st["transitions"].append({"from": int(m2.group(1)) + 1, "to": int(m2.group(3)) + 1, "spin": m2.group(2),
                                      "weight": float(m2.group(5)), "coef": float(m2.group(6)) if m2.group(6) else None})
            j += 1
        st["transitions"].sort(key=lambda t: -t["weight"])
        states.append(st)
    if states:
        def table(title):
            idx = [k for k, l in enumerate(lines) if title in l]
            rows = []
            if not idx:
                return rows
            k = idx[-1] + 5
            while k < n and lines[k].strip() and not lines[k].startswith("---"):
                l2 = lines[k]
                mm = re.match(r"\s*\S+\s*->\s*\S+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\S+)", l2)   # ORCA 6
                if not mm:
                    mm = re.match(r"\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\S+)", l2)                 # ORCA 5
                    if mm:
                        mm = [None, None, mm.group(2), None, mm.group(4)]
                if mm:
                    try:
                        val = float(mm[4])
                    except ValueError:      # "spin forbidden"
                        val = 0.0
                    rows.append((float(mm[2]), val))
                k += 1
            return rows
        for key, title in (("f", "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"),
                           ("R", "CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS")):
            rows = table(title)
            used = set()
            for st in states:
                best = None
                for r_i, (cm, val) in enumerate(rows):
                    if r_i in used:
                        continue
                    if abs(cm - st["cm"]) < 1.0 and (best is None or abs(cm - st["cm"]) < abs(rows[best][0] - st["cm"])):
                        best = r_i
                if best is not None:
                    used.add(best)
                    try:
                        st[key] = float(rows[best][1])
                    except ValueError:
                        pass
        states.sort(key=lambda s: s["eV"])
        out["td"] = {"states": states}
    # orbital energies (the last block)
    idx = [k for k, l in enumerate(lines) if l.startswith("ORBITAL ENERGIES")]
    if idx:
        k = idx[-1]
        spins = {"alpha": [], "beta": []}
        occ = {"alpha": [], "beta": []}
        cur = "alpha"
        j = k + 1
        started = False
        while j < n:
            l2 = lines[j]
            if "SPIN UP ORBITALS" in l2:
                cur = "alpha"
            elif "SPIN DOWN ORBITALS" in l2:
                cur = "beta"
            else:
                mm = re.match(r"\s*(\d+)\s+(\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", l2)
                if mm:
                    started = True
                    spins[cur].append(float(mm.group(4)))
                    occ[cur].append(float(mm.group(2)))
                elif started and (l2.startswith("*") or l2.startswith("---") or "MULLIKEN" in l2 or "Total" in l2):
                    break
            j += 1
        if spins["alpha"]:
            na = sum(1 for o in occ["alpha"] if o > 0.5)
            nb = sum(1 for o in occ["beta"] if o > 0.5) if spins["beta"] else None
            out["mos"] = {"alpha": spins["alpha"], "nocc_a": na, "beta": spins["beta"] or None, "nocc_b": nb,
                          "restricted": not spins["beta"], "occ": occ["alpha"]}
    for key, title in (("Mulliken", "MULLIKEN ATOMIC CHARGES"), ("Loewdin", "LOEWDIN ATOMIC CHARGES")):
        idx = [k for k, l in enumerate(lines) if l.startswith(title)]
        if not idx or not natom:
            continue
        k = idx[-1] + 2
        ch, sp = [], []
        for l2 in lines[k:k + natom]:
            mm = re.match(r"\s*\d+\s+\S+\s*:\s*(-?\d+\.\d+)(?:\s+(-?\d+\.\d+))?", l2)
            if not mm:
                break
            ch.append(float(mm.group(1)))
            if mm.group(2):
                sp.append(float(mm.group(2)))
        if len(ch) == natom:
            out["charges"][key] = ch
            if len(sp) == natom:
                out["charges"][key + " spin"] = sp
    mm = re.findall(r"Total Dipole Moment\s+:\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", text)
    if mm:
        v = [float(x) / 0.393430237 for x in mm[-1]]   # a.u. -> Debye
        out["dipole"] = {"vector": v, "total": float(np.linalg.norm(v))}
    out["energies"] = [s["energy"] for s in geoms if s["energy"] is not None]
    m = re.findall(r"Expectation value of <S\*\*2>\s+:\s+(\d+\.\d+)", text)
    m2 = re.findall(r"Ideal value S\*\(S\+1\) for S=\S+\s+:\s+(\d+\.\d+)", text)
    if m and m2:
        out["s2"] = {"value": float(m[-1]), "ideal": float(m2[-1])}
        if float(m[-1]) - float(m2[-1]) > 0.1:
            out["warnings"].append(f"Spin contamination: <S**2> = {float(m[-1]):.3f}, {float(m2[-1]):.3f} expected.")
    if "SCF NOT CONVERGED" in text:
        out["warnings"].append("An SCF did not converge.")
    try:
        _orca_orbitals(lines, out, name)
    except Exception as e:      # orbitals are a bonus: keep the rest of the file
        out["warnings"].append(f"Could not read the orbital coefficients: {e}")
    return out


_ORCA_P = [2, 0, 1]     # ORCA prints p as pz, px, py: the Basis slots (x, y, z = 0, 1, 2) of those rows


def _orca_orbitals(lines, out, name):
    """Basis sets from 'BASIS SET IN INPUT FORMAT' (! PrintBasis) and coefficients from the last
    'MOLECULAR ORBITALS' block (! PrintMOs or ! LargePrint)."""
    n = len(lines)
    mo_at = [k for k, l in enumerate(lines) if l.startswith("MOLECULAR ORBITALS")]
    bs_at = [k for k, l in enumerate(lines) if l.startswith("BASIS SET IN INPUT FORMAT")]
    if not mo_at or not out["steps"]:
        return
    if not bs_at:
        out["warnings"].append("The file has MO coefficients but no basis set: add ! PrintBasis to the input to view orbitals.")
        return
    # which group each atom uses (BASIS SET INFORMATION, printed just before), then the groups in order
    info = [k for k, l in enumerate(lines[:bs_at[0]]) if l.startswith("BASIS SET INFORMATION")]
    atom_group, group_el = {}, {}
    for l2 in lines[info[-1] if info else max(0, bs_at[0] - 2000):bs_at[0]]:
        mm = re.match(r"Atom\s+(\d+)\D+basis set group =>\s+(\d+)", l2.strip())
        if mm:
            atom_group[int(mm.group(1))] = int(mm.group(2)) - 1
        mm = re.match(r"Group\s+(\d+)\s+Type\s+([A-Za-z]+)", l2.strip())
        if mm:
            group_el[int(mm.group(1)) - 1] = mm.group(2).capitalize()
    groups, block_el = [], []
    k = bs_at[0] + 2
    cur = None
    while k < n:
        s = lines[k].strip()
        if s.startswith("NewGTO"):
            cur = []
            groups.append(cur)
            block_el.append(s.split()[1].capitalize() if len(s.split()) > 1 else "")
        elif s.startswith("end"):
            cur = None
        elif cur is not None and re.match(r"^[SPDFGHI]\s+\d+$", s):
            lt, npr = s.split()
            ex, co = [], []
            for l2 in lines[k + 1:k + 1 + int(npr)]:
                f = l2.split()
                ex.append(float(f[1]))
                co.append(float(f[2]))
            cur.append(("SPDFGHI".index(lt), ex, co))
            k += 1 + int(npr)
            continue
        elif cur is None and (s.startswith("---") or s.startswith("AUXILIARY")):
            break
        k += 1
    els = out["steps"][-1]["elements"]
    xyz_b = np.array(out["steps"][-1]["xyz"], float) / BOHR
    if not groups or len(atom_group) < len(els):
        raise ValueError("the basis set section is incomplete")
    # the blocks are not always printed in group order: match the k-th group of an element to its k-th block
    if group_el and len(group_el) == len(groups):
        order = {}
        for g in sorted(group_el):
            cands = [b for b, e in enumerate(block_el) if e == group_el[g] and b not in order.values()]
            if not cands:
                order = {}
                break
            order[g] = cands[0]
        if order:
            atom_group = {a: order[g] for a, g in atom_group.items()}
    shells = []
    for a in range(len(els)):
        for l, ex, co in groups[atom_group[a]]:
            shells.append({"center": xyz_b[a], "atom": a, "l": l, "pure": l >= 2, "exps": ex, "coefs": co})
    basis = Basis(shells, order="std", cart_norm="each", orca_signs=True)
    nbf = basis.nbf
    # where each printed AO row goes in the Basis order (p rows reordered within a shell)
    perm, mu = [], 0
    for sh in basis.shells:
        nf = sh["nf"]
        perm.extend([mu + q for q in _ORCA_P] if sh["l"] == 1 else range(mu, mu + nf))
        mu += nf
    # the MO block: columns of up to 6 with index, energy and occupation rows above the AO rows
    k = mo_at[-1] + 2
    cols, ene, occ = [], [], []
    while k < n:
        f = lines[k].split()
        if not f:
            k += 1
            if k < n and not lines[k].strip():
                break
            continue
        if not all(x.isdigit() for x in f):
            break
        idx = [int(x) for x in f]
        e = [float(x) for x in lines[k + 1].split()]
        o = [float(x) for x in lines[k + 2].split()]
        w = len(idx)
        block = np.zeros((nbf, w))
        j = k + 4
        for r in range(nbf):
            row = lines[j + r]
            vals = [float(row[16 + 10 * c:26 + 10 * c]) for c in range(w)]
            block[perm[r]] = vals
        cols.append(block)
        ene.extend(e)
        occ.extend(o)
        k = j + nbf
    if not cols:
        return
    C = np.hstack(cols)
    nmo = C.shape[1]
    uhf = nmo >= 2 * nbf or (nmo % 2 == 0 and "UHF" in lines[mo_at[-1]] and nmo > nbf)
    if uhf:
        h = nmo // 2
        ca, cb = C[:, :h], C[:, h:]
        occa, occb = occ[:h], occ[h:]
    else:
        ca, cb, occa, occb = C, None, occ, None
    na = sum(1 for o in occa if o > 0.5)
    nb = sum(1 for o in occb if o > 0.5) if cb is not None else None
    if not out.get("mos"):
        out["mos"] = {"alpha": [x * HARTREE_EV for x in ene[:ca.shape[1]]], "nocc_a": na,
                      "beta": [x * HARTREE_EV for x in ene[ca.shape[1]:]] if cb is not None else None, "nocc_b": nb,
                      "restricted": cb is None, "occ": occa}
    _ORB[name] = {"basis": basis, "alpha": ca, "beta": cb, "nocc_a": na, "nocc_b": nb, "occ_a": occa, "occ_b": occb,
                  "xyz": xyz_b * BOHR, "elements": els}
    out["orbitals"] = True


def _xyz_frames(text, name):
    """A multi-frame xyz file (an optimization or scan trajectory); energies are read from the comment lines."""
    out = _empty("xyz", name)
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        s = lines[k].strip()
        if not s.isdigit():
            k += 1
            continue
        na = int(s)
        comment = lines[k + 1] if k + 1 < len(lines) else ""
        els, xyz = [], []
        for l2 in lines[k + 2:k + 2 + na]:
            f = l2.split()
            if len(f) < 4:
                break
            els.append(_sym(_z(f[0])))
            xyz.append([float(f[1]), float(f[2]), float(f[3])])
        if len(els) != na:
            break
        mm = re.search(r"E\s*[=:]?\s*(-\d+\.\d+)", comment) or re.search(r"(-\d+\.\d{5,})", comment)
        out["steps"].append({"elements": els, "xyz": xyz, "energy": float(mm.group(1)) if mm else None, "conv": None})
        k += 2 + na
    if not out["steps"]:
        raise ValueError("No coordinates found in the xyz file.")
    out["elements"] = out["steps"][-1]["elements"]
    out["energies"] = [s["energy"] for s in out["steps"] if s["energy"] is not None]
    out["terminated"] = True
    return out


def _input_file(text, name):
    """Coordinates from a Gaussian (.gjf/.com) or ORCA (.inp) input file."""
    out = _empty("input", name)
    els, xyz = [], []
    m = re.search(r"^\s*\*\s*xyz\s+(-?\d+)\s+(\d+)\s*$(.*?)^\s*\*", text, re.M | re.S | re.I)
    if m:
        out["program"] = "ORCA input"
        out["charge"], out["mult"] = int(m.group(1)), int(m.group(2))
        body = m.group(3)
    else:
        m = re.search(r"^\s*(-?\d+)\s+(\d+)\s*$\n(.*?)(?:^\s*$|\Z)", text, re.M | re.S)
        if not m:
            raise ValueError("No '* xyz charge mult' block or Gaussian charge/multiplicity line found.")
        out["program"] = "Gaussian input"
        out["charge"], out["mult"] = int(m.group(1)), int(m.group(2))
        body = m.group(3)
    for line in body.splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        el = re.sub(r"\(.*", "", f[0])
        el = re.sub(r"[^A-Za-z]", "", el)
        nums = [v for v in f[1:] if re.match(r"^-?\d+(\.\d*)?$", v)]
        if len(nums) >= 4 and nums[0] in ("0", "-1"):
            nums = nums[1:]
        if len(nums) < 3 or not el:
            continue
        els.append(_sym(_z(el)))
        xyz.append([float(nums[0]), float(nums[1]), float(nums[2])])
    if not els:
        raise ValueError("No Cartesian coordinates found (Z-matrices are not read).")
    out["steps"] = [{"elements": els, "xyz": xyz, "energy": None, "conv": None}]
    out["elements"] = els
    out["route"] = " ".join(l.strip() for l in text.splitlines() if l.strip().startswith(("#", "!")))
    out["terminated"] = True
    return out


# ---------------------------------------------------------------- basis sets and orbitals
def _dfact(n):
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def _monomials(l, order="std"):
    """The Cartesian components of a shell in the program's order."""
    if l == 0:
        return [(0, 0, 0)]
    if l == 1:
        return [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    if l == 2:
        return [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    if l == 3:
        return [(3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0), (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1)]
    if l == 4 and order == "molden":
        names = "xxxx yyyy zzzz xxxy xxxz yyyx yyyz zzzx zzzy xxyy xxzz yyzz xxyz yyxz zzxy".split()
        return [(s.count("x"), s.count("y"), s.count("z")) for s in names]
    # Gaussian order for l >= 4: z^l first, x^l last
    return [(a, b, l - a - b) for a in range(l + 1) for b in range(l - a + 1)]


def _solid(l, m):
    """The real solid harmonic of degree l, order m as {(a, b, c): coefficient} (Helgaker, eq. 6.4.48; unnormalized)."""
    am = abs(m)
    vm = 0.0 if m >= 0 else 0.5
    poly = {}
    for t in range((l - am) // 2 + 1):
        for u in range(t + 1):
            v = vm
            while v <= am / 2 - vm + 1e-9 + vm:
                if v > am / 2 + 1e-9:
                    break
                c = ((-1) ** int(round(t + v - vm)) * 0.25 ** t * math.comb(l, t) * math.comb(l - t, am + t)
                     * math.comb(t, u) * math.comb(am, int(round(2 * v))))
                a = int(round(2 * t + am - 2 * (u + v)))
                b = int(round(2 * (u + v)))
                key = (a, b, l - 2 * t - am)
                if c:
                    poly[key] = poly.get(key, 0.0) + c
                v += 1.0
    return {k: v for k, v in poly.items() if abs(v) > 1e-14}


def _poly_norm2(poly):
    """S(P) = sum c_i c_j prod (a_i + a_j - 1)!!; the integral of P^2 exp(-2a r^2) is (pi/2a)^1.5 (4a)^-l S(P)."""
    s = 0.0
    items = list(poly.items())
    for (k1, c1) in items:
        for (k2, c2) in items:
            e = [k1[d] + k2[d] for d in range(3)]
            if any(v % 2 for v in e):
                continue
            s += c1 * c2 * _dfact(e[0] - 1) * _dfact(e[1] - 1) * _dfact(e[2] - 1)
    return s


def _pure_order(l):
    return [0] + [s * m for m in range(1, l + 1) for s in (1, -1)]


class Basis:
    """Contracted Gaussian shells and the functions on them, in the order of the MO coefficients."""

    def __init__(self, shells, order="std", cart_norm="each", raw_prims=None, orca_signs=False):
        # shells: [{"center": [x, y, z] bohr, "atom": i, "l": l, "pure": bool, "exps": [...], "coefs": [...]}]
        self.shells = []
        if raw_prims is None:
            raw_prims = self._guess_raw(shells)
        for sh in shells:
            l, exps, coefs = sh["l"], np.asarray(sh["exps"], float), np.asarray(sh["coefs"], float)
            if raw_prims:   # the coefficients multiply bare primitives: move the primitive norms out
                coefs = coefs / ((2 * exps / np.pi) ** 0.75 * (4 * exps) ** (l / 2) / math.sqrt(_dfact(2 * l - 1)))
            # radial part for a polynomial P/sqrt(S(P)): sum c_i n_i exp(-a_i r^2), n_i = (2a/pi)^.75 (4a)^(l/2)
            n = (2 * exps / np.pi) ** 0.75 * (4 * exps) ** (l / 2)
            p = exps[:, None] + exps[None, :]
            s = float(np.sum(np.outer(coefs * n, coefs * n) * (np.pi / p) ** 1.5 * (2 * p) ** (-l)))
            w = coefs * n / math.sqrt(s) if s > 0 else coefs * n
            mons = _monomials(l, order)
            if sh["pure"] and l >= 2:
                funcs = []
                for m in _pure_order(l):
                    poly = _solid(l, m)
                    sign = -1.0 if (orca_signs and abs(m) >= 3) else 1.0
                    nrm = math.sqrt(_poly_norm2(poly))
                    funcs.append({k: sign * v / nrm for k, v in poly.items()})
            else:
                funcs = []
                for k in mons:
                    if cart_norm == "each":
                        nrm = math.sqrt(_dfact(2 * k[0] - 1) * _dfact(2 * k[1] - 1) * _dfact(2 * k[2] - 1))
                    else:   # every component scaled like x^l
                        nrm = math.sqrt(_dfact(2 * l - 1))
                    funcs.append({k: 1.0 / nrm})
            allmons = sorted({k for f in funcs for k in f})
            T = np.zeros((len(funcs), len(allmons)))
            for i, f in enumerate(funcs):
                for k, v in f.items():
                    T[i, allmons.index(k)] = v
            self.shells.append({"center": np.asarray(sh["center"], float), "atom": sh.get("atom", 0), "l": l,
                                "exps": exps, "w": w, "mons": np.array(allmons, int), "T": T, "nf": len(funcs),
                                "rcut2": 36.0 / float(exps.min())})
        self.nbf = sum(sh["nf"] for sh in self.shells)

    @staticmethod
    def _guess_raw(shells):
        """Whether contraction coefficients multiply bare primitives (ORCA) or normalized ones (most programs):
        the reading under which the contractions come out normalized wins."""
        dev = {False: 0.0, True: 0.0}
        for sh in shells:
            l, exps, coefs = sh["l"], np.asarray(sh["exps"], float), np.asarray(sh["coefs"], float)
            n = (2 * exps / np.pi) ** 0.75 * (4 * exps) ** (l / 2)
            p = exps[:, None] + exps[None, :]
            ov = (np.pi / p) ** 1.5 * (2 * p) ** (-l)
            s_norm = float(np.sum(np.outer(coefs * n, coefs * n) * ov))
            c2 = coefs / (n / math.sqrt(_dfact(2 * l - 1)))
            s_raw = float(np.sum(np.outer(c2 * n, c2 * n) * ov))
            dev[False] += abs(math.log(max(s_norm, 1e-300)))
            dev[True] += abs(math.log(max(s_raw, 1e-300)))
        return dev[True] < dev[False]

    def values(self, pts, C):
        """sum_mu C[mu, k] phi_mu at the points (bohr): an array [npts, k]."""
        C = np.asarray(C, float)
        if C.ndim == 1:
            C = C[:, None]
        out = np.zeros((len(pts), C.shape[1]))
        mu = 0
        for sh in self.shells:
            nf = sh["nf"]
            W = sh["T"].T @ C[mu:mu + nf]          # [nmon, k]
            mu += nf
            if not np.any(W):
                continue
            d = pts - sh["center"]
            r2 = np.einsum("ij,ij->i", d, d)
            sel = np.nonzero(r2 < sh["rcut2"])[0]
            if not len(sel):
                continue
            dd, rr = d[sel], r2[sel]
            rad = np.exp(-np.outer(rr, sh["exps"])) @ sh["w"]
            mons = sh["mons"]
            if sh["l"] == 0:
                ang = np.ones((len(sel), 1))
            else:
                ang = (dd[:, 0:1] ** mons[None, :, 0]) * (dd[:, 1:2] ** mons[None, :, 1]) * (dd[:, 2:3] ** mons[None, :, 2])
            out[sel] += (ang @ W) * rad[:, None]
        return out

    def grid_values(self, lo, h, n, C, cut=25.0):
        """sum_mu C[mu, k] phi_mu on a regular grid (origin lo and step h in bohr, n points a side): [k, nx, ny, nz].
        A Cartesian Gaussian x^i y^j z^k exp(-a r^2) is a product of one factor per axis, so each primitive costs
        three short 1D arrays and two small contractions over its own box (where exp(-a r^2) > e^-cut), instead
        of an exponential at every grid point: tens of times faster for one orbital."""
        C = np.asarray(C, float)
        if C.ndim == 1:
            C = C[:, None]
        K = C.shape[1]
        out = np.zeros((K, int(n[0]), int(n[1]), int(n[2])))
        ax = [lo[d] + h * np.arange(n[d]) for d in range(3)]
        mu = 0
        for sh in self.shells:
            nf = sh["nf"]
            W = sh["T"].T @ C[mu:mu + nf]          # [nmon, K]
            mu += nf
            if not np.any(W):
                continue
            l, mons, c = sh["l"], sh["mons"], sh["center"]
            for a, wp in zip(sh["exps"], sh["w"]):
                r = math.sqrt(cut / a)
                sl, F = [], []
                for d in range(3):
                    i0 = max(0, int(math.ceil((c[d] - r - lo[d]) / h)))
                    i1 = min(int(n[d]), int(math.floor((c[d] + r - lo[d]) / h)) + 1)
                    if i1 <= i0:
                        break
                    dx = ax[d][i0:i1] - c[d]
                    e = np.exp(-a * dx * dx)
                    F.append(np.stack([dx ** i * e for i in range(l + 1)]))   # [l+1, points on this axis]
                    sl.append(slice(i0, i1))
                if len(F) < 3:
                    continue
                A = np.zeros((K, l + 1, l + 1, l + 1))
                A[:, mons[:, 0], mons[:, 1], mons[:, 2]] = wp * W.T
                t = A @ F[2]                                    # [K, i, j, z]
                t = np.einsum("Kijz,jy->Kiyz", t, F[1])
                out[:, sl[0], sl[1], sl[2]] += np.einsum("Kiyz,ix->Kxyz", t, F[0])
        return out


def _fchk_sections(text):
    sec = {}
    lines = text.splitlines()
    i = 2
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(\S.{0,40}?)\s+([IRCLH])\s+(N=)?\s*(\S+)\s*$", line)
        if not m:
            i += 1
            continue
        key, typ, arr, val = m.group(1).strip(), m.group(2), m.group(3), m.group(4)
        if not arr:
            sec[key] = int(val) if typ == "I" else (float(val) if typ == "R" else val)
            i += 1
            continue
        count = int(val)
        vals = []
        i += 1
        if typ in ("C", "H"):
            while i < len(lines) and not re.match(r"^\S", lines[i]):
                vals.append(lines[i])
                i += 1
            sec[key] = "".join(vals)
            continue
        while i < len(lines) and len(vals) < count:
            vals += lines[i].split()
            i += 1
        sec[key] = np.array([int(v) for v in vals], int) if typ == "I" else np.array([float(v.replace("D", "E")) for v in vals])
    return sec


def _fchk(text, name):
    out = _empty("Gaussian fchk", name)
    sec = _fchk_sections(text)
    lines = text.splitlines()
    out["title"] = lines[0].strip() if lines else ""
    out["route"] = lines[1].strip() if len(lines) > 1 else ""
    zs = sec["Atomic numbers"]
    xyz = (sec["Current cartesian coordinates"].reshape(-1, 3) * BOHR)
    els = [_sym(z) for z in zs]
    out["elements"] = els
    out["charge"], out["mult"] = sec.get("Charge"), sec.get("Multiplicity")
    e = sec.get("Total Energy", sec.get("SCF Energy"))
    out["steps"] = [{"elements": els, "xyz": xyz.tolist(), "energy": e, "conv": None}]
    # optimization / scan steps stored in the fchk
    if "Opt point       1 Geometries" in sec:
        pass
    out["energies"] = [e] if e is not None else []
    if "Mulliken Charges" in sec:
        out["charges"]["Mulliken"] = sec["Mulliken Charges"].tolist()
    if "Dipole Moment" in sec:
        v = (sec["Dipole Moment"] * 2.541746).tolist()
        out["dipole"] = {"vector": v, "total": float(np.linalg.norm(v))}
    na, nb = sec.get("Number of alpha electrons", 0), sec.get("Number of beta electrons", 0)
    ea = sec.get("Alpha Orbital Energies")
    eb = sec.get("Beta Orbital Energies")
    if ea is not None:
        out["mos"] = {"alpha": (ea * HARTREE_EV).tolist(), "nocc_a": na,
                      "beta": (eb * HARTREE_EV).tolist() if eb is not None else None, "nocc_b": nb}
    # vibrations (Gaussian 16 writes them to the fchk of a Freq job)
    if "Vib-E2" in sec and "Vib-Modes" in sec:
        nm = len(sec["Vib-Modes"]) // (3 * len(els))
        e2 = sec["Vib-E2"]
        out["freq"] = {"freqs": e2[:nm].tolist(), "ir": e2[3 * nm:4 * nm].tolist(), "raman": None, "syms": [""] * nm,
                       "modes": sec["Vib-Modes"].reshape(nm, len(els), 3).tolist(), "redmass": e2[nm:2 * nm].tolist()}
    out["terminated"] = True
    # basis
    if "Shell types" in sec:
        types = sec["Shell types"]
        nprim = sec["Number of primitives per shell"]
        s2a = sec["Shell to atom map"]
        exps = sec["Primitive exponents"]
        cc = sec["Contraction coefficients"]
        spc = sec.get("P(S=P) Contraction coefficients")
        centers = sec.get("Coordinates of each shell")
        centers = centers.reshape(-1, 3) if centers is not None else None
        shells = []
        p0 = 0
        for k, t in enumerate(types):
            npr = int(nprim[k])
            ex, cf = exps[p0:p0 + npr], cc[p0:p0 + npr]
            cen = centers[k] if centers is not None else xyz[s2a[k] - 1] / BOHR
            if t == -1:
                shells.append({"center": cen, "atom": int(s2a[k]) - 1, "l": 0, "pure": False, "exps": ex, "coefs": cf})
                shells.append({"center": cen, "atom": int(s2a[k]) - 1, "l": 1, "pure": False, "exps": ex,
                               "coefs": spc[p0:p0 + npr]})
            else:
                shells.append({"center": cen, "atom": int(s2a[k]) - 1, "l": abs(int(t)), "pure": t < -1, "exps": ex, "coefs": cf})
            p0 += npr
        basis = Basis(shells, order="std", cart_norm="axis" if False else "each", raw_prims=False)
        nbf = basis.nbf
        ca = sec["Alpha MO coefficients"].reshape(-1, nbf).T
        cb = sec["Beta MO coefficients"].reshape(-1, nbf).T if "Beta MO coefficients" in sec else None
        _ORB[name] = {"basis": basis, "alpha": ca, "beta": cb, "nocc_a": na, "nocc_b": nb,
                      "occ_a": None, "occ_b": None, "xyz": xyz, "elements": els}
        out["orbitals"] = True
    return out


def _molden(text, name):
    out = _empty("Molden", name)
    lower = text.lower()
    m = re.search(r"\[atoms\]\s*\(?(au|angs)\)?", lower)
    if not m:
        raise ValueError("No [Atoms] section in the Molden file.")
    unit = BOHR if m.group(1) == "au" else 1.0
    lines = text.splitlines()
    sect = None
    els, xyz = [], []
    shells = []
    pure_d = pure_f = pure_g = False
    mos = []
    cur = None
    cur_atom = None
    i = 0
    program = "orca" if "orca" in lower[:400] else ("psi4" if "psi4" in lower[:400] else "")
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        sl = s.lower()
        if s.startswith("["):
            tag = sl.split("]")[0] + "]"
            sect = tag
            if tag in ("[5d]", "[5d7f]"):
                pure_d = pure_f = True
            elif tag == "[5d10f]":
                pure_d = True
            elif tag == "[7f]":
                pure_f = True
            elif tag == "[9g]":
                pure_g = True
            i += 1
            continue
        if sect == "[atoms]" and s:
            f = s.split()
            if len(f) >= 6:
                els.append(_sym(int(f[2])) if f[2].isdigit() else _sym(_z(f[0])))
                xyz.append([float(f[3]) * unit, float(f[4]) * unit, float(f[5]) * unit])
        elif sect == "[gto]" and s:
            f = s.split()
            if len(f) == 2 and f[0].isdigit() and not re.match(r"^[a-z]", f[0]):
                cur_atom = int(f[0]) - 1
            elif f[0].lower() in ("s", "p", "d", "f", "g", "h", "sp") and len(f) >= 2:
                lt = f[0].lower()
                npr = int(f[1])
                ex, c1, c2 = [], [], []
                for l2 in lines[i + 1:i + 1 + npr]:
                    v = [float(x.replace("D", "E").replace("d", "e")) for x in l2.split()]
                    ex.append(v[0])
                    c1.append(v[1])
                    if len(v) > 2:
                        c2.append(v[2])
                if lt == "sp":
                    shells.append({"atom": cur_atom, "l": 0, "exps": ex, "coefs": c1})
                    shells.append({"atom": cur_atom, "l": 1, "exps": ex, "coefs": c2})
                else:
                    shells.append({"atom": cur_atom, "l": "spdfgh".index(lt), "exps": ex, "coefs": c1})
                i += 1 + npr
                continue
        elif sect == "[mo]" and s:
            if "=" in s:
                k, v = [x.strip() for x in s.split("=", 1)]
                k = k.lower()
                if k == "ene" or (cur is None) or (cur and cur.get("_done")):
                    if cur is None or cur.get("_done"):
                        cur = {"sym": "", "ene": 0.0, "spin": "alpha", "occ": 0.0, "c": {}}
                        mos.append(cur)
                if k == "ene":
                    cur["ene"] = float(v)
                elif k == "spin":
                    cur["spin"] = "beta" if v.lower().startswith("beta") else "alpha"
                elif k == "occup":
                    cur["occ"] = float(v)
                elif k == "sym":
                    cur["sym"] = v
            else:
                f = s.split()
                if cur is not None and len(f) >= 2:
                    cur["c"][int(f[0]) - 1] = float(f[1])
                    cur["_done"] = True
        i += 1
    if not els:
        raise ValueError("No atoms in the Molden file.")
    xyz_b = np.array(xyz) / BOHR    # bohr
    for sh in shells:
        sh["center"] = xyz_b[sh["atom"]]
        sh["pure"] = (sh["l"] == 2 and pure_d) or (sh["l"] == 3 and pure_f) or (sh["l"] == 4 and pure_g) or sh["l"] == 5 and pure_g
    basis = Basis(shells, order="molden", cart_norm="each", orca_signs=(program == "orca"))
    nbf = basis.nbf
    alpha = [mo for mo in mos if mo["spin"] == "alpha"]
    beta = [mo for mo in mos if mo["spin"] == "beta"]

    def mat(lst):
        C = np.zeros((nbf, len(lst)))
        for j, mo in enumerate(lst):
            for k, v in mo["c"].items():
                if k < nbf:
                    C[k, j] = v
        return C
    ca = mat(alpha)
    cb = mat(beta) if beta else None
    occa = [mo["occ"] for mo in alpha]
    occb = [mo["occ"] for mo in beta] if beta else None
    na = sum(1 for o in occa if o > 0.5)
    nb = sum(1 for o in occb if o > 0.5) if beta else None
    out["elements"] = els
    out["steps"] = [{"elements": els, "xyz": (np.array(xyz) * (1.0)).tolist() if unit == 1.0 else (xyz_b * BOHR).tolist(),
                     "energy": None, "conv": None}]
    out["mos"] = {"alpha": [mo["ene"] * HARTREE_EV for mo in alpha], "nocc_a": na,
                  "beta": [mo["ene"] * HARTREE_EV for mo in beta] if beta else None, "nocc_b": nb, "occ": occa}
    out["terminated"] = True
    _ORB[name] = {"basis": basis, "alpha": ca, "beta": cb, "nocc_a": na, "nocc_b": nb, "occ_a": occa, "occ_b": occb,
                  "xyz": xyz_b * BOHR, "elements": els}
    out["orbitals"] = True
    return out


_ORB = {}     # name -> basis and MO coefficients


def cmd_read(p):
    name, text = p.get("name", "file"), p.get("text", "")
    low = name.lower()
    head = text[:5000]
    if low.endswith((".fchk", ".fch")) or re.search(r"^Number of atoms\s+I", text[:3000], re.M):
        out = _fchk(text, name)
    elif "[molden format]" in head.lower() or low.endswith(".molden"):
        out = _molden(text, name)
    elif "Entering Gaussian System" in head or "Gaussian, Inc." in head or " Gaussian 16" in head or " Gaussian 09" in head:
        out = _gaussian(text, name)
    elif "O   R   C   A" in head or "* O   R   C   A *" in text[:20000] or "Program Version" in head and "ORCA" in text[:20000]:
        out = _orca(text, name)
    elif low.endswith((".gjf", ".com", ".inp")):
        out = _input_file(text, name)
    elif low.endswith((".xyz", ".trj")):
        out = _xyz_frames(text, name)
    elif "O   R   C   A" in text[:50000]:
        out = _orca(text, name)
    else:
        raise ValueError("Not a Gaussian or ORCA output, .fchk, Molden, input or xyz file that this tool reads.")
    if not out["steps"]:
        raise ValueError("No geometry found in the file.")
    for st in out["steps"]:
        st["bonds"] = None
    last = out["steps"][-1]
    last["bonds"] = bonds_of(last["elements"], last["xyz"])
    if out["freq"]:
        f = out["freq"]
        f["nimag"] = sum(1 for v in f["freqs"] if v < 0)
        if f["nimag"]:
            out["warnings"].append(f"{f['nimag']} imaginary frequenc{'y' if f['nimag'] == 1 else 'ies'} "
                                   f"({', '.join(f'{v:.1f}i' for v in f['freqs'] if v < 0)} cm-1).")
    if out["mos"]:
        mo = out["mos"]
        if mo.get("nocc_a"):
            na = mo["nocc_a"]
            if 0 < na < len(mo["alpha"]):
                mo["gap"] = mo["alpha"][na] - mo["alpha"][na - 1]
    _FILES[name] = out
    return out


def _grid(xyz_a, spacing, pad=4.0, max_points=1_500_000):
    lo = xyz_a.min(0) - pad
    hi = xyz_a.max(0) + pad
    h = float(spacing)
    while True:
        n = np.ceil((hi - lo) / h).astype(int) + 1
        if int(np.prod(n)) <= max_points:
            break
        h *= 1.1
    return lo, h, n


def cmd_orbital(p):
    """One MO, the density or the spin density on a grid. Returns a cube: origin and steps in Angstrom,
    values (k fastest) as base64 float32."""
    name = p["file"]
    if name not in _ORB:
        raise ValueError("This file has no orbital data: load the .fchk or .molden file of the job, or an ORCA output run with ! PrintBasis PrintMOs.")
    o = _ORB[name]
    basis = o["basis"]
    kind = p.get("kind", "mo")
    spin = p.get("spin", "alpha")
    lo, h, n = _grid(np.asarray(o["xyz"]), p.get("spacing", 0.2), p.get("pad", 4.0), p.get("max_points", 1_500_000))
    if kind == "mo":
        C = o["beta"] if (spin == "beta" and o["beta"] is not None) else o["alpha"]
        idx = int(p["index"])
        if not 0 <= idx < C.shape[1]:
            raise ValueError("No such orbital.")
        cols = C[:, idx:idx + 1]
        weights = None
    else:
        def occ_cols(C, occ, nocc):
            if occ is not None:
                w = np.asarray(occ[:C.shape[1]], float)
            else:
                w = np.zeros(C.shape[1])
                w[:nocc] = 1.0
            keep = np.nonzero(w > 1e-6)[0]
            return C[:, keep], w[keep]
        ca, wa = occ_cols(o["alpha"], o["occ_a"], o["nocc_a"])
        if o["beta"] is not None:
            cb, wb = occ_cols(o["beta"], o["occ_b"], o["nocc_b"])
        else:   # restricted: occupations already count both spins when given; else doubly occupied up to the
            # beta count, singly (restricted open shell) up to the alpha count
            cb, wb = None, None
            na = int(o["nocc_a"] or 0)
            nb = o.get("nocc_b")
            nb = na if nb is None else int(nb)
            if o["occ_a"] is None:
                wa = np.where(np.arange(len(wa)) < min(na, nb), 2.0, 1.0)
            if kind == "spin":   # the singly occupied orbitals
                if o["occ_a"] is not None:
                    occ = np.asarray(o["occ_a"][:o["alpha"].shape[1]], float)
                    single = np.nonzero(np.abs(occ - 1.0) < 0.01)[0]
                else:
                    single = np.arange(nb, na) if na > nb else np.arange(0)
                if not len(single):
                    raise ValueError("A closed-shell (restricted) calculation has no spin density.")
                ca, wa = o["alpha"][:, single], np.ones(len(single))
        if kind == "spin" and cb is not None:
            wb = -wb
        cols = np.hstack([ca, cb]) if cb is not None else ca
        weights = np.concatenate([wa, wb]) if cb is not None else wa
    lo_b, h_b = lo / BOHR, h / BOHR
    if weights is None:
        vals = basis.grid_values(lo_b, h_b, n, cols)[0].ravel()
    else:   # densities: orbitals in batches that keep memory near 100 MB
        acc = np.zeros(tuple(int(v) for v in n))
        batch = max(1, int(1.2e7 // max(1, int(np.prod(n)))))
        for s in range(0, cols.shape[1], batch):
            v = basis.grid_values(lo_b, h_b, n, cols[:, s:s + batch])
            acc += np.einsum("kxyz,k->xyz", v * v, weights[s:s + batch])
        vals = acc.ravel()
    dv = (h / BOHR) ** 3
    norm = float(np.sum(vals ** 2) * dv) if weights is None else float(np.sum(vals) * dv)
    data = vals.astype(np.float32)
    return {"origin": lo.tolist(), "axes": [[h, 0, 0], [0, h, 0], [0, 0, h]], "n": n.tolist(),
            "data": base64.b64encode(data.tobytes()).decode("ascii"), "norm": norm,
            "max": float(np.abs(data).max()), "kind": kind, "index": p.get("index"), "spin": spin}



# ---------------------------------------------------------------- spectra
def _shape(x, x0, w, kind):
    """Line shape with unit area; w is the FWHM."""
    if kind == "gaussian":
        s = w / (2 * math.sqrt(2 * math.log(2)))
        return np.exp(-0.5 * ((x - x0) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    g = w / 2
    return g / math.pi / ((x - x0) ** 2 + g * g)


def cmd_spectrum(p):
    """Broadened spectra with their sticks.
    ir:     x cm-1, y molar absorptivity (L mol-1 cm-1); sticks in km/mol
    raman:  x cm-1, y activity (A^4/amu) or intensity for a laser line and temperature
    uvvis:  x nm, eV or cm-1, y molar absorptivity; sticks oscillator strengths
    ecd:    x as uvvis, y delta epsilon; sticks rotatory strengths (1e-40 cgs)"""
    f = _FILES.get(p["file"])
    if not f:
        raise ValueError("Load the file first.")
    kind = p.get("kind", "ir")
    shape = p.get("shape", "lorentzian" if kind in ("ir", "raman") else "gaussian")
    npts = int(p.get("points", 2000))
    if kind in ("ir", "raman"):
        fr = f.get("freq")
        if not fr:
            raise ValueError("This file has no frequencies.")
        scale = float(p.get("scale", 1.0))
        nu = np.array(fr["freqs"]) * scale
        if kind == "ir":
            inten = np.array(fr["ir"], float)
        else:
            if not fr.get("raman"):
                raise ValueError("This file has no Raman activities (run Freq=Raman in Gaussian, or %elprop polar 1 with Freq in ORCA).")
            act = np.array([v or 0.0 for v in fr["raman"]], float)
            if p.get("raman_mode", "activity") == "intensity":
                nu0 = 1e7 / float(p.get("laser", 532.0))
                T = float(p.get("temperature", 298.15))
                c2 = 1.438776877   # hc/k in cm K
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    bose = 1.0 - np.exp(-c2 * nu / T)
                    inten = np.where(nu > 1, (nu0 - nu) ** 4 / nu / bose * act, 0.0)
                inten = inten / inten.max() * act.max() if inten.max() > 0 else inten
            else:
                inten = act
        real = nu > 0
        x0 = float(p.get("xmin", 0.0))
        x1 = float(p.get("xmax", max(4000.0, float(nu.max()) + 200 if len(nu) else 4000.0)))
        x = np.linspace(x0, x1, npts)
        w = float(p.get("fwhm", 10.0))
        y = np.zeros_like(x)
        for v, a in zip(nu[real], inten[real]):
            y += a * _shape(x, v, w, shape)
        if kind == "ir":
            y *= 100.0 / math.log(10)    # km/mol -> L mol-1 cm-2 (decadic), times a line shape in cm
        sticks = {"x": nu.tolist(), "y": inten.tolist(), "mode": list(range(len(nu)))}
        return {"x": x.tolist(), "y": y.tolist(), "sticks": sticks, "xunit": "cm-1"}
    td = f.get("td")
    if not td:
        raise ValueError("This file has no excited states.")
    states = [s for s in td["states"] if s["eV"] and s["eV"] > 0]
    mults = p.get("mults")
    if mults:
        states = [s for s in states if s["mult"] in mults or s["mult"] is None]
    shift = float(p.get("shift", 0.0))
    E = np.array([s["eV"] + shift for s in states])
    unit = p.get("unit", "nm")
    w = float(p.get("fwhm", 0.4))             # eV
    if unit == "nm":
        lo, hi = p.get("xmin"), p.get("xmax")
        lo = float(lo) if lo else max(100.0, EV_NM / (E.max() + 3 * w) if len(E) else 150.0)
        hi = float(hi) if hi else (EV_NM / max(E.min() - 3 * w, 0.5) if len(E) else 800.0)
        x = np.linspace(lo, hi, npts)
        ex = EV_NM / x
    elif unit == "cm-1":
        lo = float(p.get("xmin") or max(0.0, (E.min() - 3 * w) * EV_CM))
        hi = float(p.get("xmax") or (E.max() + 3 * w) * EV_CM)
        x = np.linspace(lo, hi, npts)
        ex = x / EV_CM
    else:
        lo = float(p.get("xmin") or max(0.0, E.min() - 3 * w))
        hi = float(p.get("xmax") or E.max() + 3 * w)
        x = np.linspace(lo, hi, npts)
        ex = x
    y = np.zeros_like(x)
    if kind == "uvvis":
        val = np.array([s["f"] or 0.0 for s in states])
        # epsilon = 28700 L mol-1 cm-1 eV * f * g(E), g with unit area in eV (Gaussian's 1.3062974e8 f / sigma[cm-1])
        k = 1.3062974e8 * math.sqrt(math.pi) / EV_CM
        for e0, fo in zip(E, val):
            y += k * fo * _shape(ex, e0, w, shape)
    else:
        val = np.array([s["R"] or 0.0 for s in states])
        # delta epsilon = E R / (2.296e-39 sqrt(pi) sigma) exp(...) with R in cgs: with a unit-area shape g(E),
        # delta epsilon = E R g(E) / 2.296e-39 (E, g in eV, R in 1e-40 cgs)
        for e0, r in zip(E, val):
            y += e0 * r * 1e-40 * _shape(ex, e0, w, shape) / 2.296e-39
    sx = {"nm": EV_NM / E, "cm-1": E * EV_CM}.get(unit, E)
    sticks = {"x": sx.tolist(), "y": val.tolist(), "state": [s["n"] for s in states], "mult": [s["mult"] for s in states]}
    return {"x": x.tolist(), "y": y.tolist(), "sticks": sticks, "xunit": unit}


# ---------------------------------------------------------------- input files
# functional: (Gaussian name, ORCA name, kind) - kind "gga" gets RI, hybrids RIJCOSX; dispersion built in when "disp"
FUNCTIONALS = {
    "B3LYP": ("B3LYP", "B3LYP", "hybrid"), "PBE0": ("PBE1PBE", "PBE0", "hybrid"), "TPSSh": ("TPSSh", "TPSSh", "hybrid"),
    "M06-2X": ("M062X", "M062X", "hybrid"), "M06": ("M06", "M06", "hybrid"), "M06-L": ("M06L", "M06L", "gga"),
    "CAM-B3LYP": ("CAM-B3LYP", "CAM-B3LYP", "hybrid"), "wB97X-D": ("wB97XD", "wB97X-D3", "hybrid-disp"),
    "wB97X-V": ("", "wB97X-V", "hybrid-disp"), "wB97M-V": ("", "wB97M-V", "hybrid-disp"),
    "B97-D": ("B97D3", "B97-D3", "gga-disp"),
    "BP86": ("BP86", "BP86", "gga"), "PBE": ("PBEPBE", "PBE", "gga"), "TPSS": ("TPSSTPSS", "TPSS", "gga"),
    "r2SCAN": ("", "r2SCAN", "gga"), "B2PLYP": ("B2PLYP", "B2PLYP", "double"), "HF": ("HF", "HF", "hybrid"),
    "r2SCAN-3c": ("", "r2SCAN-3c", "composite"), "B97-3c": ("", "B97-3c", "composite"),
    "PBEh-3c": ("", "PBEh-3c", "composite"), "GFN2-xTB": ("", "XTB2", "composite"),
}
# basis: (Gaussian name, ORCA name, family)
BASES = {
    "def2-SVP": ("Def2SVP", "def2-SVP", "def2"), "def2-TZVP": ("Def2TZVP", "def2-TZVP", "def2"),
    "def2-TZVPP": ("Def2TZVPP", "def2-TZVPP", "def2"), "def2-QZVP": ("Def2QZVP", "def2-QZVP", "def2"),
    "ma-def2-SVP": ("", "ma-def2-SVP", "def2"), "ma-def2-TZVP": ("", "ma-def2-TZVP", "def2"),
    "6-31G(d)": ("6-31G(d)", "6-31G(d)", "pople"), "6-31G(d,p)": ("6-31G(d,p)", "6-31G(d,p)", "pople"),
    "6-31+G(d,p)": ("6-31+G(d,p)", "6-31+G(d,p)", "pople"), "6-311G(d,p)": ("6-311G(d,p)", "6-311G(d,p)", "pople"),
    "6-311+G(d,p)": ("6-311+G(d,p)", "6-311+G(d,p)", "pople"), "cc-pVDZ": ("cc-pVDZ", "cc-pVDZ", "dunning"),
    "cc-pVTZ": ("cc-pVTZ", "cc-pVTZ", "dunning"), "aug-cc-pVDZ": ("aug-cc-pVDZ", "aug-cc-pVDZ", "dunning"),
    "aug-cc-pVTZ": ("aug-cc-pVTZ", "aug-cc-pVTZ", "dunning"), "LANL2DZ": ("LANL2DZ", "", "ecp"),
}
SOLVENTS = ["Water", "Acetonitrile", "Methanol", "Ethanol", "DMSO", "DMF", "THF", "Dichloromethane", "Chloroform",
            "Toluene", "Benzene", "Acetone", "Diethylether", "Hexane", "Pyridine", "CarbonTetraChloride"]
_ORCA_SOLV = {"Dichloromethane": "CH2Cl2", "Chloroform": "Chloroform", "Diethylether": "Diethyl ether",
              "CarbonTetraChloride": "CCl4"}
_G16_SOLV = {"Diethylether": "DiethylEther"}


def cmd_options(p):
    return {"functionals": list(FUNCTIONALS), "bases": list(BASES), "solvents": SOLVENTS}


def _coords(atoms, frozen=(), program="gaussian"):
    rows = []
    fz = set(frozen or ())
    for i, a in enumerate(atoms):
        el, x, y, z = a[0], float(a[1]), float(a[2]), float(a[3])
        if program == "gaussian" and fz:
            rows.append(f" {el:<2s}  {-1 if i in fz else 0:>2d}  {x:13.8f} {y:13.8f} {z:13.8f}")
        else:
            rows.append(f" {el:<2s}  {x:13.8f} {y:13.8f} {z:13.8f}")
    return rows


def _scan_line(sc, program):
    at = [int(v) for v in sc["atoms"]]
    kind = {2: "B", 3: "A", 4: "D"}[len(at)]
    n, step = int(sc.get("steps", 10)), float(sc.get("step", 0.1))
    if program == "gaussian":
        return f"{kind} {' '.join(str(i + 1) for i in at)} S {n} {step:.4f}"
    start = float(sc["start"])
    end = start + n * step
    return f"  Scan {kind} {' '.join(str(i) for i in at)} = {start:.4f}, {end:.4f}, {n + 1} end"


def cmd_input(p):
    atoms = p.get("atoms") or []
    o = p.get("options", {})
    if not atoms:
        raise ValueError("Build or load a structure first.")
    program = o.get("program", "gaussian")
    job = o.get("job", "opt")
    func = o.get("functional", "B3LYP")
    basis = o.get("basis", "def2-SVP")
    disp = o.get("dispersion", "D3BJ")
    charge, mult = int(o.get("charge", 0)), int(o.get("mult", 1))
    nproc, mem = int(o.get("nprocs", 8)), float(o.get("mem", 16))
    solv_model, solvent = o.get("solvation", "none"), o.get("solvent", "Water")
    title = (o.get("title") or "Generated by the DFT input builder").strip()
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", o.get("name") or "job")
    frozen = o.get("frozen") or []
    scan = o.get("scan")
    els = [a[0] for a in atoms]
    nel = sum(_z(e) for e in els) - charge
    warn = []
    if (nel + mult - 1) % 2:
        warn.append(f"{nel} electrons cannot have multiplicity {mult}.")
    unr = o.get("unrestricted", "auto")
    unr = (mult > 1) if unr == "auto" else bool(unr)
    fdat = FUNCTIONALS.get(func, (func, func, "hybrid"))
    bdat = BASES.get(basis, (basis, basis, "other"))
    heavy = sorted({e for e in els if _z(e) > 36})
    td = o.get("td") or {}
    td_on = job in ("td", "opt_td") or bool(td.get("on"))
    nstates, root = int(td.get("nstates", 10)), int(td.get("root", 1))
    tda, trip = bool(td.get("tda", False)), td.get("spin", "singlets")
    if program == "gaussian":
        if not fdat[0]:
            raise ValueError(f"{func} is not available in Gaussian; choose another functional or ORCA.")
        if not bdat[0]:
            raise ValueError(f"{basis} is not available in Gaussian.")
        method = ("U" if unr and func not in ("HF",) else ("U" if unr else "")) + fdat[0]
        route = [f"#p {method}/{('GenECP' if heavy and bdat[2] in ('pople', 'dunning') else bdat[0])}"]
        if disp != "none" and "disp" not in fdat[2] and func != "HF":
            route.append({"D3BJ": "EmpiricalDispersion=GD3BJ", "D3": "EmpiricalDispersion=GD3",
                          "D4": "EmpiricalDispersion=GD3BJ"}.get(disp, ""))
            if disp == "D4":
                warn.append("Gaussian has no D4; D3(BJ) was used.")
        if job == "opt":
            route.append("Opt=ModRedundant" if scan else "Opt")
        elif job == "optfreq":
            route.append("Opt Freq" + ("=Raman" if o.get("raman") else ""))
        elif job == "freq":
            route.append("Freq" + ("=Raman" if o.get("raman") else ""))
        elif job == "ts":
            route.append("Opt=(TS,CalcFC,NoEigenTest) Freq")
        elif job == "irc":
            route.append(f"IRC=(CalcFC,MaxPoints={int(o.get('irc_points', 20))})")
        elif job == "scan":
            route.append("Opt=ModRedundant")
        elif job == "nmr":
            route.append("NMR=GIAO")
        elif job == "opt_td":
            route.append("Opt")
        if td_on:
            tdkey = "TDA" if tda else "TD"
            sp = {"singlets": "", "triplets": ",Triplets", "both": ",50-50"}[trip]
            rt = f",Root={root}" if job == "opt_td" or root != 1 else ""
            route.append(f"{tdkey}=(NStates={nstates}{rt}{sp})")
        if solv_model != "none":
            sv = _G16_SOLV.get(solvent, solvent)
            route.append(f"SCRF=({'SMD' if solv_model == 'smd' else 'PCM'},Solvent={sv})")
        if o.get("extra"):
            route.append(o["extra"].strip())
        if o.get("pop"):
            route.append("Pop=" + o["pop"])
        lines = [f"%nprocshared={nproc}", f"%mem={int(mem)}GB", f"%chk={name}.chk", " ".join(r for r in route if r), "",
                 title, "", f"{charge} {mult}"]
        lines += _coords(atoms, frozen if job not in ("scan",) else frozen, "gaussian")
        lines.append("")
        if scan and job in ("scan", "opt"):
            lines.append(_scan_line(scan, "gaussian"))
            lines.append("")
        if heavy and bdat[2] in ("pople", "dunning"):
            light = sorted({e for e in els if _z(e) <= 36}, key=_z)
            lines += [" ".join(light) + " 0", bdat[0], "****", " ".join(heavy) + " 0", "LANL2DZ", "****", "",
                      " ".join(heavy) + " 0", "LANL2DZ", ""]
            warn.append(f"{', '.join(heavy)} get LANL2DZ with its ECP (GenECP); def2 basis sets cover them directly.")
        text = "\n".join(lines) + "\n"
        ext = ".gjf"
    else:
        if not fdat[1]:
            raise ValueError(f"{func} is not available in ORCA.")
        kw = []
        if unr and fdat[2] != "composite":
            kw.append("UKS" if func != "HF" else "UHF")
        kw.append(fdat[1])
        if fdat[2] != "composite":
            if disp != "none" and "disp" not in fdat[2] and func != "HF":
                kw.append({"D3BJ": "D3BJ", "D3": "D3ZERO", "D4": "D4"}[disp])
            if not bdat[1]:
                raise ValueError(f"{basis} is not available in ORCA; def2 basis sets with their ECPs cover heavy elements.")
            kw.append(bdat[1])
            if fdat[2].startswith("gga"):
                kw += ["def2/J"] if bdat[2] == "def2" else ["AutoAux"]
                kw.insert(0, "RI")
            elif fdat[2].startswith("hybrid"):
                kw += ["RIJCOSX", "def2/J" if bdat[2] == "def2" else "AutoAux"]
            elif fdat[2] == "double":
                kw += ["RIJCOSX", "def2/J", bdat[1] + "/C" if bdat[2] == "def2" else "AutoAux"]
            if heavy and bdat[2] != "def2":
                warn.append("Pople and Dunning basis sets do not cover " + ", ".join(heavy) + " in ORCA; use def2.")
        jobkw = {"sp": [], "opt": ["Opt"], "optfreq": ["Opt", "Freq"], "freq": ["Freq"], "ts": ["OptTS", "Freq"],
                 "irc": ["IRC"], "scan": ["Opt"], "nmr": ["NMR"], "td": [], "opt_td": ["Opt"]}[job]
        kw += jobkw
        kw.append(o.get("scf", "TightSCF"))
        if solv_model != "none":
            sv = _ORCA_SOLV.get(solvent, solvent)
            kw.append(f"CPCM({sv})")
        if o.get("extra"):
            kw.append(o["extra"].strip())
        lines = [f"# {title}", "! " + " ".join(kw), f"%pal nprocs {nproc} end",
                 f"%maxcore {int(mem * 1000 * 0.75 / max(nproc, 1))}"]
        if solv_model == "smd":
            lines += ["%cpcm", "  smd true", f'  SMDsolvent "{_ORCA_SOLV.get(solvent, solvent)}"', "end"]
        if td_on:
            lines += ["%tddft", f"  nroots {nstates}"]
            if job == "opt_td" or root != 1:
                lines.append(f"  iroot {root}")
            if trip in ("triplets", "both"):
                lines.append("  triplets true")
            lines.append(f"  tda {'true' if tda else 'false'}")
            lines.append("end")
        if o.get("raman") and job in ("freq", "optfreq"):
            lines += ["%elprop", "  polar 1", "end"]
        geom = []
        if job == "ts":
            geom += ["  Calc_Hess true"]
        if frozen:
            geom += ["  Constraints"] + [f"    {{C {i} C}}" for i in frozen] + ["  end"]
        if scan and job in ("scan", "opt"):
            geom.append(_scan_line(scan, "orca"))
        if geom:
            lines += ["%geom"] + geom + ["end"]
        if job == "irc":
            lines += ["%irc", f"  MaxIter {int(o.get('irc_points', 20))}", "end"]
        lines += [f"* xyz {charge} {mult}"] + _coords(atoms, (), "orca") + ["*"]
        text = "\n".join(lines) + "\n"
        ext = ".inp"
    return {"text": text, "filename": name + ext, "warnings": warn, "electrons": nel}


# ---------------------------------------------------------------- builder
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _polyhedra(n, metal=False):
    """Ideal directions for n ligands (square planar and square pyramidal alternatives for metals)."""
    s3 = math.sqrt(3) / 2
    if n <= 1:
        return [np.array([[1.0, 0, 0]])]
    if n == 2:
        return [np.array([[1.0, 0, 0], [-1.0, 0, 0]])]
    if n == 3:
        return [np.array([[1.0, 0, 0], [-0.5, s3, 0], [-0.5, -s3, 0]])]
    if n == 4:
        t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / math.sqrt(3)
        sq = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
        return [t, sq] if metal else [t]
    if n == 5:
        tbp = np.array([[0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0], [-0.5, s3, 0], [-0.5, -s3, 0]])
        sp = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
        return [tbp, sp] if metal else [tbp]
    if n == 6:
        return [np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]])]
    if n == 7:
        ring = [[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5), 0] for k in range(5)]
        return [np.array(ring + [[0, 0, 1.0], [0, 0, -1.0]])]
    # n >= 8: points spread on a sphere (Fibonacci)
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = math.pi * (1 + 5 ** 0.5) * k
    return [np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)]


def _kabsch(A, B):
    """Rotation R minimizing |A R - B| (rows are vectors)."""
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return U @ D @ Vt


def _fit_polyhedron(dirs, n, ref=None, metal=False):
    """Best orientation of an ideal n-vertex polyhedron for the existing unit directions dirs (k <= n of them).
    Returns (vertices rotated, assignment of dirs to vertices, rmsd)."""
    import itertools
    best = None
    k = len(dirs)
    for P in _polyhedra(n, metal):
        if k == 0:
            R = np.eye(3)
            V = P.copy()
            if ref is not None:
                R = _kabsch(P[:1], ref[None, :]) if False else np.eye(3)
            cand = (V, [], 0.0)
            if best is None:
                best = cand
            continue
        if k == 1:
            # rotate vertex 0 onto the direction; roll so vertex 1 points away from ref (staggered/anti)
            a = P[0]
            b = dirs[0]
            V = P @ _rot_onto(a, b).T
            if ref is not None and n > 1:
                # roll about b to put another vertex anti to ref projected
                rp = ref - b * np.dot(ref, b)
                if np.linalg.norm(rp) > 1e-6:
                    v1 = V[1] - b * np.dot(V[1], b)
                    ang = math.atan2(np.dot(np.cross(v1, -rp), b), np.dot(v1, -rp))
                    V = V @ _axis_rot(b, ang).T
            cand = (V, [0], 0.0)
            if best is None or cand[2] < best[2] - 1e-9:
                best = cand
            continue
        for perm in itertools.permutations(range(len(P)), k):
            A = P[list(perm)]
            R = _kabsch(A, dirs)
            rms = float(np.sqrt(np.mean(np.sum((A @ R - dirs) ** 2, 1))))
            if best is None or rms < best[2] - 1e-9:
                best = (P @ R, list(perm), rms)
    return best


def _rot_onto(a, b):
    a, b = _unit(np.asarray(a, float)), _unit(np.asarray(b, float))
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = _unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return _axis_rot(perp, math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def _axis_rot(axis, ang):
    a = _unit(np.asarray(axis, float))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _orders(els, xyz, bonds):
    """Bond orders: the given ones, else estimated from the bond length."""
    out = []
    for b in bonds:
        i, j = int(b[0]), int(b[1])
        if len(b) > 2 and b[2]:
            out.append(float(b[2]))
            continue
        d = float(np.linalg.norm(np.asarray(xyz[i]) - np.asarray(xyz[j])))
        r = d / (_cov(els[i]) + _cov(els[j]))
        if els[i] in METALS or els[j] in METALS or "H" in (els[i], els[j]):
            out.append(1.0)
        elif r < 0.82:
            out.append(3.0)
        elif r < 0.895:
            out.append(2.0)
        elif r < 0.95:
            out.append(1.5)
        else:
            out.append(1.0)
    return out


def _nbrs(n, bonds):
    nb = [[] for _ in range(n)]
    for b in bonds:
        i, j = int(b[0]), int(b[1])
        nb[i].append(j)
        nb[j].append(i)
    return nb


def _steric(el, nb_count, pi):
    """Number of electron domains (ligands + lone pairs) around an atom: sets its ideal geometry."""
    if el in METALS:
        return max(nb_count, 1)
    if el in ("H", "F", "Cl", "Br", "I") and nb_count <= 1:
        return 1
    if el in ("B", "Al", "Ga"):
        return max(nb_count, 3 - int(round(pi)))
    if nb_count > 4:
        return nb_count
    return max(nb_count, 4 - int(round(pi)))


def _ideal_length(e1, e2, order=1.0):
    if "H" in (e1, e2):
        other = e2 if e1 == "H" else e1
        table = {"C": 1.09, "N": 1.01, "O": 0.96, "B": 1.19, "Si": 1.48, "P": 1.42, "S": 1.34, "H": 0.74}
        if other in table:
            return table[other]
    f = {1.0: 1.0, 1.5: 0.915, 2.0: 0.875, 3.0: 0.785}.get(float(order), 1.0)
    if (e1 in METALS) != (e2 in METALS):
        f *= 0.93      # Cordero's metal radii run long for dative bonds in complexes
    return (_cov(e1) + _cov(e2)) * f


def _free_direction(els, xyz, bonds, at, steric=None):
    """A direction for a new ligand on atom `at`: the free vertex of its ideal polyhedron farthest from other atoms."""
    xyz = np.asarray(xyz, float)
    nb = _nbrs(len(els), bonds)[at]
    orders = _orders(els, xyz, bonds)
    pi = sum(o - 1 for b, o in zip(bonds, orders) if at in (int(b[0]), int(b[1])))
    dirs = np.array([_unit(xyz[j] - xyz[at]) for j in nb]).reshape(-1, 3)
    n = steric or _steric(els[at], len(nb) + 1, pi)
    n = max(n, len(nb) + 1)
    ref = None
    if len(nb) == 1:
        nn = [k for k in _nbrs(len(els), bonds)[nb[0]] if k != at]
        if nn:
            ref = _unit(xyz[nn[0]] - xyz[nb[0]])
    V, used, rms = _fit_polyhedron(dirs, n, ref, els[at] in METALS)
    free = [k for k in range(len(V)) if k not in used]
    if not free or (len(nb) >= 2 and rms > 0.5):
        # fall back: the direction on a sphere farthest from the existing bonds
        P = _polyhedra(60)[0]
        score = [min([math.acos(max(-1, min(1, float(np.dot(p, d))))) for d in dirs] or [math.pi]) for p in P]
        return P[int(np.argmax(score))]
    others = np.delete(xyz, [at] + nb, 0) if len(xyz) > 1 else np.zeros((0, 3))
    best, bscore = None, -1e9
    for k in free:
        pos = xyz[at] + V[k] * 1.5
        sc = float(np.min(np.linalg.norm(others - pos, axis=1))) if len(others) else 0.0
        if sc > bscore + 1e-6:
            best, bscore = V[k], sc
    return _unit(best)


def _result(els, xyz, bonds, extra=None):
    out = {"atoms": [[e, float(x), float(y), float(z)] for e, (x, y, z) in zip(els, np.asarray(xyz, float).reshape(-1, 3))],
           "bonds": [[int(b[0]), int(b[1]), float(b[2]) if len(b) > 2 else 1.0] for b in bonds]}
    if extra:
        out.update(extra)
    return out


def _unpack(p):
    atoms = p.get("atoms") or []
    els = [_sym(_z(a[0])) for a in atoms]
    xyz = np.array([[float(a[1]), float(a[2]), float(a[3])] for a in atoms], float).reshape(-1, 3)
    bonds = [[int(b[0]), int(b[1]), float(b[2]) if len(b) > 2 else 1.0] for b in (p.get("bonds") or [])]
    return els, xyz, bonds


def cmd_attach(p):
    """A new atom of `element` bonded to atom `at` (or alone at `pos` when at is null)."""
    els, xyz, bonds = _unpack(p)
    el = _sym(_z(p.get("element", "C")))
    at = p.get("at")
    order = float(p.get("order", 1))
    if at is None or not len(els):
        pos = np.asarray(p.get("pos", [0, 0, 0]), float)
        els.append(el)
        xyz = np.vstack([xyz, pos])
        return _result(els, xyz, bonds, {"new": len(els) - 1})
    at = int(at)
    d = _free_direction(els, xyz, bonds, at)
    pos = xyz[at] + d * _ideal_length(els[at], el, order)
    els.append(el)
    xyz = np.vstack([xyz, pos])
    bonds.append([at, len(els) - 1, order])
    return _result(els, xyz, bonds, {"new": len(els) - 1})


def cmd_setel(p):
    """Atom `at` becomes `element`. A terminal atom moves along its bond to the new bond length; with fix_h, the
    hydrogens on it are taken off and put back as its new valence asks (so C-H3 clicked to O becomes O-H)."""
    els, xyz, bonds = _unpack(p)
    at = int(p["at"])
    el = _sym(_z(p.get("element", "C")))
    els[at] = el
    nbrs = [b[1] if b[0] == at else b[0] for b in bonds if at in (b[0], b[1])]
    heavy = [j for j in nbrs if els[j] != "H"]
    if len(nbrs) == 1:   # terminal: the new bond length
        j = nbrs[0]
        order = next(b[2] for b in bonds if at in (b[0], b[1]))
        d = xyz[at] - xyz[j]
        r = float(np.linalg.norm(d)) or 1.0
        xyz[at] = xyz[j] + d / r * _ideal_length(els[j], el, order)
    if p.get("fix_h", True) and el != "H" and el in VALENCE and el not in METALS:
        drop = sorted(j for j in nbrs if els[j] == "H" and len([b for b in bonds if j in (b[0], b[1])]) == 1)
        if drop:
            keep = [i for i in range(len(els)) if i not in set(drop)]
            remap = {old: new for new, old in enumerate(keep)}
            els = [els[i] for i in keep]
            xyz = xyz[keep]
            bonds = [[remap[b[0]], remap[b[1]], b[2]] for b in bonds if b[0] in remap and b[1] in remap]
            at = remap[at]
        r = cmd_addh({"atoms": [[e, *x] for e, x in zip(els, xyz.tolist())], "bonds": bonds, "only": [at]})
        r["at"] = at
        return r
    return _result(els, xyz, bonds, {"at": at})


def cmd_addh(p):
    """Hydrogens on main-group atoms with open valences (bond orders from the bonds, or from the bond lengths)."""
    els, xyz, bonds = _unpack(p)
    only = p.get("only")
    orders = _orders(els, xyz, bonds)
    bonds = [[b[0], b[1], o] for b, o in zip(bonds, orders)]
    n0 = len(els)
    targets = range(n0) if only is None else [int(i) for i in only]
    added = 0
    for at in targets:
        el = els[at]
        if el not in VALENCE or el == "H":
            continue
        used = sum(b[2] for b in bonds if at in (b[0], b[1]))
        nb = sum(1 for b in bonds if at in (b[0], b[1]))
        val = VALENCE[el]
        if el in ("P", "S", "Se", "Te", "As", "Sb", "I", "Br", "Cl") and used > val:
            continue   # hypervalent: leave it
        nh = int(round(val - used))
        if el == "B" and nb == 0:
            nh = 3
        pi = sum(b[2] - 1 for b in bonds if at in (b[0], b[1]))
        for _ in range(max(nh, 0)):
            nbc = sum(1 for b in bonds if at in (b[0], b[1]))
            d = _free_direction(els, xyz, bonds, at, _steric(el, nbc + 1 + max(nh - 1, 0) * 0, pi) if nbc == 0 else None)
            if nbc == 0:
                d = _polyhedra(_steric(el, nh, pi))[0][0] if False else d
            pos = xyz[at] + d * _ideal_length(el, "H")
            els.append("H")
            xyz = np.vstack([xyz, pos])
            bonds.append([at, len(els) - 1, 1.0])
            added += 1
    return _result(els, xyz, bonds, {"added": added})


# ------------- clean-up force field
def _lbfgs(fg, x0, fixed_mask=None, maxiter=400, gtol=1e-3, m=8, callback=None):
    x = x0.copy()
    f, g = fg(x)
    if fixed_mask is not None:
        g[fixed_mask] = 0
    S, Y = [], []
    for it in range(maxiter):
        if np.max(np.abs(g)) < gtol:
            break
        q = g.copy()
        al = []
        for s, y in reversed(list(zip(S, Y))):
            r = 1.0 / np.dot(y, s)
            a = r * np.dot(s, q)
            q -= a * y
            al.append((a, r, s, y))
        if S:
            q *= np.dot(S[-1], Y[-1]) / np.dot(Y[-1], Y[-1])
        else:
            q *= 0.05 / max(np.max(np.abs(g)), 1e-9)
        for a, r, s, y in reversed(al):
            b = r * np.dot(y, q)
            q += s * (a - b)
        dvec = -q
        if fixed_mask is not None:
            dvec[fixed_mask] = 0
        if np.dot(dvec, g) >= 0:
            dvec = -g * 0.05 / max(np.max(np.abs(g)), 1e-9)
            S, Y = [], []
        # limit the step to 0.3 A per coordinate
        mx = np.max(np.abs(dvec))
        if mx > 0.3:
            dvec *= 0.3 / mx
        t = 1.0
        while True:
            xn = x + t * dvec
            fn, gn = fg(xn)
            if fn <= f + 1e-4 * t * np.dot(g, dvec) or t < 1e-4:
                break
            t *= 0.5
        if fixed_mask is not None:
            gn[fixed_mask] = 0
        s, y = xn - x, gn - g
        if np.dot(s, y) > 1e-10:
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        x, f, g = xn, fn, gn
        if callback is not None:
            callback(x, f, g)
    return x, f, it


def _ff_terms(els, xyz, bonds, torsions=False):
    n = len(els)
    orders = _orders(els, xyz, bonds)
    nb = _nbrs(n, bonds)
    pairs, r0, k = [], [], []
    for b, o in zip(bonds, orders):
        pairs.append((b[0], b[1]))
        r0.append(_ideal_length(els[b[0]], els[b[1]], o))
        k.append(1.0)
    # angles as 1-3 distances from each centre's ideal polyhedron
    oop = []
    trigonal = set()
    for c in range(n):
        lig = nb[c]
        if len(lig) < 2:
            continue
        pi = sum(o - 1 for b, o in zip(bonds, orders) if c in (b[0], b[1]))
        nst = _steric(els[c], len(lig), pi)
        if nst == 3 and els[c] not in METALS:
            trigonal.add(c)
        dirs = np.array([_unit(xyz[j] - xyz[c]) for j in lig])
        if len(lig) > 8:
            continue
        V, perm, rms = _fit_polyhedron(dirs, max(nst, len(lig)), None, els[c] in METALS)
        for a in range(len(lig)):
            for b2 in range(a + 1, len(lig)):
                i, j = lig[a], lig[b2]
                cosang = float(np.dot(V[perm[a]], V[perm[b2]]))
                ri = _ideal_length(els[c], els[i], 1.0)
                rj = _ideal_length(els[c], els[j], 1.0)
                for bb, o in zip(bonds, orders):
                    if {bb[0], bb[1]} == {c, i}:
                        ri = _ideal_length(els[c], els[i], o)
                    if {bb[0], bb[1]} == {c, j}:
                        rj = _ideal_length(els[c], els[j], o)
                d = math.sqrt(max(ri * ri + rj * rj - 2 * ri * rj * cosang, 0.01))
                pairs.append((i, j))
                r0.append(d)
                k.append(0.3 if els[c] not in METALS else 0.15)
        if len(lig) == 3 and nst == 3:
            oop.append((c, lig[0], lig[1], lig[2]))
    # torsions about double bonds, and single bonds between two sp2 centres (conjugation): keep the substituents
    # in plane (1-4 planarity as an improper)
    for b, o in zip(bonds, orders):
        if o >= 1.5 or (b[0] in trigonal and b[1] in trigonal):
            i, j = b[0], b[1]
            for a in nb[i]:
                if a == j:
                    continue
                for d in nb[j]:
                    if d == i or d == a:
                        continue
                    oop.append((None, a, i, j, d))
    # repulsion between atoms more than two bonds apart
    close = set()
    for i in range(n):
        close.add((i, i))
        for j in nb[i]:
            close.add((min(i, j), max(i, j)))
            for l in nb[j]:
                close.add((min(i, l), max(i, l)))
    rep = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in close]
    rep_d = [(_cov(els[i]) + _cov(els[j])) * 1.0 + 1.25 for i, j in rep]
    # threefold torsions about single bonds between tetrahedral centres (staggered conformations)
    tors = []
    if torsions:
        for b, o in zip(bonds, orders):
            i, j = b[0], b[1]
            if o >= 1.5 or i in trigonal or j in trigonal or els[i] in METALS or els[j] in METALS:
                continue
            A = [a for a in nb[i] if a != j]
            D = [d for d in nb[j] if d != i]
            if not A or not D or len(nb[i]) < 3 or len(nb[j]) < 3:
                continue
            v = 0.06 / (len(A) * len(D))
            tors.extend((a, i, j, d, v) for a in A for d in D if a != d)
    return (np.array(pairs, int).reshape(-1, 2), np.array(r0), np.array(k), oop,
            np.array(rep, int).reshape(-1, 2), np.array(rep_d), tors)


def _ff_energy(x, terms, n):
    pairs, r0, kk, oop, rep, rep_d = terms[:6]
    tors = terms[6] if len(terms) > 6 else ()
    X = x.reshape(n, 3)
    g = np.zeros_like(X)
    e = 0.0
    if len(pairs):
        d = X[pairs[:, 1]] - X[pairs[:, 0]]
        r = np.linalg.norm(d, axis=1)
        dr = r - r0
        e += float(np.sum(kk * dr * dr))
        f = (2 * kk * dr / np.maximum(r, 1e-9))[:, None] * d
        np.add.at(g, pairs[:, 1], f)
        np.add.at(g, pairs[:, 0], -f)
    if len(rep):
        d = X[rep[:, 1]] - X[rep[:, 0]]
        r = np.linalg.norm(d, axis=1)
        m = r < rep_d
        if np.any(m):
            dr = r[m] - rep_d[m]
            e += float(np.sum(0.1 * dr * dr))
            f = (2 * 0.1 * dr / np.maximum(r[m], 1e-9))[:, None] * d[m]
            np.add.at(g, rep[m, 1], f)
            np.add.at(g, rep[m, 0], -f)
    for t in oop:
        if t[0] is not None:
            c, a, b, d_ = t
            pts = (c, a, b, d_)
        else:
            _, a, b, c, d_ = t
            pts = (a, b, c, d_)
        p0, p1, p2, p3 = (X[i] for i in pts)
        # signed volume of the tetrahedron spanned by the four points
        u, v, w = p1 - p0, p2 - p0, p3 - p0
        vol = float(np.dot(u, np.cross(v, w)))
        kv = 0.5
        e += kv * vol * vol
        gu = np.cross(v, w)
        gv = np.cross(w, u)
        gw = np.cross(u, v)
        fac = 2 * kv * vol
        g[pts[1]] += fac * gu
        g[pts[2]] += fac * gv
        g[pts[3]] += fac * gw
        g[pts[0]] -= fac * (gu + gv + gw)
    for a, b, c, d_, v in tors:
        # E = v (1 + cos 3 phi), phi the a-b-c-d dihedral (Blondel and Karplus gradient)
        b1, b2, b3 = X[b] - X[a], X[c] - X[b], X[d_] - X[c]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        l2 = float(np.dot(b2, b2))
        q1, q2 = float(np.dot(n1, n1)), float(np.dot(n2, n2))
        if q1 < 1e-10 or q2 < 1e-10 or l2 < 1e-10:
            continue
        lb = math.sqrt(l2)
        phi = math.atan2(lb * float(np.dot(b1, n2)), float(np.dot(n1, n2)))
        e += v * (1 + math.cos(3 * phi))
        dE = -3 * v * math.sin(3 * phi)
        ga = -lb / q1 * n1
        gd = lb / q2 * n2
        s1, s3 = float(np.dot(b1, b2)) / l2, float(np.dot(b3, b2)) / l2
        gb = (-s1 - 1) * ga + s3 * gd
        gc = -(ga + gb + gd)
        g[a] += dE * ga
        g[b] += dE * gb
        g[c] += dE * gc
        g[d_] += dE * gd
    return e, g.ravel()


def cmd_clean(p):
    """A quick force-field clean-up (bond lengths from covalent radii and bond orders, angles from VSEPR or the
    closest ideal polyhedron, planar sp2 centres, non-bonded repulsion). Atoms in `fixed` stay put."""
    els, xyz, bonds = _unpack(p)
    n = len(els)
    if n < 2:
        return _result(els, xyz, bonds)
    if not bonds:
        bonds = [[b[0], b[1], 1.0] for b in bonds_of(els, xyz)]
    fixed = set(int(i) for i in (p.get("fixed") or []))
    x = xyz.ravel().copy()
    # small random push so perfectly flat or linear starts can leave the plane
    rng = np.random.default_rng(7)
    x += rng.normal(0, 0.01, x.shape) * np.repeat([0.0 if i in fixed else 1.0 for i in range(n)], 3)
    mask = np.zeros(3 * n, bool)
    for i in fixed:
        mask[3 * i:3 * i + 3] = True
    e = None
    for rnd in range(3):        # rebuild the angle targets as the assignment settles
        terms = _ff_terms(els, x.reshape(n, 3), bonds)
        x, e, it = _lbfgs(lambda v: _ff_energy(v, terms, n), x, mask, maxiter=int(p.get("maxiter", 300)))
    X = x.reshape(n, 3)
    if not fixed:
        X -= X.mean(0) - xyz.mean(0)
    return _result(els, X, bonds, {"energy": e})


def _side(n, bonds, a, b):
    """Atoms reachable from b without crossing the bond a-b (None if a is reachable: a ring)."""
    nb = _nbrs(n, bonds)
    seen = {b}
    stack = [b]
    while stack:
        i = stack.pop()
        for j in nb[i]:
            if i == b and j == a:
                continue
            if j == a:
                return None
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def _measure(X, sel):
    if len(sel) == 2:
        return float(np.linalg.norm(X[sel[1]] - X[sel[0]]))
    if len(sel) == 3:
        u, v = X[sel[0]] - X[sel[1]], X[sel[2]] - X[sel[1]]
        return math.degrees(math.acos(max(-1, min(1, np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))))
    b0, b1, b2 = X[sel[0]] - X[sel[1]], X[sel[2]] - X[sel[1]], X[sel[3]] - X[sel[2]]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    # IUPAC sign
    b1u = _unit(b1)
    m1 = np.cross(n1, b1u)
    return math.degrees(math.atan2(np.dot(m1, n2), np.dot(n1, n2))) * -1


def cmd_setgeom(p):
    """Set a bond length (2 atoms), angle (3) or dihedral (4): the part on the side of the last atom moves."""
    els, X, bonds = _unpack(p)
    sel = [int(i) for i in p["sel"]]
    val = float(p["value"])
    n = len(els)
    a, b = sel[-2], sel[-1]
    move = _side(n, bonds, a, b) if any({a, b} == {bb[0], bb[1]} for bb in bonds) else None
    if move is None:
        move = [b]           # in a ring or not bonded: move the last atom only
    move = np.array(move, int)
    if len(sel) == 2:
        d = _unit(X[b] - X[a])
        shift = d * (val - _measure(X, sel))
        X[move] += shift
    elif len(sel) == 3:
        c = sel[1]
        u, v = X[sel[0]] - X[c], X[b] - X[c]
        axis = np.cross(u, v)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, [1, 0, 0] if abs(_unit(u)[0]) < 0.9 else [0, 1, 0])
        ang = math.radians(val - _measure(X, sel))
        R = _axis_rot(axis, ang)
        X[move] = (X[move] - X[c]) @ R.T + X[c]
    else:
        j, k = sel[1], sel[2]
        move = _side(n, bonds, j, k) if any({j, k} == {bb[0], bb[1]} for bb in bonds) else None
        if move is None:
            raise ValueError("The middle bond of this dihedral is in a ring; it cannot be twisted on its own.")
        move = np.array([m for m in move if m != k], int)
        cur = _measure(X, sel)
        ang = math.radians(val - cur)
        R = _axis_rot(X[k] - X[j], -ang)
        X[move] = (X[move] - X[k]) @ R.T + X[k]
        if abs(_measure(X, sel) - val) > 0.5 and abs(abs(_measure(X, sel) - val) - 360) > 0.5:
            R = _axis_rot(X[k] - X[j], 2 * ang)
            X[move] = (X[move] - X[k]) @ R.T + X[k]
    return _result(els, X, bonds, {"value": _measure(X, sel)})


def cmd_measure(p):
    els, X, bonds = _unpack(p)
    return {"value": _measure(X, [int(i) for i in p["sel"]])}


_FRAGS = None


def _fragments():
    global _FRAGS
    if _FRAGS is None:
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "dftfrag.json")) as fh:
            _FRAGS = json.load(fh)
    return _FRAGS


def cmd_fragments(p):
    fr = _fragments()
    return [{"name": k, "label": v.get("label", k), "group": v.get("group", "")} for k, v in fr.items()]


def cmd_fragment(p):
    """A group or ligand from the library bonded to atom `at`. A clicked hydrogen (or other terminal atom on a
    single bond) is replaced. Each library entry has a dummy position X (where the atom it binds sits) and its
    donor atoms; monodentate groups get the bond length from covalent radii."""
    els, X, bonds = _unpack(p)
    fr = _fragments().get(p["name"])
    if fr is None:
        raise ValueError("Unknown fragment " + str(p["name"]))
    F = np.array([a[1:4] for a in fr["atoms"]], float)
    fels = [a[0] for a in fr["atoms"]]
    fbonds = [list(b) for b in fr["bonds"]]
    dummy = np.array(fr["dummy"], float)
    donors = fr["donors"]
    at = p.get("at")
    if at is None or not len(els):
        # alone: centred at pos
        pos = np.asarray(p.get("pos", [0, 0, 0]), float)
        n0 = len(els)
        els += fels
        X = np.vstack([X.reshape(-1, 3), F - F.mean(0) + pos])
        bonds += [[n0 + b[0], n0 + b[1], b[2]] for b in fbonds]
        return _result(els, X, bonds, {"new": list(range(n0, len(els)))})
    at = int(at)
    nb = _nbrs(len(els), bonds)
    if len(nb[at]) == 1 and els[at] in ("H", "F", "Cl", "Br", "I") and len(els) > 1:
        # replace a terminal atom: its partner becomes the anchor
        partner = nb[at][0]
        direction = _unit(X[at] - X[partner])
        keep = [i for i in range(len(els)) if i != at]
        remap = {o: k for k, o in enumerate(keep)}
        els = [els[i] for i in keep]
        X = X[keep]
        bonds = [[remap[b[0]], remap[b[1]], b[2]] for b in bonds if at not in (b[0], b[1])]
        at = remap[partner]
    else:
        direction = _free_direction(els, X, bonds, at)
    # place: X (dummy) on the anchor atom, the vector dummy -> donor centre along `direction`
    dc = F[donors].mean(0)
    v = _unit(dc - dummy)
    R = _rot_onto(v, direction)
    G = (F - dummy) @ R.T
    if len(donors) == 1 and fr.get("group") == "Groups":
        L = _ideal_length(els[at], fels[donors[0]], fr.get("order", 1.0))
        G = G - G[donors[0]] + direction * L
    G = G + X[at]
    # spin about the bond to keep clear of the rest of the molecule
    others = X
    best, bestG = -1e9, G
    for k in range(24):
        Rk = _axis_rot(direction, 2 * math.pi * k / 24)
        Gk = (G - X[at]) @ Rk.T + X[at]
        dmin = float(np.min(np.linalg.norm(Gk[:, None, :] - others[None, :, :], axis=2))) if len(others) > 1 else 0
        # count only atoms other than the anchor
        dd = np.linalg.norm(Gk[:, None, :] - np.delete(others, at, 0)[None, :, :], axis=2) if len(others) > 1 else np.ones((1, 1)) * 9
        sc = float(np.sum(np.minimum(dd, 3.0)))
        if sc > best:
            best, bestG = sc, Gk
    n0 = len(els)
    els += fels
    X = np.vstack([X, bestG])
    bonds += [[n0 + b[0], n0 + b[1], b[2]] for b in fbonds]
    for d in donors:
        bonds.append([at, n0 + d, fr.get("order", 1.0) if len(donors) == 1 else 1.0])
    return _result(els, X, bonds, {"new": list(range(n0, len(els)))})


_SMI_ORGANIC = {"B": [3], "C": [4], "N": [3, 5], "O": [2], "P": [3, 5], "S": [2, 4, 6], "F": [1], "Cl": [1], "Br": [1], "I": [1]}


def _parse_smiles(smi):
    """SMILES -> (elements, bonds [i, j, order], charges, explicit H counts per atom, has_stereo).
    Handles the organic subset, bracket atoms, branches, ring closures (also %nn), aromatic atoms and dots."""
    els, aromatic, charges, hcount, bracket = [], [], [], [], []
    bonds = []
    stack = []
    prev = None
    pending = None        # bond symbol before the next atom
    rings = {}
    stereo = False
    i = 0
    n = len(smi)

    def add_atom(el, arom, charge=0, h=None, br=False):
        nonlocal prev, pending
        els.append(el)
        aromatic.append(arom)
        charges.append(charge)
        hcount.append(h)
        bracket.append(br)
        k = len(els) - 1
        if prev is not None:
            bonds.append([prev, k, _bond_order(pending, aromatic[prev], arom)])
        prev = k
        pending = None

    def _bond_order(sym, a1, a2):
        if sym == "=":
            return 2.0
        if sym == "#":
            return 3.0
        if sym == "$":
            return 4.0
        if sym == ":":
            return 1.5
        if sym in ("-", "/", "\\"):
            return 1.0
        return 1.5 if (a1 and a2) else 1.0

    while i < n:
        c = smi[i]
        if c in " \t\n":
            break
        if c == "(":
            stack.append(prev)
            i += 1
        elif c == ")":
            prev = stack.pop()
            i += 1
        elif c in "-=#$:/\\":
            if c in "/\\":
                stereo = True
            pending = c
            i += 1
        elif c == ".":
            prev = None
            pending = None
            i += 1
        elif c.isdigit() or c == "%":
            if c == "%":
                num = int(smi[i + 1:i + 3])
                i += 3
            else:
                num = int(c)
                i += 1
            if num in rings:
                j, sym = rings.pop(num)
                bonds.append([j, prev, _bond_order(pending or sym, aromatic[j], aromatic[prev])])
                pending = None
            else:
                rings[num] = (prev, pending)
                pending = None
        elif c == "[":
            j = smi.index("]", i)
            body = smi[i + 1:j]
            m = re.match(r"(\d*)([A-Z][a-z]?|[bcnopsei]|se|as|\*)(@*)(H\d*)?([+-]+\d*|[+-]\d+)?(?::\d+)?$", body)
            if not m:
                raise ValueError(f"Cannot read the bracket atom [{body}].")
            sym = m.group(2)
            if m.group(3):
                stereo = True
            arom = sym[0].islower()
            el = "C" if sym == "*" else sym[0].upper() + sym[1:]
            h = 0
            if m.group(4):
                h = int(m.group(4)[1:] or 1)
            ch = 0
            if m.group(5):
                g = m.group(5)
                if g[1:].isdigit():
                    ch = int(g[1:]) * (1 if g[0] == "+" else -1)
                else:
                    ch = g.count("+") - g.count("-")
            _z(el)
            add_atom(el, arom, ch, h, True)
            i = j + 1
        else:
            two = smi[i:i + 2]
            if two in ("Cl", "Br"):
                add_atom(two, False)
                i += 2
            elif c in "BCNOPSFI":
                add_atom(c, False)
                i += 1
            elif c in "bcnops":
                add_atom(c.upper(), True)
                i += 1
            else:
                raise ValueError(f"Unexpected character {c!r} in the SMILES.")
    if rings:
        raise ValueError("A ring is not closed: ring bond " + ", ".join(str(k) for k in rings) + ".")
    if stack:
        raise ValueError("A branch is not closed.")
    # implicit hydrogens for the organic subset
    for k, el in enumerate(els):
        if bracket[k]:
            continue
        mine = [b for b in bonds if k in (b[0], b[1])]
        used = sum(1.0 if b[2] == 1.5 else b[2] for b in mine)
        if aromatic[k]:      # one valence goes to the ring's pi system: c in benzene has 1 H, n(C) none
            hcount[k] = max(0, int(round(_SMI_ORGANIC.get(el, [0])[0] - used - 1)))
            continue
        val = next((v for v in _SMI_ORGANIC.get(el, [0]) if v >= used), None)
        hcount[k] = max(0, int(round((val if val is not None else used) - used)))
    return els, bonds, charges, hcount, stereo


def cmd_smiles(p):
    """A 3D structure from SMILES, without RDKit: the graph (with hydrogens) is laid out from the eigenvectors of its
    Laplacian, then relaxed with the builder's force field (several starts; the lowest energy wins).
    Stereo marks (@, /, \\) are not followed."""
    smi = (p.get("smiles") or "").strip()
    if not smi:
        raise ValueError("Type a SMILES string.")
    els, bonds, charges, hcount, stereo = _parse_smiles(smi)
    n = len(els)
    if n + sum(hcount) > 400:
        raise ValueError("That molecule is too large for the quick builder (over 400 atoms).")
    A = np.zeros((n, n))
    for i, j, _ in bonds:
        A[i, j] = A[j, i] = 1.0
    # connected pieces are embedded side by side
    comp = [-1] * n
    pieces = []
    for s0 in range(n):
        if comp[s0] >= 0:
            continue
        stack, members = [s0], []
        comp[s0] = len(pieces)
        while stack:
            i = stack.pop()
            members.append(i)
            for j in np.nonzero(A[i])[0]:
                if comp[j] < 0:
                    comp[j] = len(pieces)
                    stack.append(int(j))
        pieces.append(sorted(members))
    best = None
    rng = np.random.default_rng(11)
    for trial in range(4):
        # the heavy-atom skeleton: Laplacian eigenvectors, then the force field
        X = np.zeros((n, 3))
        offset = 0.0
        for members in pieces:
            m = len(members)
            if m == 1:
                X[members[0]] = [offset, 0, 0]
                offset += 3.5
                continue
            sub = A[np.ix_(members, members)]
            L = np.diag(sub.sum(1)) - sub
            w, V = np.linalg.eigh(L)
            Y = V[:, 1:4] if m > 3 else np.hstack([V[:, 1:m], np.zeros((m, 4 - m))])
            Y = Y - Y.mean(0)
            bl = [np.linalg.norm(Y[a] - Y[b]) for a in range(m) for b in range(a + 1, m) if sub[a, b]]
            Y *= 1.45 / max(np.mean(bl), 1e-6)
            Y += rng.normal(0, 0.2 + 0.15 * trial, Y.shape)
            Y[:, 0] += offset - Y[:, 0].min()
            offset = Y[:, 0].max() + 4.0
            X[members] = Y
        x = X.ravel()
        if n > 1:
            for rnd in range(4):
                terms = _ff_terms(els, x.reshape(n, 3), bonds)
                x, e, it = _lbfgs(lambda v: _ff_energy(v, terms, n), x, None, maxiter=400)
        # hydrogens where the heavy atoms' ideal polyhedra leave room
        E = list(els)
        XX = x.reshape(n, 3).copy()
        B = [list(b) for b in bonds]
        for k in range(n):
            pi = sum(b[2] - 1 for b in bonds if k in (b[0], b[1]))
            nb0 = sum(1 for b in bonds if k in (b[0], b[1]))
            steric = _steric(E[k], nb0 + hcount[k], pi)
            for _ in range(hcount[k]):
                d = _free_direction(E, XX, B, k, steric)
                E.append("H")
                XX = np.vstack([XX, XX[k] + d * _ideal_length(E[k], "H")])
                B.append([k, len(E) - 1, 1.0])
        N = len(E)
        x = XX.ravel()
        for rnd in range(3):
            terms = _ff_terms(E, x.reshape(N, 3), B)
            x, e, it = _lbfgs(lambda v: _ff_energy(v, terms, N), x, None, maxiter=400)
        if best is None or e < best[0]:
            best = (e, x.copy(), E, B)
    e, x, els, bonds = best
    X = x.reshape(len(els), 3)
    X -= X.mean(0)
    charge = int(sum(charges))
    nel = sum(_z(e) for e in els) - charge
    out = _result(els, X, bonds, {"charge": charge, "mult": 1 if nel % 2 == 0 else 2, "energy": e})
    if stereo:
        out["note"] = "Stereo marks (@, /, \\) are not followed: check the configuration."
    return out


def cmd_bonds(p):
    els, X, _ = _unpack(p)
    b = bonds_of(els, X)
    o = _orders(els, X, b)
    return {"bonds": [[i, j, oo] for (i, j), oo in zip(b, o)]}


def cmd_displace(p):
    """The last geometry of a file moved along normal mode `mode` so the largest atom displacement is `amount` A."""
    f = _FILES.get(p["file"])
    if not f or not f.get("freq"):
        raise ValueError("This file has no normal modes.")
    st = f["steps"][-1]
    X = np.array(st["xyz"], float)
    D = np.array(f["freq"]["modes"][int(p["mode"])], float)
    mx = np.max(np.linalg.norm(D, axis=1))
    X = X + D / mx * float(p.get("amount", 0.15)) * (1 if p.get("sign", 1) >= 0 else -1)
    els = st["elements"]
    b = bonds_of(els, X)
    return _result(els, X, [[i, j, 1.0] for i, j in b])


def cmd_forget(p):
    for name in p.get("names", []):
        _FILES.pop(name, None)
        _ORB.pop(name, None)
    return True



# ---------------------------------------------------------------- mass spectra
# isotopes: exact mass (u) and natural abundance (IUPAC/NIST); elements missing here use one peak at the mean mass
_ISO_TEXT = """
H 1.00782503207 .999885 2.0141017778 .000115
He 3.0160293 .00000134 4.00260325 .99999866
Li 6.015122795 .0759 7.01600455 .9241
Be 9.0121822 1
B 10.0129370 .199 11.0093054 .801
C 12 .9893 13.0033548378 .0107
N 14.0030740048 .99636 15.0001088982 .00364
O 15.99491461956 .99757 16.99913170 .00038 17.9991610 .00205
F 18.99840322 1
Ne 19.9924401754 .9048 20.99384668 .0027 21.991385114 .0925
Na 22.9897692809 1
Mg 23.985041700 .7899 24.98583692 .1000 25.982592929 .1101
Al 26.98153863 1
Si 27.9769265325 .92223 28.976494700 .04685 29.97377017 .03092
P 30.97376163 1
S 31.97207100 .9499 32.97145876 .0075 33.96786690 .0425 35.96708076 .0001
Cl 34.96885268 .7576 36.96590259 .2424
Ar 35.967545106 .003365 37.9627324 .000632 39.9623831225 .996003
K 38.96370668 .932581 39.96399848 .000117 40.96182576 .067302
Ca 39.96259098 .96941 41.95861801 .00647 42.9587666 .00135 43.9554818 .02086 45.9536926 .00004 47.952534 .00187
Sc 44.9559119 1
Ti 45.9526316 .0825 46.9517631 .0744 47.9479463 .7372 48.9478700 .0541 49.9447912 .0518
V 49.9471585 .0025 50.9439595 .9975
Cr 49.9460442 .04345 51.9405075 .83789 52.9406494 .09501 53.9388804 .02365
Mn 54.9380451 1
Fe 53.9396105 .05845 55.9349375 .91754 56.9353940 .02119 57.9332756 .00282
Co 58.9331950 1
Ni 57.9353429 .680769 59.9307864 .262231 60.9310560 .011399 61.9283451 .036345 63.9279660 .009256
Cu 62.9295975 .6915 64.9277895 .3085
Zn 63.9291422 .48268 65.9260334 .27975 66.9271273 .04102 67.9248442 .19024 69.9253193 .00631
Ga 68.9255736 .60108 70.9247013 .39892
Ge 69.9242474 .2038 71.9220758 .2731 72.9234589 .0776 73.9211778 .3672 75.9214026 .0783
As 74.9215965 1
Se 73.9224764 .0089 75.9192136 .0937 76.9199140 .0763 77.9173091 .2377 79.9165213 .4961 81.9166994 .0873
Br 78.9183371 .5069 80.9162906 .4931
Kr 77.9203648 .0035 79.9163790 .0228 81.9134836 .1158 82.914136 .1149 83.911507 .5700 85.91061073 .1730
Rb 84.911789738 .7217 86.909180527 .2783
Sr 83.913425 .0056 85.9092602 .0986 86.9088771 .0700 87.9056121 .8258
Y 88.9058483 1
Zr 89.9047044 .5145 90.9056458 .1122 91.9050408 .1715 93.9063152 .1738 95.9082734 .0280
Nb 92.9063781 1
Mo 91.906811 .1477 93.9050883 .0923 94.9058421 .1590 95.9046795 .1668 96.9060215 .0956 97.9054082 .2419 99.907477 .0967
Ru 95.907598 .0554 97.905287 .0187 98.9059393 .1276 99.9042195 .1260 100.9055821 .1706 101.9043493 .3155 103.905433 .1862
Rh 102.905504 1
Pd 101.905609 .0102 103.904036 .1114 104.905085 .2233 105.903486 .2733 107.903892 .2646 109.905153 .1172
Ag 106.905097 .51839 108.904752 .48161
Cd 105.906459 .0125 107.904184 .0089 109.9030021 .1249 110.9041781 .1280 111.9027578 .2413 112.9044017 .1222 113.9033585 .2873 115.904756 .0749
In 112.904058 .0429 114.903878 .9571
Sn 111.904818 .0097 113.902779 .0066 114.903342 .0034 115.901741 .1454 116.902952 .0768 117.901603 .2422 118.903308 .0859 119.9021947 .3258 121.903439 .0463 123.9052739 .0579
Sb 120.9038157 .5721 122.904214 .4279
Te 119.90402 .0009 121.9030439 .0255 122.90427 .0089 123.9028179 .0474 124.9044307 .0707 125.9033117 .1884 127.9044631 .3174 129.9062244 .3408
I 126.904473 1
Xe 123.905893 .000952 125.904274 .000890 127.9035313 .019102 128.9047794 .264006 129.9035080 .040710 130.9050824 .212324 131.9041535 .269086 133.9053945 .104357 135.907219 .088573
Cs 132.905451933 1
Ba 129.9063208 .00106 131.9050613 .00101 133.9045084 .02417 134.9056886 .06592 135.9045759 .07854 136.9058274 .11232 137.9052472 .71698
La 137.907112 .00090 138.9063533 .99910
Hf 173.940046 .0016 175.9414086 .0526 176.9432207 .1860 177.9436988 .2728 178.9458161 .1362 179.946550 .3508
Ta 179.9474648 .00012 180.9479958 .99988
W 179.946704 .0012 181.9482042 .2650 182.950223 .1431 183.9509312 .3064 185.9543641 .2843
Re 184.952955 .3740 186.9557531 .6260
Os 183.9524891 .0002 185.9538382 .0159 186.9557505 .0196 187.9558382 .1324 188.9581475 .1615 189.958447 .2626 191.9614807 .4078
Ir 190.960594 .373 192.9629264 .627
Pt 189.959932 .00014 191.961038 .00782 193.9626803 .32967 194.9647911 .33832 195.9649515 .25242 197.967893 .07163
Au 196.9665687 1
Hg 195.965833 .0015 197.966769 .0997 198.9682799 .1687 199.968326 .2310 200.9703023 .1318 201.970643 .2986 203.9734939 .0687
Tl 202.9723442 .2952 204.9744275 .7048
Pb 203.9730436 .014 205.9744653 .241 206.9758969 .221 207.9766521 .524
Bi 208.9803987 1
Th 232.0380553 1
U 234.0409521 .000054 235.0439299 .007204 238.0507882 .992742
"""
ISOTOPES = {}
for _line in _ISO_TEXT.strip().splitlines():
    _f = _line.split()
    _v = [float(x) for x in _f[1:]]
    _m, _a = np.array(_v[0::2]), np.array(_v[1::2])
    ISOTOPES[_f[0]] = (_m, _a / _a.sum())
ELECTRON = 0.000548579909

# the ion made from the molecule M: (label, formula change, charge per unit of z, whether z multiplies the change)
ADDUCTS = {
    "M+": ("[M]{z}+", {}, 1), "M-": ("[M]{z}−", {}, -1),
    "M+H": ("[M+{z}H]{z}+", {"H": 1}, 1), "M-H": ("[M−{z}H]{z}−", {"H": -1}, -1),
    "M+Na": ("[M+Na]+", {"Na": 1}, 1), "M+K": ("[M+K]+", {"K": 1}, 1), "M+NH4": ("[M+NH4]+", {"N": 1, "H": 4}, 1),
    "M+Cl": ("[M+Cl]−", {"Cl": 1}, -1), "M": ("M (neutral)", {}, 0),
}


# common abbreviations in formulas (Pr and Ac alone are the elements; write nPr, iPr, OAc)
ABBREV = [("Cp*", "C10H15"), ("tBu", "C4H9"), ("nBu", "C4H9"), ("iBu", "C4H9"), ("sBu", "C4H9"), ("Bu", "C4H9"),
          ("iPr", "C3H7"), ("nPr", "C3H7"), ("Mes", "C9H11"), ("Dipp", "C12H17"), ("Ph", "C6H5"), ("Me", "CH3"),
          ("Et", "C2H5"), ("Cy", "C6H11"), ("Cp", "C5H5"), ("Bn", "C7H7"), ("Tol", "C7H7"), ("OAc", "C2H3O2"),
          ("OTf", "CF3SO3"), ("Tf", "CF3SO2"), ("py", "C5H5N"), ("acac", "C5H7O2"), ("cod", "C8H12"), ("THF", "C4H8O"),
          ("MeCN", "C2H3N"), ("dppe", "C26H24P2"), ("dppf", "C34H28FeP2"), ("bpy", "C10H8N2"), ("phen", "C12H8N2")]


def _parse_formula(text):
    """C6H5Cl, Fe(C5H5)2, [Cu(PPh3)2]+, Cp*2Fe ... as {element: count}. Brackets nest; a trailing charge is ignored;
    the abbreviations in ABBREV are expanded."""
    text = re.sub(r"[\s·•.]+", "", text)
    for k, v in sorted(ABBREV, key=lambda kv: -len(kv[0])):
        text = re.sub(re.escape(k) + r"(?![a-z])", "(" + v + ")", text)
    text = re.sub(r"[+\-−]\d*$|\d*[+\-−]$", "", text.rstrip("]")) if re.search(r"[+\-−]\d*\]?$|\d*[+\-−]\]?$", text) else text
    text = text.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    pos = 0

    def group():
        nonlocal pos
        out = {}
        while pos < len(text):
            ch = text[pos]
            if ch == "(":
                pos += 1
                inner = group()
                if pos >= len(text) or text[pos] != ")":
                    raise ValueError("Unbalanced brackets in the formula.")
                pos += 1
                m = re.match(r"\d+", text[pos:])
                k = int(m.group(0)) if m else 1
                pos += len(m.group(0)) if m else 0
                for e, c in inner.items():
                    out[e] = out.get(e, 0) + c * k
            elif ch == ")":
                return out
            else:
                m = re.match(r"([A-Z][a-z]?)(\d*)", text[pos:])
                if not m:
                    raise ValueError(f"Cannot read the formula at '{text[pos:pos + 6]}'.")
                e = m.group(1)
                if e not in SYMBOLS and e != "D":
                    raise ValueError(f"Unknown element {e}.")
                out[e] = out.get(e, 0) + (int(m.group(2)) if m.group(2) else 1)
                pos += len(m.group(0))
        return out
    f = group()
    if "D" in f:    # deuterium: kept as its own "element"
        pass
    if not f:
        raise ValueError("Empty formula.")
    return f


def _hill(f):
    keys = sorted(f)
    if "C" in f:
        keys = ["C"] + (["H"] if "H" in f else []) + sorted(k for k in f if k not in ("C", "H"))
    return "".join(f"{k}{f[k] if f[k] != 1 else ''}" for k in keys if f[k] > 0)


def _iso_of(el):
    if el == "D":
        return np.array([2.0141017778]), np.array([1.0])
    if el in ISOTOPES:
        return ISOTOPES[el]
    return np.array([MASS[_z(el) - 1]]), np.array([1.0])


def _merge(m, p, tol):
    """Peaks closer than tol merged (abundance-weighted mass)."""
    o = np.argsort(m)
    m, p = m[o], p[o]
    out_m, out_p = [], []
    cm, cp = m[0] * p[0], p[0]
    last = m[0]
    for mi, pi in zip(m[1:], p[1:]):
        if mi - last <= tol:
            cm += mi * pi
            cp += pi
        else:
            out_m.append(cm / cp)
            out_p.append(cp)
            cm, cp = mi * pi, pi
        last = mi
    out_m.append(cm / cp)
    out_p.append(cp)
    return np.array(out_m), np.array(out_p)


def _convolve(a, b, tol, prune, keep):
    m = (a[0][:, None] + b[0][None, :]).ravel()
    p = (a[1][:, None] * b[1][None, :]).ravel()
    s = p > prune * p.max()
    m, p = _merge(m[s], p[s], tol)
    if len(p) > keep:
        top = np.argsort(p)[-keep:]
        m, p = m[top], p[top]
    return m, p


def isotope_pattern(formula, tol=1e-4, prune=1e-7, keep=4000):
    """Fine-structure isotope pattern of a formula: (masses, abundances), merged within tol u."""
    dist = (np.array([0.0]), np.array([1.0]))
    for el, n in formula.items():
        if n <= 0:
            continue
        one = _iso_of(el)
        # binary powers of the single-atom pattern
        acc, base = None, one
        while n:
            if n & 1:
                acc = base if acc is None else _convolve(acc, base, tol, prune, keep)
            n >>= 1
            if n:
                base = _convolve(base, base, tol, prune, keep)
        dist = _convolve(dist, acc, tol, prune, keep)
    return dist


def _mono(formula):
    return sum(_iso_of(e)[0][np.argmax(_iso_of(e)[1])] * n for e, n in formula.items())


def _avg(formula):
    return sum(float(np.dot(*_iso_of(e))) * n for e, n in formula.items())


def _ion(formula, adduct, z):
    """The ion's formula and charge for a neutral formula and an adduct key."""
    label, delta, sign = ADDUCTS[adduct]
    zz = max(1, int(z)) if "{z}" in label else 1
    f = dict(formula)
    for e, c in delta.items():
        f[e] = f.get(e, 0) + c * zz
    if any(v < 0 for v in f.values()):
        raise ValueError("The adduct removes more atoms than the formula has.")
    charge = sign * zz
    lab = label.replace("{z}H", f"{zz if zz > 1 else ''}H").replace("]{z}", "]" + (str(zz) if zz > 1 else ""))
    return {k: v for k, v in f.items() if v}, charge, lab


def _mz(mass, charge):
    if charge == 0:
        return mass
    return (mass - charge * ELECTRON) / abs(charge)


def _profile(m, p, fwhm, lo=None, hi=None, npts=4000):
    """Gaussian peaks of the given FWHM (u) on a grid, the tallest at 100."""
    lo = m.min() - 4 * fwhm - 0.5 if lo is None else lo
    hi = m.max() + 4 * fwhm + 0.5 if hi is None else hi
    step = max((hi - lo) / npts, fwhm / 8)
    x = np.arange(lo, hi + step, step)
    s = fwhm / 2.3548200450309493
    y = np.zeros_like(x)
    for mi, pi in zip(m, p):
        i0, i1 = np.searchsorted(x, [mi - 5 * s, mi + 5 * s])
        y[i0:i1] += pi * np.exp(-0.5 * ((x[i0:i1] - mi) / s) ** 2)
    if y.max() > 0:
        y *= 100 / y.max()
    return x, y


def _centroids(m, p, fwhm):
    """The peaks an instrument of this resolution would report: neighbours within FWHM/2 merged."""
    cm, cp = _merge(m, p, fwhm / 2)
    cp = cp * 100 / cp.max()
    keep = cp >= 0.01
    return cm[keep], cp[keep]


def _fwhm_at(mz, p):
    if p.get("resolution_kind") == "power":
        return max(mz / max(float(p.get("resolution", 20000)), 1.0), 1e-5)
    return max(float(p.get("resolution", 0.1)), 1e-5)


def _formula_of(els, idx=None):
    f = {}
    for i in (range(len(els)) if idx is None else idx):
        f[els[i]] = f.get(els[i], 0) + 1
    return f


def _ion_record(f, adduct, z, p, atoms=None, ways=1):
    fi, charge, lab = _ion(f, adduct, z)
    m, a = isotope_pattern(fi)
    mz = np.array([_mz(x, charge) for x in m])
    top = int(np.argmax(a))
    return {"formula": _hill(f), "ion": lab.replace("M", _hill(f)) if lab != "M (neutral)" else _hill(f), "ion_formula": _hill(fi),
            "charge": charge, "mono": _mz(_mono(fi), charge), "most": float(mz[top]), "avg": _mz(_avg(fi), charge),
            "nominal": int(round(_mz(sum(round(_iso_of(e)[0][np.argmax(_iso_of(e)[1])]) * n for e, n in fi.items()), charge) if charge else sum(round(_iso_of(e)[0][np.argmax(_iso_of(e)[1])]) * n for e, n in fi.items()))),
            "atoms": atoms, "ways": ways, "_m": mz, "_p": a}


def _fragments_by_bonds(n, bonds, max_single, max_multi, limit=200000):
    """Atom sets left when up to max_single single and max_multi multiple bonds are cut: {frozenset: ways}."""
    from itertools import combinations
    single = [k for k, b in enumerate(bonds) if (b[2] if len(b) > 2 else 1) < 1.5]
    multi = [k for k, b in enumerate(bonds) if (b[2] if len(b) > 2 else 1) >= 1.5]
    found = {}
    count = 0

    def comps(cut):
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for k, b in enumerate(bonds):
            if k in cut:
                continue
            ra, rb = find(b[0]), find(b[1])
            if ra != rb:
                parent[ra] = rb
        groups = {}
        for a in range(n):
            groups.setdefault(find(a), []).append(a)
        return [frozenset(g) for g in groups.values()]
    for ns in range(0, max_single + 1):
        for nm in range(0, max_multi + 1):
            if ns + nm == 0:
                continue
            for cs in combinations(single, ns):
                for cm_ in combinations(multi, nm):
                    count += 1
                    if count > limit:
                        raise ValueError(f"More than {limit} ways to cut the bonds: allow fewer cut bonds.")
                    for g in comps(set(cs) | set(cm_)):
                        if len(g) < n:
                            found[g] = found.get(g, 0) + 1
    return found


def _formulas_for_peak(total, target, tol, adduct, z, limit=3_000_000):
    """Every sub-formula of `total` whose ion falls within target ± tol (monoisotopic m/z)."""
    els = sorted(total, key=lambda e: -_iso_of(e)[0][np.argmax(_iso_of(e)[1])])
    label, delta, sign = ADDUCTS[adduct]
    zz = max(1, int(z)) if "{z}" in label else 1
    charge = sign * zz
    dmass = sum(_iso_of(e)[0][np.argmax(_iso_of(e)[1])] * c * zz for e, c in delta.items())
    # neutral mass window for the fragment itself
    if charge:
        lo_n = (target - tol) * abs(charge) + charge * ELECTRON - dmass
        hi_n = (target + tol) * abs(charge) + charge * ELECTRON - dmass
    else:
        lo_n, hi_n = target - tol - dmass, target + tol - dmass
    masses = np.array([0.0])
    counts = np.zeros((1, 0), int)
    for k, e in enumerate(els):
        me = _iso_of(e)[0][np.argmax(_iso_of(e)[1])]
        rest = sum(_iso_of(x)[0][np.argmax(_iso_of(x)[1])] * total[x] for x in els[k + 1:])
        ks = np.arange(total[e] + 1)
        mm = (masses[:, None] + ks[None, :] * me).ravel()
        cc = np.repeat(counts, len(ks), axis=0)
        cc = np.hstack([cc, np.tile(ks, len(masses))[:, None]])
        ok = (mm <= hi_n) & (mm + rest >= lo_n)
        masses, counts = mm[ok], cc[ok]
        if len(masses) > limit:
            raise ValueError("Too many formulas: narrow the tolerance.")
    ok = (masses >= lo_n) & (masses <= hi_n)
    out = []
    for row in counts[ok]:
        f = {e: int(c) for e, c in zip(els, row) if c}
        if f:
            out.append(f)
    return out


def cmd_massspec(p):
    """Isotope patterns of the molecular ion or of fragment ions (bonds cut), or the formulas behind a peak."""
    adduct = p.get("adduct", "M+")
    if adduct not in ADDUCTS:
        raise ValueError("Unknown ion type.")
    z = int(p.get("z", 1) or 1)
    els, bonds = None, None
    if p.get("formula"):
        total = _parse_formula(p["formula"])
    else:
        els, xyz, bonds = _unpack(p)
        if not els:
            raise ValueError("Build or load a molecule, or type a formula.")
        if not bonds:
            bonds = [[b[0], b[1], 1.0] for b in bonds_of(els, xyz)]
        total = _formula_of(els)
    mode = p.get("mode", "molecular")
    warnings = []
    missing = sorted(e for e in total if e not in ISOTOPES and e != "D")
    if missing:
        warnings.append("No isotope data for " + ", ".join(missing) + ": one peak at the mean atomic mass.")
    ions = []
    if mode == "molecular":
        ions.append(_ion_record(total, adduct, z, p, atoms=None))
    elif mode == "fragments":
        if els is None:
            raise ValueError("Fragments need a structure (bonds), not a typed formula.")
        found = _fragments_by_bonds(len(els), bonds, int(p.get("max_single", 2)), int(p.get("max_multi", 0)))
        by_formula = {}
        for g, ways in found.items():
            key = _hill(_formula_of(els, g))
            if key not in by_formula:
                by_formula[key] = [sorted(g), 0]
            by_formula[key][1] += ways
        ions.append(_ion_record(total, adduct, z, p, atoms=None))
        for key, (atoms, ways) in by_formula.items():
            ions.append(_ion_record(_formula_of(els, atoms), adduct, z, p, atoms=atoms, ways=ways))
        if p.get("peak") not in (None, ""):
            t, tol = float(p["peak"]), float(p.get("tol", 0.5))
            ions = [r for r in ions if np.any(np.abs(r["_m"] - t) <= tol)]
    elif mode == "peak":
        t, tol = float(p["peak"]), float(p.get("tol", 0.01))
        for f in _formulas_for_peak(total, t, tol, adduct, z):
            ions.append(_ion_record(f, adduct, z, p))
        ions.sort(key=lambda r: abs(r["mono"] - t))
        ions = ions[:500]
    else:
        raise ValueError("Unknown mode.")
    if mode != "peak":
        ions.sort(key=lambda r: -r["mono"])
    # the spectrum: the selected ion (or, for fragments, all of them with equal weight)
    show = p.get("show")
    picked = [ions[int(show)]] if show is not None and 0 <= int(show) < len(ions) else (ions if mode == "fragments" else ions[:1])
    spec = None
    if picked:
        M = np.concatenate([r["_m"] for r in picked])
        P = np.concatenate([r["_p"] / r["_p"].sum() for r in picked])
        fwhm = _fwhm_at(float(np.average(M, weights=P)), p)
        x, y = _profile(M, P, fwhm, npts=6000 if len(picked) > 1 else 3000)
        cm, cp = _centroids(M, P, fwhm)
        spec = {"x": x.tolist(), "y": y.tolist(), "sticks": {"x": cm.tolist(), "y": cp.tolist()}, "fwhm": fwhm}
    table = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ions]
    if len(ions) == 1 and spec:
        table[0]["peaks"] = [[float(a), float(b)] for a, b in zip(spec["sticks"]["x"], spec["sticks"]["y"]) if b >= 0.1][:200]
    return {"ions": table, "spectrum": spec, "warnings": warnings, "formula": _hill(total)}


# ---------------------------------------------------------------- collision diameter
def _rotation(v):
    """Rotation matrix from a rotation vector."""
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _box(X, r, R):
    Y = X @ R.T
    return (Y + r[:, None]).max(0) - (Y - r[:, None]).min(0)


def _nelder_mead(f, x0, step=0.3, iters=300, tol=1e-9):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    vals = [f(q) for q in pts]
    for _ in range(iters):
        o = np.argsort(vals)
        pts, vals = [pts[i] for i in o], [vals[i] for i in o]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + 1e-12):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (q - pts[0]) for q in pts]
                vals = [f(q) for q in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def _projected_area(X, r, normal, h=0.02):
    """Area of the union of the atoms' discs seen along `normal` (Å²), on a grid of spacing h."""
    nrm = normal / np.linalg.norm(normal)
    a = np.cross(nrm, [1.0, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(nrm, a)
    U = np.stack([X @ a, X @ b], 1)
    lo, hi = (U - r[:, None]).min(0), (U + r[:, None]).max(0)
    h = max(h, float(np.max(hi - lo)) / 1500)
    gx = np.arange(lo[0], hi[0] + h, h)
    gy = np.arange(lo[1], hi[1] + h, h)
    G = np.zeros((len(gx), len(gy)), bool)
    for (u, v), ri in zip(U, r):
        i0, i1 = np.searchsorted(gx, [u - ri, u + ri])
        j0, j1 = np.searchsorted(gy, [v - ri, v + ri])
        if i1 <= i0 or j1 <= j0:
            continue
        dx = gx[i0:i1, None] - u
        dy = gy[None, j0:j1] - v
        G[i0:i1, j0:j1] |= dx * dx + dy * dy <= ri * ri
    return float(G.sum()) * h * h


def cmd_colldiam(p):
    """Collision diameter after Chemcraft (Sharipov): the box of least volume around the atoms' van der Waals spheres;
    sigma = (A B C)^(1/3). Also the box faces' areas and, with a direction, the area the molecule covers seen along it."""
    els, xyz, _ = _unpack(p)
    if not els:
        raise ValueError("Build or load a molecule first.")
    r = np.array([float(v) for v in p["radii"]])
    X = xyz - xyz.mean(0)
    vol = lambda v: float(np.prod(_box(X, r, _rotation(v))))
    starts = [np.zeros(3)]
    if len(els) > 2:
        w, V = np.linalg.eigh(np.cov(X.T) + 1e-9 * np.eye(3))
        if np.linalg.det(V) < 0:
            V[:, 0] *= -1
        # the rotation vector of the principal axes
        ang = math.acos(max(-1.0, min(1.0, (np.trace(V.T) - 1) / 2)))
        if ang > 1e-6:
            ax = np.array([V.T[2, 1] - V.T[1, 2], V.T[0, 2] - V.T[2, 0], V.T[1, 0] - V.T[0, 1]]) / (2 * math.sin(ang)) if abs(math.sin(ang)) > 1e-6 else np.array([1.0, 0, 0])
            starts.append(ax * ang)
    rng = np.random.default_rng(3)
    for _ in range(24):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        ang = 2 * math.acos(min(1.0, abs(q[0])))
        ax = q[1:] / (np.linalg.norm(q[1:]) or 1)
        starts.append(ax * ang)
    best = None
    for s in sorted(starts, key=vol)[:8]:
        v, f = _nelder_mead(vol, s)
        if best is None or f < best[1]:
            best = (v, f)
    R = _rotation(best[0])
    edges = _box(X, r, R)
    order = np.argsort(edges)[::-1]
    edges, axes = edges[order], R[order]
    Y = X @ axes.T
    center = ((Y + r[:, None]).max(0) + (Y - r[:, None]).min(0)) / 2
    out = {"edges": edges.tolist(), "sigma": float(np.prod(edges)) ** (1 / 3), "volume": float(np.prod(edges)),
           "axes": axes.tolist(), "center": (center @ axes + xyz.mean(0)).tolist(),
           "faces": [float(edges[0] * edges[1]), float(edges[0] * edges[2]), float(edges[1] * edges[2])],
           "areas_along_axes": [_projected_area(X, r, axes[k]) for k in range(3)]}
    sel = [int(i) for i in (p.get("selection") or [])]
    if len(sel) >= 3:
        P = xyz[sel] - xyz[sel].mean(0)
        normal = np.linalg.svd(P)[2][2]
        out["plane_area"] = _projected_area(X, r, normal)
        out["plane_atoms"] = len(sel)
    elif len(sel) == 2:
        out["axis_area"] = _projected_area(X, r, xyz[sel[1]] - xyz[sel[0]])
    return out


# ---------------------------------------------------------------- force-field optimization
def cmd_optimize(p):
    """A force-field geometry optimization (the clean-up force field with torsions), kept step by step so it can be
    viewed like an optimization from Gaussian or ORCA. Not a quantum-chemical optimization."""
    els, xyz, bonds = _unpack(p)
    n = len(els)
    if n < 2:
        raise ValueError("Build or load a molecule first.")
    if not bonds:
        bonds = [[b[0], b[1], 1.0] for b in bonds_of(els, xyz)]
    fixed = set(int(i) for i in (p.get("fixed") or []))
    mask = np.zeros(3 * n, bool)
    for i in fixed:
        mask[3 * i:3 * i + 3] = True
    x = xyz.ravel().copy()
    frames = []
    gtol = float(p.get("gtol", 2e-4))

    def record(xv, f, g):
        gg = g.copy()
        gg[mask] = 0
        frames.append((xv.copy(), f, float(np.max(np.abs(gg))) if len(gg) else 0.0))
    terms = None
    total_it = 0
    for rnd in range(4):
        terms = _ff_terms(els, x.reshape(n, 3), bonds, torsions=True)
        fg = lambda v: _ff_energy(v, terms, n)
        f0, g0 = fg(x)
        if rnd == 0:
            record(x, f0, g0)
        x, e, it = _lbfgs(fg, x, mask, maxiter=int(p.get("maxiter", 600)), gtol=gtol, callback=record)
        total_it += it
        if it == 0:
            break
    f, g = _ff_energy(x, terms, n)
    g[mask] = 0
    gmax = float(np.max(np.abs(g)))
    converged = gmax < gtol * 1.01
    # at most 120 steps kept, always the first and the last
    if len(frames) > 120:
        idx = sorted(set(np.linspace(0, len(frames) - 1, 120).round().astype(int).tolist()))
        frames = [frames[i] for i in idx]
    frames[-1] = (x.copy(), f, gmax)
    name = p.get("name", "molecule") + " (force field)"
    out = _empty("Force field", name)
    out["elements"] = list(els)
    out["energy_unit"] = "ff"
    out["steps"] = [{"elements": list(els), "xyz": fr[0].reshape(n, 3).tolist(), "energy": fr[1],
                     "conv": [{"item": "MAX gradient", "value": fr[2], "threshold": gtol, "ok": fr[2] < gtol * 1.01}]}
                    for fr in frames]
    out["energies"] = [s["energy"] for s in out["steps"]]
    out["opt"] = {"converged": bool(converged)}
    out["terminated"] = True
    out["route"] = "force-field optimization (bonds, angles, planarity, torsions, repulsion)"
    if not converged:
        out["warnings"].append(f"Stopped after {total_it} iterations with a largest gradient of {gmax:.2e}.")
    out["warnings"].append("A force-field geometry: a starting point for a DFT optimization, not a result.")
    for st in out["steps"]:
        st["bonds"] = None
    out["steps"][-1]["bonds"] = [[b[0], b[1], b[2] if len(b) > 2 else 1.0] for b in bonds]
    _FILES[name] = out
    return out


COMMANDS = {"read": cmd_read, "orbital": cmd_orbital, "spectrum": cmd_spectrum, "input": cmd_input,
            "options": cmd_options, "attach": cmd_attach, "addh": cmd_addh, "clean": cmd_clean,
            "setgeom": cmd_setgeom, "measure": cmd_measure, "fragments": cmd_fragments, "fragment": cmd_fragment,
            "smiles": cmd_smiles, "bonds": cmd_bonds, "displace": cmd_displace, "forget": cmd_forget,
            "massspec": cmd_massspec, "setel": cmd_setel, "colldiam": cmd_colldiam, "optimize": cmd_optimize}
