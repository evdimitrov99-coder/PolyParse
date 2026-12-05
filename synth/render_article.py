"""Article-like drawing of a labelled polymer molecule (RDKit), calibrated on ~400 real crops.

What real polymer figures look like and how it is copied here:
  - the repeat unit is drawn with its backbone left to right; brackets are TALL: they span the
    whole unit (substituents included), square with short inward serifs or round, on the bond
    that leaves the unit; the chain end runs a little past the bracket;
  - two units in a row: closing and opening brackets side by side, "][";
  - the count (n, m, x, y, 20 ...) at the lower right of the closing bracket;
  - ~85% black on white; colour is usually ONE colour for the whole structure, rarely CPK;
  - Arial/Helvetica most often, Times and others less; long alkyls written as C8H17, OMe as OCH3,
    azide as N3;
  - tight crops (little white margin), sometimes a name or a stray word next to the structure.
Gold labels are not affected: only the drawing is abbreviated.
"""
from __future__ import annotations

import io
import math
import os

import numpy as np
from PIL import Image, ImageOps
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D, Point3D

FONTS = [(None, 0.25), ("arial.ttf", 0.4), ("times.ttf", 0.2), ("calibri.ttf", 0.08), ("verdana.ttf", 0.07)]
COLOURS = [(0.0, 0.2, 0.8), (0.8, 0.1, 0.1), (0.0, 0.5, 0.1), (0.45, 0.1, 0.6), (0.3, 0.3, 0.3)]
# neutral compound numbers only: a polymer name under the wrong structure would teach a wrong label
NAMES = ["1", "2", "3", "1a", "2b", "4c", "P1", "P2", "P3", "Polymer 1", "Polymer 2", "(5)", "6"]


def _pick(rng, items):
    r, acc = rng.random(), 0.0
    for x, p in items:
        acc += p
        if r < acc:
            return x
    return items[-1][0]


def _orient(m, crossings):
    """Rotate the depiction so the chain runs left to right (between the outermost crossing points)."""
    conf = m.GetConformer()
    xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])
    if len(crossings) >= 2:
        mids = np.array([(xy[a] + xy[b]) / 2 for a, b, _ in crossings])
        d = mids[:, None, :] - mids[None, :, :]
        i, j = np.unravel_index(np.argmax((d ** 2).sum(-1)), d.shape[:2])
        v = mids[i] - mids[j]
        ang = -math.atan2(v[1], v[0])
    else:
        ang = 0.0
    c, s = math.cos(ang), math.sin(ang)
    xy = xy @ np.array([[c, s], [-s, c]])
    if len(crossings) >= 2 and xy[crossings[0][0], 0] > xy[crossings[-1][0], 0]:
        xy[:, 0] *= -1  # first unit on the left
    for i, (x, y) in enumerate(xy):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), 0.0))
    return xy


def _abbreviate(m, protected, rng, salt_text=False, ch2_runs=False):
    """Drawing copy with long terminal alkyls as C8H17 and OMe as OCH3; returns (mol, old->new index).
    ``salt_text``: covalent salt groups written as text (SO3Na, COONa); ``ch2_runs``: runs of CH2 as (CH2)k."""
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms():
        a.SetIntProp("orig", a.GetIdx())
    drop, labels = set(), {}
    if salt_text:  # item 10: the salt as one label on the S / C (decoded as covalent, scored as an ion pair)
        for smarts, text in (("S(=O)(=O)O[Na]", "SO<sub>3</sub>Na"), ("S(=O)(=O)O[K]", "SO<sub>3</sub>K"),
                             ("S(=O)(=O)O[Li]", "SO<sub>3</sub>Li"), ("C(=O)O[Na]", "COONa"), ("C(=O)O[K]", "COOK"),
                             ("C(=O)O[Li]", "COOLi")):
            for match in m.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
                if not (set(match[1:]) & (protected | drop)) and match[0] not in labels:
                    labels[match[0]] = "CO<sub>2</sub>Na" if text == "COONa" and rng.random() < 0.3 else text
                    drop |= set(match[1:])
    if ch2_runs:  # item 13: an unbranched CH2 run written (CH2)k on one drawn atom
        seen = set()
        for a in m.GetAtoms():
            if a.GetIdx() in seen or a.GetSymbol() != "C" or a.GetDegree() != 2 or a.GetTotalNumHs() != 2 or a.IsInRing():
                continue
            run, todo = [a.GetIdx()], [a]
            while todo:
                x = todo.pop()
                for n in x.GetNeighbors():
                    if (n.GetIdx() not in run and n.GetSymbol() == "C" and n.GetDegree() == 2
                            and n.GetTotalNumHs() == 2 and not n.IsInRing()):
                        run.append(n.GetIdx())
                        todo.append(n)
            seen |= set(run)
            if len(run) >= 2 and not (set(run) & protected) and not (set(run) & drop):
                ends_ = [i for i in run if sum(1 for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in run) <= 1]
                head, tail = ends_[0], ends_[-1]
                labels[head] = f"(CH<sub>2</sub>)<sub>{len(run)}</sub>"
                drop |= set(run) - {head}
                far = [n.GetIdx() for n in m.GetAtomWithIdx(tail).GetNeighbors() if n.GetIdx() not in run]
                if far:  # the run is one drawn atom: its far neighbour joins the head
                    rw.AddBond(head, far[0], Chem.BondType.SINGLE)
    if rng.random() < 0.6:
        for a in m.GetAtoms():  # walk from a terminal CH3 inwards along an unbranched CH2 run
            if a.GetSymbol() != "C" or a.GetDegree() != 1 or a.GetTotalNumHs() != 3 or a.GetIdx() in protected:
                continue
            run, cur, prev = [a.GetIdx()], a, None
            while True:
                nxt = [n for n in cur.GetNeighbors() if n.GetIdx() != (prev.GetIdx() if prev else -1)]
                if len(nxt) != 1:
                    break
                n = nxt[0]
                if (n.GetSymbol() != "C" or n.GetIsAromatic() or n.IsInRing() or n.GetTotalNumHs() != 2
                        or n.GetDegree() != 2 or n.GetIdx() in protected):
                    break
                prev, cur = cur, n
                run.append(n.GetIdx())
            if len(run) >= 4 and not (set(run) & drop):
                k = len(run)
                head = run[-1]
                labels[head] = (f"H<sub>{2 * k + 1}</sub>C<sub>{k}</sub>" if rng.random() < 0.25  # as written on a left side
                                else f"C<sub>{k}</sub>H<sub>{2 * k + 1}</sub>")
                drop |= set(run[:-1])
    if rng.random() < 0.5:
        for a in m.GetAtoms():
            if a.GetSymbol() == "O" and a.GetDegree() == 2 and not a.IsInRing() and a.GetIdx() not in protected:
                me = [n for n in a.GetNeighbors() if n.GetSymbol() == "C" and n.GetDegree() == 1 and n.GetIdx() not in drop]
                if me:
                    labels[a.GetIdx()] = "OCH<sub>3</sub>"
                    drop.add(me[0].GetIdx())
    # fluorinated carbons written as CF2, CF, CF3 (perfluorinated chains such as Nafion drawn as
    # -(CF2-CF2)n-(CF2-CF)m-; the model failed on them): the F atoms go into the carbon's label
    fc = [a for a in m.GetAtoms() if a.GetSymbol() == "C" and not a.IsInRing() and a.GetIdx() not in drop
          and any(n.GetSymbol() == "F" and n.GetDegree() == 1 for n in a.GetNeighbors())]
    if len(fc) >= 2 and rng.random() < 0.6:
        for a in fc:
            fs_ = [n.GetIdx() for n in a.GetNeighbors() if n.GetSymbol() == "F" and n.GetDegree() == 1
                   and n.GetIdx() not in protected]
            if not fs_ or a.GetIdx() in labels:
                continue
            h = a.GetTotalNumHs()
            k = len(fs_)
            labels[a.GetIdx()] = "C" + ("H" if h == 1 else f"H<sub>{h}</sub>" if h > 1 else "") + "F" + (f"<sub>{k}</sub>" if k > 1 else "")
            drop |= set(fs_)
    if rng.random() < 0.7:  # item 11: an isocyanate end written NCO or, on a left side, OCN
        for match in m.GetSubstructMatches(Chem.MolFromSmarts("[NX2]=C=[OX1]")):
            if not (set(match[1:]) & (protected | drop)) and match[0] not in labels:
                labels[match[0]] = rng.choice(["NCO", "NCO", "OCN"])
                drop |= set(match[1:])
    # nitroxide end groups written by name (SG1 in a dev2 drawing): the O keeps the bond
    for name, smarts in (("TEMPO", "[OX2]N1C(C)(C)CCCC1(C)C"), ("SG1", "[OX2]N(C(C)(C)C)C(C(C)(C)C)P(=O)(OCC)OCC"),
                         # initiator and RAFT fragments written by name
                         ("AIBN", "[CH0;X4;D4]([CH3])([CH3])C#N"), ("CPDB", "[SX2]C(=S)c1ccccc1"),
                         ("DDMAT", "[SX2]C(=S)SCCCCCCCCCCCC")):
        if rng.random() < 0.6 and not m.HasProp("_no_names"):
            for match in m.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
                # the first atom keeps its bonds (it may sit next to a bracket); the rest is folded into the label
                if not (set(match[1:]) & (protected | drop)) and match[0] not in drop and match[0] not in labels:
                    labels[match[0]] = name
                    drop |= set(match[1:])
    for match in m.GetSubstructMatches(Chem.MolFromSmarts("N=[N+]=[N-]")):  # azide is written N3
        if not (set(match) & (protected | drop)):
            labels[match[0]] = "N<sub>3</sub>"
            drop |= set(match[1:])
    for i in sorted(drop, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    new = {a.GetIntProp("orig"): a.GetIdx() for a in out.GetAtoms()}
    for old, text in labels.items():
        if old in new:
            out.GetAtomWithIdx(new[old]).SetProp("atomLabel", text)
    return out, new


def _sru_sets(m):
    out = []
    for g in Chem.GetMolSubstanceGroups(m):
        if g.GetProp("TYPE") == "SRU":
            atoms = {i for i in g.GetAtoms() if m.GetAtomWithIdx(i).GetAtomicNum() != 0 or m.GetAtomWithIdx(i).GetIsotope()}
            label = g.GetProp("LABEL") if g.HasProp("LABEL") else "n"
            out.append((atoms, label))
    return out


def _backbone(m, crossings):
    """The longest path between chain ends that runs through the most bracket-crossing bonds."""
    ends = [a.GetIdx() for a in m.GetAtoms() if a.GetDegree() == 1]
    cross = {frozenset((i, j)) for i, j, _ in crossings}  # (callers pass top-level units only)
    best, key = [], (-1, -1, -1)
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            path = list(Chem.GetShortestPath(m, ends[x], ends[y]))
            hits = sum(frozenset(e) in cross for e in zip(path, path[1:]))
            open_ends = sum(m.GetAtomWithIdx(a).GetAtomicNum() == 0 and not m.GetAtomWithIdx(a).GetIsotope()
                            for a in (ends[x], ends[y]))
            if (hits, open_ends, len(path)) > key:  # bare chain ends beat a side-chain tip
                best, key = path, (hits, open_ends, len(path))
    return best


def _free(P, direction, L, xy, segments, labelled):
    """How far a bracket can run from P along `direction` (up to L) before it meets a bond, or comes
    within r of an atom (`labelled`: [(atom, r)])."""
    best = L
    for u, v in segments:
        a, b = xy[u], xy[v]
        M = np.array([direction, a - b]).T
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        s_, r_ = np.linalg.solve(M, a - P)
        if 0 <= r_ <= 1 and 1e-6 < s_ < best:
            best = s_
    for a, r in labelled:
        w = xy[a] - P
        s_ = float(w @ direction)
        if 0 < s_ < best + r and np.linalg.norm(w - s_ * direction) < r:
            best = min(best, max(0.0, s_ - r))
    return best


def _stretch(m, xy, crossings, bl=1.5):
    """Lengthen the chain bonds that carry brackets, as hand drawings do, so "][" between two units
    and a bracket next to an end group have room: everything beyond the bond moves right."""
    shared = {}
    for i, j, k in crossings:
        shared.setdefault(frozenset((i, j)), []).append(k)
    xy = xy.copy()
    for bond in sorted(shared, key=lambda b: min(xy[a][0] for a in b)):
        i, j = sorted(bond, key=lambda a: xy[a][0])
        if abs(xy[j][0] - xy[i][0]) < 0.5 * np.linalg.norm(xy[j] - xy[i]):
            continue  # not a left-right bond
        rw = Chem.RWMol(m)
        rw.RemoveBond(i, j)
        right = next((set(f) for f in Chem.GetMolFrags(rw.GetMol(), sanitizeFrags=False) if j in f), set())
        if i in right:
            continue  # the bond is in a ring: nothing to move
        gap = (0.75 if len(shared[bond]) > 1 else 0.35) * bl
        for a in right:
            xy[a][0] += gap
    conf = m.GetConformer()
    for a, (x, y) in enumerate(xy):
        conf.SetAtomPosition(a, Point3D(float(x), float(y), 0.0))
    return xy


# chair projection of a 1,4-linked pyranose (bond length 1), as polysaccharides are drawn
_CHAIR = {"C4": (0.0, 0.0), "C3": (0.8, -0.55), "C2": (2.0, -0.45), "C1": (2.75, 0.1), "O5": (2.0, 0.5),
          "C5": (0.8, 0.45), "O4": (-0.75, -0.3)}
_CHAIR_STEP = 4.4  # one unit to the next, along the chain


def _pyranose(dm, atoms, crossings, k):
    """Ring atoms of a 1,4-linked pyranose unit by name (C1..C5, O5, and the glycosidic O4), or None."""
    ring = next((r for r in dm.GetRingInfo().AtomRings() if len(r) == 6 and set(r) <= atoms
                 and sum(dm.GetAtomWithIdx(i).GetSymbol() == "O" for i in r) == 1), None)
    if ring is None:
        return None
    mine = [(i, j) for i, j, kk in crossings if kk == k]
    o4 = next((i for i, _ in mine if dm.GetAtomWithIdx(i).GetSymbol() == "O" and i not in ring), None)
    c1 = next((i for i, _ in mine if i in ring), None)
    if o4 is None or c1 is None:
        return None
    o5 = next((n.GetIdx() for n in dm.GetAtomWithIdx(c1).GetNeighbors() if n.GetIdx() in ring and n.GetSymbol() == "O"), None)
    c4 = next((n.GetIdx() for n in dm.GetAtomWithIdx(o4).GetNeighbors() if n.GetIdx() in ring), None)
    if o5 is None or c4 is None:
        return None
    order = [c1, o5]
    while len(order) < 6:
        order.append(next(n.GetIdx() for n in dm.GetAtomWithIdx(order[-1]).GetNeighbors()
                          if n.GetIdx() in ring and n.GetIdx() not in order))
    names = dict(zip(["C1", "O5", "C5", "C4", "C3", "C2"], order))
    if names["C4"] != c4:
        return None
    names["O4"] = o4
    return names


def _chair_layout(dm, srus, crossings, bl=1.5):
    """Fixed chair coordinates when every unit is a 1,4-linked pyranose; returns the bold
    front-edge bonds, or None (then the ordinary layout is used)."""
    units = [_pyranose(dm, a, crossings, k) for k, (a, _) in enumerate(srus)]
    if not units or any(u is None for u in units):
        return None
    # chain order: a unit whose C1 bonds to another unit's O4 comes before it
    nxt = {}
    for a, u in enumerate(units):
        for b, v in enumerate(units):
            if a != b and dm.GetBondBetweenAtoms(u["C1"], v["O4"]) is not None:
                nxt[a] = b
    first = next((a for a in range(len(units)) if a not in nxt.values()), 0)
    seq = [first]
    while seq[-1] in nxt and nxt[seq[-1]] not in seq:
        seq.append(nxt[seq[-1]])
    if len(seq) != len(units):
        return None
    cmap, bold = {}, []
    for pos, a in enumerate(seq):
        for name, (x, y) in _CHAIR.items():
            cmap[units[a][name]] = Point2D(bl * (x + pos * _CHAIR_STEP), bl * y)
        bold.append((units[a]["C3"], units[a]["C2"]))
    rdDepictor.Compute2DCoords(dm, coordMap=cmap, canonOrient=False)
    return bold


def brackets(xy, srus, crossings, chain: bool, bl: float, rng, bonds=(), labelled=(), atoms_all=True,
             gap: float = 0.3) -> list[dict]:
    """One bracket per bond that leaves a unit: end points A, B, outward direction d (away from
    the unit), extent lo..hi along the bracket. Two units sharing a bond get "][" side by side.
    On a left-right chain the bracket is vertical; it covers the whole unit when the unit is
    compact (up to ~2.5 bonds high), otherwise about one bond above and below the chain. It always
    stops short of any other bond and keeps clear of atoms (labels wider), so it crosses only its
    own bond; the position along the bond with the most room is used."""
    shared = {}
    for i, j, k in crossings:
        shared.setdefault(frozenset((i, j)), []).append(k)
    out = []
    for i, j, k in crossings:
        p, q = xy[i], xy[j]
        dvec0 = (q - p) / (np.linalg.norm(q - p) or 1.0)
        nested = any(srus[k][0] < a for a, _ in srus)  # a side chain inside a graft bracket
        upright = chain and not nested and abs(dvec0[0]) >= 0.5
        others = [(u, v) for u, v in bonds if {u, v} != {i, j}]
        lab = dict(labelled)
        obstacles = [(a, lab.get(a, 0.28 * bl)) for a in range(len(xy)) if a not in (i, j)] if atoms_all and bonds else             [(a, r) for a, r in labelled if a not in (i, j)]
        ts = [gap] if len(shared[frozenset((i, j))]) > 1 else [0.4, 0.5, 0.6]
        options = []
        for t in ts:
            P = p + t * (q - p)
            if upright:
                perp, dvec = np.array([0.0, 1.0]), np.array([1.0 if dvec0[0] > 0 else -1.0, 0.0])
                rel = np.array([xy[a][1] - P[1] for a in srus[k][0]])
                if rel.max() - rel.min() <= 2.5 * bl:  # compact unit: cover all of it
                    lo, hi = min(rel.min(), -0.4 * bl) - 0.3 * bl, max(rel.max(), 0.4 * bl) + 0.3 * bl
                else:
                    lo, hi = -1.1 * bl, 1.1 * bl
            else:  # an arm or a side chain: a short bracket across its bond
                perp, dvec = np.array([-dvec0[1], dvec0[0]]), dvec0
                lo, hi = -0.7 * bl, 0.7 * bl
            if others or obstacles:
                up = _free(P, perp, hi, xy, others, obstacles) - 0.2 * bl
                down = _free(P, -perp, -lo, xy, others, obstacles) - 0.2 * bl
                hi, lo = min(hi, up), -min(-lo, down)
            options.append((min(hi, -lo) - 0.05 * bl * abs(t - 0.5), P, perp, dvec, lo, hi))
        _, P, perp, dvec, lo, hi = max(options, key=lambda o: o[0])
        out.append(dict(k=k, bond=(i, j), P=P, perp=perp, d=dvec, lo=lo, hi=hi, upright=upright))
    # one size for all brackets of a unit (one bracket was longer than the other):
    # upright ones share one top and bottom line, the others one half-length; the room each found
    # is respected, so the common size is the smallest
    for k in {b["k"] for b in out}:
        mine = [b for b in out if b["k"] == k]
        up = [b for b in mine if b["upright"]]
        if up:
            top = min(b["P"][1] + b["hi"] for b in up)
            bottom = max(b["P"][1] + b["lo"] for b in up)
            for b in up:
                b["hi"], b["lo"] = top - b["P"][1], bottom - b["P"][1]
        flat = [b for b in mine if not b["upright"]]
        if flat:
            h = min(min(b["hi"], -b["lo"]) for b in flat)
            for b in flat:
                b["hi"], b["lo"] = h, -h
    for b in out:
        b["A"], b["B"] = b["P"] + b["lo"] * b["perp"], b["P"] + b["hi"] * b["perp"]
    return out



_METALS = {"Na", "K", "Li"}


def _covalent_salts(m):
    """The drawing copy with each lone Na+ / K+ / Li+ bonded to a charged O of the unit (O-Na), charges removed;
    the metal joins the O's units (item 10: salts drawn ionic, covalent or as text)."""
    ions = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() in _METALS and a.GetDegree() == 0 and a.GetFormalCharge() == 1]
    oxy = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "O" and a.GetFormalCharge() == -1]
    if not ions or len(ions) > len(oxy):
        return m
    groups = [(g.GetProp("TYPE"), set(g.GetAtoms()), g.GetProp("LABEL") if g.HasProp("LABEL") else "",
               g.GetProp("SUBTYPE") if g.HasProp("SUBTYPE") else "") for g in Chem.GetMolSubstanceGroups(m)]
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    pairs = list(zip(ions, oxy))
    for mi, oi in pairs:
        rw.GetAtomWithIdx(mi).SetFormalCharge(0)
        rw.GetAtomWithIdx(oi).SetFormalCharge(0)
        rw.GetAtomWithIdx(mi).SetNoImplicit(True)
        rw.AddBond(oi, mi, Chem.BondType.SINGLE)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    for kind, atoms, label, sub in groups:
        st = set(atoms) | {mi for mi, oi in pairs if oi in atoms}
        g = Chem.CreateMolSubstanceGroup(out, kind)
        for i in sorted(st):
            g.AddAtomWithIdx(i)
        for b in out.GetBonds():
            if (b.GetBeginAtomIdx() in st) != (b.GetEndAtomIdx() in st):
                g.AddBondWithIdx(b.GetIdx())
        if kind == "SRU":
            g.SetProp("CONNECT", "HT")
        if label:
            g.SetProp("LABEL", label)
        if sub:
            g.SetProp("SUBTYPE", sub)
    return out


def _plain_chain(m):
    """Atoms of the main chain when the molecule is one unbranched chain whose only side atoms are carbonyl O
    (polyesters, polyamides, polyurethanes, polyethers): then it can be written as a one-line text formula
    (item 13). None otherwise."""
    heavy = [a for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    if any(a.IsInRing() or a.GetIsAromatic() for a in heavy) or len(Chem.GetMolFrags(m)) != 1:
        return None
    side = {a.GetIdx() for a in heavy if a.GetSymbol() == "O" and a.GetDegree() == 1
            and a.GetBonds()[0].GetBondType() == Chem.BondType.DOUBLE}
    ends = [a.GetIdx() for a in m.GetAtoms() if a.GetDegree() == 1 and a.GetIdx() not in side]
    if len(ends) != 2:
        return None
    path = list(Chem.GetShortestPath(m, ends[0], ends[1]))
    if set(range(m.GetNumAtoms())) - set(path) - side:
        return None
    return path


FORCE = None  # test sets only (synth/typeset_test.py): "skeletal", "typeset", "oneline" or "alkyltext"
PKG_L = False  # package L (synth/generate.py --package L): written-out carbons on a straight line 15 %, colour 35 %


def _typeset_line(dm, top, rng):
    """Written-out formula as in real crops: the backbone one straight horizontal line,
    each substituent on a vertical bond (up or down), straight on for a few atoms; rings keep their skeletal shape
    (RDKit). None when the backbone is too short."""
    path = _backbone(dm, top)
    if len(path) < 3 or any(dm.GetAtomWithIdx(i).IsInRing() for i in path):  # a ring in the backbone stays skeletal
        return None
    on = set(path)
    cmap = {}
    sx = 2.1  # wider than a bond: the CH2 / CH labels and the dashes between them need room on the line
    for k, i in enumerate(path):
        cmap[i] = Point2D(k * sx, 0.0)
    for k, i in enumerate(path):
        subs = [n.GetIdx() for n in dm.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in on]
        first_up = rng.random() < 0.5
        for t, j in enumerate(subs[:2]):
            sg = 1.0 if (t == 0) == first_up else -1.0
            prev, cur, depth = i, j, 1
            while cur is not None and depth <= 3 and not dm.GetAtomWithIdx(cur).IsInRing():
                cmap[cur] = Point2D(k * sx, sg * 1.45 * depth)
                nxt = [n.GetIdx() for n in dm.GetAtomWithIdx(cur).GetNeighbors()
                       if n.GetIdx() not in on and n.GetIdx() != prev and n.GetIdx() not in cmap]
                # straight on along the heaviest branch (C=O: the O goes beside, by RDKit)
                nxt = sorted(nxt, key=lambda x: (dm.GetBondBetweenAtoms(cur, x).GetBondType() == Chem.BondType.DOUBLE,
                                                 -dm.GetAtomWithIdx(x).GetDegree()))
                prev, cur, depth = cur, (nxt[0] if nxt else None), depth + 1
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(dm, coordMap=cmap, canonOrient=False)
    return np.array([[p.x, p.y] for p in (dm.GetConformer().GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])


def draw_article(m, rng, arch: str = "", names=None) -> tuple[Image.Image, dict]:
    """PNG of `m` (a labelled polymer with SRU Sgroups) in a randomised article style. ``names``:
    correct names of the drawn polymer (homopolymers only), sometimes printed under it."""
    extra_px = []  # non-atom drawings kept inside the crop (a counted arm's closing bracket)
    salt_style = None
    if any(a.GetSymbol() in _METALS and a.GetDegree() == 0 for a in m.GetAtoms()) and not m.HasProp("_ionic_only"):
        salt_style = rng.choices(["ionic", "covalent", "text"], [0.5, 0.2, 0.3])[0]
        if PKG_L:  # (an O-Na bond or "ONa" text would contradict the ionic label; package L)
            salt_style = "ionic"
        if salt_style != "ionic":
            m2 = _covalent_salts(m)
            salt_style = salt_style if m2 is not m else "ionic"
            m = m2
    srus = _sru_sets(m)
    cop = next((g.GetProp("SUBTYPE") for g in Chem.GetMolSubstanceGroups(m)
                if g.GetProp("TYPE") == "COP" and g.HasProp("SUBTYPE")), None)
    protected = set()
    for atoms, _ in srus:
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in atoms) != (j in atoms):
                protected |= {i, j}
    oneline = (arch in ("", "homopolymer", "block", "random_alternating") and _plain_chain(m) is not None
               and rng.random() < 0.7)  # item 13: -[C(=O)(CH2)2C(=O)O(CH2)4O]x- written on one line
    if FORCE is not None:
        oneline = FORCE == "oneline" and _plain_chain(m) is not None
    abbreviate = rng.random() < 0.85 or salt_style == "text" or oneline
    if FORCE is not None:
        abbreviate = FORCE in ("alkyltext", "oneline", "typeset")
    dm, new = (_abbreviate(m, protected, rng, salt_text=salt_style == "text", ch2_runs=oneline)
               if abbreviate else (Chem.Mol(m), {i: i for i in range(m.GetNumAtoms())}))
    for a in dm.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope():  # an R group: its label, R1 written R with subscript 1
            from synth.rgroups import DRAWN
            a.SetProp("atomLabel", DRAWN.get(a.GetProp("atomLabel") if a.HasProp("atomLabel") else "R", "R"))
        elif a.GetAtomicNum() == 0:
            r_ = rng.random()  # an open chain end: bare, '*', or a circled P (solid support / resin)
            a.SetProp("atomLabel", "*" if r_ < 0.06 else "P" if r_ < 0.11 else "")
            if r_ >= 0.06 and r_ < 0.11:
                a.SetBoolProp("_support", True)
    # an old typewritten/scanned figure: every non-aromatic carbon written out (CH2, CH, C, also in rings),
    # serif type, heavy lines, then a rough scan (~1/4 of the fine-tuned model's dev failures)
    oldscan = arch != "dendritic_hyperbranched" and not m.HasProp("_no_written_c") and rng.random() < 0.13
    if PKG_L:  # (bold letters along a zigzag read wrongly: HO as NO, C=O merged; package L)
        oldscan = False
    c20 = not (oldscan or oneline) and arch in ("", "homopolymer", "block", "random_alternating") and rng.random() < 0.2
    condensed = oldscan or oneline or (c20 and not PKG_L)
    # package L: written-out carbons only as the real straight line, never at zigzag vertices
    typeset_l = PKG_L and not oneline and not oldscan and arch in ("", "homopolymer", "block", "random_alternating") \
        and (c20 or rng.random() < 0.15)
    if typeset_l:  # only a backbone without rings is written out on one line (else the skeletal drawing stays)
        cr_m = [(i, j, k) for k, (atoms, _) in enumerate(srus) for b in m.GetBonds()
                for i, j in [(b.GetBeginAtomIdx(), b.GetEndAtomIdx())] if (i in atoms) != (j in atoms)]
        cr_m = [(i, j, k) if i in atoms_ else (j, i, k) for (i, j, k) in cr_m for atoms_ in [srus[k][0]]]
        top_m = [c for c in cr_m if not any(srus[c[2]][0] < a for a, _ in srus)]
        path_m = _backbone(m, top_m)
        typeset_l = len(path_m) >= 3 and not any(m.GetAtomWithIdx(i).IsInRing() for i in path_m)
    condensed = condensed or typeset_l
    if FORCE is not None:  # typeset: every chain atom as text, typewriter / serif scan half the time
        oldscan = FORCE == "typeset" and rng.random() < 0.5
        condensed = FORCE in ("typeset", "oneline")
    if FORCE in ("bareC_bonds", "bareC_h2"):  # test set (synth/bare_c_test.py): the bare-C written line, no scan
        oldscan = False
        cr_m = [(i, j, k) for k, (atoms, _) in enumerate(srus) for b in m.GetBonds()
                for i, j in [(b.GetBeginAtomIdx(), b.GetEndAtomIdx())] if (i in atoms) != (j in atoms)]
        cr_m = [(i, j, k) if i in atoms_ else (j, i, k) for (i, j, k) in cr_m for atoms_ in [srus[k][0]]]
        path_m = _backbone(m, [c for c in cr_m if not any(srus[c[2]][0] < a for a, _ in srus)])
        typeset_l = len(path_m) >= 3 and not any(m.GetAtomWithIdx(i).IsInRing() for i in path_m)
        if not typeset_l:
            raise ValueError("no ring-free backbone for the written line")
        condensed = True
    bare_c = typeset_l and (FORCE in ("bareC_bonds", "bareC_h2") or rng.random() < 0.6)  # bare C, its H drawn round it
    # (only the line's inner carbons are written bare: two line bonds, so their H fill exactly the free vertical
    # places; line ends, methyls and side groups keep their full CH3 / CH2 text; package L)
    bare_set = set()
    if bare_c:
        on_line = set(path_m)
        bare_set = {new[i] for i in path_m if i in new and m.GetAtomWithIdx(i).GetSymbol() == "C"
                    and sum(n.GetIdx() in on_line for n in m.GetAtomWithIdx(i).GetNeighbors()) == 2}
    if condensed:  # condensed formula: chain carbons written out, -CH2-CH(...)-C(=O)- (as in ~1/8 of crops)
        for a in dm.GetAtoms():
            if a.GetSymbol() == "C" and not a.GetIsAromatic() and (oldscan or not a.IsInRing()) and not a.HasProp("atomLabel"):
                h = a.GetTotalNumHs()
                a.SetProp("atomLabel", "C" if a.GetIdx() in bare_set else "C" + ("" if h == 0 else "H" if h == 1 else f"H<sub>{h}</sub>"))
    srus = [({new[i] for i in atoms if i in new}, label) for atoms, label in srus]
    dm = Chem.Mol(dm)
    Chem.ClearMolSubstanceGroups(dm)

    crossings = []  # (inside atom, outside atom, sru index)
    for k, (atoms, _) in enumerate(srus):
        for b in dm.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in atoms) != (j in atoms):
                crossings.append((i, j, k) if i in atoms else (j, i, k))
    # linear chains get the hand-drawn left-to-right layout; branched ones a free 2D layout
    chain = arch in ("", "homopolymer", "block", "random_alternating")
    bold = _chair_layout(dm, srus, crossings) if chain and rng.random() < (1.0 if PKG_L else 0.85) else None
    if bold is not None:  # polysaccharide: chairs side by side, already left to right
        top = crossings
        xy = np.array([[p.x, p.y] for p in (dm.GetConformer().GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])
    elif chain and typeset_l and _typeset_line(dm, [c for c in crossings if not any(srus[c[2]][0] < a for a, _ in srus)], rng) is not None:
        top = [c for c in crossings if not any(srus[c[2]][0] < a for a, _ in srus)]
        xy = np.array([[p.x, p.y] for p in (dm.GetConformer().GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])
        pass
    elif chain:
        # the backbone a horizontal zigzag, as chains are drawn by hand (lp3 layout)
        from synth.lp3poly.polymer_drawing import _coordinates
        top = [c for c in crossings if not any(srus[c[2]][0] < a for a, _ in srus)]  # not side chains
        _coordinates(dm, _backbone(dm, top), frozenset().union(*(a for a, _ in srus)))
        xy = _stretch(dm, _orient(dm, top), top)
        path = _plain_chain(dm) if oneline else None
        if path:  # one straight line, each carbonyl O straight above its C
            conf = dm.GetConformer()
            for k_, i in enumerate(path):
                conf.SetAtomPosition(i, Point3D(k_ * 1.5, 0.0, 0.0))
            for a in dm.GetAtoms():
                if a.GetIdx() not in path:
                    c = a.GetNeighbors()[0].GetIdx()
                    conf.SetAtomPosition(a.GetIdx(), Point3D(path.index(c) * 1.5, 1.35, 0.0))
            xy = np.array([[p_.x, p_.y] for p_ in (conf.GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])
    elif m.HasProp("_keep_xy") and dm.GetNumConformers():  # a layout made by the builder (synth/arch2.py)
        xy = np.array([[p.x, p.y] for p in (dm.GetConformer().GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])
        if m.HasProp("_chair_bold"):  # polysaccharide chairs laid out by the builder: their front edges heavy
            bold = [(new[int(i)], new[int(j)]) for i, j in (e.split("-") for e in m.GetProp("_chair_bold").split(";"))
                    if int(i) in new and int(j) in new]
    else:
        rdDepictor.SetPreferCoordGen(rng.random() < 0.6)
        rdDepictor.Compute2DCoords(dm)
        xy = np.array([[p.x, p.y] for p in (dm.GetConformer().GetAtomPosition(i) for i in range(dm.GetNumAtoms()))])
    # RDKit writes "C" on a carbon whose two bonds are in a straight line; real drawings never do
    # (except at a triple bond), so such a vertex is bent a little
    conf = dm.GetConformer()
    for a in dm.GetAtoms():
        if a.GetSymbol() != "C" or a.GetDegree() != 2 or a.HasProp("atomLabel") or a.IsInRing():
            continue
        if any(b.GetBondType() == Chem.BondType.TRIPLE for b in a.GetBonds()) or                 sum(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()) == 2:
            continue
        i = a.GetIdx()
        n1, n2 = (n.GetIdx() for n in a.GetNeighbors())
        u, v = xy[n1] - xy[i], xy[n2] - xy[i]
        cos = float(u @ v) / ((np.linalg.norm(u) * np.linalg.norm(v)) or 1.0)
        if cos < -0.985:
            perp = np.array([-u[1], u[0]]) / (np.linalg.norm(u) or 1.0)
            xy[i] = xy[i] + 0.35 * np.linalg.norm(u) * perp
            conf.SetAtomPosition(i, Point3D(float(xy[i][0]), float(xy[i][1]), 0.0))
    if rng.random() < 0.1 and not any(a.HasProp("_cl_end") for a in dm.GetAtoms()):  # a slight tilt, as in scanned or hand-placed figures
        a = math.radians(rng.uniform(-6, 6))
        xy = xy @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        conf = dm.GetConformer()
        for i, (x, y) in enumerate(xy):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), 0.0))
    bonds = [np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()]) for b in dm.GetBonds()]
    bl = float(np.median(bonds)) if bonds else 1.5
    if m.HasProp("_keep_xy") or ((PKG_L or FORCE in ("bareC_bonds", "bareC_h2")) and condensed):  # written-out labels (CH2, CH ...): no two labels on top of each
        import re as _re  # other
        boxes = []
        for a in dm.GetAtoms():
            lab = (a.GetProp("atomLabel") if a.HasProp("atomLabel") else "" if a.GetSymbol() == "C" or a.GetAtomicNum() == 0
                   else a.GetSymbol() + ("H" if a.GetTotalNumHs() else ""))
            n_ = len(_re.sub(r"<[^>]+>", "", lab))
            if n_:
                boxes.append((a.GetIdx(), (0.25 if typeset_l else 0.42) * bl * n_ + 0.1 * bl, 0.5 * bl))
            elif typeset_l and a.IsInRing():
                boxes.append((a.GetIdx(), 0.2 * bl, 0.2 * bl))
        for x_ in range(len(boxes)):
            for y_ in range(x_ + 1, len(boxes)):
                (i, wi, hi), (j, wj, hj) = boxes[x_], boxes[y_]
                if abs(xy[i][0] - xy[j][0]) < (wi + wj) / 2 and abs(xy[i][1] - xy[j][1]) < (hi + hj) / 2:
                    raise ValueError("atom labels overlap")
    # a counter-ion (or any separate fragment) never on top of the structure: moved clear of it, to the right or
    # below, as authors place it (a TFSI anion landed on a chain end)
    frags = sorted(Chem.GetMolFrags(dm), key=len, reverse=True)
    if len(frags) > 1:
        main = np.array([xy[i] for i in frags[0]])
        conf = dm.GetConformer()
        placed_pts = main
        for fr in frags[1:]:
            pts = np.array([xy[i] for i in fr])
            if min(float(np.min(np.linalg.norm(placed_pts - p_, axis=1))) for p_ in pts) >= 1.2 * bl:
                placed_pts = np.vstack([placed_pts, pts])
                continue
            c = pts.mean(0)
            if rng.random() < 0.6:  # right of everything placed so far, at a random height
                target = np.array([placed_pts[:, 0].max() + 1.5 * bl + (pts[:, 0].max() - pts[:, 0].min()) / 2,
                                   rng.uniform(placed_pts[:, 1].min(), placed_pts[:, 1].max())])
            else:  # below
                target = np.array([rng.uniform(placed_pts[:, 0].min(), placed_pts[:, 0].max()),
                                   placed_pts[:, 1].min() - 1.5 * bl - (pts[:, 1].max() - pts[:, 1].min()) / 2])
            for i in fr:
                xy[i] = xy[i] - c + target
                conf.SetAtomPosition(i, Point3D(float(xy[i][0]), float(xy[i][1]), 0.0))
            placed_pts = np.vstack([placed_pts, np.array([xy[i] for i in fr])])

    open_ends = [(i, j) for i, j, _ in crossings if dm.GetAtomWithIdx(j).GetAtomicNum() == 0
                 and not dm.GetAtomWithIdx(j).GetIsotope()]
    # ~~CH2-CH~~ : chain ends drawn wavy, no brackets (a single unit with both ends open, ~1 in 10)
    wavy = chain and bold is None and len(srus) == 1 and len(open_ends) == 2 and rng.random() < 0.1
    style = dict(style="article", font=_pick(rng, FONTS), bond_px=rng.choice([42, 48, 56, 64, 72, 80] if m.HasProp("_big") or typeset_l else [28, 32, 36, 42, 48, 56, 64]),
                 line_frac=rng.uniform(0.035, 0.06) if m.HasProp("_big") else rng.uniform(0.04, 0.075),
                 round=m.HasProp("_round_brackets") or rng.random() < 0.35,
                 colour="bw" if rng.random() < (0.6 if PKG_L else 0.8) else ("one" if rng.random() < 0.65 else "cpk"),
                 caption=rng.random() < 0.15, condensed=condensed, chair=bold is not None, wavy=wavy)
    if oldscan:
        style.update(oldscan=True, font=rng.choice(["times.ttf", "timesbd.ttf", "cour.ttf", "courbd.ttf", "BOOKOS.TTF"]),
                     colour="bw", line_frac=rng.uniform(0.06, 0.1), round=rng.random() < 0.5)
    if typeset_l:
        style["typeset_line"] = True
    # canvas sized for the wanted bond length in pixels (a flexible canvas caps it)
    span = xy.max(0) - xy.min(0) + 2.4 * bl
    closing = any(a.HasProp("_cl_end") for a in dm.GetAtoms())  # a cyclic chain closed by a drawn line
    if m.HasProp("_close_arm") or closing:  # room for the closing bracket (or line) and its count beyond the atoms
        span = span + np.array([3.0 * bl if not closing else 4.0 * bl, 1.6 * bl])
    scale = style["bond_px"] / bl
    d = rdMolDraw2D.MolDraw2DCairo(int(span[0] * scale), int(span[1] * scale))
    o = d.drawOptions()
    o.fixedBondLength = style["bond_px"]
    style["line"] = round(style.pop("line_frac") * style["bond_px"], 2)
    o.bondLineWidth = style["line"]
    o.padding = (2.6 if m.HasProp("_close_arm") or closing else 1.2) * bl / max(span)
    o.scaleBondWidth = False
    o.additionalAtomLabelPadding = rng.uniform(0.0, 0.15)
    if style["font"] and os.path.exists(rf"C:\Windows\Fonts\{style['font']}"):
        o.fontFile = rf"C:\Windows\Fonts\{style['font']}"
    o.baseFontSize = rng.uniform(0.55, 0.85)
    if typeset_l:  # the written-out line: letters small beside the bonds, as in the real crops
        o.baseFontSize = rng.uniform(0.42, 0.55)
    ink = (0.0, 0.0, 0.0)
    if style["colour"] == "bw":
        o.useBWAtomPalette()
    elif style["colour"] == "one":
        ink = rng.choice(COLOURS)
        o.setAtomPalette({z: ink for z in range(-1, 119)})
        o.setSymbolColour(ink)
        o.setAnnotationColour(ink)
    charged = [a.GetIdx() for a in dm.GetAtoms() if a.GetFormalCharge() and a.GetAtomicNum() > 1
               and a.GetDegree() > 0 and not a.HasProp("atomLabel")]
    circled = charged and not typeset_l and rng.random() < 0.4  # N(+) written with the charge in a circle
    if circled:
        for i in charged:
            a = dm.GetAtomWithIdx(i)
            h = a.GetTotalNumHs()
            a.SetProp("atomLabel", a.GetSymbol() + ("" if h == 0 else "H" if h == 1 else f"H<sub>{h}</sub>"))
        style["circled_charge"] = True
    hl = {}
    if rng.random() < 0.06:  # a coloured spot behind an atom or two, as authors mark reactive sites
        het = [a.GetIdx() for a in dm.GetAtoms() if a.GetSymbol() in ("O", "N", "S") and a.GetDegree() > 0]
        if het:
            col = rng.choice([(1.0, 0.75, 0.8), (0.85, 0.75, 1.0), (1.0, 0.9, 0.6), (0.7, 0.9, 1.0)])
            hl = {i: col for i in rng.sample(het, min(len(het), rng.choice([1, 1, 2])))}
            style["highlight"] = len(hl)
    if bold and rng.random() < 0.35:  # ring carbons numbered 1-6, as in carbohydrate papers
        for k, (atoms, _) in enumerate(srus):
            ring = _pyranose(dm, atoms, crossings, k)  # was `names`, which overwrote the caption names
            if ring:
                for num, key in ((1, "C1"), (2, "C2"), (3, "C3"), (4, "C4"), (5, "C5")):
                    dm.GetAtomWithIdx(ring[key]).SetProp("atomNote", str(num))
                c6 = next((n.GetIdx() for n in dm.GetAtomWithIdx(ring["C5"]).GetNeighbors()
                           if n.GetSymbol() == "C" and not n.IsInRing()), None)
                if c6 is not None:
                    dm.GetAtomWithIdx(c6).SetProp("atomNote", "6")
        style["numbered"] = True
    # aromatic rings drawn with a circle inside ("with all kinds of rings, 1,2,3-triazoles too");
    # the label then writes these bonds as aromatic (MolScribe bond class 4) instead of Kekule
    arom_rings = [r for r in dm.GetRingInfo().AtomRings() if all(dm.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    circles = bool(arom_rings) and not oldscan and rng.random() < 0.15
    draw_mol = dm
    if circles:
        draw_mol = Chem.RWMol(dm)
        for a in draw_mol.GetAtoms():  # keep each atom's H count as drawn (a pyridine N must not become NH)
            a.SetNumExplicitHs(dm.GetAtomWithIdx(a.GetIdx()).GetTotalNumHs())
            a.SetNoImplicit(True)
        for b in draw_mol.GetBonds():
            if b.GetIsAromatic():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
        for a in draw_mol.GetAtoms():
            a.SetIsAromatic(False)
        draw_mol = draw_mol.GetMol()
        draw_mol.UpdatePropertyCache(strict=False)
        o.prepareMolsBeforeDrawing = False
        style["aromatic_circles"] = len(arom_rings)
    # a cyclic polymer drawn as a chain closed by a line (synth/arch2.py: _cl_end on the chain's two end atoms, _cl_att
    # on the atom(s) of the line): RDKit leaves out the two bonds to the line, which is drawn below, rectangular or as
    # an arc, from one end of the chain round to the other
    closure = None
    ends_ = {a.GetProp("_cl_end"): a.GetIdx() for a in dm.GetAtoms() if a.HasProp("_cl_end")}
    atts_ = {s_: a.GetIdx() for a in dm.GetAtoms() if a.HasProp("_cl_att") for s_ in a.GetProp("_cl_att")}
    if set(ends_) == {"L", "R"} and set(atts_) == {"L", "R"} and dm.GetBondBetweenAtoms(ends_["L"], atts_["L"]) \
            and dm.GetBondBetweenAtoms(ends_["R"], atts_["R"]):
        closure = dict(h1=ends_["L"], h2=ends_["R"], cl=atts_["L"], cr=atts_["R"],
                       shape=dm.GetAtomWithIdx(atts_["L"]).GetProp("_closure"))
        rw_ = Chem.RWMol(draw_mol)
        if not circles:
            Chem.Kekulize(rw_, clearAromaticFlags=True)
        for a in rw_.GetAtoms():  # each atom's H count as drawn: no OH where a bond to the line was left out
            a.SetNumExplicitHs(dm.GetAtomWithIdx(a.GetIdx()).GetTotalNumHs())
            a.SetNoImplicit(True)
        rw_.RemoveBond(closure["h1"], closure["cl"])
        rw_.RemoveBond(closure["h2"], closure["cr"])
        for c_ in {closure["cl"], closure["cr"]}:
            if rw_.GetAtomWithIdx(c_).GetSymbol() == "C":
                rw_.GetAtomWithIdx(c_).SetProp("atomLabel", "")  # a point on the line, never a CH2 / CH4 label
        draw_mol = rw_.GetMol()
        draw_mol.UpdatePropertyCache(strict=False)
        o.prepareMolsBeforeDrawing = False
        style["closing_line"] = closure["shape"]
    if hl:
        o.fillHighlights = True
        o.continuousHighlight = False
        d.DrawMolecule(draw_mol, highlightAtoms=list(hl), highlightAtomColors=hl, highlightBonds=[],
                       highlightAtomRadii={i: 0.45 for i in hl})
    else:
        d.DrawMolecule(draw_mol)
    if circles:
        d.SetColour(ink)
        d.SetLineWidth(max(1, int(round(style["line"]))))
        d.SetFillPolys(False)
        for ring in arom_rings:
            pts_r = np.array([xy[i] for i in ring])
            c = pts_r.mean(0)
            r_in = float(np.mean(np.linalg.norm(pts_r - c, axis=1))) * math.cos(math.pi / len(ring))
            r = 0.62 * r_in
            d.DrawEllipse(Point2D(*(c - r)), Point2D(*(c + r)))
        d.SetFillPolys(True)
    if not typeset_l and rng.random() < 0.1:  # item 12: NMR assignment marks next to some atoms (numbers, letters, primes), not in the label
        real = [a.GetIdx() for a in dm.GetAtoms() if a.GetAtomicNum() > 1]
        if real:
            pick = rng.sample(real, min(len(real), rng.randint(3, 10)))
            kind = rng.choice(["num", "num", "let", "prime"])
            col = rng.choice([ink, (0.85, 0.1, 0.1), (0.1, 0.2, 0.85), (0.85, 0.1, 0.1)])
            d.SetColour(col)
            fs0 = d.FontSize()
            d.SetFontSize(fs0 * rng.uniform(0.55, 0.8))
            for n_, i in enumerate(pick, 1):
                mark = str(n_) if kind == "num" else "abcdefghij"[n_ - 1] if kind == "let" else f"{n_}'"
                nb = [xy[n.GetIdx()] for n in dm.GetAtomWithIdx(i).GetNeighbors()]
                away = xy[i] - (np.mean(nb, axis=0) if nb else xy[i] + np.array([0.0, -1.0]))
                away = away / (np.linalg.norm(away) or 1.0)
                d.DrawString(mark, Point2D(*(xy[i] + 0.45 * bl * away)), 0)
            d.SetFontSize(fs0)
            d.SetColour(ink)
            style["nmr_marks"] = len(pick)
    if bare_c and style.get("typeset_line"):  # H of each written C: on vertical bonds above / below, or "H2" above
        d.SetColour(ink)
        d.SetLineWidth(max(1, int(round(style["line"]))))
        fs_ = d.FontSize()
        h_mode = {"bareC_bonds": "bonds", "bareC_h2": "h2"}.get(FORCE) or rng.choice(["bonds", "bonds", "h2"])
        for a in dm.GetAtoms():
            if a.GetIdx() not in bare_set or a.GetTotalNumHs() == 0:
                continue
            i = a.GetIdx()
            up = any(xy[n.GetIdx()][1] > xy[i][1] + 0.4 * bl for n in a.GetNeighbors())
            down = any(xy[n.GetIdx()][1] < xy[i][1] - 0.4 * bl for n in a.GetNeighbors())
            free = [s_ for s_, taken in ((1.0, up), (-1.0, down)) if not taken][: a.GetTotalNumHs()]
            if h_mode == "h2" and not up:  # "H2" (or "H") written straight above the C
                n_h = a.GetTotalNumHs()
                d.SetFontSize(fs_ * 0.8)
                d.DrawString("H" + (f"<sub>{n_h}</sub>" if n_h > 1 else ""), Point2D(*(xy[i] + np.array([0.0, 0.55 * bl]))), 0)
                d.SetFontSize(fs_)
                continue
            for s_ in free:
                d.DrawLine(Point2D(*(xy[i] + np.array([0.0, s_ * 0.3 * bl]))), Point2D(*(xy[i] + np.array([0.0, s_ * 0.75 * bl]))))
                d.SetFontSize(fs_ * 0.85)
                d.DrawString("H", Point2D(*(xy[i] + np.array([0.0, s_ * 1.0 * bl]))), 0)
                d.SetFontSize(fs_)
        style["bare_c"] = h_mode
    closure_pts = np.zeros((0, 2))
    closure_star = None
    if closure is not None:
        import re as _re
        h1, h2, cl_, cr_ = closure["h1"], closure["h2"], closure["cl"], closure["cr"]
        below = "below" in closure["shape"]
        def off(i):  # where a line leaving atom i starts: at the atom, or just past its label
            a = dm.GetAtomWithIdx(i)
            lab = a.GetProp("atomLabel") if a.HasProp("atomLabel") else ("" if a.GetSymbol() == "C" else a.GetSymbol())
            if i in (cl_, cr_) and a.GetSymbol() == "C":
                lab = ""
            n_ = len(_re.sub(r"<[^>]+>", "", lab))
            return 0.0 if not n_ else (0.32 + 0.14 * (n_ - 1)) * bl
        yb = (xy[cl_][1] + xy[cr_][1]) / 2
        # the vertical parts just out from the chain's ends; a wider linker is reached along the line's long side
        xl = (min(xy[h1][0], xy[cl_][0] - 0.3 * bl) if cl_ == cr_ else xy[h1][0]) - 0.95 * bl
        xr = (max(xy[h2][0], xy[cr_][0] + 0.3 * bl) if cl_ == cr_ else xy[h2][0]) + (1.75 if below else 0.95) * bl
        s1, s2 = xy[h1] - np.array([off(h1), 0.0]), xy[h2] + np.array([off(h2), 0.0])
        p1, p4 = np.array([xl, xy[h1][1]]), np.array([xr, xy[h2][1]])
        if closure["shape"].startswith("arc"):
            y0 = (p1[1] + p4[1]) / 2
            rx, ry, sg = (xr - xl) / 2, abs(yb - y0), (-1.0 if below else 1.0)
            arc = [np.array([(xl + xr) / 2 - rx * math.cos(t), y0 + sg * ry * math.sin(t)]) for t in np.linspace(0, math.pi, 41)]
            polylines = [[s1, p1] + arc + [p4, s2]]
        elif cl_ == cr_:
            polylines = [[s1, p1, np.array([xl, yb]), np.array([xr, yb]), p4, s2]]
        else:
            sl = -1.0 if xy[cl_][0] >= xl else 1.0  # the side of the linker atom the line comes in from
            sr = 1.0 if xy[cr_][0] <= xr else -1.0
            def vin(i, y0):  # a linker end atom further out than the line: the vertical runs straight into it
                a = dm.GetAtomWithIdx(i)
                lab = a.GetSymbol() != "C" or (a.HasProp("atomLabel") and a.GetProp("atomLabel"))
                return xy[i] + np.array([0.0, (0.3 * bl if lab else 0.0) * (1.0 if y0 > xy[i][1] else -1.0)])
            # (the vertical met the last linker bond inside it, leaving a stub / triangle)
            left = ([s1, np.array([xy[cl_][0], xy[h1][1]]), vin(cl_, xy[h1][1])] if xy[cl_][0] < xl
                    else [s1, p1, np.array([xl, yb]), xy[cl_] + np.array([sl * off(cl_), 0.0])])
            right = ([vin(cr_, xy[h2][1]), np.array([xy[cr_][0], xy[h2][1]]), s2] if xy[cr_][0] > xr
                     else [xy[cr_] + np.array([sr * off(cr_), 0.0]), np.array([xr, yb]), p4, s2])
            polylines = [left, right]
        d.SetColour(ink)
        d.SetLineWidth(max(1, int(round(style["line"]))))
        pts_l = []
        for pl in polylines:
            for u_, v_ in zip(pl, pl[1:]):
                d.DrawLine(Point2D(*u_), Point2D(*v_))
                n_ = max(1, int(np.linalg.norm(v_ - u_) / (0.25 * bl)))
                pts_l += [u_ + (v_ - u_) * t for t in np.linspace(0, 1, n_ + 1)]
            for q_ in pl:
                c2 = d.GetDrawCoords(Point2D(*q_))
                extra_px.append([c2.x, c2.y])
        closure_pts = np.array(pts_l)
        if cl_ == cr_:  # where the line leaves the chain: the open ends of the open label (synth/arch2.open_label)
            closure_star = (h1, h2, cl_, np.array([[d.GetDrawCoords(Point2D(*q_)).x, d.GetDrawCoords(Point2D(*q_)).y]
                                                   for q_ in (p1, p4)], dtype=float))
    # where each atom landed on the canvas, for the MolScribe label (synth/ms_label.py)
    atom_px = np.array([[d.GetDrawCoords(i).x, d.GetDrawCoords(i).y] for i in range(dm.GetNumAtoms())], dtype=float)
    style["_graph"] = dict(mol=dm, pts=atom_px, aromatic=circles)
    # RDKit does not shrink a fixed-bond-length drawing that overflows its canvas: the structure would
    # be cut by the image edge while its label still has every atom (seen in ~5% of drawings)
    W, H = int(span[0] * scale), int(span[1] * scale)
    room = np.array([0.3 * style["bond_px"] if (a.GetSymbol() != "C" and a.GetAtomicNum() != 0) or a.GetPropsAsDict().get("atomLabel")
                     else 0.0 for a in dm.GetAtoms()])
    if (atom_px[:, 0] < room).any() or (atom_px[:, 1] < room).any() or (atom_px[:, 0] > W - room).any() or (atom_px[:, 1] > H - room).any():
        raise ValueError("drawing cut by the canvas")
    if circled:
        d.SetColour(ink)
        d.SetLineWidth(1)
        d.SetFillPolys(False)
        r = 0.17 * bl
        for i in charged:
            c = xy[i] + np.array([0.3, 0.3]) * bl
            d.DrawEllipse(Point2D(*(c - r)), Point2D(*(c + r)))
            q = dm.GetAtomWithIdx(i).GetFormalCharge()
            d.DrawLine(Point2D(c[0] - 0.6 * r, c[1]), Point2D(c[0] + 0.6 * r, c[1]))
            if q > 0:
                d.DrawLine(Point2D(c[0], c[1] - 0.6 * r), Point2D(c[0], c[1] + 0.6 * r))
        d.SetFillPolys(True)
    support = [a.GetIdx() for a in dm.GetAtoms() if a.HasProp("_support")]
    if support:  # the P of a support end in a circle
        d.SetColour(ink)
        d.SetLineWidth(max(1, int(round(style["line"]))))
        d.SetFillPolys(False)
        for i in support:
            r = 0.3 * bl
            d.DrawEllipse(Point2D(*(xy[i] - r)), Point2D(*(xy[i] + r)))
        d.SetFillPolys(True)
        style["support"] = len(support)
    if bold:  # the front edge of each chair drawn heavy, as in Haworth/chair drawings
        d.SetColour(ink)
        d.SetLineWidth(max(2, int(round(style["line"] * 3.2))))
        for i, j in bold:
            d.DrawLine(Point2D(*xy[i]), Point2D(*xy[j]))

    # brackets and counts, in molecule coordinates
    d.SetColour(ink)
    d.SetLineWidth(max(1, int(round(style["line"]))))
    ends_by_unit = {}
    line_bonds = set() if closure is None else {frozenset((closure["h1"], closure["cl"])), frozenset((closure["h2"], closure["cr"]))}
    bond_list = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in dm.GetBonds()
                 if frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) not in line_bonds]
    chain_like = chain or closure is not None  # a style 1 cyclic is drawn as a left-to-right chain
    labelled = [(a.GetIdx(), 0.4 * bl) for a in dm.GetAtoms() if (a.GetSymbol() != "C" or a.HasProp("atomLabel"))
                and not (a.GetAtomicNum() == 0 and not a.GetPropsAsDict().get("atomLabel"))]
    if wavy:  # a wavy line across each open chain end instead of brackets and a count
        for i, j in open_ends:
            p, q = xy[i], xy[j]
            P = p + 0.6 * (q - p)
            dv = (q - p) / (np.linalg.norm(q - p) or 1.0)
            pp = np.array([-dv[1], dv[0]])
            pts = [P + pp * bl * (t - 0.5) * 0.9 + dv * 0.08 * bl * math.sin(t * 4 * math.pi) for t in np.linspace(0, 1, 25)]
            for u, v in zip(pts, pts[1:]):
                d.DrawLine(Point2D(*u), Point2D(*v))
        d.FinishDrawing()
        img = _tight(Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB"), rng, atom_px)
        if style["caption"]:
            img = _caption(img, rng.choice(names) if names and rng.random() < 0.6 else rng.choice(NAMES), style, ink)
        return img, style
    # the copolymer word (the model reads r, b, co as atoms): above the "][" pair, or on the
    # bond between them ("]-r-[", "]-b-[" for a block, "]-co-["), or a slash across that bond (= co); "b" gets
    # no token (a block is the plain sequence of brackets)
    # one bracket around both units with a slash across the bond between them (PLLA-co-PTMC
    # drawn [ A / B ]n): the inner "][" is not drawn; its brackets and the first unit's count stay in the label
    shared_k = {}
    for i, j, k in crossings:
        shared_k.setdefault(frozenset((i, j)), set()).add(k)
    wmode = None
    if cop in ("RAN", "ALT"):
        wmode = rng.choices(["above", "inline", "slash"], [0.45, 0.35, 0.2 if cop == "RAN" else 0.0])[0]
    elif cop == "BLO" and rng.random() < 0.3:
        wmode = rng.choice(["above", "inline"])
    one_bracket = (wmode == "slash" and chain and len(srus) == 2
                   and sum(1 for ks in shared_k.values() if len(ks) == 2) == 1 and rng.random() < 0.5)
    cross_main = [c_ for c_ in crossings if frozenset(c_[:2]) not in line_bonds]
    gap_ = 0.13 if wmode in ("inline", "slash") else 0.3
    if closure is None:
        placed = brackets(xy, srus, cross_main, chain, bl, rng, bond_list, labelled, gap=gap_)
    else:  # the ring's units as on a chain (upright brackets); a tadpole's tail or a side chain as on an arm
        ring_ = next((set(r) for r in sorted(Chem.GetSymmSSSR(dm), key=len) if closure["h1"] in r and closure["cl"] in r), set())
        ring_k = {k_ for k_, (atoms_, _) in enumerate(srus) if atoms_ & ring_}
        placed = (brackets(xy, srus, [c_ for c_ in cross_main if c_[2] in ring_k], True, bl, rng, bond_list, labelled, gap=gap_)
                  + brackets(xy, srus, [c_ for c_ in cross_main if c_[2] not in ring_k], False, bl, rng, bond_list, labelled, gap=gap_))
    if closure is not None:  # the two brackets on the line: upright on its short horizontal ends, as tall as the unit's others
        line_br = [dict(k=k_, bond=(i_, j_)) for i_, j_, k_ in crossings if frozenset((i_, j_)) in line_bonds]
        for br in line_br:
            i, j = int(br["bond"][0]), int(br["bond"][1])
            side = -1.0 if i == closure["h1"] else 1.0
            mates = [b for b in placed if b["k"] == br["k"] and b["upright"] and frozenset(b["bond"]) not in line_bonds]
            obst = [(a_, r_) for a_, r_ in labelled if a_ != i] + [(a_, 0.28 * bl) for a_ in range(len(xy))
                                                                  if a_ != i and a_ not in dict(labelled)]
            best = None
            for f_ in (0.4, 0.5, 0.62):
                P = xy[i] + np.array([side * f_ * bl, 0.0])
                if mates:
                    top, bot = mates[0]["P"][1] + mates[0]["hi"], mates[0]["P"][1] + mates[0]["lo"]
                else:
                    ys_ = np.array([xy[a][1] for a in srus[br["k"]][0]])
                    top, bot = ys_.max() + 0.3 * bl, ys_.min() - 0.3 * bl
                    if top - bot > 2.6 * bl:  # a tall unit (a brush's side chain): a short bracket, the count clear of it
                        top, bot = P[1] + 0.65 * bl, P[1] - 0.65 * bl
                top, bot = max(top, P[1] + 0.45 * bl), min(bot, P[1] - 0.45 * bl)
                up = _free(P, np.array([0.0, 1.0]), top - P[1], xy, bond_list, obst) - 0.15 * bl
                dn = _free(P, np.array([0.0, -1.0]), P[1] - bot, xy, bond_list, obst) - 0.15 * bl
                top, bot = P[1] + min(top - P[1], up), P[1] - min(P[1] - bot, dn)
                if best is None or min(top - P[1], P[1] - bot) > best[0]:
                    best = (min(top - P[1], P[1] - bot), P, top, bot)
            _, P, top, bot = best
            br.update(P=P, P0=P, perp=np.array([0.0, 1.0]), d=np.array([side, 0.0]), lo=bot - P[1], hi=top - P[1], upright=True)
            br["A"], br["B"] = P + br["lo"] * br["perp"], P + br["hi"] * br["perp"]
        placed += line_br
        ups = {}
        for br in placed:  # one size for the unit's two brackets
            if br["upright"] and frozenset(br["bond"]) in line_bonds:
                ups.setdefault(br["k"], []).append(br)
        for k_, brs in ups.items():
            top, bot = min(b["P"][1] + b["hi"] for b in brs), max(b["P"][1] + b["lo"] for b in brs)
            for b in brs:
                b["hi"], b["lo"] = top - b["P"][1], bot - b["P"][1]
                b["A"], b["B"] = b["P"] + b["lo"] * b["perp"], b["P"] + b["hi"] * b["perp"]
    if any(min(b["hi"], -b["lo"]) < 0.3 * bl for b in placed):
        raise ValueError("no room for a bracket")  # crowded drawing: the generator skips it
    # a counted arm ("[ core-[unit]n-end ]4", synth/arch2.py): one big bracket on the core bond and a closing bracket
    # after the arm's end group, both covering the whole arm, the count beside the closing one
    close_arm = {}
    if m.HasProp("_close_arm"):
        for k, (atoms, lab) in enumerate(srus):
            mine = [b for b in placed if b["k"] == k]
            if len(mine) != 1 or not lab.strip().isdigit():
                continue
            b = mine[0]
            pts = np.array([xy[a] for a in atoms])
            sx = 1.0 if pts[:, 0].mean() >= b["P"][0] else -1.0  # the arm runs right (or left) of the core bond
            din, up = np.array([sx, 0.0]), np.array([0.0, 1.0])
            ymid = (pts[:, 1].min() + pts[:, 1].max()) / 2
            H = (pts[:, 1].max() - pts[:, 1].min()) / 2 + 0.55 * bl
            P1 = np.array([b["P"][0], ymid])
            b["P0"] = b["P"]  # the crossing itself stays the bracket token's place in the MolScribe label
            b["P"], b["perp"], b["d"], b["lo"], b["hi"] = P1, up, -din, -H, H
            b["A"], b["B"] = P1 - H * up, P1 + H * up
            far = pts[:, 0].max() if sx > 0 else pts[:, 0].min()
            P2 = np.array([far + sx * 0.6 * bl, ymid])
            close_arm[k] = (P2 - H * up, P2 + H * up, din)
    # where each bracket crosses its bond, in pixels (MolScribe label: one [Bkt] atom per crossing)
    bpx = np.array([[d.GetDrawCoords(Point2D(*br.get("P0", br["P"]))).x, d.GetDrawCoords(Point2D(*br.get("P0", br["P"]))).y] for br in placed],
                   dtype=float).reshape(-1, 2)
    atom_px = np.vstack([atom_px, bpx])
    style["_graph"].update(pts=atom_px, brackets=[tuple(int(x) for x in br["bond"]) for br in placed])
    hidden = {id(br) for br in placed if one_bracket and len(shared_k[frozenset(br["bond"])]) == 2}
    # a form-A network's bond from a unit to the bridge outside: not drawn (real drawings bracket only the main chain);
    # the label keeps its bracket token (synth/arch2.py marks the bridge atom)
    hidden |= {id(br) for br in placed if dm.GetAtomWithIdx(int(br["bond"][1])).HasProp("_hide_br")}
    # a branch of a hyperbranched unit drawn as a short wavy stub instead of a bracket (the dev2
    # check: the model read such stubs as CH3); the label keeps its bracket token there
    n_cross = {}
    for br in placed:
        n_cross[br["k"]] = n_cross.get(br["k"], 0) + 1
    wavy_branch = set()
    force_wavy = arch == "network" and m.HasProp("_wavy_ends")  # synth/arch2.py layout: ~1/3 of networks
    # (the linear generator's networks and every dendritic drawing keep the earlier random rule)
    old_rule = arch == "dendritic_hyperbranched" or (arch == "network" and not m.HasProp("_keep_xy"))
    if force_wavy or (old_rule and rng.random() < 0.5):
        for br in placed:
            i, j = br["bond"]
            if dm.GetAtomWithIdx(j).GetAtomicNum() == 0 and not dm.GetAtomWithIdx(j).GetIsotope() \
                    and (force_wavy or ((n_cross[br["k"]] >= 3 or arch == "network") and rng.random() < 0.6)):
                wavy_branch.add(id(br))
        if len(wavy_branch) == len(placed):  # keep at least one real bracket
            wavy_branch.discard(id(placed[0]))
    # a crosslinker unit's far bonds into the next chain (synth/arch2.py marks them): always a wavy cut
    wavy_end = {id(br) for br in placed if dm.GetAtomWithIdx(int(br["bond"][1])).HasProp("_wavy_end")}
    wavy_branch |= wavy_end
    for br in placed:
        if id(br) in hidden:
            ends_by_unit.setdefault(br["k"], [])
            continue
        if id(br) in wavy_branch:
            P, dv = br["P"], br["d"]
            pp = np.array([-dv[1], dv[0]])
            big = force_wavy or id(br) in wavy_end
            amp, ln = (0.13, 1.0) if big else (0.07, 0.7)  # networks: a wave that shows at thumbnail size
            pts = [P + pp * bl * (t - 0.5) * ln + dv * amp * bl * math.sin(t * 4 * math.pi)
                   for t in np.linspace(0, 1, 31 if big else 21)]
            for u, v in zip(pts, pts[1:]):
                d.DrawLine(Point2D(*u), Point2D(*v))
            style["wavy_branch"] = len(wavy_branch)
            continue
        A, B, dvec, lo, hi = br["A"], br["B"], br["d"], br["lo"], br["hi"]
        if style["round"]:
            bulge = min(0.07 * (hi - lo), 0.22 * bl)
            pts = [A + s_ * (B - A) + bulge * (1 - (2 * s_ - 1) ** 2) * dvec for s_ in np.linspace(0, 1, 17)]
            for u, v in zip(pts, pts[1:]):
                d.DrawLine(Point2D(*u), Point2D(*v))
        else:
            serif = -0.14 * bl * dvec
            for u, v in ((A + serif, A), (A, B), (B, B + serif)):
                d.DrawLine(Point2D(*u), Point2D(*v))
        ends_by_unit.setdefault(br["k"], []).append((A, B, dvec))
    extra_px = list(extra_px)
    for k, (A, B, dvec) in close_arm.items():  # the closing bracket of a counted arm (no bond crosses it)
        for q in (A, B):
            c_ = d.GetDrawCoords(Point2D(*q))
            extra_px.append([c_.x, c_.y])
        serif = -0.14 * bl * dvec
        for u, v in ((A + serif, A), (A, B), (B, B + serif)):
            d.DrawLine(Point2D(*u), Point2D(*v))
        ends_by_unit[k] = [(A, B, dvec)]
    fs = d.FontSize()
    counts_px = []
    drawn_count = None
    if one_bracket:
        style["one_bracket"] = True
    if one_bracket:  # the unit whose drawn bracket is right-most carries the one count
        right_k = max(ends_by_unit, key=lambda k: max((e[0][0] for e in ends_by_unit[k]), default=-1e9))
        drawn_count = srus[right_k][1]
    for k, ends in sorted(ends_by_unit.items(), key=lambda kv: one_bracket and kv[0] != right_k):
        if one_bracket and k != right_k:  # its count is not drawn: the token sits at its (left) bracket, same text
            A, B, dv = ends[0]
            c_ = d.GetDrawCoords(Point2D(*((A + B) / 2)))
            counts_px.append((drawn_count, [c_.x, c_.y]))
            continue
        # the count beside the closing bracket (right-most on a chain, the outer one on an arm),
        # at the free spot nearest its lower end
        # (a style 1 cyclic: the ring's units as on a chain; a tail or side chain as on an arm)
        chain_k = chain or (closure is not None and any(b["upright"] for b in placed if b["k"] == k))
        A, B, dv = max(ends, key=lambda e: (e[0][0] + e[1][0]) if chain_k else float(e[2] @ (e[0] - xy.mean(0))))
        low = A if A[1] < B[1] else B
        out = dv if not chain_k else np.array([1.0, 0.0])
        # left-aligned text starting just right of the bracket's lower end (never above or in front)
        w = 0.32 * bl * len(srus[k][1])
        dys, dxs = [-0.28, -0.55], [0.12, 0.4]
        if m.HasProp("_tight_count"):  # synth/arch2.py: the count right at the closing bracket's end (<= ~0.5 bond)
            dys, dxs = [-0.15, -0.28, -0.4], [0.05, 0.15, 0.3]
        elif rng.random() < 0.4:  # closer, farther or lower than usual (counts often missed)
            dys, dxs = [rng.uniform(-0.8, -0.12)] + dys, [rng.uniform(0.03, 0.7)] + dxs
        cands = [low + bl * (dx * out + np.array([0, dy])) for dy in dys for dx in dxs]
        probes = [np.array([0.05 * bl, 0]), np.array([0.5 * w, 0]), np.array([w, 0])]
        mids = np.array([(xy[i_] + xy[j_]) / 2 for i_, j_ in bond_list]) if bond_list else xy
        pts_ = np.vstack([xy, mids, closure_pts])
        clear = [min(float(np.min(np.linalg.norm(pts_ - (c + q), axis=1))) for q in probes) for c in cands]
        free = next((n for n, c in enumerate(clear) if c > 0.45 * bl), None)
        if free is None:  # the count would sit on an atom label or bond and read as its subscript
            raise ValueError("no clear place for the count")
        pos = cands[free]
        d.SetFontSize(fs * (rng.uniform(0.95, 1.3) if k in close_arm else rng.uniform(0.65, 1.25)))
        d.DrawString(srus[k][1], Point2D(*pos), 1)  # 1 = start-aligned
        d.SetFontSize(fs)
        c_ = d.GetDrawCoords(Point2D(*(pos + np.array([0.5 * w, 0.0]))))  # the count's middle, for the MolScribe label
        counts_px.append((srus[k][1], [c_.x, c_.y]))
    if wmode:  # the copolymer word at each "][" pair
        word = "alt" if cop == "ALT" else "b" if cop == "BLO" else rng.choice(["co", "co", "co", "ran", "stat", "r", "r", "st"])
        pairs = {}
        for br in placed:
            pairs.setdefault(frozenset(br["bond"]), []).append(br)
        wpx = []
        for brs in pairs.values():
            if len(brs) != 2 or brs[0]["k"] == brs[1]["k"]:
                continue
            if wmode in ("inline", "slash"):  # on the bond between the two brackets
                M = np.mean([b["P"] for b in brs], axis=0)
                if wmode == "slash":
                    d.DrawLine(Point2D(*(M + np.array([-0.12, -0.25]) * bl)), Point2D(*(M + np.array([0.12, 0.25]) * bl)))
                    p_ = d.GetDrawCoords(Point2D(*M))
                    wpx.append([p_.x, p_.y])
                    continue
                half = np.array([0.16 * bl * len(word) + 0.08 * bl, 0.22 * bl])
                d.SetColour((1.0, 1.0, 1.0))
                d.SetFillPolys(True)
                d.DrawRect(Point2D(*(M - half)), Point2D(*(M + half)))
                d.SetColour(ink)
                d.SetFontSize(fs * rng.uniform(0.8, 1.0))
                d.DrawString(word, Point2D(*M), 0)
                d.SetFontSize(fs)
                p_ = d.GetDrawCoords(Point2D(*M))
                wpx.append([p_.x, p_.y])
                continue
            x = float(np.mean([b["P"][0] for b in brs]))
            top = max(max((b["A"][1], b["B"][1])) for b in brs)
            mids = np.array([(xy[b.GetBeginAtomIdx()] + xy[b.GetEndAtomIdx()]) / 2 for b in dm.GetBonds()])
            pts_ = np.vstack([xy, mids])
            spot = next((np.array([x, top + dy * bl]) for dy in (0.35, 0.6, 0.9)
                         if min(float(np.min(np.linalg.norm(pts_ - (np.array([x, top + dy * bl]) + q), axis=1)))
                                for q in (np.zeros(2), np.array([0.3 * bl, 0]), np.array([-0.3 * bl, 0]))) > 0.45 * bl), None)
            if spot is None:
                raise ValueError("no clear place for the copolymer word")
            d.SetFontSize(fs * rng.uniform(0.8, 1.0))
            d.DrawString(word, Point2D(*spot), 0)  # 0 = centred
            d.SetFontSize(fs)
            p_ = d.GetDrawCoords(Point2D(*spot))
            wpx.append([p_.x, p_.y])
        style["word"] = ("/" if wmode == "slash" else word) + ("" if wmode == "above" else " inline")
        token = "co" if wmode == "slash" else word
        if wpx and word != "b":  # a block's "b" is drawn but not written in the label
            atom_px = np.vstack([atom_px, np.array(wpx, dtype=float)])
            style["_graph"].update(pts=atom_px, words=[token] * len(wpx))
    if counts_px:  # rows: atoms, brackets, words, counts
        atom_px = np.vstack([atom_px, np.array([p_ for _, p_ in counts_px], dtype=float)])
        style["_graph"].update(pts=atom_px, counts=[c for c, _ in counts_px])
    if closure_star is not None:  # two extra rows after the counts (molscribe_label ignores them; arch2_rows reads them)
        atom_px = np.vstack([atom_px, closure_star[3]])
        style["_graph"].update(pts=atom_px, closure=closure_star[:3])
    d.FinishDrawing()
    all_px = atom_px if not extra_px else np.vstack([atom_px, np.array(extra_px, dtype=float)])
    img = _tight(Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB"), rng, all_px)
    if extra_px:  # (the crop moved the stacked copy: the atom rows follow it; before they did not)
        atom_px[:] = all_px[: len(atom_px)]
    # each block or unit in its own colour, end groups in another (about 1 in 10 of the
    # failures on the development set colour parts of the structure)
    if style["colour"] == "bw" and not oldscan and srus and rng.random() < 0.08:
        group = [min((k for k, (atoms, _) in enumerate(srus) if i in atoms), key=lambda k: len(srus[k][0]), default=-1)
                 for i in range(dm.GetNumAtoms())]
        img = _part_colours(img, atom_px[: dm.GetNumAtoms()], group, rng)
        style["parts"] = True
    if style["caption"]:  # the polymer's own name (when known), else a compound number, under the drawing
        img = _caption(img, rng.choice(names) if names and rng.random() < 0.6 else rng.choice(NAMES), style, ink)
    if not oldscan and rng.random() < 0.03:  # a pale, low-contrast drawing
        a = np.asarray(img).astype(float)
        f = rng.uniform(0.35, 0.6)
        img = Image.fromarray((255 - (255 - a) * f).clip(0, 255).astype(np.uint8))
        style["faint"] = round(f, 2)
    return img, style


PART_COLOURS = [(200, 30, 30), (30, 60, 200), (20, 130, 40), (230, 120, 0), (130, 40, 160), (0, 0, 0), (40, 150, 200)]


def _part_colours(img, pts, group, rng):
    """Recolour the ink by the nearest atom's group (a unit index, -1 outside every bracket)."""
    a = np.asarray(img.convert("RGB")).astype(float)
    gray = a.mean(axis=2)
    ys, xs = np.nonzero(gray < 200)
    if not len(ys) or not len(pts):
        return img
    cols = rng.sample(PART_COLOURS, min(len(PART_COLOURS), len(set(group))))
    colour_of = {g: cols[k % len(cols)] for k, g in enumerate(sorted(set(group)))}
    if rng.random() < 0.5:
        colour_of[-1] = (0, 0, 0)  # end groups often stay black
    P = np.asarray(pts, dtype=float)
    out = a.copy()
    for start in range(0, len(ys), 20000):
        yy, xx = ys[start:start + 20000], xs[start:start + 20000]
        near = np.argmin((P[None, :, 0] - xx[:, None]) ** 2 + (P[None, :, 1] - yy[:, None]) ** 2, axis=1)
        dark = ((255 - gray[yy, xx]) / 255)[:, None]
        c = np.array([colour_of[group[k]] for k in near], dtype=float)
        out[yy, xx] = 255 - (255 - c) * dark
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def _caption(img, text, style, ink):
    from PIL import ImageDraw, ImageFont
    size = max(10, int(style["bond_px"] * 0.55))
    try:
        font = ImageFont.truetype(rf"C:\Windows\Fonts\{style['font'] or 'arial.ttf'}", size)
    except OSError:
        font = ImageFont.load_default()
    out = Image.new("RGB", (img.width, img.height + int(size * 1.6)), "white")
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    w = dr.textlength(text, font=font)
    dr.text(((img.width - w) / 2, img.height + size * 0.2), text, fill=tuple(int(255 * c) for c in ink), font=font)
    return out


def _tight(img: Image.Image, rng, pts=None) -> Image.Image:
    """Crop to the ink with a small margin, as detector crops are. ``pts`` (atom positions in pixels,
    n x 2) are moved with the crop, in place."""
    box = ImageOps.invert(img.convert("L")).point(lambda v: 255 if v > 25 else 0).getbbox()
    if box:
        m = int(rng.uniform(0.02, 0.08) * max(img.size))
        box = (max(0, box[0] - m), max(0, box[1] - m), min(img.width, box[2] + m), min(img.height, box[3] + m))
        img = img.crop(box)
        if pts is not None:
            pts -= np.array(box[:2], dtype=float)
    return img
