"""Cyclic polymer drawn as one bracketed unit whose two open ends are joined by a ring line around the bracket.
gold: the unit closed into a ring, the bracket label over every ring atom, no crossing bond.
label: the two open ends '*' stay as tokens and are bonded to each other (ms_label.graph_label ring_bond); the read-back
(train/ms_graph.py, CLOSED_RING) closes the unit from that '*'-'*' bond.
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from rdkit import Chem

MIN_RING = 5  # the scorer opens a ring of >= 7 atoms, or of 5-6 atoms with a heteroatom in it


def open_ends(m):
    return [a.GetIdx() for a in m.GetAtoms()
            if a.GetAtomicNum() == 0 and a.GetDegree() == 1 and not a.HasProp('_v2text')
            and not (a.HasProp('atomLabel') and a.GetProp('atomLabel') not in ('', '*'))]


def close_gold(cx):
    """Linear one-unit gold with two open ends -> closed-ring gold (CXSMILES). ValueError if it cannot be one."""
    mol = Chem.MolFromSmiles(cx)
    if mol is None:
        raise ValueError('parse')
    st = open_ends(mol)
    sgs = [g for g in Chem.GetMolSubstanceGroups(mol) if g.GetProp('TYPE') == 'SRU']
    if len(st) != 2 or len(sgs) != 1:
        raise ValueError('loop: needs one unit and two open ends')
    nb = [mol.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx() for s in st]
    if nb[0] == nb[1] or mol.GetBondBetweenAtoms(nb[0], nb[1]) is not None:
        raise ValueError('loop: unit too short')
    if all(mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16) for i in nb):
        raise ValueError('hetero join')
    ring = len(Chem.GetShortestPath(mol, nb[0], nb[1]))
    if ring < MIN_RING:
        raise ValueError('loop: ring too small')
    path = Chem.GetShortestPath(mol, nb[0], nb[1])
    if ring < 7 and all(mol.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in path):
        raise ValueError('loop: small carbocycle')  # the scorer keeps it a small molecule (cyclohexane in an n bracket)
    if any(len(r) >= ring for r in mol.GetRingInfo().AtomRings()):
        raise ValueError('loop: a side ring as big as the closed ring')  # the scorer opens the biggest ring
    sg = sgs[0]
    atoms = list(sg.GetAtoms())
    if nb[0] not in atoms or nb[1] not in atoms:
        raise ValueError('loop: open ends not on the unit')
    lab = sg.GetProp('LABEL') if sg.HasProp('LABEL') else 'n'
    rw = Chem.RWMol(mol)
    Chem.ClearMolSubstanceGroups(rw)
    rw.AddBond(nb[0], nb[1], Chem.BondType.SINGLE)
    for s in sorted(st, reverse=True):
        rw.RemoveAtom(s)
    nm = rw.GetMol()
    Chem.SanitizeMol(nm)
    mp0 = lambda i: i - sum(1 for s in st if s < i)
    jb = nm.GetBondBetweenAtoms(mp0(nb[0]), mp0(nb[1]))
    if jb is None or jb.GetIsAromatic() or not any(not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.SINGLE
                                                   for b in nm.GetBonds() if b.IsInRingSize(ring)):
        raise ValueError('loop: closed ring all aromatic')  # the scorer has no single bond to open it at
    mp = lambda i: i - sum(1 for s in st if s < i)
    g = Chem.CreateMolSubstanceGroup(nm, 'SRU')
    for a in atoms:
        if a not in st:
            g.AddAtomWithIdx(mp(a))
    g.SetProp('LABEL', lab); g.SetProp('CONNECT', 'HT')
    inside = {mp(a) for a in atoms if a not in st}
    for b in nm.GetBonds():
        if (b.GetBeginAtomIdx() in inside) != (b.GetEndAtomIdx() in inside):
            g.AddBondWithIdx(b.GetIdx())
    return Chem.MolToCXSmiles(nm)


def _bezier(p0, p1, p2, p3, n=80):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _path(p1, p2, d1, d2, u, nrm, off, style, bond_px, rng):
    """Points of the closing line from p1 to p2; off = distance along nrm (from p1) the line must reach."""
    if style == 'u':
        e1 = p1 + d1 * bond_px * rng.uniform(0.0, 0.5)
        e2 = p2 + d2 * bond_px * rng.uniform(0.0, 0.5)
        a = e1 + nrm * (off - np.dot(e1 - p1, nrm))
        b = e2 + nrm * (off - np.dot(e2 - p1, nrm))
        r = bond_px * rng.uniform(0.0, 0.5)  # rounded corners in some papers
        pts = [p1, e1]
        for c, prev, nxt in ((a, e1, b), (b, a, e2)):
            if r > 1:
                v1 = (prev - c) / max(np.linalg.norm(prev - c), 1e-6)
                v2 = (nxt - c) / max(np.linalg.norm(nxt - c), 1e-6)
                rr = min(r, np.linalg.norm(prev - c) / 2, np.linalg.norm(nxt - c) / 2)
                pts += list(_bezier(c + v1 * rr, c, c, c + v2 * rr, 12))
            else:
                pts.append(c)
        pts += [e2, p2]
        return np.array(pts, dtype=float)
    # arc: one cubic curve leaving each end along its bond, swinging round past the drawing; an end bond that
    # points away from the loop's side is bent level first (else the curve dips under the chain before it turns)
    def _lev(d):
        d = d - min(0.0, float(d @ nrm)) * nrm
        return d / max(np.linalg.norm(d), 1e-6)
    d1, d2 = _lev(d1), _lev(d2)
    k = bond_px * rng.uniform(0.6, 1.6)
    h = off / 0.75
    for _ in range(8):
        c1, c2 = p1 + d1 * k + nrm * h, p2 + d2 * k + nrm * h
        pts = _bezier(p1, c1, c2, p2)
        reach = (pts - p1) @ nrm
        if reach.max() >= off:
            return pts
        h *= 1.25
    return pts


def draw_loop(canvas, px, m, counts, brackets, bond_px, lw, ink, rng, words=()):
    """Draw the ring line between the two open ends. Returns (canvas, px, counts, brackets, words, (s1, s2))."""
    st = open_ends(m)
    if len(st) != 2:
        raise ValueError('loop: open ends')
    s1, s2 = st
    p1, p2 = px[s1].astype(float), px[s2].astype(float)
    n1 = m.GetAtomWithIdx(s1).GetNeighbors()[0].GetIdx()
    n2 = m.GetAtomWithIdx(s2).GetNeighbors()[0].GetIdx()
    d1 = (p1 - px[n1]) / max(np.linalg.norm(p1 - px[n1]), 1e-6)
    d2 = (p2 - px[n2]) / max(np.linalg.norm(p2 - px[n2]), 1e-6)
    L = np.linalg.norm(p2 - p1)
    if L < 1.5 * bond_px:
        raise ValueError('loop: ends too close')
    u = (p2 - p1) / L
    nrm0 = np.array([-u[1], u[0]])
    g = np.asarray(canvas.convert('L'))
    ys, xs = np.nonzero(g < 200)
    ink_pts = np.stack([xs, ys], 1).astype(float)
    # side: the one with less drawing on it (side groups stay outside the ring, as chemists draw it); the line
    # check below moves it to the other side when a count or label is in the way
    style = 'u' if rng.random() < 0.45 else 'arc'
    if style == 'u':  # a box-shaped line follows the page axes, also when the chain is drawn slanted
        nrm0 = np.array([0.0, 1.0]) if abs(nrm0[1]) >= abs(nrm0[0]) else np.array([1.0, 0.0])
    ext_of = lambda s: float(((ink_pts - p1) @ s).max()) if len(ink_pts) else 0.0
    sides = sorted([nrm0, -nrm0], key=ext_of)
    if rng.random() < 0.1:
        sides = sides[::-1]
    lwi = max(1, int(round(lw)))
    for nrm in sides:
        ext = ext_of(nrm)
        off = ext + bond_px * rng.uniform(0.5, 1.1)
        pts = _path(p1, p2, d1, d2, u, nrm, off, style, bond_px, rng)
        # the line must pass only white paper (no atom, bond, bracket, count) away from its two ends
        far = (np.linalg.norm(pts - p1, axis=1) > 0.45 * bond_px) & (np.linalg.norm(pts - p2, axis=1) > 0.45 * bond_px)
        dense = []
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 2))
            dense += list(a + (b - a) * np.linspace(0, 1, n)[:, None])
        dense = np.array(dense)
        far = (np.linalg.norm(dense - p1, axis=1) > 0.45 * bond_px) & (np.linalg.norm(dense - p2, axis=1) > 0.45 * bond_px)
        H, W = g.shape
        clash = False
        rad = lwi + 2
        for x, y in dense[far].round().astype(int):
            x0, x1, y0, y1 = max(0, x - rad), min(W, x + rad + 1), max(0, y - rad), min(H, y + rad + 1)
            if x0 < x1 and y0 < y1 and g[y0:y1, x0:x1].min() < 200:
                clash = True
                break
        if not clash:
            break
    else:
        raise ValueError('loop clash')
    # grow the canvas so the line fits with a margin
    mar = int(bond_px * rng.uniform(0.4, 0.9)) + lwi
    lo = np.floor(dense.min(0)) - mar
    hi = np.ceil(dense.max(0)) + mar
    W, H = canvas.size
    dx, dy = int(max(0, -lo[0])), int(max(0, -lo[1]))
    nW, nH = int(max(W, hi[0]) + dx), int(max(H, hi[1]) + dy)
    if (nW, nH) != (W, H):
        c = Image.new('RGB', (nW, nH), 'white'); c.paste(canvas, (dx, dy)); canvas = c
        sh = np.array([dx, dy], dtype=float)
        px = px + sh; pts = pts + sh
        counts = [(t, (x + dx, y + dy)) for t, (x, y) in counts]
        brackets = [(i, o, (x + dx, y + dy)) for i, o, (x, y) in brackets]
        words = [(t, (x + dx, y + dy)) for t, (x, y) in words]
    # anti-aliased like the renderer's bonds: draw at 3x, shrink, darken the canvas under it
    S = 3
    W, H = canvas.size
    mk = Image.new('L', (W * S, H * S), 0)
    ImageDraw.Draw(mk).line([tuple(p) for p in (pts * S + S / 2)], fill=255, width=lwi * S, joint='curve')
    mk = mk.resize((W, H), Image.LANCZOS)
    a = np.asarray(mk).astype(float)[..., None] / 255.0
    arr = np.asarray(canvas).astype(float)
    inkc = float(ink if ink is not None else 0)
    arr = np.minimum(arr, arr * (1 - a) + inkc * a)
    canvas = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    return canvas, px, counts, brackets, list(words), (s1, s2), style
