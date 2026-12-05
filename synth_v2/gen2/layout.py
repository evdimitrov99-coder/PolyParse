"""2D layout for v2: several layout engines + chemist-style post-processing (straight horizontal backbone)."""
import math, random
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D

BOND = 1.0  # all layouts normalised to bond length 1.0, y up


def sru_info(m):
    """List of (atom_set, crossing_bonds[(in,out)], label) for every SRU sgroup."""
    out = []
    for sg in Chem.GetMolSubstanceGroups(m):
        if sg.GetProp('TYPE') != 'SRU':
            continue
        atoms = set(sg.GetAtoms())
        cross = []
        for b in m.GetBonds():
            a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (a in atoms) != (c in atoms):
                cross.append((a, c) if a in atoms else (c, a))
        lab = sg.GetProp('LABEL') if sg.HasProp('LABEL') else 'n'
        out.append((atoms, cross, lab))
    return out


def upright_wanted(m, srus):
    """True for chain drawings (homo, block, co, graft backbone), where main-chain brackets stand upright.
    False for stars (3+ main units hang on a core) and cyclic chains (one unit closed through a linker),
    whose brackets follow the arms or the ring ."""
    top = [(a, c) for a, c, _ in srus if not any(a < b for b, _, _ in srus)]
    inside = set().union(*[a for a, _, _ in srus]) if srus else set()
    outer_hits = [a for a, c in top if any(o not in inside for _, o in c)]
    if len(outer_hits) >= 3:
        return False
    # components of the atoms outside every unit
    comp = {}
    for at in m.GetAtoms():
        k = at.GetIdx()
        if k in inside or k in comp:
            continue
        stack = [k]; comp[k] = k
        while stack:
            x = stack.pop()
            for nb in m.GetAtomWithIdx(x).GetNeighbors():
                y = nb.GetIdx()
                if y not in inside and y not in comp:
                    comp[y] = k; stack.append(y)
    for a, c in top:
        outs = [comp.get(o) for _, o in c if o not in inside]
        if len(outs) >= 2 and len(set(outs)) < len(outs):
            return False
    return True


def tilt_pen(xy, srus):
    """Main-chain crossing bonds far from horizontal (their brackets would lie on their side)."""
    pen = 0.0
    for atoms, cross, _ in srus:
        if any(atoms < b for b, _, _ in srus):
            continue
        for i, o in cross:
            v = xy[o] - xy[i]; L = float(np.hypot(*v)) or 1.0
            if abs(v[0]) / L < 0.8:
                pen += 3
    return pen


def end_pen(m, xy):
    """Open chain ends (*) that do not leave the drawing outward along the chain: a chemist draws the end bond
    roughly horizontal and pointing away from the drawing ."""
    real = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 0]
    if not real:
        return 0.0
    c = xy[real].mean(0)
    srus = sru_info(m)
    nested = set()
    for atoms, _, _ in srus:
        if any(atoms < b for b, _, _ in srus):
            nested |= atoms  # a side-chain unit's open end may hang any way (graft)
    pen = 0.0
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0 or a.GetDegree() != 1:
            continue
        k = a.GetIdx(); nb = a.GetNeighbors()[0].GetIdx()
        if nb in nested:
            continue
        v = xy[k] - xy[nb]; L = float(np.hypot(*v)) or 1.0
        w = xy[nb] - c
        if abs(v[0]) / L < 0.6 or (abs(w[0]) > 0.5 and v[0] * w[0] < 0):
            pen += 3
    return pen


def _norm(xy, m):
    L = [np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()]) for b in m.GetBonds()]
    L = [l for l in L if l > 1e-6]
    if not L:
        return xy
    return xy / np.median(L)


def plain(m):
    """Copy for layout/drawing tools: dummy atoms -> carbon, no sgroups."""
    mm = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(mm)
    for a in list(mm.GetAtoms()):
        if a.GetAtomicNum() == 0 or a.HasQuery():
            na = Chem.Atom(6 if a.GetAtomicNum() == 0 else a.GetAtomicNum())
            na.SetNoImplicit(a.GetAtomicNum() != 0); na.SetFormalCharge(a.GetFormalCharge()); na.SetIsAromatic(a.GetIsAromatic())
            for prop in ('_v2text', 'atomLabel', 'molFileAlias'):  # an R group / label drawn as its text
                if a.HasProp(prop):
                    na.SetProp(prop, a.GetProp(prop))
            mm.ReplaceAtom(a.GetIdx(), na)
    for a in mm.GetAtoms():
        a.SetIsotope(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    mm = mm.GetMol()
    mm.UpdatePropertyCache(False)
    return mm


def plain_block(m):
    mm = plain(m)
    rdDepictor.Compute2DCoords(mm)
    try:
        return Chem.MolToMolBlock(mm, kekulize=True)
    except Exception:
        return Chem.MolToMolBlock(mm, kekulize=False)


def coords_rdkit(m, seed=0, coordgen=False):
    mm = plain(m)
    rdDepictor.SetPreferCoordGen(coordgen)
    rdDepictor.Compute2DCoords(mm, canonOrient=True, clearConfs=True, nFlipsPerSample=(3 if seed else 0), nSample=(20 if seed else 0), sampleSeed=int(seed), permuteDeg4Nodes=bool(seed))
    rdDepictor.SetPreferCoordGen(False)
    c = mm.GetConformer()
    return np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])


_IND = None
def coords_indigo(m):
    global _IND
    from indigo import Indigo
    if _IND is None:
        _IND = Indigo()
        _IND.setOption('timeout', '3000')  # Indigo's layout can run without end on some rings
    im = _IND.loadMolecule(plain_block(m))
    im.layout()
    xy = []
    for a in im.iterateAtoms():
        x, y, z = a.xyz()
        xy.append([x, y])
    return np.array(xy)


_CDK = None
def coords_cdk(m):
    global _CDK
    from gen2 import cdkbridge
    return cdkbridge.layout(plain_block(m))


def layout_candidates(m, rng, n=4):
    engines = ['rdkit', 'coordgen', 'indigo', 'cdk']
    cands = []
    for e in rng.sample(engines, k=min(n, len(engines))):
        try:
            if e == 'rdkit':
                xy = coords_rdkit(m, seed=rng.randint(1, 10**6))
            elif e == 'coordgen':
                ri = m.GetRingInfo()
                if m.GetNumAtoms() > 90 or any(len(r) > 10 for r in ri.AtomRings()):
                    continue  # CoordGen can run without end on big or macrocyclic drawings
                xy = coords_rdkit(m, coordgen=True)
            elif e == 'indigo':
                xy = coords_indigo(m)
            else:
                xy = coords_cdk(m)
            if xy.shape[0] == m.GetNumAtoms() and np.isfinite(xy).all():
                cands.append((e, _norm(xy, m)))
        except Exception:
            continue
    return cands


def rotate(xy, ang):
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s], [s, c]])
    ctr = xy.mean(0)
    return (xy - ctr) @ R.T + ctr


def straighten(m, xy, srus):
    """Rotate so that the main repeat unit's attachment axis (outside atom -> outside atom) is horizontal."""
    best = None
    for atoms, cross, lab in srus:
        if len(cross) == 2:
            span = len(atoms)
            if best is None or span > best[0]:
                best = (span, cross)
    if best is None:
        # no 2-ended SRU: principal axis horizontal
        c = xy - xy.mean(0)
        u, s, vt = np.linalg.svd(c, full_matrices=False)
        ang = -math.atan2(vt[0, 1], vt[0, 0])
        return rotate(xy, ang)
    (i1, o1), (i2, o2) = best[1]
    v = xy[o2] - xy[o1]
    ang = -math.atan2(v[1], v[0])
    xy = rotate(xy, ang)
    if xy[o1][0] > xy[o2][0]:
        xy = rotate(xy, math.pi)
    return xy


_NONMETAL = {0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}


def quality(m, xy, srus):
    """Lower is better: overlaps, crowding, backbone deviation from the horizontal axis."""
    n = len(xy)
    pen = 0.0
    if n > 1:
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)) + np.eye(n) * 9
        pen += 10.0 * (d < 0.45).sum() / 2 + 1.0 * (d < 0.75).sum() / 2
    # bond crossings
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    if len(bonds) < 400:  # (crossing test is quadratic)
        P = xy
        for i in range(len(bonds)):
            a, b = bonds[i]
            for j in range(i + 1, len(bonds)):
                c, e = bonds[j]
                if len({a, b, c, e}) < 4:
                    continue
                if _cross(P[a], P[b], P[c], P[e]):
                    pen += 8
    for atoms, cross, lab in srus:
        if len(cross) == 2:
            ys = [xy[a][1] for a in atoms]
            (i1, o1), (i2, o2) = cross
            y0 = (xy[o1][1] + xy[o2][1]) / 2
            pen += 0.5 * abs(xy[i1][1] - xy[i2][1])
            # the two brackets of a unit stand facing each other on one line, not one above the other
            # (only for linear chains: stars and other many-arm drawings put arms at every angle)
            ntop = sum(1 for a2, _, _ in srus if not any(a2 < b for b, _, _ in srus))
            top = ntop <= 2 and not any(atoms < b for b, _, _ in srus)
            m1, m2 = (xy[i1] + xy[o1]) / 2, (xy[i2] + xy[o2]) / 2
            if top and abs(m1[1] - m2[1]) > max(0.6, abs(m1[0] - m2[0])):
                pen += 8
    # stretched or squashed bonds (a ring pulled across the drawing); shared bonds between two units may be long
    shared = {}
    for atoms, cross, lab in srus:
        for i, o in cross:
            k = frozenset((i, o)); shared[k] = shared.get(k, 0) + 1
    _MET = {i for i in range(n) if m.GetAtomWithIdx(i).GetAtomicNum() not in _NONMETAL}
    for a, b in bonds:
        L = float(np.hypot(*(xy[a] - xy[b])))
        hi = 2.4 if shared.get(frozenset((a, b)), 0) > 1 else 1.45
        if a in _MET or b in _MET:  # metal-ligand bonds are drawn longer in real complexes (porphyrin core, chelates)
            hi = 2.6
        if L > hi or L < 0.6:
            pen += 6
    w = np.ptp(xy[:, 0]) + 1; h = np.ptp(xy[:, 1]) + 1
    pen += 0.3 * max(0, h / w - 1.2)  # papers are landscape
    return pen


def _cross(p1, p2, p3, p4):
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2, d3, d4 = o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def best_layout(m, rng, n=4):
    srus = sru_info(m)
    cands = layout_candidates(m, rng, n=n)
    scored = []
    up = upright_wanted(m, srus)
    for e, xy in cands:
        xy = straighten(m, xy, srus)
        q = quality(m, xy, srus)
        scored.append((q + (tilt_pen(xy, srus) + end_pen(m, xy) if up else 0.0), q, e, xy))
    if not scored:
        raise RuntimeError('no layout')
    scored.sort(key=lambda t: t[0])
    _, q, e, xy = scored[0]
    if rng.random() < 0.15:  # mirror
        xy = xy * np.array([1, -1])
    return e, xy, q
