"""Chemist-style layout for chain polymers: straight horizontal backbone (zigzag), ring systems on the
backbone turned so the chain runs through them left to right, bonds into/out of rings horizontal,
side chains laid out by RDKit around the fixed backbone."""
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point2D
from gen2.layout import plain, sru_info, _norm, quality, rotate

C30, S30 = math.cos(math.pi / 6), 0.5


def _far_chain(m, start, avoid, limit=8):
    """Longest simple acyclic path from start avoiding atoms in avoid (DFS, small)."""
    best = [start]
    def dfs(a, path):
        nonlocal best
        if len(path) > len(best):
            best = list(path)
        if len(path) >= limit:
            return
        for nb in m.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j in avoid or j in path:
                continue
            dfs(j, path + [j])
    dfs(start, [start])
    return best


def main_path(m, srus):
    cross_atoms = []
    cross_bonds = set()
    # only top-level units set the backbone: a bracket nested inside another (graft side chain) hangs off it
    top = [(a, c, l) for a, c, l in srus if not any(a < b for b, _, _ in srus)]
    for atoms, cross, lab in top:
        for i, o in cross:
            cross_atoms += [i, o]
            cross_bonds.add(frozenset((i, o)))
    if not cross_bonds:
        return None
    dm = Chem.GetDistanceMatrix(m)
    outs = list(set(cross_atoms))
    a, b = max(((x, y) for x in outs for y in outs), key=lambda p: dm[p[0], p[1]])
    path = list(Chem.GetShortestPath(m, a, b)) if a != b else [a]
    on = {frozenset((path[k], path[k + 1])) for k in range(len(path) - 1)}
    if not cross_bonds <= on:
        return None
    # extend both ends outwards through end groups (acyclic part)
    left = _far_chain(m, path[0], set(path[1:]))
    right = _far_chain(m, path[-1], set(path[:-1]) | set(left))
    full = list(reversed(left))[:-1] + path + right[1:]
    return full


def ring_systems(m):
    ri = m.GetRingInfo()
    systems = []
    for ring in ri.AtomRings():
        ring = set(ring)
        merged = [s for s in systems if len(s & ring) >= 2]
        for s in merged:
            ring |= s
            systems.remove(s)
        systems.append(ring)
    return systems


def chemist_coords(m, rng, horiz_cross=None):
    srus = sru_info(m)
    path = main_path(m, srus)
    if path is None or len(path) < 2:
        return None
    pm = plain(m)
    rdDepictor.Compute2DCoords(pm)
    T = _norm(np.array([[p.x, p.y] for p in pm.GetConformer().GetPositions()[:, :2].tolist() and
                          [pm.GetConformer().GetAtomPosition(i) for i in range(pm.GetNumAtoms())]]), pm)
    systems = ring_systems(m)
    sys_of = {}
    for k, s in enumerate(systems):
        for a in s:
            sys_of[a] = k
    cross, shared = set(), set()
    for atoms, cr, lab in srus:
        for i, o in cr:
            f = frozenset((i, o))
            (shared if f in cross else cross).add(f)
    long_shared = rng.uniform(1.5, 2.3)  # papers leave room for the two brackets between units
    if horiz_cross is None:
        horiz_cross = rng.random() < 0.5
    placed = {}
    cur = np.array([0.0, 0.0])
    sign = 1 if rng.random() < 0.5 else -1
    k = 0
    prev = None
    while k < len(path):
        a = path[k]
        s = sys_of.get(a)
        # ring system entered here and left at a different atom further along the path?
        if s is not None:
            j = k
            while j + 1 < len(path) and sys_of.get(path[j + 1]) == s:
                j += 1
            ex = path[j]
        else:
            j, ex = k, a
        if prev is not None:
            pb = frozenset((prev, a))
            horiz = (s is not None and ex != a) or (sys_of.get(prev) is not None and sys_of.get(prev) != s) or \
                    (pb in cross and horiz_cross)
            if pb in shared:
                step = np.array([long_shared, 0.0])
            elif horiz:
                step = np.array([1.0, 0.0])
            else:
                step = np.array([C30, S30 * sign]); sign = -sign
            cur = placed[prev] + step
        if s is not None and ex != a:
            R = sorted(systems[s])
            P = T[R]
            v = T[ex] - T[a]
            ang = -math.atan2(v[1], v[0])
            c, si = math.cos(ang), math.sin(ang)
            Q = (P - T[a]) @ np.array([[c, -si], [si, c]]).T
            if rng.random() < 0.5:
                Q[:, 1] *= -1
            for idx, q in zip(R, Q):
                if idx not in placed:
                    placed[idx] = cur + q
            prev = ex
            k = j + 1
            continue
        placed[a] = cur.copy()
        prev = a
        k += 1
    placed = {i: p * 1.5 for i, p in placed.items()}  # RDKit's own bond length
    cmap = {int(i): Point2D(float(p[0]), float(p[1])) for i, p in placed.items()}
    try:
        rdDepictor.Compute2DCoords(pm, coordMap=cmap, canonOrient=False)
    except Exception:
        return None
    xy = np.array([[pm.GetConformer().GetAtomPosition(i).x, pm.GetConformer().GetAtomPosition(i).y]
                   for i in range(pm.GetNumAtoms())])
    # RDKit may move/rotate the constrained set rigidly: re-align to our backbone
    idx = list(placed)
    A = xy[idx]; B = np.array([placed[i] for i in idx])
    if np.abs(A - B).max() > 1e-3:
        # Procrustes (rotation + translation)
        Am, Bm = A - A.mean(0), B - B.mean(0)
        U, S, Vt = np.linalg.svd(Am.T @ Bm)
        Rm = (U @ Vt).T
        if np.linalg.det(Rm) < 0:
            Vt[-1] *= -1; Rm = (U @ Vt).T
        xy = (xy - A.mean(0)) @ Rm.T + B.mean(0)
    return xy / 1.5


def best_chemist(m, rng, tries=3):
    srus = sru_info(m)
    best = None
    for t in range(tries):
        xy = chemist_coords(m, rng)
        if xy is None:
            return None
        q = quality(m, xy, srus)
        if best is None or q < best[0]:
            best = (q, xy)
        if q < 1:
            break
    return best
