"""Network bridge-cut rule: in a network drawing the brackets cut only the main chains,
so the drawing does not say where a unit ends on a crosslink bridge. For a gold whose architecture is 'network', every SRU of the
gold and of the reading is trimmed to its main-chain part before scoring: the path between the unit's two chain-end crossings
(crossing bonds to a free '*' end), the rings that path runs through, and side groups that do not lead to another crossing.
A side branch that reaches a further crossing (the bridge) is dropped from the unit. Forgiving only: the item is scored with
and without the rule and each level keeps the better result. Molecule (exact) is untouched."""
from collections import deque
from rdkit import Chem

CX = Chem.CXSmilesFields.CX_ALL


def _free_end(m, i):
    a = m.GetAtomWithIdx(i)
    return a.GetAtomicNum() == 0 and a.GetDegree() == 1 and not a.GetIsotope() and not (a.HasProp("atomLabel") and a.GetProp("atomLabel") not in ("", "*"))


def trim_unit(m, S):
    S = set(S)
    cross = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) if b.GetBeginAtomIdx() in S else (b.GetEndAtomIdx(), b.GetBeginAtomIdx())
             for b in m.GetBonds() if (b.GetBeginAtomIdx() in S) != (b.GetEndAtomIdx() in S)]
    ends = [i for i, o in cross if _free_end(m, o)]
    other = [i for i, o in cross if not _free_end(m, o)]
    if len(ends) != 2 or not other:
        return S, False
    # shortest path inside the unit between the two end atoms
    a, b = ends
    prev = {a: None}; q = deque([a])
    while q:
        x = q.popleft()
        if x == b: break
        for nb in m.GetAtomWithIdx(x).GetNeighbors():
            y = nb.GetIdx()
            if y in S and y not in prev:
                prev[y] = x; q.append(y)
    if b not in prev:
        return S, False
    P = set(); x = b
    while x is not None:
        P.add(x); x = prev[x]
    for ring in m.GetRingInfo().AtomRings():
        if set(ring) & P and set(ring) <= S:
            P |= set(ring)
    # side branches: components of S - P; drop those that hold a non-end crossing atom
    rest = S - P; keep = set(P); seen = set(); otherset = set(other)
    for s0 in rest:
        if s0 in seen: continue
        comp = {s0}; q = deque([s0]); seen.add(s0)
        while q:
            x = q.popleft()
            for nb in m.GetAtomWithIdx(x).GetNeighbors():
                y = nb.GetIdx()
                if y in rest and y not in seen:
                    seen.add(y); comp.add(y); q.append(y)
        if not (comp & otherset):
            keep |= comp
    # a bridge crossing that starts on the path itself: nothing to drop
    return keep, keep != S


def apply(cx):
    """CXSMILES -> CXSMILES with every SRU trimmed; returns (new cx, changed)."""
    ps = Chem.SmilesParserParams(); ps.sanitize = False; ps.removeHs = False
    m = Chem.MolFromSmiles(cx, ps)
    if m is None:
        return cx, False
    m.UpdatePropertyCache(False)
    Chem.FastFindRings(m)
    groups = list(Chem.GetMolSubstanceGroups(m))
    new, changed = [], False
    for g in groups:
        atoms = list(g.GetAtoms())
        if g.GetProp("TYPE") == "SRU":
            k, ch = trim_unit(m, atoms)
            if ch:
                changed = True; atoms = sorted(k)
        new.append((g, atoms))
    if not changed:
        return cx, False
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    for g, atoms in new:
        ng = Chem.CreateMolSubstanceGroup(rw, g.GetProp("TYPE"))
        for p in ("LABEL", "CONNECT", "SUBTYPE"):
            if g.HasProp(p):
                ng.SetProp(p, g.GetProp(p))
        for a in atoms: ng.AddAtomWithIdx(int(a))
        S = set(atoms)
        if g.GetProp("TYPE") == "SRU":
            for b in rw.GetBonds():
                if (b.GetBeginAtomIdx() in S) != (b.GetEndAtomIdx() in S):
                    ng.AddBondWithIdx(b.GetIdx())
    w = Chem.SmilesWriteParams(); w.canonical = False
    return Chem.MolToCXSmiles(rw, w, Chem.CXSmilesFields.CX_ATOM_LABELS | Chem.CXSmilesFields.CX_SGROUPS | Chem.CXSmilesFields.CX_POLYMER), True
