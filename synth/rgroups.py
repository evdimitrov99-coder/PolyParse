"""R groups in repeat units, as papers draw them (R, R1, R2, R', Ar, X in ~1/5 of real crops).

A substituent of the repeat unit (a branch off the chain, or the end of one, such as the alkyl of an
ester) is replaced by one dummy atom with an R label. In the label (CXSMILES) the dummy carries the
label text ($R1$) and isotope k ([k*]); the polymer reader treats it as an atom of the unit, not as a
chain end.
"""
from __future__ import annotations

from rdkit import Chem

LABELS = ["R", "R1", "R2", "R3"]
DRAWN = {"R": "R", "R1": "R<sub>1</sub>", "R2": "R<sub>2</sub>", "R3": "R<sub>3</sub>", "R'": "R'",
         "Ar": "Ar", "X": "X"}


def _backbone(m):
    """Atoms on the path between the unit's attachment dummies (head, tail, and a graft point)."""
    att = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope()]
    keep = set(att)
    for i in range(len(att)):
        for j in range(i + 1, len(att)):
            keep |= set(Chem.GetShortestPath(m, att[i], att[j]))
    for ring in m.GetRingInfo().AtomRings():  # a ring on the chain belongs to the chain
        if keep & set(ring):
            keep |= set(ring)
    return keep


def _branch(m, start, came_from):
    seen, todo = {start}, [start]
    while todo:
        a = todo.pop()
        for nb in m.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j != came_from and j not in seen:
                seen.add(j)
                todo.append(j)
    return seen


def candidates(m):
    """(bond inner atom, outer atom, atoms replaced) for every single bond whose far side is a
    side group of 1-14 heavy atoms: a whole substituent on the chain, or the group on an O, N or S
    of one (the R of OR, NR, C(=O)OR)."""
    chain = _backbone(m)
    out = []
    for b in m.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        for inner, outer in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            if outer in chain:
                continue
            if inner not in chain and m.GetAtomWithIdx(inner).GetSymbol() not in ("O", "N", "S"):
                continue  # a whole substituent, or what hangs on an O/N/S (OR, NR2, C(=O)OR), not half an alkyl
            far = _branch(m, outer, inner)
            if inner in far or far & chain:
                continue  # not a pendant group
            heavy = [i for i in far if m.GetAtomWithIdx(i).GetAtomicNum() > 1]
            if 1 <= len(heavy) <= 14 and not any(m.GetAtomWithIdx(i).GetAtomicNum() == 0 for i in far):
                out.append((inner, outer, far))
    return out


def chain_runs(m):
    """Runs of >= 3 acyclic CH2 on the chain path: the spacer papers often write as one R in the chain
    (-C(=O)-R-C(=O)-, -NH-R-NH-)."""
    chain = _backbone(m)
    ch2 = {a.GetIdx() for a in m.GetAtoms() if a.GetIdx() in chain and a.GetSymbol() == "C" and not a.IsInRing()
           and a.GetTotalNumHs() == 2 and a.GetDegree() == 2}
    runs, seen = [], set()
    for start in ch2:
        if start in seen:
            continue
        run, todo = set(), [start]
        while todo:
            a = todo.pop()
            if a in run:
                continue
            run.add(a)
            todo += [n.GetIdx() for n in m.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() in ch2]
        seen |= run
        ends = [n.GetIdx() for a in run for n in m.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() not in run]
        if len(run) >= 3 and len(ends) == 2 and all(m.GetAtomWithIdx(e).GetAtomicNum() != 0 for e in ends):
            runs.append((run, ends))
    return runs


def replace(m, rng, k_max=2):
    """Copy of `m` with 1..k_max substituents replaced by labelled R dummies, and the labels used;
    (m, []) when the unit has no side group. Sometimes a CH2 spacer in the
    chain itself becomes one R with two bonds."""
    runs = chain_runs(m)
    if runs and rng.random() < 0.5:
        run, (u, v) = rng.choice(runs)
        rw = Chem.RWMol(m)
        d = Chem.Atom(0)
        d.SetIsotope(1)
        name = rng.choice(["R", "R", "R'", "R1"])
        d.SetProp("atomLabel", name)
        di = rw.AddAtom(d)
        rw.AddBond(u, di, Chem.BondType.SINGLE)
        rw.AddBond(v, di, Chem.BondType.SINGLE)
        for i in sorted(run, reverse=True):
            rw.RemoveAtom(i)
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
            return out, [name]
        except Exception:
            pass
    cands = candidates(m)
    if not cands:
        return m, []
    rng.shuffle(cands)
    rw = Chem.RWMol(m)
    used, gone, labels = set(), set(), []
    n = 1 if rng.random() < 0.6 else k_max
    # R3 only next to R1/R2 (a lone R3 is rare in papers); one group: R, R1 or R2
    names = rng.sample(["R1", "R2"], 2) if n > 1 else [rng.choice(["R", "R", "R1", "R2"])]
    if n > 1 and rng.random() < 0.25:
        names.append("R3")
    for inner, outer, far in cands:
        if len(labels) >= n or far & gone or inner in gone or inner in used:
            continue
        group = m.GetAtomWithIdx(outer)
        aromatic = group.GetIsAromatic() and len(far) >= 6
        halogen = len(far) == 1 and group.GetSymbol() in ("F", "Cl", "Br", "I")
        name = "Ar" if aromatic and rng.random() < 0.7 else "X" if halogen else names[len(labels)]
        d = Chem.Atom(0)
        d.SetIsotope(1 + len(labels))
        d.SetProp("atomLabel", name)
        di = rw.AddAtom(d)
        rw.AddBond(inner, di, Chem.BondType.SINGLE)
        gone |= far
        used.add(inner)
        labels.append(name)
    for i in sorted(gone, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m, []
    return out, labels


def mapped_unit(smiles: str, rng):
    """A library unit ([*:1]...[*:2]) with R groups, as CXSMILES (labels kept for the Builder)."""
    m = Chem.MolFromSmiles(smiles)
    out, labels = replace(m, rng)
    if not labels:
        return smiles, []
    return Chem.MolToCXSmiles(out), labels


def lp3_unit(smiles: str, rng):
    """An lp3 unit ('*' ends) with R groups as isotope dummies [k*], and lp3 residue labels."""
    m = Chem.MolFromSmiles(smiles)
    out, labels = replace(m, rng)
    if not labels:
        return smiles, {}
    for a in out.GetAtoms():
        a.ClearProp("atomLabel")
    stars = [a.GetIdx() for a in out.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope()]
    s = Chem.MolToSmiles(out, rootedAtAtom=stars[0], canonical=False) if stars else Chem.MolToSmiles(out)
    # lp3 takes the first '*' written as the head: keep the original head first
    return s, {str(k + 1): DRAWN[name] for k, name in enumerate(labels)}
