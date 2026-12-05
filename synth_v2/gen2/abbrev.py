"""Condensed text groups as papers write them (OMe, CO2Et, C8H17, tBu, Ph ...). A leaf group is collapsed to its
anchor atom carrying the text (ms_label writes it as one token, e.g. [OMe]); the scorer expands it back."""
import random
from rdkit import Chem

# expanded SMILES of the group (anchor first) -> (right-side texts, left-side texts)
TABLE = {
    'OC': (['OMe', 'OCH3', 'OCH3'], ['MeO', 'H3CO', 'CH3O']),
    'OCC': (['OEt', 'OC2H5'], ['EtO', 'C2H5O']),
    'OC(C)=O': (['OAc'], ['AcO']),
    'C(=O)OC': (['CO2Me', 'COOMe', 'COOCH3', 'CO2CH3'], ['MeO2C', 'CH3OOC']),
    'C(=O)OCC': (['CO2Et', 'COOEt', 'COOC2H5'], ['EtO2C']),
    'C(=O)O': (['COOH', 'CO2H'], ['HOOC']),
    'C(C)(C)C': (['tBu', 't-Bu'], ['tBu']),
    'c1ccccc1': (['Ph', 'C6H5'], ['Ph']),
    'C(F)(F)F': (['CF3'], ['F3C']),
    'C#N': (['CN'], ['NC']),
    '[N+](=O)[O-]': (['NO2'], ['O2N']),
    'N(C)C': (['NMe2', 'N(CH3)2'], ['Me2N', '(CH3)2N']),
    'C(=O)OC(C)(C)C': (['Boc'], ['Boc']),
    'S(=O)(=O)O': (['SO3H'], ['SO3H']),
    'S(=O)(=O)O[Na]': (['SO3Na'], ['NaO3S']),
    'C(=O)O[Na]': (['COONa', 'CO2Na'], ['NaOOC']),
    '[Si](C)(C)C': (['TMS', 'SiMe3'], ['Me3Si']),
    'N=[N+]=[N-]': (['N3'], ['N3']),
    'CO': (['CH2OH'], ['HOCH2']),
    'C(N)=O': (['CONH2'], ['H2NOC']),
    'NC(C)=O': (['NHAc'], ['AcHN']),
    'Cc1ccccc1': (['Bn'], ['Bn']),
    'OCc1ccccc1': (['OBn'], ['BnO']),
}
for k in range(4, 19):
    TABLE['C' * k] = ([f'C{k}H{2 * k + 1}'], [f'C{k}H{2 * k + 1}'])
TABLE['CC'] = (['Et', 'C2H5'], ['Et', 'H5C2'])
TABLE['CCC'] = (['Pr', 'C3H7'], ['Pr'])

_PAT = {}
for smi in TABLE:
    q = Chem.MolFromSmiles(smi)
    _PAT[smi] = (Chem.MolToSmiles(q, rootedAtAtom=0), q.GetNumAtoms())


def leaf_groups(m, protect):
    """(anchor, atoms) for every acyclic-attached branch off a protected atom set (main chain etc.)."""
    out = []
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        for a, k in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            if k in protect:
                continue
            # group = everything on k's side
            seen, todo = {k}, [k]
            while todo:
                x = todo.pop()
                for nb in m.GetAtomWithIdx(x).GetNeighbors():
                    j = nb.GetIdx()
                    if j != a and j not in seen:
                        seen.add(j); todo.append(j)
                if len(seen) > 20:
                    break
            if len(seen) > 20 or a in seen or seen & protect:
                continue
            pa = m.GetAtomWithIdx(a)  # never split a chain: no group hanging off a plain CH2 of an open chain
            if pa.GetSymbol() == 'C' and not pa.IsInRing() and pa.GetDegree() == 2 and a not in protect \
                    and all(bb.GetBondType() == Chem.BondType.SINGLE for bb in pa.GetBonds()):
                continue
            out.append((a, k, seen))
    return out


def group_key(m, k, atoms):
    rw = Chem.RWMol()
    mp = {}
    for i in [k] + sorted(atoms - {k}):
        at = m.GetAtomWithIdx(i)
        na = Chem.Atom(at.GetAtomicNum()); na.SetFormalCharge(at.GetFormalCharge()); na.SetIsAromatic(at.GetIsAromatic())
        mp[i] = rw.AddAtom(na)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in mp and j in mp:
            rw.AddBond(mp[i], mp[j], b.GetBondType())
    try:
        mol = rw.GetMol(); Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, rootedAtAtom=0)
    except Exception:
        return None


def choose(m, protect, rng, p=0.35):
    """Pick non-overlapping groups to collapse: list of (anchor_atom_of_group, atoms, smiles_key)."""
    cands = []
    keys = {v[0]: s for s, v in _PAT.items()}
    for a, k, atoms in leaf_groups(m, protect):
        key = group_key(m, k, atoms)
        if key is None:
            continue
        km = Chem.MolFromSmiles(key)
        canon = Chem.MolToSmiles(km, rootedAtAtom=0) if km is not None else None
        if canon in keys:
            cands.append((k, atoms, keys[canon]))
    cands.sort(key=lambda c: -len(c[1]))
    used, chosen = set(), []
    for k, atoms, key in cands:
        if atoms & used:
            continue
        if len(atoms) == 1:
            continue
        if rng.random() < p:
            chosen.append((k, atoms, key))
            used |= atoms
    return chosen


def text_for(key, left, rng):
    r, l = TABLE[key]
    return rng.choice(l if left else r)


def _sub(t):
    """'CO2Me' -> 'CO<sub>2</sub>Me' (RDKit atomLabel markup); leading digits never occur."""
    import re
    return re.sub(r'(?<=[A-Za-z\)])(\d+)', r'<sub>\1</sub>', t)


def protect_set(m):
    """Atoms that must stay drawn: open ends, atoms on crossing bonds, and the main chain between them."""
    from gen2.layout import sru_info
    ends = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    keys = set(ends)
    for atoms, cross, lab in sru_info(m):
        for i, o in cross:
            keys.add(i); keys.add(o)
    keys = sorted(keys)
    prot = set(keys)
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            prot.update(Chem.GetShortestPath(m, keys[x], keys[y]))
    return prot


def collapse(m, groups):
    """Remove every group's atoms except its anchor; the anchor keeps its element and gets '_v2key'.
    SRU / COP sgroups are rebuilt on the new indices."""
    drop = set()
    for k, atoms, key in groups:
        drop |= atoms - {k}
    keep = [i for i in range(m.GetNumAtoms()) if i not in drop]
    new = {o: n for n, o in enumerate(keep)}
    sgs = []
    for sg in Chem.GetMolSubstanceGroups(m):
        props = {p: sg.GetProp(p) for p in ('TYPE', 'LABEL', 'CONNECT', 'SUBTYPE') if sg.HasProp(p)}
        sgs.append((props, [new[a] for a in sg.GetAtoms() if a in new]))
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    for k, atoms, key in groups:
        a = rw.GetAtomWithIdx(k)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetIsAromatic(False); na.SetNoImplicit(True); na.SetNumExplicitHs(0)
        na.SetProp('_v2key', key)
        rw.ReplaceAtom(k, na, preserveProps=False)
    for b in rw.GetBonds():
        if b.GetBeginAtomIdx() in {g[0] for g in groups} or b.GetEndAtomIdx() in {g[0] for g in groups}:
            if b.GetIsAromatic() and not b.IsInRing():
                b.SetIsAromatic(False); b.SetBondType(Chem.BondType.SINGLE)
    for i in sorted(drop, reverse=True):
        rw.RemoveAtom(i)
    mm = rw.GetMol()
    mm.UpdatePropertyCache(False)
    for props, atoms in sgs:
        sg = Chem.CreateMolSubstanceGroup(mm, props['TYPE'])
        for a in atoms:
            sg.AddAtomWithIdx(int(a))
        if props['TYPE'] == 'SRU':
            aset = set(atoms)
            for b in mm.GetBonds():
                if (b.GetBeginAtomIdx() in aset) != (b.GetEndAtomIdx() in aset):
                    sg.AddBondWithIdx(b.GetIdx())
        for p, v in props.items():
            if p != 'TYPE':
                sg.SetProp(p, v)
    return mm


def label_texts(m, xy, rng):
    """After layout: pick the written text per collapsed anchor (left-side form when the group points left)."""
    for a in m.GetAtoms():
        if not a.HasProp('_v2key'):
            continue
        nb = a.GetNeighbors()[0].GetIdx()
        left = xy[a.GetIdx()][0] < xy[nb][0] - 0.3
        t = text_for(a.GetProp('_v2key'), left, rng)
        a.SetProp('_v2text', t)
        a.SetProp('atomLabel', _sub(t))
        a.SetProp('molFileAlias', t)


def methyl_texts(m, xy, rng, p=0.7):
    """Write true methyl groups as CH3 / H3C text (the label keeps a plain C: ms_label reads an element-only text as
    the element). Open ends ('*') and their neighbours' bonds are never touched."""
    n = 0
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetDegree() != 1 or a.HasProp('_v2text') or a.GetTotalNumHs() != 3 \
                or a.GetFormalCharge() or a.GetIsotope():
            continue
        nb = a.GetNeighbors()[0]
        if nb.GetAtomicNum() == 0 or rng.random() >= p:
            continue
        left = xy[a.GetIdx()][0] < xy[nb.GetIdx()][0] - 0.3
        t = 'H3C' if left else 'CH3'
        a.SetProp('_v2text', t); a.SetProp('atomLabel', _sub(t)); a.SetProp('molFileAlias', t)
        n += 1
    return n
