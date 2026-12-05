"""Architecture builders: repeat units (psmiles with two [*]) -> full molecule with SRU sgroups -> CXSMILES (gold format)."""
import random
from rdkit import Chem

END_GROUPS = ['C', 'C', 'C', 'CC', 'CCCC', 'Br', 'Cl', 'O', 'OC', 'C(C)(C)C#N', 'C(C)(C)C(=O)OC', 'SC(=S)c1ccccc1',
              'SC(=S)SCCCCCCCCCCCC', 'C(C)C(=O)OCC', 'c1ccccc1', 'CC(=O)O', 'N', 'OCC', 'C(=O)O', 'Cc1ccccc1',
              'CCCCC(CC)CO', 'OCCO']
COUNT_LABELS = {'n': 0.55, 'm': 0.15, 'x': 0.08, 'y': 0.06, 'p': 0.02, 'q': 0.01, 'k': 0.01, 'z': 0.01, 'num': 0.11}


COP_WORDS = {'co': 'RAN', 'ran': 'RAN', 'stat': 'RAN', 'r': 'RAN', 'alt': 'ALT'}


def count_label(rng, used=()):
    for _ in range(20):
        k = rng.choices(list(COUNT_LABELS), list(COUNT_LABELS.values()))[0]
        if k == 'num':
            k = str(rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 45, 50, 100, 113, 200]))
        if k not in used:
            return k
    return 'n'


class Chain:
    """Growing RWMol with one open attachment (the tail) and recorded SRUs."""
    def __init__(self):
        self.m = Chem.RWMol()
        self.srus = []  # (atom list, label)
        self.tail = None

    def add_fragment(self, smi):
        """smi with [*:1] head and [*:2] tail (or just [*:1] for end groups). Returns (atoms, head_atom, tail_atom)."""
        f = Chem.MolFromSmiles(smi)
        if f is None:
            raise ValueError('bad fragment ' + smi)
        off = self.m.GetNumAtoms()
        amap = {}
        head = tail = None
        for a in f.GetAtoms():
            if a.GetAtomicNum() == 0 and a.GetAtomMapNum() in (1, 2):
                continue
            na = Chem.Atom(a.GetAtomicNum())
            na.SetFormalCharge(a.GetFormalCharge()); na.SetIsAromatic(a.GetIsAromatic())
            na.SetNumExplicitHs(a.GetNumExplicitHs()); na.SetNoImplicit(a.GetNoImplicit())
            if a.GetAtomicNum() == 0:
                na.SetIsotope(a.GetIsotope())
            amap[a.GetIdx()] = self.m.AddAtom(na)
        for b in f.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in amap and j in amap:
                self.m.AddBond(amap[i], amap[j], b.GetBondType())
                if b.GetIsAromatic():
                    self.m.GetBondBetweenAtoms(amap[i], amap[j]).SetIsAromatic(True)
        for a in f.GetAtoms():
            if a.GetAtomicNum() == 0 and a.GetAtomMapNum() in (1, 2):
                nb = a.GetNeighbors()[0].GetIdx()
                bt = f.GetBondBetweenAtoms(a.GetIdx(), nb).GetBondType()
                if a.GetAtomMapNum() == 1:
                    head = (amap[nb], bt)
                else:
                    tail = (amap[nb], bt)
        return list(amap.values()), head, tail


def unit_smiles(psmiles):
    """'[*]CC([*])c1ccccc1' or '*CC(*)...' -> '[*:1]CC([*:2])...'"""
    s = psmiles.replace('[*]', '*')
    k = 0
    out = []
    for ch in s:
        if ch == '*':
            k += 1
            out.append(f'[*:{k}]')
        else:
            out.append(ch)
    if k != 2:
        raise ValueError('unit needs two stars')
    return ''.join(out)


def _end(rng, p_star):
    return None if rng.random() < p_star else rng.choice(END_GROUPS)


def linear(units, labels, rng, ends=(None, None), word=None):
    """Concatenate bracketed units; ends: SMILES of end groups or None (open end = *)."""
    c = Chain()
    m = c.m
    # left end
    if ends[0] is None:
        left = m.AddAtom(Chem.Atom(0)); prev = (left, Chem.BondType.SINGLE)
    else:
        atoms, h, t = c.add_fragment(_endfrag(ends[0]))
        prev = (t[0], Chem.BondType.SINGLE)
    for u, lab in zip(units, labels):
        atoms, h, t = c.add_fragment(unit_smiles(u))
        _no_hetero_pair(m, prev[0], h[0])
        m.AddBond(prev[0], h[0], h[1])
        c.srus.append((atoms, lab))
        prev = t
    if ends[1] is None:
        right = m.AddAtom(Chem.Atom(0)); m.AddBond(prev[0], right, prev[1])
    else:
        atoms, h, t = c.add_fragment(_endfrag(ends[1], head=True))
        _no_hetero_pair(m, prev[0], h[0])
        m.AddBond(prev[0], h[0], prev[1])
    return finish(c, word)


def _no_hetero_pair(m, p, q):
    """Joins never make N-O, O-O, O-S ... (an OH end put on an amide N)."""
    if m.GetAtomWithIdx(p).GetAtomicNum() in (7, 8, 16) and m.GetAtomWithIdx(q).GetAtomicNum() in (7, 8, 16):
        raise ValueError('hetero join')


def _endfrag(smi, head=False):
    if smi == '[H]':
        return '[*:1][H]' if head else '[H][*:2]'
    return f'[*:1]{smi}' if head else f'[*:2]{smi}'


def finish(c, word=None, extra_sgroups=()):
    m = c.m.GetMol()
    Chem.SanitizeMol(m)
    for atoms, lab in c.srus:
        sg = Chem.CreateMolSubstanceGroup(m, 'SRU')
        for a in atoms:
            sg.AddAtomWithIdx(int(a))
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in atoms) != (j in atoms):
                sg.AddBondWithIdx(b.GetIdx())
        sg.SetProp('LABEL', lab)
        sg.SetProp('CONNECT', 'HT')
    sub = COP_WORDS.get(word)
    if sub and len(c.srus) >= 2:
        sg = Chem.CreateMolSubstanceGroup(m, 'COP')
        for a in sorted({int(a) for atoms, _ in c.srus for a in atoms}):
            sg.AddAtomWithIdx(a)
        sg.SetProp('SUBTYPE', sub)
    cx = Chem.MolToCXSmiles(m)
    return cx, m


def homopolymer(unit, rng, p_star=0.7):
    lab = count_label(rng)
    ends = (_end(rng, p_star), _end(rng, p_star))
    if (ends[0] is None) != (ends[1] is None) and rng.random() < 0.7:
        ends = (None, None)
    return linear([unit], [lab], rng, ends=ends), dict(architecture='homopolymer')


def block(units, rng, p_star=0.6):
    used = []
    for _ in units:
        used.append(count_label(rng, used))
    ends = (_end(rng, p_star), _end(rng, p_star))
    return linear(units, used, rng, ends=ends), dict(architecture='block')


def random_co(units, rng, p_star=0.75):
    used = []
    r = rng.random()
    for _ in units:
        if r < 0.35:
            used.append(count_label(rng, used))
        elif r < 0.7:
            used.append(rng.choice(['x', 'y', 'm', 'n']) if not used else rng.choice([l for l in 'xymn' if l not in used]))
        else:
            used.append(str(rng.choice([0.1, 0.2, 0.25, 0.3, 0.5, 0.7, 0.75, 0.8, 0.9, 10, 20, 30, 70, 80, 90])))
    word = rng.choice(['co', 'co', 'ran', 'stat', 'r', None, None])
    ends = (_end(rng, p_star), _end(rng, p_star))
    arch = 'random_alternating' if word else 'block'  # no word between brackets = block
    return linear(units, used, rng, ends=ends, word=word), dict(architecture=arch, word=word)


def alternating(units, rng, p_star=0.75):
    used = [count_label(rng)] if rng.random() < 0.5 else ['n', 'n']
    if len(used) == 1:
        used.append(count_label(rng, used))
    ends = (_end(rng, p_star), _end(rng, p_star))
    return linear(units[:2], used, rng, ends=ends, word='alt'), dict(architecture='random_alternating', word='alt')


# ---------------- branched architectures (graft, star, hyperbranched) ----------------
STAR_CORES = ['C(C*)(C*)(C*)C*', 'C(CO*)(CO*)(CO*)CO*', 'c1c(*)cc(*)cc1*', 'N(CC*)(CC*)CC*', 'CC(C*)(C*)C*',
              'C(COC(=O)*)(COC(=O)*)(COC(=O)*)COC(=O)*', 'c1(*)c(*)c(*)c(*)c(*)c1*', 'O=C(*)c1cc(C(*)=O)cc(C(*)=O)c1',
              'C(O*)C(O*)CO*', 'CCC(COC(=O)C(C)(C)*)(COC(=O)C(C)(C)*)COC(=O)C(C)(C)*']


def _ins(rw, smi):
    """Insert ``smi`` (dummies '*' are attachment points) into rw. Returns (real atom ids, [(neighbour id, bond type)
    for each '*' in order of appearance])."""
    f = Chem.MolFromSmiles(smi)
    if f is None:
        raise ValueError('bad piece ' + smi)
    off = rw.GetNumAtoms()
    rw.InsertMol(f)
    pts, real = [], []
    for a in f.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope() == 0 and not a.HasProp('atomLabel') and a.GetDegree() == 1:
            nb = a.GetNeighbors()[0]
            pts.append((a.GetAtomMapNum(), off + a.GetIdx(), off + nb.GetIdx(),
                        f.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx()).GetBondType()))
        else:
            real.append(off + a.GetIdx())
    pts.sort(key=lambda t: t[0])  # mapped points (1, 2, 3 ...) in map order, unmapped ones first in SMILES order
    for i in real:
        rw.GetAtomWithIdx(i).SetAtomMapNum(0)
    for t in pts:
        rw.GetAtomWithIdx(t[1]).SetAtomMapNum(0)
    return real, [t[1:] for t in pts]


def _sites(m, avoid=(), terminal_first=True):
    """Atoms that can take one more bond (an H to replace): C/N/O with an H, not a dummy, not next to one."""
    nd = {nb.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 for nb in a.GetNeighbors()}
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() in (6, 7, 8) and a.GetTotalNumHs() >= 1 and a.GetIdx() not in nd and a.GetIdx() not in avoid \
                and a.GetFormalCharge() == 0:
            out.append(a.GetIdx())
    return out


def add_star(psmiles, rng, k=1, off_main=True):
    """Unit SMILES with ``k`` extra open ends on atoms that carry an H (side positions first)."""
    m = Chem.MolFromSmiles(psmiles)
    if m is None:
        return None
    st = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    main = set(Chem.GetShortestPath(m, st[0], st[1])) if len(st) == 2 else set()
    cands = _sites(m, avoid=main if off_main else ())
    if len(cands) < k:
        cands = _sites(m)
    if len(cands) < k:
        return None
    rw = Chem.RWMol(m)
    for n, i in enumerate(st):
        rw.GetAtomWithIdx(i).SetAtomMapNum(n + 1)  # the unit's own ends keep maps 1, 2; new ends get 3, 4 ...
    for n, a in enumerate(rng.sample(cands, k)):
        d = rw.AddAtom(Chem.Atom(0)); rw.AddBond(a, d, Chem.BondType.SINGLE)
        rw.GetAtomWithIdx(d).SetAtomMapNum(len(st) + n + 1)
    try:
        out = rw.GetMol(); Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out)
    except Exception:
        return None


def _join(rw, p, q):
    """Bond the atom behind attachment point p to the atom behind q; both dummies are removed later."""
    rw.AddBond(p[1], q[1], p[2] if p[2] != Chem.BondType.SINGLE else q[2])


def _finish_rw(rw, srus, word=None):
    """Remove used attachment dummies (isotope 99) and write SRU sgroups; srus: [(atom ids, label)]."""
    dead = sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetIsotope() == 99], reverse=True)
    keep = [i for i in range(rw.GetNumAtoms()) if i not in set(dead)]
    new = {old: k for k, old in enumerate(keep)}
    for i in dead:
        rw.RemoveAtom(i)
    c = Chain()
    c.m = rw
    c.srus = [([new[a] for a in atoms if a in new], lab) for atoms, lab in srus]
    return finish(c, word)


def _use(rw, p):
    rw.GetAtomWithIdx(p[0]).SetIsotope(99)


def _open_or_end(rw, p, end):
    """Leave attachment point p as an open end '*', or put end group ``end`` (SMILES with one '*') there."""
    if end is None:
        return []
    _use(rw, p)
    atoms, pts = _ins(rw, end if '*' in end else '*' + end)
    _join(rw, p, pts[0]); _use(rw, pts[0])
    return atoms


def graft(back_u, side_u, rng, back_lab='n', side_lab='m', side_end='C', ends=(None, None)):
    """Comb / graft: backbone unit in brackets with a bracketed side chain hanging off it (nested brackets)."""
    b3 = add_star(back_u, rng, 1)
    if b3 is None:
        raise ValueError('graft site')
    rw = Chem.RWMol()
    batoms, bp = _ins(rw, b3)
    if len(bp) != 3:
        raise ValueError('graft points')
    left, right, site = bp  # maps 1, 2 = the backbone's own ends, 3 = the new graft site
    satoms, sp = _ins(rw, side_u)
    _use(rw, site); _use(rw, sp[0]); _join(rw, site, sp[0])
    eatoms = _open_or_end(rw, sp[1], side_end)
    la = _open_or_end(rw, left, ends[0]); ra = _open_or_end(rw, right, ends[1])
    srus = [(batoms + satoms + eatoms, back_lab), (satoms, side_lab)]
    cx, m = _finish_rw(rw, srus)
    return cx, m


def star(arm_units, core, rng, labels=None, arm_end=None):
    """Core with 3-6 arms, each arm a bracketed unit (head on the core) and an open end or an end group."""
    rw = Chem.RWMol()
    catoms, cp = _ins(rw, core)
    srus = []
    for k, p in enumerate(cp):
        u = arm_units[k % len(arm_units)]
        atoms, up = _ins(rw, u)
        _use(rw, p); _use(rw, up[0]); _join(rw, p, up[0])
        _open_or_end(rw, up[1], arm_end)
        srus.append((atoms, (labels or ['n'])[k % len(labels or ['n'])]))
    return _finish_rw(rw, srus)


def hyperbranched(u, rng, lab='n'):
    """AB2 unit: one bracket with three open ends."""
    u3 = add_star(u, rng, 1)
    if u3 is None:
        raise ValueError('hb site')
    rw = Chem.RWMol()
    atoms, pts = _ins(rw, u3)
    return _finish_rw(rw, [(atoms, lab)])


# ---------------- cyclic and network ----------------
CYCLIC_LINKERS = ['*C*', '*CCCCCCCCCC*', '*CCOCCOCCOCC*', '*C(=O)NCCCCCCNC(*)=O', '*CCc1cn(CCCCC*)nn1',
                  '*CCOC(=O)CCCCC(=O)OCC*', '*C(=O)OCC(C)(C)COC(=O)CCCC*', '*CCCCCCCCCCCC*', '*CC(=O)OCCOCCOC(=O)C*',
                  '*CC(C)(C)C(=O)OCCCCOC(=O)C(C)(C)C*', '*CCCCOCCCCOCCCC*', '*CCc1ccc(CC*)cc1']


def _ring_ok(m, atoms):
    """The ring a cyclic chain closes is drawn like a paper's: a big ring (14+ atoms), or a small chain closed by
    one CH2 with no aromatic ring on it (cyclic PS drawn as a 3-5 ring). Cyclophane-like knots are dropped."""
    s = set(atoms)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (i in s) != (j in s):
            ring = min((r for r in m.GetRingInfo().AtomRings() if i in r and j in r), key=len, default=())
            if len(ring) >= 14:
                return True
            out = [x for x in ring if x not in s]
            return len(out) == 1 and not any(m.GetAtomWithIdx(x).GetIsAromatic() for x in ring) and 4 <= len(ring) <= 8
    return False


def _hetero_join(rw, p, q):
    """True if joining p and q would bond two heteroatoms (O-O, N-O, O-S ...): pick another piece."""
    return all(rw.GetAtomWithIdx(x[1]).GetAtomicNum() in (7, 8, 16) for x in (p, q))


def cyclic(u, rng, lab='n', linker=None):
    """Cyclic chain: the bracketed unit closed into a ring by a linker drawn outside the bracket."""
    for _ in range(12):
        rw = Chem.RWMol()
        atoms, up = _ins(rw, u)
        latoms, lp = _ins(rw, linker or rng.choice(CYCLIC_LINKERS))
        if not (_hetero_join(rw, up[0], lp[0]) or _hetero_join(rw, up[1], lp[1])):
            break
        linker = None
    else:
        raise ValueError('cyclic linker')
    for p in up + lp:
        _use(rw, p)
    _join(rw, up[0], lp[0]); _join(rw, up[1], lp[1])
    cx, m = _finish_rw(rw, [(atoms, lab)])
    sg = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp('TYPE') == 'SRU'][0]
    if not _ring_ok(m, list(sg.GetAtoms())):
        raise ValueError('cyclic ring')
    return cx, m


NETWORK_BRIDGES = ['*CC*', '*OCCO*', '*C(=O)OCCOC(*)=O', '*S*', '*SS*', '*c1ccc(*)cc1', '*C(=O)NCNC(*)=O',
                   '*OCCOCCO*', '*[Si](C)(C)O[Si](*)(C)C']


def network(u1, u2, rng, labels=('n', 'm'), bridge=None):
    """Two chains, each one bracketed unit with a third end, joined by a bridge outside the brackets (crosslinked)."""
    a3 = add_star(u1, rng, 1); b3 = add_star(u2, rng, 1)
    if a3 is None or b3 is None:
        raise ValueError('network site')
    rw = Chem.RWMol()
    aa, ap = _ins(rw, a3); ba, bp = _ins(rw, b3)
    if len(ap) != 3 or len(bp) != 3:
        raise ValueError('network points')
    for _ in range(12):
        xa, xp = _ins(rw, bridge or rng.choice(NETWORK_BRIDGES))
        if not (_hetero_join(rw, ap[2], xp[0]) or _hetero_join(rw, bp[2], xp[1])):
            break
        for i in sorted(xa + [x[0] for x in xp], reverse=True):
            rw.RemoveAtom(i)
        bridge = None
    else:
        raise ValueError('network bridge')
    for p in (ap[2], bp[2]) + tuple(xp):
        _use(rw, p)
    _join(rw, ap[2], xp[0]); _join(rw, bp[2], xp[1])
    return _finish_rw(rw, [(aa, labels[0]), (ba, labels[1])])
