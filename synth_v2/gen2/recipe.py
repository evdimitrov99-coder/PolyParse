"""What to draw: real repeat units (from checked labels of real training figures), recombined across articles (side
groups and end groups from other articles), plus hypothetical units (sample_hypo.py). Returns gold CXSMILES + meta.
"""
import hashlib
import csv, math, os, random
from rdkit import Chem, RDLogger
from gen2 import build
RDLogger.DisableLog('rdApp.*')


def _load(path, key='smiles', w='n', power=0.6):
    if not os.path.exists(path):
        return [], []
    items, ws = [], []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        items.append(r[key]); ws.append(float(r.get(w) or 1) ** power if w else 1.0)
    return items, ws


def linear_unit_ok(u):
    """Two open ends, each on a single bond, one fragment (salts / counter-ions left out for now)."""
    if '.' in u or '=*' in u or '*=' in u:
        return False
    m = Chem.MolFromSmiles(u)
    if m is None:
        return False
    st = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    return len(st) == 2 and all(a.GetDegree() == 1 for a in st) and st[0].GetNeighbors()[0].GetAtomicNum() != 0


def family_heldout(smi, k=20):
    """Unit family = the unit's canonical SMILES (side-chain swaps of it stay in the same family). One family in k
    is held out, so the held-out test never shares a backbone unit with training."""
    m = Chem.MolFromSmiles(smi)
    key = Chem.MolToSmiles(m) if m is not None else smi
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % k == 0


class Pieces:
    def __init__(self, root, split=None):
        units, uw = _load(os.path.join(root, 'units.csv'))
        keep = [(u, w) for u, w in zip(units, uw) if linear_unit_ok(u)]
        self.units = [u for u, _ in keep]; self.uw = [w for _, w in keep]
        ends, ew = _load(os.path.join(root, 'ends.csv'))
        keep = [(e, w) for e, w in zip(ends, ew) if e.count('*') == 1 and e not in ('*[H]', '[*][Zn]')
                and Chem.MolFromSmiles(e) is not None]
        self.ends = [e[1:] if e.startswith('*') else e for e, _ in keep]
        self.ew = [w for _, w in keep]
        sides, sw = _load(os.path.join(root, 'sides.csv'))
        keep = [(s, w) for s, w in zip(sides, sw) if s.count('*') == 1 and Chem.MolFromSmiles(s) is not None]
        self.sides = [s for s, _ in keep]; self.sw = [w for _, w in keep]
        self.counts, self.cw = _load(os.path.join(root, 'counts.csv'), power=0.7)
        hp = os.path.join(root, 'hypo_units.csv')
        self.hypo = [r['smiles'] for r in csv.DictReader(open(hp, encoding='utf-8'))] if os.path.exists(hp) else []
        self.hypo = [h for h in self.hypo if linear_unit_ok(h)]
        wp = os.path.join(root, 'wholes.csv')
        self.wholes = [(r['cxsmiles'], r.get('architecture', '')) for r in csv.DictReader(open(wp, encoding='utf-8'))] \
            if os.path.exists(wp) else []
        self.want = None  # family side kept (None = no split)
        if split in ('train', 'heldout'):  # keep only one side of the family split
            want = self.want = split == 'heldout'
            keep = [(u, w) for u, w in zip(self.units, self.uw) if family_heldout(u) == want]
            self.units = [u for u, _ in keep]; self.uw = [w for _, w in keep]
            self.hypo = [h for h in self.hypo if family_heldout(h) == want]
            self.wholes = [x for x in self.wholes if family_heldout(x[0].split(' ')[0]) == want]

    def unit(self, rng, p_hypo=1 / 3):
        if self.hypo and (rng.random() < p_hypo or not self.units):
            return rng.choice(self.hypo), 'hypo'
        u = rng.choices(self.units, self.uw)[0]
        if self.sides and rng.random() < 0.4:
            v = swap_side(u, rng.choices(self.sides, self.sw)[0], rng)
            # a swapped side chain can land in the other side's family (train acrylate -> held-out acrylamide):
            # keep the unswapped unit then
            if v and (self.want is None or family_heldout(v) == self.want):
                return v, 'real_swapped'
        return u, 'real'

    def end(self, rng):
        return rng.choices(self.ends, self.ew)[0] if self.ends else rng.choice(build.END_GROUPS)

    def count(self, rng, used=()):
        for _ in range(20):
            c = rng.choices(self.counts, self.cw)[0] if self.counts else build.count_label(rng)
            if c not in used and c.strip():
                return c
        return build.count_label(rng, used)


def swap_side(psmiles, side, rng):
    """Replace one side group hanging off the unit's main chain by another side group ('*X')."""
    m = Chem.MolFromSmiles(psmiles)
    if m is None:
        return None
    stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        return None
    main = set(Chem.GetShortestPath(m, stars[0], stars[1]))
    ri = m.GetRingInfo()
    cands = []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        for a, k in ((i, j), (j, i)):
            if a in main and k not in main:
                seen, todo = {k}, [k]
                while todo:
                    x = todo.pop()
                    for nb in m.GetAtomWithIdx(x).GetNeighbors():
                        y = nb.GetIdx()
                        if y != a and y not in seen:
                            seen.add(y); todo.append(y)
                if not (seen & main) and len(seen) <= 25:
                    cands.append((a, k, seen))
    if not cands:
        return None
    a, k, seen = rng.choice(cands)
    s = Chem.MolFromSmiles(side)
    rw = Chem.RWMol(m)
    off = rw.GetNumAtoms()
    rw.InsertMol(s)
    sstar = [x.GetIdx() + off for x in s.GetAtoms() if x.GetAtomicNum() == 0][0]
    sat = rw.GetAtomWithIdx(sstar).GetNeighbors()[0].GetIdx()
    rw.AddBond(a, sat, Chem.BondType.SINGLE)
    for x in sorted(seen | {sstar}, reverse=True):
        rw.RemoveAtom(x)
    try:
        out = rw.GetMol(); Chem.SanitizeMol(out)
        smi = Chem.MolToSmiles(out)
        return smi if smi.count('*') == 2 else None
    except Exception:
        return None


ARCH_W = {'homopolymer': 0.52, 'block': 0.24, 'random_alternating': 0.08, 'whole': 0.06,
          'graft_comb': 0.05, 'star': 0.05, 'dendritic_hyperbranched': 0.0,
          'cyclic': 0.0, 'cyclic_loop': 0.0, 'network': 0.0, 'metal_complex': 0.0}  # cyclic and network off: such drawings look unnatural
# checked real training labels (1,041): homo 69.5 %, block 28.9 %, ran/alt 1.4 %, graft/star 0.1 % each;
# hyperbranched off: one bracket with three ends looks wrong to a chemist.
# rare architectures are kept above their census share so the model sees them at all


def _heavy(s):
    m = Chem.MolFromSmiles(s)
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 0) if m is not None else 99


def small_unit(P, rng, lo=2, hi=14, tries=30):
    for _ in range(tries):
        u, src = P.unit(rng)
        if lo <= _heavy(u) <= hi:
            return u, src
    return rng.choice(['*CCO*', '*CC(*)c1ccccc1', '*CC(*)(C)C(=O)OC', '*CC(*)C(=O)OCCCC', '*O[Si](C)(C)*']), 'stock'


def draw_recipe(P, rng, arch=None):
    arch = arch or rng.choices(list(ARCH_W), list(ARCH_W.values()))[0]
    if arch == 'whole' and P.wholes:
        cx, a = rng.choice(P.wholes)
        return cx, dict(architecture=a or 'whole', source='whole')
    if arch == 'whole':
        arch = 'homopolymer'
    if arch == 'graft_comb':
        b, bs = P.unit(rng)
        sd, ss = small_unit(P, rng)
        lab = P.count(rng); lab2 = P.count(rng, [lab])
        side_end = rng.choice([None, 'C', 'C', 'OC', 'CCCC', P.end(rng)])
        cx, m = build.graft(b, sd, rng, back_lab=lab, side_lab=lab2, side_end=side_end, ends=_ends(P, rng, 0.75))
        return cx, dict(architecture='graft_comb', source=f'{bs}/{ss}')
    if arch == 'star':
        core = rng.choice(build.STAR_CORES)
        k = core.count('*')
        arms = [small_unit(P, rng, hi=16)]
        if rng.random() < 0.2:  # miktoarm: two kinds of arm
            arms.append(small_unit(P, rng, hi=16))
        lab = 'n' if rng.random() < 0.7 else P.count(rng)
        labels = [lab] if len(arms) == 1 else [lab, P.count(rng, [lab])]
        end = None if rng.random() < 0.6 else P.end(rng)
        cx, m = build.star([u for u, _ in arms], core, rng, labels=labels, arm_end=end)
        return cx, dict(architecture='star', source='+'.join(s for _, s in arms))
    if arch == 'dendritic_hyperbranched':
        u, src = small_unit(P, rng, lo=5, hi=24)
        cx, m = build.hyperbranched(u, rng, lab=rng.choice(['n', 'n', 'hb', 'n']) if False else 'n')
        return cx, dict(architecture='dendritic_hyperbranched', source=src)
    if arch == 'cyclic':
        u, src = small_unit(P, rng, lo=2, hi=20)
        cx, m = build.cyclic(u, rng, lab=P.count(rng) if rng.random() < 0.3 else 'n')
        return cx, dict(architecture='cyclic', source=src)
    if arch == 'cyclic_loop':  # one unit, ring line around its bracket; weight set per run
        from gen2 import loop
        for _ in range(30):
            u, src = P.unit(rng)
            try:
                lab = P.count(rng) if rng.random() < 0.5 else 'n'
                if not any(ch.isalpha() for ch in lab):
                    lab = 'n'  # a fixed number closes a discrete macrocycle: a small molecule
                cx, m = build.linear([u], [lab], rng, ends=(None, None))
                closed = loop.close_gold(cx)
            except ValueError:
                continue
            return cx, dict(architecture='cyclic', source=src, closed=True, gold_closed=closed)
        raise ValueError('loop: no unit')
    if arch and arch.startswith('metal_complex'):  # metal complexes; weight set per run, see metal.py;
        from gen2 import metal                       # 'metal_complex:<kind>' fixes the kind per image
        return metal.draw(P, rng, kind=arch.split(':', 1)[1] if ':' in arch else None)
    if arch == 'network':
        (u1, s1), (u2, s2) = small_unit(P, rng, hi=18), small_unit(P, rng, hi=18)
        if rng.random() < 0.5:
            u2, s2 = u1, s1
        lab = P.count(rng)
        cx, m = build.network(u1, u2, rng, labels=(lab, P.count(rng, [lab]) if rng.random() < 0.5 else lab))
        return cx, dict(architecture='network', source=f'{s1}/{s2}')
    if arch == 'homopolymer':
        u, src = P.unit(rng)
        ends = _ends(P, rng, 0.7)
        cx, m = build.linear([u], [P.count(rng)], rng, ends=ends)
        return cx, dict(architecture='homopolymer', source=src)
    k = 2 if arch == 'random_alternating' or rng.random() < 0.8 else rng.choice([3, 4])
    us = [P.unit(rng) for _ in range(k)]
    used = []
    for _ in us:
        used.append(P.count(rng, used))
    word = None
    if arch == 'random_alternating':
        word = rng.choices(['co', 'ran', 'stat', 'r', 'alt'], [0.4, 0.25, 0.1, 0.05, 0.2])[0]
        if word == 'alt' and rng.random() < 0.5:
            used = ['n', 'n'] if rng.random() < 0.5 else used
        if rng.random() < 0.25 and word != 'alt':
            f = rng.choice([0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9])
            used = [str(f), str(round(1 - f, 2))]
    ends = _ends(P, rng, 0.65)
    cx, m = build.linear([u for u, _ in us], used, rng, ends=ends, word=word)
    return cx, dict(architecture=arch, source='+'.join(s for _, s in us), word=word)


def _ends(P, rng, p_star):
    e = (None if rng.random() < p_star else P.end(rng), None if rng.random() < p_star else P.end(rng))
    if (e[0] is None) != (e[1] is None) and rng.random() < 0.6:
        e = (None, None)
    return e
