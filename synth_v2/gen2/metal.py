"""Recipe 'metal_complex': polymers and small molecules with metal complexes, metal-containing end groups or salts.
Weight 0 in ARCH_W; set per run with --arch-counts metal_complex=N.

Kinds and shares follow a census of the real training drawings; the rare kinds are kept above their census share, as for rare
architectures:
  salt drawn with a bond (COO-Na, SO3-K, O-Li) on a real unit .......... census 66 %  -> 0.35
  organometallic sigma bond (living chain end C-Li / Ni / Zr; Pt-acetylide
    and organotin units in the main chain) ............................. census 18 %  -> 0.15
  other coordination (Zn carboxylate in the main chain, metal alkoxide
    chain ends, Ni / Cu salen side groups, Pd(PR3)2Cl2) ................ census 12 %  -> 0.20
  polypyridyl / cyclometalated (Ir(ppy)2(bpy)+, Ru(bpy)3 2+, Pt(ppy)(acac))
    on a side chain, counter-ions PF6- / Cl- as drawn ................... census 3 %   -> 0.20
  Zn porphyrin in the main chain or on a side chain ..................... census 1 %   -> 0.10
  metallocenes: no real training drawing with bonds (only text labels) -> not drawn.
Polymers 80 %, small complexes 20 %. 'metal_complex:<kind>' fixes the kind of a drawing to one of SUB (salt,
sigma_chain_end, sigma_organotin, coord_alkoxide, coord_ni_salen, bpy_cl2, porphyrin_main), the kinds whose drawings a
chemist accepted; the training rows of the paper were drawn with these.
Gold: the metal-ligand bonds that RDKit needs as dative (a donor over its valence: pyridine N, imine N, C=O) are written as
dative ('->'); the drawing and the training label show every one as a plain single bond (compose.parse / ms_label,
LABEL_DATIVE_SINGLE). The round trip scores with DATIVE_AS_SINGLE (roundtrip.load).
"""
from rdkit import Chem
from gen2 import build

NONMETAL = {0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}
KIND_W = {'salt': 0.35, 'sigma': 0.15, 'coord': 0.20, 'polypyridyl': 0.20, 'porphyrin': 0.10}
P_SMALL = 0.40  # of the coordination / polypyridyl / porphyrin drawings: about 20 % of all

PF6 = 'F[P-](F)(F)(F)(F)F'
COMPLEX = {  # '*' = where it hangs on (side groups) or one H of the small complex
    'ir_ppy2_bpy': ('*c1cc[n]2c(c1)-c1cccc[n]1[Ir+]2%10%11(c1ccccc1-c1cccc[n]1%10)c1ccccc1-c1cccc[n]1%11', [PF6]),
    'ru_bpy3': ('*c1cc[n]2c(c1)-c1cccc[n]1[Ru+2]2%10%11([n]1ccccc1-c1cccc[n]1%10)[n]1ccccc1-c1cccc[n]1%11', [PF6, PF6]),
    'pt_ppy_acac': ('*c1ccc2c(c1)-c1cccc[n]1[Pt]21OC(C)=CC(C)=O1', []),
    'pt_bpy_cl2': ('*c1cc[n]2c(c1)-c1cccc[n]1[Pt]2([Cl])[Cl]', []),
    'pd_bpy_cl2': ('*c1cc[n]2c(c1)-c1cccc[n]1[Pd]2([Cl])[Cl]', []),
    'zn_bpy_cl2': ('*c1cc[n]2c(c1)-c1cccc[n]1[Zn]2([Cl])[Cl]', []),
    'ni_salen': ('*c1ccc2c(c1)C=[N]3CC[N]4=Cc5ccccc5O[Ni]34O2', []),
    'cu_salen': ('*c1ccc2c(c1)C=[N]3CC[N]4=Cc5ccccc5O[Cu]34O2', []),
    'pd_pph3_cl2': ('*c1ccc([P](c2ccccc2)(c2ccccc2)[Pd]([Cl])([Cl])[P](c2ccccc2)(c2ccccc2)c2ccccc2)cc1', []),
}
# Ir(ppy)2(bpy)+ and Ru(bpy)3 2+ (octahedral tris-chelates) are kept in COMPLEX but not drawn: every layout engine of gen2
# lays them out with crossing bonds; Re(bpy)(CO)3Cl: CO has no valid plain-bond form
PYRIDYL = ['pt_ppy_acac', 'pt_bpy_cl2', 'pd_bpy_cl2', 'zn_bpy_cl2']
BPY_CL2 = ['pt_bpy_cl2', 'pd_bpy_cl2', 'zn_bpy_cl2']
COORD_SIDE = ['ni_salen', 'cu_salen', 'pd_pph3_cl2']
LINKERS = ['', 'C(=O)OCC', 'CCCCO', 'C(=O)NCCC', 'COC(=O)', 'c1ccc(cc1)C(=O)O', 'OCCO', 'C(=O)OCCCCCCO']
SPACERS = ['c1ccc(*)cc1', 'c1ccc(-c2ccc(*)cc2)cc1', 'c1ccc2cc(*)ccc2c1', 'c1cc(*)sc1', 'c1ccc(*)c(OCCCCCC)c1']
SMALL_CAPS = ['[H]', 'C', 'C(C)(C)C', 'OC', 'F', 'C(=O)OC', 'CCCCCC']


def dativize(smi):
    """plain single bonds to metals -> dative where RDKit needs it (aromatic N donors first, then any donor RDKit reports
    over its valence); returns canonical SMILES with '->'"""
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        raise ValueError('metal: template')
    rw = Chem.RWMol(m)
    for b in list(m.GetBonds()):
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for lig, met in ((i, j), (j, i)):
            L, M = m.GetAtomWithIdx(lig), m.GetAtomWithIdx(met)
            if L.GetAtomicNum() == 7 and L.GetIsAromatic() and M.GetAtomicNum() not in NONMETAL and b.GetBondType() == Chem.BondType.SINGLE:
                rw.RemoveBond(i, j); rw.AddBond(lig, met, Chem.BondType.DATIVE)
                break
    m = rw.GetMol()
    for _ in range(12):
        t = Chem.Mol(m); t.UpdatePropertyCache(strict=False)
        probs = Chem.DetectChemistryProblems(t)
        if not probs:
            break
        bad = set()
        for p in probs:
            bad |= set(p.GetAtomIndices()) if hasattr(p, 'GetAtomIndices') else {p.GetAtomIdx()}
        rw = Chem.RWMol(m); done = 0
        for b in list(m.GetBonds()):
            if b.GetBondType() != Chem.BondType.SINGLE:
                continue
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            for lig, met in ((i, j), (j, i)):
                L, M = m.GetAtomWithIdx(lig), m.GetAtomWithIdx(met)
                if lig in bad and L.GetAtomicNum() in NONMETAL and L.GetAtomicNum() > 1 and M.GetAtomicNum() not in NONMETAL:
                    rw.RemoveBond(i, j); rw.AddBond(lig, met, Chem.BondType.DATIVE); done += 1
                    break
        if not done:
            raise ValueError('metal: valence')
        m = rw.GetMol()
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


def zn_porphyrin(rng, stars):
    """Zn tetraphenylporphyrin, 'stars' open ends on the para carbons of different phenyls (2: opposite phenyls)"""
    m = Chem.RWMol(Chem.MolFromSmiles('c1ccc(cc1)c2c3ccc(n3)c(c4ccc([nH]4)c(c5ccc(n5)c(c6ccc2[nH]6)c7ccccc7)c8ccccc8)c9ccccc9'))
    ri = m.GetRingInfo()
    paras = []
    for r in ri.AtomRings():
        if len(r) == 6 and all(m.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in r):
            ipso = [i for i in r if m.GetAtomWithIdx(i).GetDegree() == 3][0]
            k = r.index(ipso)
            paras.append((ipso, r[(k + 3) % 6]))
    # phenyl order around the ring: by the meso carbon they hang on; opposite = 2 apart
    pick = [paras[0][1]] if stars == 1 else [paras[0][1], paras[2][1]] if rng.random() < 0.7 else [paras[0][1], paras[1][1]]
    nh = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7 and a.GetTotalNumHs()]
    nn = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7 and not a.GetTotalNumHs()]
    zn = m.AddAtom(Chem.Atom(30))
    for i in nh:
        a = m.GetAtomWithIdx(i); a.SetNumExplicitHs(0); a.SetNoImplicit(True)
        m.AddBond(i, zn, Chem.BondType.SINGLE)
    for i in nn:
        m.AddBond(i, zn, Chem.BondType.DATIVE)
    for p in pick:
        s = m.AddAtom(Chem.Atom(0)); m.AddBond(p, s, Chem.BondType.SINGLE)
    out = m.GetMol(); Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out)


def _salt_unit(u, rng):
    """an acid O-H of the unit (COOH, SO3H, P-OH) becomes O-M, or None"""
    m = Chem.MolFromSmiles(u)
    if m is None:
        return None
    acid = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 8 and a.GetTotalNumHs() == 1 and a.GetDegree() == 1
            and a.GetNeighbors()[0].GetAtomicNum() in (6, 15, 16)
            and any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetNeighbors()[0].GetBonds())]
    if not acid:
        return None
    rw = Chem.RWMol(m)
    metal = rng.choices([11, 19, 3], [0.75, 0.15, 0.10])[0]
    for i in rng.sample(acid, k=1 if rng.random() < 0.7 else len(acid)):
        a = rw.GetAtomWithIdx(i); a.SetNumExplicitHs(0); a.SetNoImplicit(True)
        k = rw.AddAtom(Chem.Atom(metal)); rw.AddBond(i, k, Chem.BondType.SINGLE)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return Chem.MolToSmiles(out)


def _side(rng, name):
    tpl, ions = COMPLEX[name]
    return dativize('*' + rng.choice(LINKERS) + tpl[1:]), list(ions)


def _with_side(P, rng, side):
    from gen2 import recipe
    for _ in range(40):
        u, src = P.unit(rng, p_hypo=0.2)
        v = recipe.swap_side(u, side, rng)
        if v and v.count('*') == 2:
            return v, src
    raise ValueError('metal: no unit takes the side group')


def _add_ions(cx, ions):
    if not ions:
        return cx
    m = Chem.MolFromSmiles(cx)
    rw = Chem.RWMol(m)
    for s in ions:
        rw.InsertMol(Chem.MolFromSmiles(s))
    out = rw.GetMol(); Chem.SanitizeMol(out)
    return Chem.MolToCXSmiles(out)


def _polymer(P, rng, units, ions=(), ends=None):
    from gen2 import recipe
    labs = [P.count(rng)]
    while len(labs) < len(units):
        labs.append(P.count(rng, labs))
    if ends is None:
        ends = recipe._ends(P, rng, 0.7)
    cx, m = build.linear(units, labs, rng, ends=ends)
    return _add_ions(cx, ions)


def _main_path(u):
    m = Chem.MolFromSmiles(u)
    st = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    return m, list(Chem.GetShortestPath(m, st[0], st[1]))[1:-1]


def _unit_where(P, rng, test, tries=60):
    for _ in range(tries):
        u, src = P.unit(rng, p_hypo=0.2)
        try:
            m, path = _main_path(u)
            if test(m, path):
                return u, src
        except Exception:
            pass
    raise ValueError('metal: no fitting unit')


def _vinyl(m, path):  # C-C backbone (vinyl / acrylic): living anionic or coordination chain end on a metal
    return len(path) == 2 and all(m.GetAtomWithIdx(i).GetAtomicNum() == 6 and not m.GetAtomWithIdx(i).GetIsAromatic() for i in path)


def _ester_ether(m, path):  # O in the main chain (polyester / polyether / polycarbonate): ring-opening chain end on M-O
    return any(m.GetAtomWithIdx(i).GetAtomicNum() == 8 for i in path) and not any(m.GetAtomWithIdx(i).GetIsAromatic() for i in path)


# a kind's one branch: (kind, branch value r, complex names, small allowed);
# only the kinds whose drawings a chemist accepted
SUB = {'sigma_chain_end': ('sigma', 0.0, None, False), 'sigma_organotin': ('sigma', 0.9, None, False),
       'coord_alkoxide': ('coord', 0.5, None, False), 'coord_ni_salen': ('coord', 0.9, ['ni_salen'], True),
       'bpy_cl2': ('polypyridyl', None, BPY_CL2, True), 'porphyrin_main': ('porphyrin', 0.0, None, False),
       'salt': ('salt', None, None, False)}
CHEM_REJECTS = {}


def draw(P, rng, kind=None):
    """(gold cxsmiles, meta) that passes chemcheck; a drawing
    that fails is rejected with its reason ('metal chem: ...'), so gen.py draws again"""
    cx, meta = _draw(P, rng, kind)
    from gen2 import chemcheck
    why = chemcheck.check(cx)
    if why:
        raise ValueError('metal chem: ' + why[0])
    return cx, meta


def _draw(P, rng, kind=None):
    """kind fixed per image by the recipe ('metal_complex:<kind>'), else drawn by KIND_W"""
    kind = kind or rng.choices(list(KIND_W), list(KIND_W.values()))[0]
    force, names, small_ok = None, None, True
    if kind in SUB:
        kind, force, names, small_ok = SUB[kind]
    small = small_ok and rng.random() < P_SMALL and kind in ('coord', 'polypyridyl', 'porphyrin')
    if small:
        cap = rng.choice(SMALL_CAPS)
        if kind == 'porphyrin':
            s = zn_porphyrin(rng, 1).replace('*', cap if cap != '[H]' else '[H]')
            name = 'zn_tpp'; ions = []
        else:
            name = rng.choice(names or (PYRIDYL if kind == 'polypyridyl' else COORD_SIDE))
            tpl, ions = COMPLEX[name]
            s = dativize(tpl.replace('*', cap, 1))
        s = Chem.MolToSmiles(Chem.MolFromSmiles('.'.join([s] + list(ions))))
        return s, dict(architecture='small', source='metal_small', metal_kind=kind, complex=name)
    if kind == 'salt':
        for _ in range(30):
            u, src = P.unit(rng, p_hypo=0.1)
            v = _salt_unit(u, rng)
            if v:
                break
        else:
            side = rng.choice(['*C(=O)O[Na]', '*C(=O)O[K]', '*c1ccc(S(=O)(=O)O[Na])cc1', '*CCCS(=O)(=O)O[K]', '*C(=O)O[Li]',
                               '*S(=O)(=O)O[Na]', '*C(=O)NC(C)(C)CS(=O)(=O)O[Na]'])
            v, src = _with_side(P, rng, side)
        units = [v]
        if rng.random() < 0.3:
            units.append(P.unit(rng)[0])
        return _polymer(P, rng, units), dict(architecture='homopolymer' if len(units) == 1 else 'block', source=src,
                                             metal_kind=kind, complex='salt')
    if kind == 'sigma':
        r = rng.random() if force is None else force
        if r < 0.45:  # living chain end on a metal (anionic / coordination polymerisation)
            u, src = _unit_where(P, rng, _vinyl)
            # a transition metal written bare at the chain end is gone (a bare Ni or Co is not reasonable)
            end = rng.choices(['[Li]', '[Al](CC)CC', '[Ni][Cl]'], [0.5, 0.25, 0.25])[0]
            left = rng.choice(['CCCC', 'C(C)CC', None, 'C(C)(C)C'])
            return _polymer(P, rng, [u], ends=(left, end)), dict(architecture='homopolymer', source=src, metal_kind=kind,
                                                                 complex='chain_end_' + end)
        if r < 0.8:  # trans-Pt(PR3)2 acetylide in the main chain
            pr = rng.choice(['[P](CCCC)(CCCC)CCCC', '[P](CC)(CC)CC', '[P](c9ccccc9)(c9ccccc9)c9ccccc9'])
            sp = rng.choice(SPACERS)
            u = dativize(f'*C#C[Pt]({pr})({pr})C#C{sp}')
            return _polymer(P, rng, [u], ends=(None, None)), dict(architecture='homopolymer', source='hypo_metal',
                                                                   metal_kind=kind, complex='pt_acetylide')
        sp = rng.choice(['c1ccc(C(=O)O*)cc1', 'CCCCC(=O)O*', 'c1ccc(cc1)C(=O)O*'])
        bu = rng.choice(['CCCC', 'C', 'c9ccccc9'])
        u = dativize(f'*[Sn]({bu})({bu})OC(=O){sp}')
        return _polymer(P, rng, [u], ends=(None, None)), dict(architecture='homopolymer', source='hypo_metal', metal_kind=kind,
                                                               complex='organotin')
    if kind == 'coord':
        # the metal dicarboxylate main chain is disabled (not chemically reasonable): r starts at 0.35
        r = (0.35 + 0.65 * rng.random()) if force is None else max(force, 0.35)
        if r < 0.35:  # (disabled) metal dicarboxylate in the main chain: -[M-O-C(=O)-R-C(=O)-O]-
            # (the metal sits between the two carboxylates of one dicarboxylate)
            mt = rng.choice(['Zn', 'Co', 'Mg', 'Ca', 'Cu'])  # Ca / Cu: no real Ca-O / Cu-O drawing, chemcheck rejects them
            sp = rng.choice(['c1ccc(C(=O)O*)cc1', 'CCCCC(=O)O*', 'c1cc(C(=O)O*)cc(c1)C(=O)OC', 'CCCCCCCCC(=O)O*',
                             'c1ccc(cc1)C(=O)O*', 'c1ccc2cc(C(=O)O*)ccc2c1'])
            u = dativize(f'*[{mt}]OC(=O){sp}')
            return _polymer(P, rng, [u], ends=(None, None)), dict(architecture='homopolymer', source='hypo_metal',
                                                                   metal_kind=kind, complex=mt + '_carboxylate')
        if r < 0.6:  # metal alkoxide chain end (ring-opening initiator)
            u, src = _unit_where(P, rng, _ester_ether)
            end = rng.choice(['[Zn]', '[Zn][Cl]', '[Al](CC)CC', '[Sn]', '[Ti](OC(C)C)(OC(C)C)OC(C)C', '[Mg][Br]'])                 if u.rstrip().endswith('O*') or u.endswith('O[*]') else rng.choice(['O[Zn]', 'O[Zn][Cl]', 'O[Al](CC)CC', 'O[Sn]', 'O[Ti](OC(C)C)(OC(C)C)OC(C)C', 'O[Mg][Br]'])
            return _polymer(P, rng, [u], ends=(rng.choice(['C', 'CCCC', None]), end)), dict(
                architecture='homopolymer', source=src, metal_kind=kind, complex='alkoxide_end')
        name = rng.choice(names or COORD_SIDE)
        side, ions = _side(rng, name)
        v, src = _with_side(P, rng, side)
        units = [v] + ([P.unit(rng)[0]] if rng.random() < 0.3 else [])
        return _polymer(P, rng, units, ions), dict(architecture='homopolymer' if len(units) == 1 else 'block', source=src,
                                                   metal_kind=kind, complex=name)
    if kind == 'polypyridyl':
        name = rng.choice(names or PYRIDYL)
        side, ions = _side(rng, name)
        v, src = _with_side(P, rng, side)
        units = [v] + ([P.unit(rng)[0]] if rng.random() < 0.4 else [])
        return _polymer(P, rng, units, ions), dict(architecture='homopolymer' if len(units) == 1 else 'block', source=src,
                                                   metal_kind=kind, complex=name)
    # porphyrin
    if (rng.random() if force is None else force) < 0.6:
        u = zn_porphyrin(rng, 2)
        units = [u] + ([P.unit(rng)[0]] if rng.random() < 0.3 else [])
        return _polymer(P, rng, units, ends=(None, None)), dict(architecture='homopolymer' if len(units) == 1 else 'block',
                                                                 source='hypo_metal', metal_kind=kind, complex='zn_tpp_main')
    side = zn_porphyrin(rng, 1)
    v, src = _with_side(P, rng, side)
    return _polymer(P, rng, [v]), dict(architecture='homopolymer', source=src, metal_kind=kind, complex='zn_tpp_side')
