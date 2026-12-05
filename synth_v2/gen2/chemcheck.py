"""Chemistry checks for the metal_complex recipe (metal.py):
  - charge balance over the whole drawing (complex + counter-ions);
  - per metal: oxidation state (covalent bonds to anionic ligands + bracket bonds + formal charge) and coordination number
    (all drawn bonds) within the allowed sets below;
  - a metal written alone at a living chain end (ligands not drawn, as real drawings do): only on monomer families it
    really polymerises (CHAIN_END);
  - metal / ligand-atom / bond-class pairs must occur in real training drawings (metal_pairs.json) or in drawings a chemist
    accepted (accepted_pairs.json);
  - the bracket join must not create an anhydride or a carbonate the unit does not have; no metal-metal bond.
"""
import json, os
from rdkit import Chem

NONMETAL = {0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}
NORMAL_VAL = {5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 34: 2, 35: 1, 53: 1}
METAL = {'Li': ({1}, 4), 'Na': ({1}, 6), 'K': ({1}, 6), 'Mg': ({2}, 6), 'Ca': ({2}, 8), 'Zn': ({2}, 6), 'Al': ({3}, 6),
         'Sn': ({2, 4}, 6), 'Ti': ({4}, 6), 'Zr': ({4}, 8), 'Ni': ({2}, 6), 'Pd': ({2}, 4), 'Pt': ({2, 4}, 6),
         'Cu': ({1, 2}, 6), 'Co': ({2, 3}, 6), 'Fe': ({2, 3}, 6), 'Ru': ({2, 3}, 6), 'Ir': ({3}, 6), 'Sc': ({3}, 6)}
CHAIN_END = {'Li': {'H', 'aryl', 'ester'}, 'Ni': {'H', 'aryl'}, 'Zr': {'H', 'ester'}, 'Co': {'ester', 'nitrile', 'acyloxy'},
             'Sc': {'nitrile'}, 'Al': {'H'}}
_M = '!#0;!#1;!#5;!#6;!#7;!#8;!#9;!#14;!#15;!#16;!#17;!#35;!#53'
JOIN_BAD = [(Chem.MolFromSmarts('[CX3](=O)[OX2][CX3](=O)'), 'anhydride made by the bracket join'),
            (Chem.MolFromSmarts('[OX2][CX3](=O)[OX2]'), 'carbonate made by the bracket join')]
METAL_METAL = Chem.MolFromSmarts(f'[{_M}]~[{_M}]')
IONIC_MAIN = {'Li', 'Na', 'K', 'Mg', 'Ca', 'Zn', 'Co', 'Cu', 'Ni', 'Mn', 'Fe'}
BARE_OK = {'Li', 'Na', 'K'}  # only an alkali metal may stand alone at a living chain end
# a reactive metal-carbon bond (living chain end, alkyl aluminium ...) cannot sit in a molecule with an acidic H or an anhydride
REACTIVE_MC = {'Li', 'Na', 'K', 'Mg', 'Al', 'Zn', 'Ni', 'Zr', 'Co', 'Sc', 'Ti'}
PROTIC = [(Chem.MolFromSmarts('[OX2H1,OX1H1]'), 'O-H'), (Chem.MolFromSmarts('[#7;!H0]'), 'N-H'), (Chem.MolFromSmarts('[SX2H1]'), 'S-H'),
          (Chem.MolFromSmarts('[CX3](=O)[OX2][CX3](=O)'), 'anhydride'), (Chem.MolFromSmarts('[CX4][Cl,Br,I]'), 'alkyl halide')]
HERE = os.path.dirname(os.path.abspath(__file__))


def mol(cx):
    m = Chem.MolFromSmiles(cx)
    if m is None:
        ps = Chem.SmilesParserParams(); ps.sanitize = False
        m = Chem.MolFromSmiles(cx, ps)
        if m is None:
            return None
        m.UpdatePropertyCache(strict=False); Chem.FastFindRings(m)
    return m


def bond_class(m, met, b):
    """'X' covalent (anionic ligand), 'L' neutral donor, 'S' bracket bond (the next unit: covalent)"""
    lig = b.GetOtherAtom(met)
    if lig.GetAtomicNum() == 0:
        return 'S'
    if b.GetBondType() in (Chem.BondType.DATIVE, Chem.BondType.DATIVEONE):
        return 'L'
    z = lig.GetAtomicNum()
    if lig.GetIsAromatic() and z == 7:
        return 'X' if lig.IsInRingSize(5) and not any(x.GetBondType() == Chem.BondType.DATIVE for x in lig.GetBonds()) else 'L'
    other = sum(x.GetBondTypeAsDouble() for x in lig.GetBonds() if x.GetIdx() != b.GetIdx()
                and x.GetBondType() not in (Chem.BondType.DATIVE, Chem.BondType.DATIVEONE)) + lig.GetTotalNumHs()
    return 'L' if other >= NORMAL_VAL.get(z, 99) + lig.GetFormalCharge() else 'X'


def pairs_of(m):
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() in NONMETAL:
            continue
        for b in a.GetBonds():
            c = bond_class(m, a, b)
            out.append((a.GetSymbol(), 'next unit' if c == 'S' else b.GetOtherAtom(a).GetSymbol(), c))
    return out


def monomer_family(m, c):
    """substituent class on the chain-end carbon: H / aryl / ester / nitrile / acyloxy / other"""
    if c.GetHybridization() != Chem.HybridizationType.SP3 and any(b.GetBondType() != Chem.BondType.SINGLE for b in c.GetBonds()):
        return 'other'  # a metal on an sp2 / sp carbon: not a living vinyl chain end
    kinds = set()
    for nb in c.GetNeighbors():
        z = nb.GetAtomicNum()
        if z not in NONMETAL or z in (0, 1):
            continue
        if nb.GetIsAromatic():
            kinds.add('aryl' if z == 6 else 'other')  # N-vinyl carbazole / imidazole: not polymerised on these metals
        elif z == 6 and any(x.GetBondType() == Chem.BondType.TRIPLE for x in nb.GetBonds()):
            kinds.add('nitrile')
        elif z == 6 and any(x.GetBondType() == Chem.BondType.DOUBLE and x.GetOtherAtom(nb).GetAtomicNum() == 8 for x in nb.GetBonds()):
            kinds.add('ester' if any(x.GetBondType() == Chem.BondType.SINGLE and x.GetOtherAtom(nb).GetAtomicNum() == 8
                                     and not x.GetOtherAtom(nb).IsInRing() for x in nb.GetBonds()) else 'other')
        elif z == 8 and not nb.IsInRing():
            kinds.add('acyloxy')
        elif z == 6 and not nb.IsInRing():
            pass  # alkyl (the main chain and methyl / alkyl side groups)
        else:
            kinds.add('other')
    if not kinds:
        return 'H'
    return 'other' if 'other' in kinds or len(kinds) > 1 else kinds.pop()


def _dimer(m):
    """two copies of a two-star unit joined tail to head; None when the drawing is not a simple two-star unit"""
    st = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope() and a.GetDegree() == 1]
    if len(st) != 2:
        return None
    n = m.GetNumAtoms()
    rw = Chem.RWMol(m); rw.InsertMol(m)
    h, t = st
    h_in = m.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx(); t_in = m.GetAtomWithIdx(t).GetNeighbors()[0].GetIdx()
    rw.AddBond(t_in, h_in + n, Chem.BondType.SINGLE)
    for i in sorted([t, h + n], reverse=True):
        rw.RemoveAtom(i)
    d = rw.GetMol()
    d.UpdatePropertyCache(strict=False); Chem.FastFindRings(d)
    return d


_PAIRS = None


def known_pairs():
    global _PAIRS
    if _PAIRS is None:
        _PAIRS = set()
        for f in ('metal_pairs.json', 'accepted_pairs.json'):
            p = os.path.join(HERE, f)
            if os.path.exists(p):
                _PAIRS |= {tuple(x) for x in json.load(open(p))}
    return _PAIRS


def check(cx, unit=None, pairs=True):
    """reasons the drawn compound cannot exist ([] = passes); unit: the bracketed unit's psmiles for the join test"""
    why = set()
    m = mol(cx)
    if m is None:
        return ['unparsable']
    q = sum(a.GetFormalCharge() for a in m.GetAtoms())
    if q != 0:
        why.add(f'charge not balanced ({q:+d})')
    if m.HasSubstructMatch(METAL_METAL):
        why.add('metal-metal bond')
    for a in m.GetAtoms():
        if a.GetAtomicNum() in NONMETAL:
            continue
        s = a.GetSymbol()
        if s not in METAL:
            why.add(f'{s}: metal not allowed'); continue
        oxs, cnmax = METAL[s]
        bs = list(a.GetBonds())
        cls = [bond_class(m, a, b) for b in bs]
        if s in REACTIVE_MC and any(b.GetOtherAtom(a).GetAtomicNum() == 6 and c == 'X' for b, c in zip(bs, cls)):
            for patt, txt in PROTIC:
                if m.HasSubstructMatch(patt):
                    why.add(f'{s}-C bond next to {txt} in the same molecule')
        # a metal dicarboxylate drawn as a covalent main chain -[M-O-C(=O)-R-C(=O)-O]- is
        # not chemically reasonable, nor a bare Ni or Co at a chain end
        if s in IONIC_MAIN and 'S' in cls and any(c == 'X' and b.GetOtherAtom(a).GetAtomicNum() == 8 and any(
                x.GetBondType() == Chem.BondType.DOUBLE and x.GetOtherAtom(nb).GetAtomicNum() == 8
                for nb in b.GetOtherAtom(a).GetNeighbors() if nb.GetIdx() != a.GetIdx() for x in nb.GetBonds())
                for b, c in zip(bs, cls)):
            why.add(f'{s} carboxylate drawn as a covalent main chain')
        if len(bs) == 1 and cls == ['X'] and bs[0].GetOtherAtom(a).GetAtomicNum() == 6 and s in CHAIN_END and s not in BARE_OK:
            why.add(f'{s} written alone at a chain end (its ligands are not drawn)')
            continue
        if len(bs) == 1 and cls == ['X'] and bs[0].GetOtherAtom(a).GetAtomicNum() == 6 and s in CHAIN_END:
            fam = monomer_family(m, bs[0].GetOtherAtom(a))
            if fam not in CHAIN_END[s]:
                why.add(f'{s} chain end on a {fam} monomer (allowed {sorted(CHAIN_END[s])})')
            continue  # catalyst written as its symbol at the chain end, its ligands not drawn
        ox = sum(b.GetBondTypeAsDouble() for b, c in zip(bs, cls) if c in ('X', 'S')) + a.GetFormalCharge()
        if ox not in oxs:
            why.add(f'{s}: oxidation state {ox:g} (allowed {sorted(oxs)})')
        if len(bs) > cnmax:
            why.add(f'{s}: {len(bs)} bonds (at most {cnmax})')
    if pairs:
        kp = known_pairs()
        for p in pairs_of(m):
            if p not in kp:
                why.add(f'pair {p[0]}-{p[1]} ({p[2]}) not seen in real drawings')
    u = unit
    if u is None and cx.count('*') >= 2:
        u = cx.split(' |')[0]
    um = Chem.MolFromSmiles(u) if u else None
    if um is not None:
        d = _dimer(um)
        if d is not None:
            for patt, txt in JOIN_BAD:
                if len(d.GetSubstructMatches(patt)) > 2 * len(um.GetSubstructMatches(patt)):
                    why.add(txt)
    return sorted(why)
