"""MolScribe training label of one drawn image: the graph as drawn, not the full chemistry.

MolScribe learns a SMILES whose atom tokens each carry a position on the image, plus a bond matrix
(third_party/MolScribe/molscribe/dataset.py). So the label is the drawn molecule: an abbreviation
(OCH3, C8H17, N3, NO2) or an R label is one atom token such as [OCH3] or [R1], an open chain end is
'*', and each atom has its (x, y) in the final image as a fraction of width and height.

Brackets: each place where a bracket crosses a bond becomes one extra atom token [Bkt] on that bond,
at the crossing point (u-[Bkt]-v; two brackets on one shared bond: u-[Bkt]-[Bkt]-v). The bond from
[Bkt] to the atom inside the unit has the directional type 5 (MolScribe's wedge class), so the unit
side is known. train/ms_graph.py turns this back into SRU Sgroups. A copolymer word drawn between
brackets (co, ran, stat, alt) is a lone atom token such as [co] at the word, with no bonds; it gives the
copolymer type. A count beside a bracket (n, m, x, 10 ...) is a lone token [^n], [^10] ... at the count.
"""
import os
import re

import numpy as np
from rdkit import Chem

KEEP_NUMERIC = os.environ.get("MS_KEEP_NUMERIC", "0") == "1"  # experiment s2num


def count_text(t):
    """The count token's text: letters, digits, + and -; with MS_KEEP_NUMERIC=1 also '.', '/' and '%' (a decimal comma
    becomes a point), so 4.5, n/3 and 70% are written as drawn instead of 45, n3 and 70."""
    if KEEP_NUMERIC:
        t = re.sub(r"(?<=\d),(?=\d)", ".", t)
        return re.sub(r"[^0-9A-Za-z+\-./%]", "", t)
    return re.sub(r"[^0-9A-Za-z+-]", "", t)


_TAG = re.compile(r"<[^>]+>")
# a label that is just its element with H count and/or charge: CH2, NH, H2N, OH, HO, N+, NH3+ ...
_ELEMENT = re.compile(r"^(H\d*)?([A-Z][a-z]?)(H\d*)?([+\-−]\d*)?$")
# SmilesPE atomwise tokenizer, as MolScribe uses it
_TOKENS = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
_ATOM = re.compile(r"^(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\*)$")
_CODE = 1000  # isotope of the placeholder dummies while writing the SMILES
BRACKET = "[Bkt]"
INSIDE = 5  # edge type from a bracket atom to the atom inside the unit
# "edge" mode (MS_BRACKETS=edge, for the widened edge head): no [Bkt] atoms; the crossed bond itself
# carries the bracket: class 7 at [inside atom, outside atom] (8 the other way), 9 when two brackets
# sit on one bond (both sides are units)
BR_IN, BR_SHARED = 7, 9
MODE = os.environ.get("MS_BRACKETS", "atom")
# LABEL_DATIVE_SINGLE (same rule as train/polymerlit_labels.py): the label vocabulary
# has no dative arrow, so every dative bond of the drawn molecule (CXSMILES C: coordinate bonds, RDKit's organometallic
# clean-up) is written as the plain single bond the drawing shows; Kekule form first, while the donors still have their normal
# valence. Molecules without a dative bond are untouched. Default ON for every future label build; LABEL_DATIVE_SINGLE=0 = old.
DATIVE_AS_SINGLE = os.environ.get("LABEL_DATIVE_SINGLE", "1") == "1"
_DATIVE = (Chem.BondType.DATIVE, Chem.BondType.DATIVEONE, Chem.BondType.DATIVEL, Chem.BondType.DATIVER)


def dative_to_single(m, kekulize=True):
    """a copy of m with every dative bond SINGLE (m itself when it has none)"""
    if not any(b.GetBondType() in _DATIVE for b in m.GetBonds()):
        return m
    m = Chem.Mol(m)
    if kekulize:
        try:
            Chem.Kekulize(m, clearAromaticFlags=True)
        except Exception:
            pass
    for b in m.GetBonds():
        if b.GetBondType() in _DATIVE:
            b.SetBondType(Chem.BondType.SINGLE)
    m.UpdatePropertyCache(strict=False)
    return m


def plain(label: str) -> str:
    return _TAG.sub("", label).replace("−", "-").replace(" ", "").strip()


def graph_label(dm, pts, size, ring_bond=None, drop=(), brackets=(), words=(), counts=(), aromatic=False) -> dict:
    """``dm``: the molecule as drawn (atomLabel as drawn); ``pts``: n x 2 atom positions in pixels of
    the final image; ``size``: (width, height); ``ring_bond``: (i, j) drawn as a ring line instead of a
    bond; ``drop``: atoms that are not drawn as atoms (lp3's ring stub). Raises ValueError when the
    drawing cannot be written as a MolScribe graph. ``brackets``: (inside atom, outside atom, (x, y))
    for each bracket, in pixels of the final image."""
    w, h = size
    if DATIVE_AS_SINGLE:
        dm = dative_to_single(dm, kekulize=not aromatic)
    keep = [i for i in range(dm.GetNumAtoms()) if i not in set(drop)]
    new_of = {old: k for k, old in enumerate(keep)}
    g = Chem.RWMol()
    tokens = {}
    for old in keep:
        a = dm.GetAtomWithIdx(old)
        lab = plain(a.GetProp("atomLabel")) if a.HasProp("atomLabel") else ""
        if a.GetAtomicNum() == 0:
            if not a.GetIsotope():  # an open chain end: bare, '*' or a circled-P support
                atom = Chem.Atom(0)
            else:
                atom = Chem.Atom(0)
                atom.SetIsotope(_CODE + len(tokens))
                tokens[atom.GetIsotope()] = f"[{lab or 'R'}]"
        elif lab and not ((m := _ELEMENT.match(lab)) and m.group(2) == a.GetSymbol()):
            atom = Chem.Atom(0)  # an abbreviation written on a real atom (N3, NO2, OCH3, C8H17)
            atom.SetIsotope(_CODE + len(tokens))
            tokens[atom.GetIsotope()] = f"[{lab}]"
        else:
            atom = Chem.Atom(a.GetAtomicNum())
            atom.SetFormalCharge(a.GetFormalCharge())
            atom.SetNumExplicitHs(a.GetTotalNumHs())
            atom.SetNoImplicit(True)
            atom.SetIsAromatic(a.GetIsAromatic())
        g.AddAtom(atom)
    for b in dm.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in new_of and j in new_of:
            g.AddBond(new_of[i], new_of[j], b.GetBondType())
            if b.GetIsAromatic():
                g.GetBondBetweenAtoms(new_of[i], new_of[j]).SetIsAromatic(True)
    if ring_bond is not None:
        g.AddBond(new_of[ring_bond[0]], new_of[ring_bond[1]], Chem.BondType.SINGLE)
    px = [np.asarray(pts[old], dtype=float) for old in keep]
    inside_pairs = set()
    on_bond = {}
    nest = {}  # optional 4th field of a bracket (real labels): size of its unit, to order nested brackets without coordinates
    for br in brackets:
        u, v, xy = br[:3]
        if u not in new_of or v not in new_of or g.GetBondBetweenAtoms(new_of[u], new_of[v]) is None:
            raise ValueError("bracket on a bond that is not drawn")
        it = (new_of[u], np.asarray(xy, dtype=float))
        if len(br) > 3:
            nest[id(it)] = br[3]
        on_bond.setdefault((new_of[u], new_of[v]) if new_of[u] < new_of[v] else (new_of[v], new_of[u]), []).append(it)
    edge_br = {}  # (i, j) bond in g -> class, inside first
    for (a, b), items in on_bond.items():
        order = g.GetBondBetweenAtoms(a, b).GetBondType()
        if order != Chem.BondType.SINGLE and (MODE == "edge" or order != Chem.BondType.DOUBLE or len(items) > 1):
            raise ValueError("bracket on a multiple bond")
        if MODE == "edge":
            ins = {inside for inside, _ in items}
            if len(items) >= 2 and len(ins) == 2:
                edge_br[(a, b)] = BR_SHARED
            else:
                i0 = items[0][0]
                edge_br[(i0, b if i0 == a else a)] = BR_IN
            continue
        g.RemoveBond(a, b)
        if len(items) > 1 and all(not np.any(xy) for _, xy in items):
            # (]x[ fix): real labels pass (0, 0) for every bracket, so the distance sort below kept the
            # input order and two brackets on one bond (touching blocks) could end up each next to the OTHER block's atom:
            # both lost their direction (bond type 5) and the read-back merged the two blocks. Without coordinates: the
            # brackets whose inside atom is a go next to a, those whose inside atom is b next to b; nested brackets on the
            # same side: the inner one (smaller unit, the optional 4th field) nearest its own atom. With real coordinates
            # (synthetic drawings) nothing changes.
            items.sort(key=lambda it: (0, nest.get(id(it), 0)) if it[0] == a else (1, -nest.get(id(it), 0)))
        else:
            items.sort(key=lambda it: np.linalg.norm(it[1] - px[a]))  # from a to b along the bond
        prev = a
        for inside, xy in items:
            k = g.AddAtom(Chem.Atom(0))
            g.GetAtomWithIdx(k).SetIsotope(_CODE + len(tokens))
            tokens[_CODE + len(tokens)] = BRACKET
            px.append(xy)
            g.AddBond(prev, k, order)  # a ROMP chain end (=*): both halves double, the inside one typed 5
            inside_pairs.add((k, inside))
            prev = k
        g.AddBond(prev, b, order)
    words = list(words) + [("^" + count_text(plain(c)), xy) for c, xy in counts if plain(c)]
    for word, xy in words:  # a copolymer word or a count: a lone atom token where it is written
        k = g.AddAtom(Chem.Atom(0))
        g.GetAtomWithIdx(k).SetIsotope(_CODE + len(tokens))
        tokens[_CODE + len(tokens)] = f"[{word}]"
        px.append(np.asarray(xy, dtype=float))
    g = g.GetMol()
    g.UpdatePropertyCache(strict=False)
    if aromatic:  # rings drawn with a circle: aromatic atoms and bonds in the label (bond class 4)
        smiles = Chem.MolToSmiles(g, canonical=True)
    else:
        try:
            Chem.Kekulize(g, clearAromaticFlags=True)  # drawings show Kekulé bonds
        except Exception as e:
            raise ValueError(f"kekulize: {e}")
        smiles = Chem.MolToSmiles(g, kekuleSmiles=True, canonical=True)
    order = list(g.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    for code, tok in tokens.items():
        smiles = smiles.replace(f"[{code}*]", tok)
    atoms = [t for t in _TOKENS.findall(smiles) if _ATOM.match(t)]
    if len(atoms) != g.GetNumAtoms() or "".join(_TOKENS.findall(smiles)) != smiles:
        raise ValueError(f"token count: {smiles}")
    P = np.asarray([px[i] for i in order], dtype=float) / np.array([w, h], dtype=float)
    if P.min() < -0.02 or P.max() > 1.02:
        raise ValueError("atom outside the image")
    pos = {old: k for k, old in enumerate(order)}
    edges = []
    for b in g.GetBonds():
        t = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}.get(b.GetBondType(), 4)
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (j, i) in inside_pairs:
            i, j = j, i
        if (i, j) in inside_pairs:
            t = INSIDE  # MolScribe stores 5 at [bracket, inside] and 6 at [inside, bracket]
        if (i, j) in edge_br or (j, i) in edge_br:
            k = (i, j) if (i, j) in edge_br else (j, i)
            i, j, t = k[0], k[1], edge_br[k]  # 7 at [inside, outside]; 9 symmetric
        edges.append([pos[i], pos[j], t])
    return dict(smiles=smiles, coords=np.round(P.clip(0, 1), 4).tolist(), edges=edges)
