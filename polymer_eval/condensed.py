"""A group written as text is read by a
general rule for condensed formulas, not only through the SUPERATOMS / LINKERS lists.

Covers outer parentheses ((CH2)), H-first forms (H2C, HN), runs and
counts (CH2CH2CH2, (CH2)3, (H2C)3, CO(CH2)10Br, Br(CH2)10), alkyl / alkoxy / perfluoroalkyl formulas of any length
(C22H45, (CF2)5CF3), branched alkyls (CH(CH3)2, sec-Bu), OCH2CH3, OCH2Ph, quaternary ammonium (NMe3+, N+(CH3)3),
COCl, CH=CH2, Si(CH3)2 / SiMe2 in a chain, C6H4 (para) in a chain, and a heteroatom with ANY generic group
(OR4, R4O, COOR5, NHR6, SAr2 ...).
Text that is not a chemically possible formula (C8H13, C10H25) stays unread, as before.

resolve(label) -> ("T", smiles)            a group with one bond (its first atom takes the bond)
               -> ("L", (smiles, tail))    a piece of the chain with two bonds (first atom = head, atom `tail` = tail)
               -> None                     not a formula this reader knows
"""
from __future__ import annotations

import re

from rdkit import Chem

LINK = {  # pieces with two bonds: smiles, index of the tail atom (head = atom 0)
    "CH2": ("C", 0), "H2C": ("C", 0), "CF2": ("C(F)F", 0), "F2C": ("C(F)F", 0), "O": ("O", 0), "S": ("S", 0),
    "NH": ("N", 0), "HN": ("N", 0), "CO": ("C(=O)", 0), "C=O": ("C(=O)", 0), "COO": ("C(=O)O", 2), "CO2": ("C(=O)O", 2),
    "OCO": ("OC(=O)", 1), "OOC": ("OC(=O)", 1), "O2C": ("OC(=O)", 1), "CONH": ("C(=O)N", 2), "NHCO": ("NC(=O)", 1),
    "HNOC": ("NC(=O)", 1), "OCNH": ("C(=O)N", 2), "SO2": ("S(=O)(=O)", 0),
    "Si(CH3)2": ("[Si](C)(C)", 0), "SiMe2": ("[Si](C)(C)", 0), "Me2Si": ("[Si](C)(C)", 0), "(CH3)2Si": ("[Si](C)(C)", 0),
    "C(CH3)2": ("C(C)(C)", 0), "CMe2": ("C(C)(C)", 0), "(CH3)2C": ("C(C)(C)", 0), "CH(CH3)": ("C(C)", 0),
    "CHCH3": ("C(C)", 0), "C6H4": ("c1ccc(cc1)", 3), "CH=CH": ("C=C", 1), "C2H4": ("CC", 1), "C3H6": ("CCC", 2),
    "C4H8": ("CCCC", 3), "C2H4O": ("CCO", 2), "OCH2CH2": ("OCC", 2), "CH2CH2O": ("CCO", 2), "N(CH3)": ("N(C)", 0),
    "NMe": ("N(C)", 0), "N+(CH3)2": ("[N+](C)(C)", 0), "NMe2+": ("[N+](C)(C)", 0),
}
TERM = {  # groups with one bond
    "CH3": "C", "H3C": "C", "H": "[H]", "OH": "O", "HO": "O", "Br": "Br", "Cl": "Cl", "F": "F", "I": "I",
    "CF3": "C(F)(F)F", "F3C": "C(F)(F)F", "NH2": "N", "H2N": "N", "CN": "C#N", "N3": "N=[N+]=[N-]", "COCl": "C(=O)Cl",
    "CH=CH2": "C=C", "N+(CH3)3": "[N+](C)(C)C", "NMe3+": "[N+](C)(C)C", "N(CH3)3+": "[N+](C)(C)C", "+NMe3": "[N+](C)(C)C",
    "Me3N+": "[N+](C)(C)C", "(CH3)3N+": "[N+](C)(C)C", "NEt3+": "[N+](CC)(CC)CC", "N+Et3": "[N+](CC)(CC)CC",
    "CH(CH3)2": "C(C)C", "(CH3)2CH": "C(C)C", "secBu": "C(C)CC", "CH(CH3)CH2CH3": "C(C)CC", "CH2Ph": "Cc1ccccc1",
    "Ph": "c1ccccc1", "C6H5": "c1ccccc1",
}
_GEN = r"(?:R(?:\d{1,2}|[a-z]|F)?'{0,2}|Ar\d?'?)"  # R, R4, R12, Ra, RF, R', R1'' , Ar, Ar2 (not R + more letters)
# written forward (group first, then R: OR4, COOR5) and backward (R first: R4O, R5OOC); the first atom takes the bond
_HET_FWD = (("O", "O[1*]"), ("S", "S[1*]"), ("NH", "N[1*]"), ("COO", "C(=O)O[1*]"), ("CO2", "C(=O)O[1*]"),
            ("OCO", "OC(=O)[1*]"), ("OOC", "OC(=O)[1*]"), ("O2C", "OC(=O)[1*]"), ("CO", "C(=O)[1*]"))
_HET_BWD = (("O", "O[1*]"), ("S", "S[1*]"), ("HN", "N[1*]"), ("NH", "N[1*]"), ("OOC", "C(=O)O[1*]"), ("O2C", "C(=O)O[1*]"),
            ("OCO", "C(=O)O[1*]"), ("COO", "OC(=O)[1*]"), ("CO2", "OC(=O)[1*]"), ("CO", "C(=O)[1*]"))
_TOK = sorted(set(LINK) | set(TERM), key=len, reverse=True)


def hetero(lab: str):
    """A heteroatom (or ester) with any generic group, written either way: OR4, R4O, COOR5, NHR6 -> smiles with [1*]."""
    for k, v in _HET_FWD:
        if re.fullmatch(re.escape(k) + _GEN, lab):
            return v
    for k, v in _HET_BWD:
        if re.fullmatch(_GEN + re.escape(k), lab):
            return v
    return None


def _formula(lab: str):
    """CnH2n+1 / OCnH2n+1 / CnH2n+1O / H2n+1Cn (any n) and CnF2n+1."""
    for pat, order in ((r"(O?)C(\d+)H(\d+)(O?)", "ch"), (r"(O?)H(\d+)C(\d+)(O?)", "hc")):
        m = re.fullmatch(pat, lab)
        if m:
            c, h = (int(m.group(2)), int(m.group(3))) if order == "ch" else (int(m.group(3)), int(m.group(2)))
            if h == 2 * c + 1 and not (m.group(1) and m.group(4)):
                return ("O" if (m.group(1) or m.group(4)) else "") + "C" * c
            return None
    m = re.fullmatch(r"C(\d+)F(\d+)", lab)
    if m and int(m.group(2)) == 2 * int(m.group(1)) + 1:
        return "C(F)(F)" * (int(m.group(1)) - 1) + "C(F)(F)F"
    return None


def _reroot(smi: str, tail: int):
    """The same piece written from its tail: (smiles, index of the old head)."""
    f = Chem.MolFromSmiles(smi, sanitize=False)
    s2 = Chem.MolToSmiles(f, rootedAtAtom=tail, canonical=False)
    order = list(f.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    return s2, order.index(0)


def parse(s: str):
    """A linear condensed formula -> ("T", smiles) or ("L", (smiles, tail)) or None."""
    pieces, i = [], 0
    while i < len(s):
        if s[i] == "(":
            j = s.find(")", i)
            m = re.match(r"\d+", s[j + 1:]) if j > 0 else None
            inner = parse(s[i + 1:j]) if j > 0 else None
            if inner is None or not m or inner[0] != "L":
                return None
            pieces += [inner[1]] * int(m.group())
            i = j + 1 + len(m.group())
            continue
        for t in _TOK:
            if s.startswith(t, i):
                pieces.append(LINK[t] if t in LINK else (TERM[t], None))
                i += len(t)
                break
        else:
            m = re.match(r"C(\d+)[HF](\d+)", s[i:])
            f = _formula(m.group()) if m else None
            if not f:
                return None
            pieces.append((f, None))
            i += len(m.group())
    if len(pieces) > 1 and pieces[0][1] is None and all(t is not None for _, t in pieces[1:]):
        # written right to left (Br(CH2)10, H3C(CH2)5): the group is on the left, the bond leaves on the right
        pieces = [(p, 0) if t == 0 else _reroot(p, t) for p, t in reversed(pieces[1:])] + [pieces[0]]
    if not pieces or any(t is None for _, t in pieces[:-1]):
        return None
    rw, prev, head = Chem.RWMol(), None, None
    for smi, tail in pieces:
        off = rw.GetNumAtoms()
        rw.InsertMol(Chem.MolFromSmiles(smi, sanitize=False))
        if prev is not None:
            rw.AddBond(prev, off, Chem.BondType.SINGLE)
        head = off if head is None else head
        prev = off + tail if tail is not None else None
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    smi = Chem.MolToSmiles(m, rootedAtAtom=head, canonical=False)
    if prev is None:
        return ("T", smi)
    order = list(m.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    return ("L", (smi, order.index(prev)))


_CACHE: dict = {}


def resolve(lab: str):
    if lab in _CACHE:
        return _CACHE[lab]
    n = lab.replace("−", "-")
    if re.fullmatch(r"\(([^()]+)\)", n):  # (CH2) -> CH2
        n = n[1:-1]
    out = None
    h = hetero(n)
    if h:
        out = ("T", h)
    elif _formula(n):
        out = ("T", _formula(n))
    else:
        try:
            out = parse(n)
        except Exception:
            out = None
    _CACHE[lab] = out
    return out
